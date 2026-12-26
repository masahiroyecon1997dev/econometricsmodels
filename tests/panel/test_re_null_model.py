"""`RE`の説明変数の無いモデル（`REOptions.null_model`、`x=[]`）の構造・オプション・エラーの検証。

数値の参照実装との照合は`test_re_null_model_reference.py`が担う。
"""

from __future__ import annotations

import pickle

import polars as pl
import pytest
from _assertions import assert_close
from _constants import DATA_DIR
from _errors import raises_error
from _tolerances import TOLERANCES
from econometricsmodels import RE, ErrorCode, REOptions

_RTOL = TOLERANCES["re_null_model"]["rtol_invariant"]


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    return pl.read_csv(DATA_DIR / "fe_baseline.csv")


def _fit(df: pl.DataFrame, effects: list[str] | None = None, **options):
    return RE(
        df,
        y="y",
        x=[],
        effects=effects if effects is not None else ["entity"],
        options=REOptions(null_model=True, **options),
    ).fit()


# ── 成功パス・結果型 ─────────────────────────────────────────────


def test_null_model_has_only_the_intercept(panel):
    res = _fit(panel)

    assert res.param_names == ["const"]
    assert res.df_model == 1
    assert res.df_resid == panel.height - 1
    assert res.f_statistic is None
    assert res.f_p_value is None
    assert res.f_df_num is None
    assert res.f_df_denom is None
    assert res.hausman_statistic is None
    assert res.hausman_p_value is None
    assert res.hausman_df is None
    assert res.r_squared_within == 0.0
    assert res.r_squared_between == 0.0
    assert res.r_squared_overall == 0.0
    assert len(res.residuals) == panel.height
    assert res.augment().columns == [*panel.columns, "residuals"]
    assert [row["param_name"] for row in res.params_table()] == ["const"]


@pytest.mark.parametrize(
    "variance_method", ["swamy_arora", "wallace_hussain", "amemiya"]
)
def test_icc_is_the_entity_share_of_the_variance_components(
    panel, variance_method
):
    res = _fit(panel, variance_method=variance_method)

    assert res.sigma2_u > 0.0
    assert_close(
        res.icc,
        res.sigma2_u / (res.sigma2_u + res.sigma2_eps),
        "icc",
        rtol=_RTOL,
        atol=0.0,
    )


def test_icc_is_none_for_two_way_effects(panel):
    res = _fit(panel, effects=["entity", "time"])

    assert res.sigma2_lambda is not None
    assert res.icc is None


def test_icc_is_none_for_a_model_with_regressors(panel):
    res = RE(panel, y="y", x=["x1"], effects=["entity"]).fit()

    assert res.icc is None


def test_icc_is_zero_when_the_entity_variance_is_clipped_to_zero():
    df = pl.DataFrame(
        {
            "y": [1.0, 3.0, 3.0, 1.0, 0.0, 4.0],
            "entity": ["a", "a", "b", "b", "c", "c"],
        }
    )

    res = _fit(df)

    assert res.sigma2_u == 0.0
    assert res.icc == 0.0


def test_null_model_result_and_options_survive_pickle(panel):
    options = REOptions(null_model=True)
    res = RE(panel, y="y", x=[], effects=["entity"], options=options).fit()

    restored = pickle.loads(pickle.dumps(res))

    assert restored.icc == res.icc
    assert restored.params == res.params
    assert pickle.loads(pickle.dumps(options)).null_model is True


def test_null_model_option_defaults_to_false_and_can_be_set():
    options = REOptions()
    assert options.null_model is False

    options.null_model = True

    assert options.null_model is True
    assert "null_model=True" in repr(options)


# ── ValidationError（入力データ） ─────────────────────────────────


def test_empty_x_without_null_model_raises(panel):
    with raises_error(ErrorCode.ROLE_EMPTY, argument="x"):
        RE(panel, y="y", x=[], effects=["entity"]).fit()


def test_singleton_group_is_rejected_in_a_null_model():
    df = pl.DataFrame(
        {"y": [1.0, 2.0, 4.0, 3.0, 5.0], "entity": list("aabbc")}
    )

    with raises_error(
        ErrorCode.SINGLETON_GROUP,
        column="entity",
        group="c",
        argument="effects",
    ):
        _fit(df)


def test_outcome_constant_within_every_entity_is_rejected_in_a_null_model():
    df = pl.DataFrame(
        {"y": [1.0, 1.0, 2.0, 2.0, 5.0, 5.0], "entity": list("aabbcc")}
    )

    with raises_error(ErrorCode.OUTCOME_CONSTANT_WITHIN_ENTITY, column="y"):
        _fit(df)


def test_one_cluster_is_rejected_in_a_null_model(panel):
    # 傾きが無いと「クラスター数 > 傾きの数」の検査は働かないので、下限2の検査を確かめる。
    df = panel.with_columns(pl.lit("g").alias("one"))

    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        _fit(df, cov_type="cluster", cluster="one")


def test_one_dk_period_is_rejected_in_a_null_model(panel):
    df = panel.with_columns(pl.lit(1).alias("one"))

    with raises_error(
        ErrorCode.DK_PERIODS_TOO_FEW, n_periods=1, min_periods=2
    ):
        _fit(df, cov_type="dk", dk_time="one")


@pytest.mark.parametrize(
    "variance_method", ["swamy_arora", "wallace_hussain", "amemiya"]
)
def test_one_entity_is_rejected_in_a_null_model(panel, variance_method):
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        stage="BETWEEN_REGRESSION_ENTITY",
        n_obs=1,
        n_params=1,
    ):
        _fit(
            panel.filter(pl.col("entity") == "e00"),
            variance_method=variance_method,
        )


def test_outcome_constant_in_every_row_is_rejected_in_a_null_model(panel):
    df = panel.with_columns(pl.lit(2.0).alias("y"))

    with raises_error(ErrorCode.OUTCOME_CONSTANT, column="y"):
        _fit(df)


@pytest.mark.parametrize("effects", [["entity"], ["entity", "time"]])
def test_smallest_panel_is_estimated(effects):
    # 2個体×2期。クラスター数もDKの時点数も下限の2。
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 4.0, 7.0],
            "entity": ["a", "a", "b", "b"],
            "time": [1, 2, 1, 2],
        }
    )

    for options in (
        {"cov_type": "cluster", "cluster": "entity"},
        {"cov_type": "dk", "dk_time": "time"},
    ):
        res = _fit(df, effects=effects, **options)
        assert res.stat_df == 1
        assert res.std_errors["const"] > 0.0
        assert_close(res.params["const"], 3.5, "const", rtol=_RTOL, atol=0.0)


# ── ValidationError（オプション） ────────────────────────────────


def test_null_model_with_regressors_raises(panel):
    with raises_error(
        ErrorCode.OPTION_UNUSED, option="null_model", condition="x=[]"
    ):
        RE(
            panel,
            y="y",
            x=["x1"],
            effects=["entity"],
            options=REOptions(null_model=True),
        ).fit()


@pytest.mark.parametrize("value", [1, "yes", None])
def test_null_model_that_is_not_a_bool_raises(value):
    with pytest.raises(TypeError, match="null_model must be a bool"):
        REOptions(null_model=value)
    options = REOptions()
    with pytest.raises(TypeError, match="null_model must be a bool"):
        options.null_model = value


# ── ComputationError ─────────────────────────────────────────────


def test_absorption_that_does_not_converge_raises_in_a_null_model():
    # 不均衡の2-wayは、説明変数が無くても`y`の交互射影を使う。
    df = pl.read_csv(DATA_DIR / "re_unb_small_panel.csv")

    with raises_error(
        ErrorCode.ABSORPTION_NOT_CONVERGED,
        stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
    ):
        _fit(df, effects=["entity", "time"], max_iter=1)
