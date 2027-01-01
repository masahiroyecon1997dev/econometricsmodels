"""`FEIV`・`FEIVResults`（Pythonのラッパー）の公開面のテスト。

数値の正しさは`test_fe_iv_binding.py`が`_lib`を直接呼んで照合する。ここでは、ラッパーが
`_lib`の結果を公開の形（`x_endog`の順の辞書・`FEResults`・診断のdataclass）にそろえること、
オプションの既定値、結果の型を確かめる。
"""

from __future__ import annotations

import pickle
from functools import partial

import _error_expectations as msgs
import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_option_case_insensitive,
    assert_same_estimates,
)
from _errors import raises_error
from _helpers import CASE_SPELLINGS, effects_by_label
from _tolerances import TOLERANCES
from econometricsmodels import (
    FE,
    FEIV,
    CraggDonaldResult,
    EffectiveFResult,
    ErrorCode,
    FEIVOptions,
    FEIVResults,
    FEOptions,
    FEResults,
    KleibergenPaapResult,
    _lib,
)

from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)

N_ENTITIES = 12
N_PERIODS = 5


_TOL = TOLERANCES["fe_iv_api"]
_assert_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])


def _make_data(n_periods: int) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    n = N_ENTITIES * n_periods
    entity = np.repeat(np.arange(N_ENTITIES), n_periods)
    time = np.tile(np.arange(n_periods), N_ENTITIES)
    alpha = rng.normal(size=N_ENTITIES)[entity]
    z1, z2, z3, x1, u = (rng.normal(size=n) for _ in range(5))
    a = 0.8 * z1 + 0.4 * z2 + 0.5 * u + alpha + rng.normal(size=n)
    b = 0.3 * z1 - 0.7 * z3 + 0.5 * u + rng.normal(size=n)
    y = a + 0.5 * b + x1 + u + alpha
    return pl.DataFrame(
        {
            "y": y,
            "a": a,
            "b": b,
            "x1": x1,
            "z1": z1,
            "z2": z2,
            "z3": z3,
            "entity": entity,
            "time": time,
        }
    )


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    return _make_data(N_PERIODS)


@pytest.fixture(scope="module")
def long_data() -> pl.DataFrame:
    # 第一段階とWu-Hausmanの補助回帰を`FE`で組み直すには、DKの時点数が傾きの数
    # （補助回帰は5）より多くなければならない。
    return _make_data(12)


def _fit(data: pl.DataFrame, x_endog: list[str], **options) -> FEIVResults:
    return FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=x_endog,
        instruments=["z1", "z2", "z3"],
        effects=["entity"],
        options=FEIVOptions(**options),
    ).fit()


# ── 成功パス・結果型 ─────────────────────────────────────────────────────


def test_fit_succeeds_and_returns_fe_iv_results(data):
    result = _fit(data, ["a", "b"])
    assert isinstance(result, FEIVResults)
    assert result.param_names == ["x1", "a", "b"]
    assert result.n_obs == N_ENTITIES * N_PERIODS
    assert result.n_groups == {"entity": N_ENTITIES}
    assert result.dep_var_name == "y"


def test_default_options_use_classical_cov_type(data):
    result = FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1", "z2"],
        effects=["entity"],
    ).fit()
    assert result.cov_type == "classical"
    assert result.stat_dist == "t"
    assert result.stat_df == result.df_resid
    assert result.wald_dist == "f"
    assert result.wald_df_denom == result.df_resid


# ── API構造 ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("x_endog", [["a", "b"], ["b", "a"]])
def test_per_endogenous_results_follow_the_order_of_x_endog(data, x_endog):
    """`weak_instrument_f_statistics`と`first_stage`は`x_endog`の順に並ぶ
    （何度呼んでも、pickleから復元しても同じ）。"""
    result = _fit(data, x_endog)
    for res in (result, pickle.loads(pickle.dumps(result))):
        for _ in range(10):
            assert list(res.weak_instrument_f_statistics) == x_endog
            assert list(res.first_stage) == x_endog


def test_weak_instrument_f_statistics_match_the_engine(data):
    result = _fit(data, ["a", "b"])
    assert result.weak_instrument_f_statistics == (
        result._raw.weak_instrument_f_statistics
    )
    assert result.weak_instrument_f_df_num == 3
    assert result.weak_instrument_f_df_denom is not None


@pytest.mark.parametrize(
    "options",
    [{}, {"cov_type": "cluster", "cluster": "entity"}],
    ids=["classical", "cluster"],
)
def test_first_stage_returns_fe_results(data, options):
    result = _fit(data, ["a", "b"], **options)
    stages = result.first_stage
    for name, stage in stages.items():
        assert isinstance(stage, FEResults)
        assert stage.dep_var_name == name
        assert stage.param_names == ["x1", "z1", "z2", "z3"]
        assert stage.n_groups == {"entity": N_ENTITIES}
        assert stage.cov_type == result.cov_type
        # 第一段階では全体のF検定を計算しない。
        assert stage.f_statistic is None
        assert list(effects_by_label(stage)) == ["entity"]


def test_overid_and_wu_hausman_are_exposed(data):
    result = _fit(data, ["a"])
    assert result.overid_df == 2
    assert result.overid_statistic is not None
    assert result.overid_p_value is not None
    assert result.wu_hausman_df_num == 1
    assert result.wu_hausman_statistic is not None


@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_wu_hausman_ignores_a_column_named_like_the_auxiliary_residual(
    data, estimator
):
    """外生変数の列名が補助回帰の第一段階残差の列名（`{内生変数}_first_stage_resid`）と
    同じでも、Wu-Hausmanの結果は列名を変えただけの同じモデルと変わらない（補助列名は
    補助回帰の内部のラベルで、結果は位置で読む）。"""
    clash = "a_first_stage_resid"
    reference = _fit(data, ["a"], estimator=estimator)
    renamed = FEIV(
        data.rename({"x1": clash}),
        y="y",
        x_exog=[clash],
        x_endog=["a"],
        instruments=["z1", "z2", "z3"],
        effects=["entity"],
        options=FEIVOptions(estimator=estimator),
    ).fit()

    assert renamed.wu_hausman_statistic == reference.wu_hausman_statistic
    assert renamed.wu_hausman_p_value == reference.wu_hausman_p_value
    assert renamed.wu_hausman_df_num == reference.wu_hausman_df_num
    assert renamed.wu_hausman_df_denom == reference.wu_hausman_df_denom


def _overid(data, x_endog=("a",), instruments=("z1", "z2", "z3"), **options):
    result = FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=list(x_endog),
        instruments=list(instruments),
        effects=["entity"],
        options=FEIVOptions(**options),
    ).fit()
    return result.overid_statistic, result.overid_p_value, result.overid_df


def test_two_sls_overid_follows_cov_type(data):
    classical = _overid(data)
    robust = _overid(data, cov_type="hc1")
    cluster = _overid(data, cov_type="cluster", cluster="entity")
    assert classical[2] == robust[2] == cluster[2] == 2
    # 3つは別の検定。HC1〜HC3は同じ重みなので同じ値。
    assert len({classical[0], robust[0], cluster[0]}) == 3
    assert _overid(data, cov_type="hc2") == robust
    assert _overid(data, cov_type="hc3") == robust


@pytest.mark.parametrize(
    ("cov_options", "weight"),
    [
        ({"cov_type": "hc1"}, "robust"),
        ({"cov_type": "cluster", "cluster": "entity"}, "cluster"),
    ],
)
def test_two_sls_overid_equals_gmm_hansen_j_of_the_same_weight(
    data, cov_options, weight
):
    gmm_options = {"estimator": "gmm", "gmm_weight_type": weight}
    if weight == "cluster":
        gmm_options["cluster"] = "entity"
    two_sls = _overid(data, **cov_options)
    gmm = _overid(data, **gmm_options)
    assert two_sls[2] == gmm[2]
    _assert_close(two_sls[0], gmm[0], "overid_statistic")
    _assert_close(two_sls[1], gmm[1], "overid_p_value")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "sargan"),
        ({"cov_type": "classical"}, "sargan"),
        ({"cov_type": "hc1"}, "hansen_j"),
        ({"cov_type": "hc2"}, "hansen_j"),
        ({"cov_type": "hc3"}, "hansen_j"),
        ({"cov_type": "cluster", "cluster": "entity"}, "hansen_j"),
        ({"estimator": "gmm"}, "hansen_j"),
        (
            {"estimator": "gmm", "gmm_type": "one_step"},
            "hansen_j",
        ),
        (
            {"estimator": "gmm", "gmm_weight_type": "classical"},
            "hansen_j",
        ),
    ],
)
def test_overid_test_names_the_test_of_overid_statistic(
    data, options, expected
):
    result = FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1", "z2", "z3"],
        effects=["entity"],
        options=FEIVOptions(**options),
    ).fit()
    assert result.overid_statistic is not None
    assert result.overid_test == expected
    assert pickle.loads(pickle.dumps(result)).overid_test == expected


def test_overid_test_is_none_exactly_when_overid_statistic_is_none(
    data, long_data
):
    def fit(frame, instruments, **options):
        return FEIV(
            frame,
            y="y",
            x_exog=["x1"],
            x_endog=["a"],
            instruments=instruments,
            effects=["entity"],
            options=FEIVOptions(**options),
        ).fit()

    results = [
        fit(data, ["z1"]),  # 丁度識別
        fit(data, ["z1"], estimator="gmm"),
        fit(long_data, ["z1", "z2", "z3"], cov_type="dk", dk_time="time"),
        fit(
            data.with_columns(three=pl.col("entity") % 3),
            ["z1", "z2", "z3"],
            cov_type="cluster",
            cluster="three",
        ),
    ]
    for result in results:
        assert result.overid_statistic is None
        assert result.overid_test is None


def test_two_sls_overid_is_none_for_driscoll_kraay(long_data):
    assert _overid(long_data, cov_type="dk", dk_time="time") == (
        None,
        None,
        None,
    )


def test_two_sls_overid_is_none_with_fewer_clusters_than_instruments(data):
    # l = 外生変数1 + 除外操作変数3 = 4。クラスター数3では重みが特異で、4では定義できる。
    grouped = data.with_columns(
        three=pl.col("entity") % 3, four=pl.col("entity") % 4
    )
    assert _overid(grouped, cov_type="cluster", cluster="three") == (
        None,
        None,
        None,
    )
    statistic, p_value, df = _overid(
        grouped, cov_type="cluster", cluster="four"
    )
    assert statistic is not None
    assert p_value is not None
    assert df == 2


def test_just_identified_model_has_no_overid_test(data):
    result = FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1"],
        effects=["entity"],
    ).fit()
    assert result.overid_statistic is None
    assert result.overid_p_value is None
    assert result.overid_df is None


def test_x_exog_may_be_empty(data):
    result = FEIV(
        data,
        y="y",
        x_exog=[],
        x_endog=["a"],
        instruments=["z1", "z2"],
        effects=["entity"],
    ).fit()
    assert result.param_names == ["a"]


def test_r_squared_properties_are_floats(data):
    result = _fit(data, ["a"])
    for value in (
        result.r_squared_within,
        result.r_squared_between,
        result.r_squared_overall,
    ):
        assert isinstance(value, float)


# ── 固定効果 ─────────────────────────────────────────────────────────────


def test_fixed_effects_are_keyed_by_the_effects_columns(data):
    one_way = effects_by_label(_fit(data, ["a"]))
    assert list(one_way) == ["entity"]
    assert len(one_way["entity"]) == N_ENTITIES
    two_way = FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1", "z2"],
        effects=["entity", "time"],
    ).fit()
    assert list(effects_by_label(two_way)) == ["entity", "time"]
    assert two_way.n_groups == {"entity": N_ENTITIES, "time": N_PERIODS}


# ── 診断 ─────────────────────────────────────────────────────────────────


def test_cragg_donald_wraps_the_engine_output(data):
    result = _fit(data, ["a", "b"])
    raw = result._raw.cragg_donald()
    wrapped = result.cragg_donald()
    assert isinstance(wrapped, CraggDonaldResult)
    assert wrapped.statistic == raw.statistic
    assert wrapped.n_endog == 2
    assert wrapped.n_excluded == 3
    assert wrapped.tsls_size_critical_values == (
        None
        if raw.tsls_size is None
        else {level: value for level, value in raw.tsls_size}
    )


def test_cragg_donald_equals_the_partial_f_for_one_endogenous_variable(data):
    result = _fit(data, ["a"])
    _assert_close(
        result.cragg_donald().statistic,
        result.weak_instrument_f_statistics["a"],
        "cragg_donald",
    )


def test_kleibergen_paap_wraps_the_engine_output(data):
    result = _fit(data, ["a", "b"])
    wrapped = result.kleibergen_paap()
    raw = result._raw.kleibergen_paap()
    assert isinstance(wrapped, KleibergenPaapResult)
    assert wrapped.rk_lm_statistic == raw.rk_lm_statistic
    assert wrapped.rk_wald_f == raw.rk_wald_f
    assert wrapped.n_endog == 2


def test_kleibergen_paap_follows_cov_type(data):
    classical = _fit(data, ["a"], cov_type="classical")
    _assert_close(
        classical.kleibergen_paap().rk_wald_f,
        classical.cragg_donald().statistic,
        "classical rk_wald_f",
    )


def test_effective_f_wraps_the_engine_output_and_takes_alpha_by_keyword(data):
    result = _fit(data, ["a"])
    wrapped = result.effective_f(alpha=0.1)
    assert isinstance(wrapped, EffectiveFResult)
    assert wrapped.alpha == 0.1
    assert wrapped.statistic == result._raw.effective_f(0.1).statistic
    with pytest.raises(TypeError, match="positional"):
        result.effective_f(0.1)  # type: ignore[misc]


def test_effective_f_needs_one_endogenous_variable(data):
    with raises_error(ErrorCode.EFFECTIVE_F_ENDOGENOUS_COUNT, n_endog=2):
        _fit(data, ["a", "b"]).effective_f()


# ── オプション ───────────────────────────────────────────────────────────


def test_options_is_reexported_from_the_engine():
    assert FEIVOptions is _lib.FEIVOptions


def test_options_are_not_read_before_fit(data):
    """コンストラクタは検証しない。`fit()`で初めて`ValidationError`になる。"""
    estimator = FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1", "z2"],
        effects=["entity"],
        options=FEIVOptions(cov_type="hc0"),
    )
    with raises_error(
        ErrorCode.COV_TYPE_NOT_AVAILABLE_FOR_MODEL,
        value="hc0",
        model="FEIV",
        allowed=msgs.ALLOWED_COV_TYPES_PANEL,
    ):
        estimator.fit()


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", PANEL_COV_TYPES)
def test_cov_type_is_case_insensitive(data, cov_type, spelling):
    """全`cov_type`で、`res.cov_type`が正規形（小文字）で返り、どの大文字小文字の綴りでも正規形と
    同一の推定結果になる。`hc0`はFEIVでは受け付けない（`test_fe_iv_validation.py`）。`dk`は
    `dk_time`が無いと`ValidationError`になるため`dk_time="time"`を渡す。"""
    kwargs = {
        "dk": {"dk_time": "time"},
        "cluster": {"cluster": "entity"},
    }.get(cov_type, {})

    def fit(label: str) -> FEIVResults:
        return _fit(data, ["a", "b"], cov_type=label, **kwargs)

    assert_option_case_insensitive(fit, "cov_type", cov_type, spelling)


def test_confidence_level_changes_the_interval_width(data):
    narrow = _fit(data, ["a"], confidence_level=0.8)
    wide = _fit(data, ["a"], confidence_level=0.99)
    lower_n, upper_n = narrow.conf_int["a"]
    lower_w, upper_w = wide.conf_int["a"]
    assert upper_w - lower_w > upper_n - lower_n


def test_dk_reports_the_bandwidth_used(data):
    result = _fit(data, ["a"], cov_type="dk", dk_time="time")
    assert result.dk_bandwidth_used is not None
    assert _fit(data, ["a"]).dk_bandwidth_used is None


# ── Driscoll-Kraayのカーネル（dk_kernel・dk_kernel_used） ───────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "qs"])
def test_dk_kernel_is_case_insensitive(data, kernel, spelling):
    def fit(label: str):
        return _fit(
            data, ["a"], cov_type="dk", dk_time="time", dk_kernel=label
        )

    assert_option_case_insensitive(fit, "dk_kernel_used", kernel, spelling)


def test_dk_kernel_defaults_to_bartlett_and_is_none_unless_dk(data):
    def fit(label: str | None):
        return _fit(
            data, ["a"], cov_type="dk", dk_time="time", dk_kernel=label
        )

    default = fit(None)
    assert default.dk_kernel_used == "bartlett"
    assert_same_estimates(default, fit("bartlett"))
    assert _fit(data, ["a"]).dk_kernel_used is None


# 参照パッケージの無いカーネルは、第一段階とWu-Hausman検定を、同じ列の`FE`と比べる。
_DK_KERNEL_CASES = pytest.mark.parametrize(
    ("kernel", "bandwidth"),
    [("parzen", None), ("parzen", 3), ("qs", None), ("qs", 2), ("qs", 2.5)],
)


def _dk_options(kernel: str, bandwidth: float | None) -> dict:
    return {
        "cov_type": "dk",
        "dk_time": "time",
        "dk_kernel": kernel,
        "dk_bandwidth": bandwidth,
    }


@_DK_KERNEL_CASES
def test_first_stage_matches_fe_with_dk_kernel(long_data, kernel, bandwidth):
    options = _dk_options(kernel, bandwidth)
    stages = _fit(long_data, ["a", "b"], **options).first_stage
    for name, stage in stages.items():
        direct = FE(
            long_data,
            y=name,
            x=["x1", "z1", "z2", "z3"],
            effects=["entity"],
            options=FEOptions(**options),
        ).fit()
        assert stage.dk_kernel_used == direct.dk_kernel_used == kernel
        assert stage.dk_bandwidth_used == direct.dk_bandwidth_used
        assert stage.param_names == direct.param_names
        for field in ("params", "std_errors", "p_values"):
            assert_dict_close(
                getattr(stage, field),
                getattr(direct, field),
                f"{name}/{field}",
                rtol=_TOL["rtol"],
                atol=_TOL["atol"],
            )


@_DK_KERNEL_CASES
def test_wu_hausman_matches_augmented_fe_with_dk_kernel(
    long_data, kernel, bandwidth
):
    options = _dk_options(kernel, bandwidth)
    result = _fit(long_data, ["a", "b"], **options)

    # 第一段階の残差を、個体内平均を引いた列の最小二乗で作って足す。
    columns = ["a", "b", "x1", "z1", "z2", "z3"]
    within = long_data.select(
        pl.col(c) - pl.col(c).mean().over("entity") for c in columns
    )
    regressors = within.select("x1", "z1", "z2", "z3").to_numpy()
    endog = within.select("a", "b").to_numpy()
    coef = np.linalg.lstsq(regressors, endog, rcond=None)[0]
    residuals = endog - regressors @ coef
    augmented = FE(
        long_data.with_columns(
            pl.Series("va", residuals[:, 0]),
            pl.Series("vb", residuals[:, 1]),
        ),
        y="y",
        x=["x1", "a", "b", "va", "vb"],
        effects=["entity"],
        options=FEOptions(**options),
    ).fit()

    names = ["va", "vb"]
    beta = np.array([augmented.params[n] for n in names])
    cov = np.array(
        [[augmented.cov_params[i][j] for j in names] for i in names]
    )
    wald = float(beta @ np.linalg.solve(cov, beta)) / len(names)

    assert result.wu_hausman_df_num == len(names)
    assert result.wu_hausman_df_denom == augmented.stat_df
    _assert_close(result.wu_hausman_statistic, wald, label="wu_hausman")


# ── repr ─────────────────────────────────────────────────────────────────


def test_repr_has_header_and_one_row_per_coefficient(data):
    text = repr(_fit(data, ["a", "b"]))
    lines = text.splitlines()
    assert lines[0].startswith("FEIVResults(dep_var='y'")
    assert len(lines) == 2 + 3
