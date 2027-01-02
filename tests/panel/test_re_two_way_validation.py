"""2-way REの入力・オプションの検証（`ValidationError`）と計算上のエラー（`ComputationError`）。

Hausman検定の補助回帰に必要なクラスター数・DKの時点数、between回帰・内部の2-way FEの
自由度の境界を含む。境界の反対側の成功パスは、失敗側と同じ見出しに置く。
成功パス・構造は`test_re_two_way_api.py`。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_dict_close,
)
from _constants import DATA_DIR
from _errors import approx_param, raises_error
from _re_oracle import hand_computed
from _re_two_way_helpers import (
    SHAPES,
    dense_gls,
    fit_two_way,
    shape_panel,
    two_way_baseline,
    two_way_oracle,
    two_way_small_panel,
)
from _tolerances import TOLERANCES
from econometricsmodels import (
    RE,
    ErrorCode,
    REOptions,
)

from benchmark.panel.constants import (
    SCENARIO_X_COLS,
)

_TOL = TOLERANCES["re_two_way_api"]
RTOL_HAND = _TOL["rtol_hand"]


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    return two_way_small_panel()


# ── ValidationError（入力データ: 列の値・singleton） ────


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("role", ["entity", "time", "cluster", "dk_time"])
def test_non_finite_float_group_key_columns_raise(panel, role, bad):
    """float型のグループキー列（entity・time・cluster・dk_time）のNaN・infは
    `ValidationError`（自動で除外・変換しない）。"""
    df = panel.with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(bad)
        .otherwise(pl.col("time").cast(pl.Float64))
        .alias("key")
    )
    kwargs = {
        "entity": {"effects": ["key", "time"], "options": REOptions()},
        "time": {"effects": ["entity", "key"], "options": REOptions()},
        "cluster": {
            "effects": ["entity", "time"],
            "options": REOptions(cov_type="cluster", cluster="key"),
        },
        "dk_time": {
            "effects": ["entity", "time"],
            "options": REOptions(cov_type="dk", dk_time="key", dk_bandwidth=1),
        },
    }[role]
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="key",
        value=approx_param(bad),
        row=3,
        argument="effects" if role in ("entity", "time") else role,
        data_argument="data",
    ):
        RE(df, y="y", x=["x1"], **kwargs).fit()


def test_time_with_null_values_raises(panel):
    df = panel.with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(None)
        .otherwise(pl.col("time"))
        .alias("time")
    )
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="time",
        count=1,
        argument="effects",
        data_argument="data",
    ):
        fit_two_way(df, REOptions())


def test_singleton_time_raises(panel):
    """最後の時点を1観測だけ残すと、時点のsingletonで`ValidationError`。"""
    keep = (pl.col("time") != 4) | (pl.int_range(pl.len()).over("time") == 0)
    with raises_error(
        ErrorCode.SINGLETON_GROUP,
        argument="effects",
        data_argument="data",
        column="time",
        group="4",
    ):
        fit_two_way(panel.filter(keep), REOptions(), x=("x1",))


# ── ValidationError（入力データ: 水準数の上限） ──────


def test_too_many_levels_in_the_smaller_dimension_raises():
    """不均衡の2-wayは、水準の少ない方の次元が3,000を超えると拒否する
    （3,001水準ずつの鎖。どの水準も2行）。"""
    levels = 3001
    ids = np.arange(levels)
    df = pl.DataFrame(
        {
            "entity": np.repeat(ids, 2),
            "time": np.column_stack([ids, (ids + 1) % levels]).ravel(),
            "x1": np.sin(np.arange(2 * levels)),
            "y": np.cos(np.arange(2 * levels)),
        }
    )
    with raises_error(
        ErrorCode.TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE,
        column="time",
        argument="effects",
        data_argument="data",
        n_levels=levels,
        max_levels=3000,
    ):
        fit_two_way(df, REOptions(), x=("x1",))


def _two_per_level_chain(levels: int) -> pl.DataFrame:
    """個体が`levels`水準、時点が`levels + 1`水準で、どの水準も2行以上の鎖。"""
    ids = np.arange(levels)
    entity = np.concatenate([np.repeat(ids, 2), [0, 1]])
    time = np.concatenate(
        [np.column_stack([ids, ids + 1]).ravel(), [levels, 0]]
    )
    rows = np.arange(entity.size)
    return pl.DataFrame(
        {"entity": entity, "time": time, "x1": np.sin(rows), "y": np.cos(rows)}
    )


def test_the_dimension_limit_names_the_dimension_with_fewer_levels():
    with raises_error(
        ErrorCode.TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE,
        column="entity",
        n_levels=3001,
        max_levels=3000,
    ):
        fit_two_way(_two_per_level_chain(3001), REOptions(), x=("x1",))


def test_singletons_are_reported_before_the_dimension_limit():
    df = _two_per_level_chain(3001)
    singleton = df.tail(1).with_columns(entity=pl.lit(9999, dtype=pl.Int64))
    with raises_error(
        ErrorCode.SINGLETON_GROUP, column="entity", group="9999"
    ):
        fit_two_way(pl.concat([df, singleton]), REOptions(), x=("x1",))


def test_the_dimension_limit_does_not_apply_to_one_way():
    df = _two_per_level_chain(3001)
    res = fit_two_way(df, REOptions(), x=("x1",), two_way=False)
    assert res.n_groups["entity"] == 3001


# ── ValidationError（入力データ: クラスター数・DKの時点数） ────


def test_two_way_hausman_cluster_count_must_cover_the_auxiliary_slopes(panel):
    """時点でクラスタリング（G = 4）。RE本体の傾き3個には足りるが、補助回帰の傾き
    （`x*`の3個と`x̃`の1個）には足りず`ValidationError`になる。`x1 + xi`なら通る。"""
    options = REOptions(cov_type="cluster", cluster="time")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=4,
        n_slopes=4,
        min_clusters=5,
    ):
        fit_two_way(panel, options, x=("x1", "xi", "xt"))
    res = fit_two_way(panel, options, x=("x1", "xi"))
    hand = two_way_oracle(
        panel, ("x1", "xi"), "cluster", cluster=panel["time"].to_numpy() - 1
    )
    assert res.hausman_df == 1
    assert_close(
        res.hausman_statistic,
        hand["hausman_statistic"],
        "hausman_statistic",
        rtol=RTOL_HAND,
        atol=0.0,
    )


def test_two_way_hausman_dk_periods_must_exceed_the_slopes(panel):
    """`dk_time`を3時点にまとめる。RE本体の傾き3個では`T = 3 <= q`で
    `ValidationError`、`x1 + xi`（q = 2）なら通って手計算と一致する。"""
    options = REOptions(cov_type="dk", dk_time="dk3", dk_bandwidth=1)
    with raises_error(
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
        n_periods=3,
        n_coefficients=3,
        min_periods=4,
        stage="OVERALL_F_TEST",
    ):
        fit_two_way(panel, options, x=("x1", "xi", "xt"))
    res = fit_two_way(panel, options, x=("x1", "xi"))
    hand = two_way_oracle(panel, ("x1", "xi"), "dk", dk_time_col="dk3")
    assert_close(
        res.hausman_statistic,
        hand["hausman_statistic"],
        "hausman_statistic",
        rtol=RTOL_HAND,
        atol=0.0,
    )


def test_unbalanced_cluster_count_must_cover_the_auxiliary_slopes(panel):
    """不均衡では`xi`・`xt`の時点平均も変わるので、between回帰を使わない
    `wallace_hussain`で確かめる。"""
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=4,
        n_slopes=4,
        min_clusters=5,
    ):
        fit_two_way(
            panel.slice(1),
            REOptions(
                cov_type="cluster",
                cluster="time",
                variance_method="wallace_hussain",
            ),
            x=("x1", "xi", "xt"),
        )


def test_unbalanced_dk_periods_must_exceed_the_slopes(panel):
    with raises_error(
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
        n_periods=3,
        n_coefficients=3,
        min_periods=4,
        stage="OVERALL_F_TEST",
    ):
        fit_two_way(
            panel.slice(1),
            REOptions(
                cov_type="dk",
                dk_time="dk3",
                dk_bandwidth=1,
                variance_method="wallace_hussain",
            ),
            x=("x1", "xi", "xt"),
        )


# ── ValidationError（入力データ: 自由度・推定に必要な変動） ────


def test_two_way_with_too_few_degrees_of_freedom_for_the_internal_fe_raises(
    panel,
):
    """内部の2-way FEの自由度（`n - N - T + 1 - k_tv`）が足りない2×2パネル。"""
    df = panel.filter(
        pl.col("entity").is_in(["e1", "e2"]) & (pl.col("time") <= 2)
    )
    with raises_error(
        ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
        n_obs=4,
        n_params=1,
        n_effects=3,
        min_obs=5,
        stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
    ):
        fit_two_way(df, REOptions(), x=("x1",))


@SHAPES
def test_two_way_with_many_regressors_raises_because_time_means_cannot_be_fitted(
    unbalanced,
):
    """`k = 20`・`T = 6`: 時点平均のbetween回帰が`T <= K_b + 1`で失敗する。"""
    many = shape_panel(
        pl.read_csv(DATA_DIR / "fe_many_regressors.csv"), unbalanced
    )
    with raises_error(
        ErrorCode.EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS,
        stage="BETWEEN_REGRESSION_TIME",
        column="time",
        n_groups=6,
    ):
        fit_two_way(
            many,
            REOptions(),
            x=tuple(SCENARIO_X_COLS["many_regressors"]),
        )


@pytest.mark.parametrize(("n_entities", "n_periods"), [(3, 3), (3, 4), (6, 3)])
def test_between_regression_success_boundary_matches_hand_computed(
    panel, n_entities, n_periods
):
    """between回帰の成功境界（`N = K_b + 2`・`T = K_b + 2`、`K_b = 1`）。"""
    df = panel.filter(
        pl.col("entity").is_in([f"e{i}" for i in range(1, n_entities + 1)])
        & (pl.col("time") <= n_periods)
    )
    res = fit_two_way(df, REOptions(cov_type="classical"), x=("x1",))
    hand = hand_computed(df, ["x1"], "classical", two_way=True)
    for field in ("params", "std_errors"):
        assert_dict_close(
            getattr(res, field),
            hand[field],
            field,
            rtol=RTOL_HAND,
            atol=0.0,
        )
    assert_close(
        res.sigma2_lambda,
        hand["sigma2_lambda"],
        "sigma2_lambda",
        rtol=RTOL_HAND,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("keep", "means"),
    [
        # 2時点: 時点平均のbetween回帰（`[1, x̄.ₜ]`）が`T = 2 <= K_b + 1`で失敗する。
        (pl.col("time") <= 2, "time"),
        # 2エンティティ: 個体平均のbetween回帰が`N = 2 <= K_b + 1`で失敗する。
        (pl.col("entity").is_in(["e1", "e2"]), "entity"),
    ],
)
def test_between_regression_failure_names_the_regression(panel, keep, means):
    """2-wayは個体平均・時点平均の2本のbetween回帰を推定するため、失敗したメッセージが
    どちらかを示す。"""
    with raises_error(
        ErrorCode.EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS,
        stage=f"BETWEEN_REGRESSION_{means.upper()}",
        column=means,
        n_groups=2,
    ):
        fit_two_way(panel.filter(keep), REOptions(), x=("x1",))


@pytest.fixture(scope="module")
def five_rows(panel) -> pl.DataFrame:
    """2個体×2時点に同じ組の行を1つ足した、観測5の不均衡パネル。"""
    square = panel.filter(
        pl.col("entity").is_in(["e1", "e2"]) & (pl.col("time") <= 2)
    )
    extra = square[[0]].with_columns(
        x1=pl.col("x1") + 0.7,
        x2=pl.col("x2") - 0.3,
        y=pl.col("y") + 1.1,
    )
    return pl.concat([square, extra])


@pytest.mark.parametrize("method", ["wallace_hussain", "amemiya"])
def test_unbalanced_internal_fe_degrees_of_freedom_boundary(five_rows, method):
    """内部の2-way FEの自由度（`n - N - T + 1 - k_tv`）が1なら推定でき、0なら
    拒否する。"""
    options = REOptions(variance_method=method)
    res = fit_two_way(five_rows, options, x=("x1",))
    assert res.df_resid == 3
    assert_dict_close(
        res.params,
        dict(
            zip(
                res.param_names,
                dense_gls(res, five_rows, ("x1",)),
                strict=True,
            )
        ),
        "params",
        rtol=RTOL_HAND,
        atol=0.0,
    )
    with raises_error(
        ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
        n_obs=5,
        n_params=2,
        n_effects=3,
        min_obs=6,
        stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
    ):
        fit_two_way(five_rows, options, x=("x1", "x2"))


def test_unbalanced_amemiya_rejects_one_dimensional_columns(panel):
    """不均衡パネルでも、片方の次元でしか変わらない列があるAmemiyaは列名を示して拒否する。"""
    options = REOptions(variance_method="amemiya")
    with raises_error(
        ErrorCode.AMEMIYA_REQUIRES_WITHIN_VARIATION,
        argument="x",
        data_argument="data",
        columns=["xi", "xt"],
    ):
        fit_two_way(panel[list(range(1, 24))], options, x=("x1", "xi", "xt"))


# ── ValidationError（オプション） ──────────────────────


def test_dk_time_is_independent_of_time(panel):
    """2-wayでも`cov_type="dk"`は`dk_time`が必須で、`time`は借用されない。
    `dk_time`が`time`と同じ列でも指定できる。"""
    with raises_error(ErrorCode.DK_TIME_REQUIRED):
        fit_two_way(panel, REOptions(cov_type="dk"), x=("x1", "xi"))

    res = fit_two_way(
        panel,
        REOptions(cov_type="dk", dk_time="time"),
        x=("x1", "xi"),
    )
    assert res.n_groups["time"] == 4
    assert res.dk_bandwidth_used == 1


# (データ, 2-wayか)。値の検査は、交互射影を使わないバランス・1-wayでも行う。
_ABSORPTION_SHAPES = pytest.mark.parametrize(
    ("unbalanced", "two_way"),
    [(False, True), (True, True), (False, False)],
    ids=["balanced", "unbalanced", "one_way"],
)


@_ABSORPTION_SHAPES
@pytest.mark.parametrize("tol", [0.0, -1e-9, float("inf"), float("nan")])
def test_absorption_tol_must_be_positive_and_finite(
    panel, tol, unbalanced, two_way
):
    with raises_error(ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE, option="tol"):
        fit_two_way(
            shape_panel(panel, unbalanced),
            REOptions(tol=tol),
            x=("x1",),
            two_way=two_way,
        )


@_ABSORPTION_SHAPES
@pytest.mark.parametrize("max_iter", [0, -1, 10_001])
def test_absorption_max_iter_must_be_in_range(
    panel, max_iter, unbalanced, two_way
):
    with raises_error(
        ErrorCode.MAX_ITER_OUT_OF_RANGE, value=max_iter, min=1, max=10_000
    ):
        fit_two_way(
            shape_panel(panel, unbalanced),
            REOptions(max_iter=max_iter),
            x=("x1",),
            two_way=two_way,
        )


@pytest.mark.parametrize("max_iter", [1, 10_000])
def test_absorption_max_iter_range_ends_are_accepted(panel, max_iter):
    """範囲の両端はバランスパネル（交互射影を使わない）で受理される。"""
    assert (
        fit_two_way(panel, REOptions(max_iter=max_iter), x=("x1",)).n_obs == 24
    )


# ── ComputationError ──────────────────────────────────


@SHAPES
def test_two_way_constant_column_raises_computation_error(panel, unbalanced):
    """切片と共線な定数列は、between回帰では落ちて最終回帰が特異になる。"""
    df = shape_panel(panel, unbalanced).with_columns(c=pl.lit(2.0))
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, stage="QUASI_DEMEANED_REGRESSION"
    ):
        fit_two_way(df, REOptions(), x=("x1", "c"))


@SHAPES
@pytest.mark.parametrize(
    ("columns", "x", "stage"),
    [
        # 2-way within変換後に変動する列同士の完全共線（内部の2-way FEが検出）。
        (
            {"x3": 2 * pl.col("x1") + 3 * pl.col("x2")},
            ("x1", "x2", "x3"),
            "VARIANCE_COMPONENT_WITHIN_REGRESSION",
        ),
        (
            {"x3": 1e8 * pl.col("x1")},
            ("x1", "x3"),
            "VARIANCE_COMPONENT_WITHIN_REGRESSION",
        ),
        # 個体間でのみ変わる列同士・時点間でのみ変わる列同士の共線は、between回帰では後ろの列が
        # 別名として落ちて進み、全列を残す最終回帰が検出する。
        (
            {"xi2": 2 * pl.col("xi")},
            ("x1", "xi", "xi2"),
            "QUASI_DEMEANED_REGRESSION",
        ),
        (
            {"xt2": 2 * pl.col("xt")},
            ("x1", "xt", "xt2"),
            "QUASI_DEMEANED_REGRESSION",
        ),
    ],
    ids=[
        "within_collinear",
        "scaled_duplicate",
        "xi_collinear",
        "xt_collinear",
    ],
)
def test_two_way_computation_error_paths(columns, x, stage, unbalanced):
    """2-wayは分散成分に内部の2-way FEと2本のbetween回帰を使うため、失敗する経路が
    1-wayと別になる。どれも`ComputationError`（`DESIGN_MATRIX_SINGULAR`）で、`stage`が
    失敗した回帰を示す。between回帰は別名の列を落とすため、最終回帰が特異性を検出する。"""
    df = shape_panel(two_way_baseline().with_columns(**columns), unbalanced)
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR, stage=stage):
        fit_two_way(df, REOptions(), x=x)


@SHAPES
def test_two_way_noiseless_data_is_a_perfect_fit(unbalanced):
    """誤差の無いデータ（`σ_ε² = 0`）は、分散成分を求める内部の2-way within回帰が
    完全フィット（`PERFECT_FIT`）として止まる。標準誤差が定義できない（残差が丸め誤差の
    範囲で0）ため、OLS・FEと同じく拒否する。"""
    df = shape_panel(two_way_baseline(), unbalanced).with_columns(
        y=1.0 + 2.0 * pl.col("x1") - 1.0 * pl.col("x2")
    )
    with raises_error(
        ErrorCode.PERFECT_FIT, stage="VARIANCE_COMPONENT_WITHIN_REGRESSION"
    ):
        fit_two_way(df, REOptions(), x=("x1", "x2"))


def test_effects_that_define_the_same_groups_are_singular():
    """個体と時点が同じ区分のパネルは、2つの効果の分散を分けられず、どの
    `variance_method`でも分散成分のモーメント方程式が特異になる。"""
    groups = np.repeat(np.arange(8), 4)
    rows = np.arange(32)
    df = pl.DataFrame(
        {
            "entity": groups,
            "time": groups,
            "x1": np.sin(0.9 * rows),
            "y": np.cos(2.3 * rows + 1.0),
        }
    )
    for method in ("swamy_arora", "wallace_hussain", "amemiya"):
        with raises_error(
            ErrorCode.VARIANCE_COMPONENTS_MOMENTS_SINGULAR,
            variance_method=method,
        ):
            fit_two_way(df, REOptions(variance_method=method), x=("x1",))


def test_unbalanced_pooled_regression_failure_is_a_computation_error(panel):
    """個体間でのみ変わる列とその定数倍で、Wallace-HussainのプールドOLSが特異に
    なる。"""
    df = panel.slice(1).with_columns(xi2=2.0 * pl.col("xi"))
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, stage="POOLED_REGRESSION"
    ):
        fit_two_way(
            df,
            REOptions(variance_method="wallace_hussain"),
            x=("x1", "xi", "xi2"),
        )


def test_unbalanced_non_positive_sigma2_eps_is_a_computation_error():
    """不均衡パネルのWallace-Hussainは、3本の連立が負の`σ_ε²`を返しうる。"""
    df = pl.DataFrame(
        {
            "entity": [0, 1, 1, 2, 2, 0, 2],
            "time": [0, 0, 2, 1, 2, 1, 2],
            "x1": [-1.0, 0.0, 0.0, -1.0, 1.0, 0.0, -1.0],
            "y": [11.0, 10.0, 9.0, -6.0, 1.0, 0.0, -3.0],
        }
    )
    with raises_error(
        ErrorCode.NON_POSITIVE_IDIOSYNCRATIC_VARIANCE,
        variance_method="wallace_hussain",
    ) as info:
        fit_two_way(
            df, REOptions(variance_method="wallace_hussain"), x=("x1",)
        )
    assert info.value.params["sigma2_eps"] < 0


def test_variance_ratio_beyond_double_precision_raises():
    """効果の分散が誤差の分散の約1e22倍になる不均衡パネル。"""
    rng = np.random.default_rng(0)
    n_entities, n_periods = 30, 8
    entity = np.repeat(np.arange(n_entities), n_periods)
    time = np.tile(np.arange(n_periods), n_entities)
    keep = rng.uniform(size=entity.size) > 0.3
    entity, time = entity[keep], time[keep]
    x = rng.normal(size=entity.size)
    y = (
        x
        + 1e6 * rng.normal(size=n_entities)[entity]
        + 1e6 * rng.normal(size=n_periods)[time]
        + 1e-5 * rng.normal(size=entity.size)
    )
    df = pl.DataFrame({"entity": entity, "time": time, "x1": x, "y": y})
    with raises_error(ErrorCode.TWO_WAY_TRANSFORM_SINGULAR) as info:
        fit_two_way(df, REOptions(), x=("x1",))
    assert info.value.params["variance_ratio"] > 1e20


def test_absorption_options_apply_only_to_unbalanced_panels(panel):
    """`tol`・`max_iter`はバランスパネルと1-wayでは使わず、不均衡の2-wayでは
    交互射影の収束の失敗が分散成分の推定の段階として報告される。"""
    tight = REOptions(max_iter=1)
    assert fit_two_way(panel, tight, x=("x1",)).n_obs == 24
    unbalanced = panel[list(range(1, 24))]
    assert fit_two_way(unbalanced, tight, x=("x1",), two_way=False).n_obs == 23
    with raises_error(
        ErrorCode.ABSORPTION_NOT_CONVERGED,
        stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
    ):
        fit_two_way(unbalanced, tight, x=("x1",))


def test_absorption_tol_controls_the_alternating_projections(panel):
    """既定の`tol`では3回の反復で収束しないパネルが、緩い`tol`では収束する。"""
    unbalanced = panel.slice(1)
    with raises_error(ErrorCode.ABSORPTION_NOT_CONVERGED, n_sweeps=3):
        fit_two_way(unbalanced, REOptions(max_iter=3), x=("x1",))
    loose = fit_two_way(unbalanced, REOptions(max_iter=3, tol=0.1), x=("x1",))
    assert loose.n_obs == 23
