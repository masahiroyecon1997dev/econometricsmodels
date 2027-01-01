"""2-way RE（`effects`に個体列と時点列を渡す）の構造・API・バリデーションのテスト。

参照実装（plm）・仕様どおりの手計算との網羅的な数値照合（全`cov_type`・複数シナリオ・
実データ）は`test_re_two_way_reference.py`（不均衡パネルは
`test_re_two_way_unbalanced_reference.py`）が担う。ここでは小さなバランスパネル
（`re_two_way_small.csv`）とそこから行を落とした不均衡パネルで、`n_groups`・自由度・Hausman検定（手計算との照合、クラスター数・
時点数の境界、`cluster`・`dk_time`の列指定）・分散成分と重みの構造・オプションの
バリデーションを確認する。

データ（6エンティティ×4時点）: `xi`は個体間でのみ、`xt`は時点間でのみ変わる（どちらも
RE（2-way）で許容される）。
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_differs,
    assert_unit_change_invariant,
    indexed,
)
from _constants import BENCHMARKS_DIR, DATA_DIR
from _errors import approx_param, raises_error
from _helpers import levels_to_dict
from _re_oracle import hand_computed
from _tolerances import TOLERANCES
from econometricsmodels import (
    RE,
    ErrorCode,
    REOptions,
)

from benchmark.panel.constants import (
    SCENARIO_X_COLS,
)
from benchmark.panel.re_cases import (
    HAUSMAN_COV_TYPES,
)
from benchmark.panel.re_two_way_cases import (
    SMALL_PANEL_CSV,
)

_TOL = TOLERANCES["re_two_way_api"]
RTOL_HAND = _TOL["rtol_hand"]
ATOL_HAND_RESIDUAL = _TOL["atol_hand_residual"]
RTOL_IDENTITY = _TOL["rtol_identity"]
RTOL_INVARIANT = _TOL["rtol_invariant"]
ATOL_INVARIANT_RESIDUAL = _TOL["atol_invariant_residual"]
RTOL_PLM = _TOL["rtol_plm"]
RTOL_STATSMODELS = _TOL["rtol_statsmodels"]
MIN_REL_EFFECT = _TOL["min_rel_effect"]


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    """6エンティティ×4時点（`benchmark/panel/datasets.py`の`re_two_way_small_panel`を
    固定したCSV）に、テスト用の列を足したもの。"""
    base = pl.read_csv(DATA_DIR / SMALL_PANEL_CSV)
    entity_idx = pl.col("entity").str.slice(1).cast(pl.Int64)  # 1〜6
    return base.with_columns(
        # 個体平均も時点平均も0の交互作用列。
        z=(entity_idx - 3.5) * (pl.col("time") - 2.5),
        # entityと別のクラスター列（3グループ）。
        grp=pl.format("g{}", (entity_idx - 1) // 2),
        # timeと別の並び順の時点列（値の昇順は t = 2, 4, 1, 3）。
        dk_perm=pl.col("time").replace_strict(
            {1: 30, 2: 10, 3: 40, 4: 20}, return_dtype=pl.Int64
        ),
        # 3時点にまとめた時点列。
        dk3=pl.min_horizontal(pl.col("time"), 3),
    )


def _fit(df, options, x=("x1", "xi", "xt"), *, two_way=True):
    """既定は2-way（`effects=["entity", "time"]`）。`two_way=False`で1-way。"""
    effects = ["entity", "time"] if two_way else ["entity"]
    return RE(df, y="y", x=list(x), effects=effects, options=options).fit()


def test_two_way_reports_degrees_of_freedom(panel):
    """`df_resid = n - k`、`df_model = k + 1`（切片込み）。classicalのF検定の
    分母自由度は`df_resid`、clusterは`G - 1`（plmとの数値照合は
    `test_re_two_way_reference.py`）。"""
    classical = _fit(panel, REOptions(cov_type="classical"))
    cluster = _fit(panel, REOptions(cov_type="cluster", cluster="entity"))
    assert classical.df_resid == 20
    assert classical.df_model == 4
    assert classical.f_df_denom == 20
    assert cluster.f_df_denom == 5  # G - 1


def test_two_way_reports_n_groups(panel):
    res = _fit(panel, REOptions(cov_type="classical"))

    assert res.n_groups == {"entity": 6, "time": 4}


def _oracle(panel, x, cov_type, **kwargs):
    """仕様どおりの手計算（`_re_oracle.py`）。2-wayのDKは`dk_bandwidth=1`（T=4の既定）。"""
    return hand_computed(
        panel, list(x), cov_type, two_way=True, dk_bandwidth=1, **kwargs
    )


def _options(cov_type, **kwargs):
    extra = {"dk_time": "time", "dk_bandwidth": 1} if cov_type == "dk" else {}
    if cov_type == "cluster":
        extra["cluster"] = "entity"
    return REOptions(cov_type=cov_type, **{**extra, **kwargs})


@pytest.mark.parametrize("cov_type", HAUSMAN_COV_TYPES)
@pytest.mark.parametrize(
    ("x", "df"),
    [
        # `xi`・`xt`は2-way within変換後に全ゼロで、検定対象は`x1`だけ。
        (("x1",), 1),
        (("x1", "xi", "xt"), 1),
        (("x1", "x2"), 2),
        # 交互作用列`z`は識別できず（`x*`との差が定数）検定対象から外れる。
        (("x1", "z", "x2"), 2),
        (("x1", "z"), 1),
    ],
)
def test_two_way_hausman_test_matches_hand_computed(panel, x, df, cov_type):
    """2-wayのHausman検定（補助回帰版）の統計量・p値（`χ²_df`の上側確率）・自由度が
    手計算と一致する。`hausman_df`は2-way within変換後に分散のある列のうち識別できる列の数
    （plmとの照合は`test_re_two_way_reference.py`）。"""
    res = _fit(panel, _options(cov_type), x=x)
    hand = _oracle(panel, x, cov_type)

    assert res.hausman_df == hand["hausman_df"] == df
    assert_close(
        res.hausman_statistic,
        hand["hausman_statistic"],
        "hausman_statistic",
        rtol=RTOL_HAND,
        atol=0.0,
    )
    assert_close(
        res.hausman_p_value,
        hand["hausman_p_value"],
        "hausman_p_value",
        rtol=RTOL_HAND,
        atol=0.0,
    )
    assert 0.0 <= res.hausman_p_value <= 1.0


def test_two_way_results_do_not_depend_on_the_column_order(panel):
    """時間変化のある列が先頭以外にあっても結果は同じ（列の対応づけの回帰ガード）。"""
    base = _fit(
        panel,
        REOptions(cov_type="classical"),
        x=("x1", "xi", "z", "x2"),
    )
    for x in [
        ("xi", "x1", "x2", "z"),
        ("z", "x2", "xi", "x1"),
        ("x2", "z", "x1", "xi"),
    ]:
        res = _fit(panel, REOptions(cov_type="classical"), x=x)
        assert res.hausman_df == base.hausman_df
        assert_close(
            res.hausman_statistic,
            base.hausman_statistic,
            f"{x}/hausman_statistic",
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )
        assert_close(
            res.r_squared_within,
            base.r_squared_within,
            f"{x}/r_squared_within",
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )
        assert_dict_close(
            res.params,
            base.params,
            f"{x}/params",
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )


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
        _fit(panel, options, x=("x1", "xi", "xt"))
    res = _fit(panel, options, x=("x1", "xi"))
    hand = _oracle(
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
        _fit(panel, options, x=("x1", "xi", "xt"))
    res = _fit(panel, options, x=("x1", "xi"))
    hand = _oracle(panel, ("x1", "xi"), "dk", dk_time_col="dk3")
    assert_close(
        res.hausman_statistic,
        hand["hausman_statistic"],
        "hausman_statistic",
        rtol=RTOL_HAND,
        atol=0.0,
    )


def test_two_way_hausman_uses_the_cluster_and_dk_time_columns(panel):
    """`cluster`をentityと別の列に、`dk_time`をtimeと別の並び順の列にすると、
    補助回帰の共分散もその列を使う（手計算の補助回帰と一致）。別の列で変わることも
    確かめる（entityクラスター・`time`のDKとは異なる値になる）。"""
    groups = np.unique(panel["grp"].to_numpy(), return_inverse=True)[1]
    clustered = _fit(
        panel,
        REOptions(cov_type="cluster", cluster="grp"),
        x=("x1",),
    )
    hand = _oracle(panel, ("x1",), "cluster", cluster=groups)
    assert_close(
        clustered.hausman_statistic,
        hand["hausman_statistic"],
        "cluster=grp/hausman_statistic",
        rtol=RTOL_HAND,
        atol=0.0,
    )
    default = _fit(panel, _options("cluster"), x=("x1",))
    assert_differs(
        default.hausman_statistic,
        clustered.hausman_statistic,
        "cluster=entity vs grp/hausman_statistic",
        min_rel=MIN_REL_EFFECT,
    )

    for x in [("x1",), ("x1", "xi", "xt")]:
        dk = _fit(
            panel,
            REOptions(cov_type="dk", dk_time="dk_perm", dk_bandwidth=1),
            x=x,
        )
        hand = _oracle(panel, x, "dk", dk_time_col="dk_perm")
        assert_close(
            dk.hausman_statistic,
            hand["hausman_statistic"],
            f"{x}/dk_time=dk_perm/hausman_statistic",
            rtol=RTOL_HAND,
            atol=0.0,
        )
        by_time = _fit(panel, _options("dk"), x=x)
        assert_differs(
            by_time.hausman_statistic,
            dk.hausman_statistic,
            f"{x}/dk_time=time vs dk_perm/hausman_statistic",
            min_rel=MIN_REL_EFFECT,
        )


def test_two_way_hausman_test_is_none_without_two_way_variation(panel):
    """一次元でしか変わらない列だけなら検定できず`None`（`fit()`は成功する）。"""
    res = _fit(panel, REOptions(), x=("xi", "xt"))
    assert res.hausman_statistic is None
    assert res.hausman_p_value is None
    assert res.hausman_df is None
    assert res.r_squared_within == 0.0


def test_two_way_exposes_variance_components_and_weights(panel):
    """2-wayは`sigma2_lambda`と方向ごとの重みを持ち、バランスパネルでは全個体が
    `θ₁ = 1 - σ_ε/σ₁`、全時点が`θ₂ = 1 - σ_ε/σ₂`（値のplm::ercompとの照合は
    `test_re_two_way_reference.py`）。"""
    res = _fit(panel, REOptions(), x=("x1", "xi", "xt"))
    n, t = 6, 4
    eps, u, lam = res.sigma2_eps, res.sigma2_u, res.sigma2_lambda
    theta1 = 1 - math.sqrt(eps / (eps + t * u))
    theta2 = 1 - math.sqrt(eps / (eps + n * lam))
    assert list(levels_to_dict(res.theta_entity)) == [
        f"e{i}" for i in range(1, n + 1)
    ]
    assert_dict_close(
        levels_to_dict(res.theta_entity),
        dict.fromkeys(levels_to_dict(res.theta_entity), theta1),
        "theta_entity",
        rtol=RTOL_IDENTITY,
        atol=0.0,
    )
    assert len(levels_to_dict(res.theta_time)) == t
    assert_dict_close(
        levels_to_dict(res.theta_time),
        dict.fromkeys(levels_to_dict(res.theta_time), theta2),
        "theta_time",
        rtol=RTOL_IDENTITY,
        atol=0.0,
    )


def test_theta_time_keys_follow_the_time_order(panel):
    """`theta_time`のキーは時点の順（整数の時点は数値順で、文字列の辞書順ではない）。"""
    df = panel.with_columns(
        period=pl.col("time").rank("dense").cast(pl.Int64) * 4
    )
    res = RE(df, y="y", x=["x1"], effects=["entity", "period"]).fit()
    assert list(levels_to_dict(res.theta_time)) == ["4", "8", "12", "16"]


def test_one_way_exposes_theta_per_entity_and_no_time_weights(panel):
    """1-wayは`σ_λ²`と`theta_time`が`None`で、`theta_entity`はエンティティID→θ_i
    （バランスパネルなので全エンティティで同じ値、`1 - sqrt(σ_ε² / (T·σ_u² + σ_ε²))`）。
    値のplmとの照合は`test_re_time_invariant.py`。"""
    res = _fit(
        panel, REOptions(cov_type="classical"), x=("x1", "xt"), two_way=False
    )
    assert res.sigma2_lambda is None
    assert res.theta_time is None
    assert list(levels_to_dict(res.theta_entity)) == [
        f"e{i}" for i in range(1, 7)
    ]
    want = 1 - math.sqrt(res.sigma2_eps / (4 * res.sigma2_u + res.sigma2_eps))
    assert_dict_close(
        levels_to_dict(res.theta_entity),
        dict.fromkeys(levels_to_dict(res.theta_entity), want),
        "theta_entity",
        rtol=RTOL_IDENTITY,
        atol=0.0,
    )


def test_weights_are_zero_when_a_variance_component_is_zero(panel):
    """分散成分が0に切り上げられると重みは丸め誤差なしで0になる
    （グループ効果が無いDGPで`σ_u²`・`σ_λ²`がともに0）。"""
    df = panel.with_columns(
        y=2.0 * pl.col("x1")
        + pl.Series([0.1 * ((r * 7) % 5) for r in range(24)])
    )
    res = _fit(df, REOptions(), x=("x1",))
    assert res.sigma2_u == 0.0
    assert res.sigma2_lambda == 0.0
    assert set(levels_to_dict(res.theta_entity).values()) == {0.0}
    assert set(levels_to_dict(res.theta_time).values()) == {0.0}


def test_one_way_has_no_n_periods(panel):
    """`effects`が1要素の1-wayは`n_groups`に`time`を含まず、、`dk_time`だけの指定でも同じ。"""
    plain = _fit(
        panel,
        REOptions(cov_type="classical"),
        x=("x1", "xi"),
        two_way=False,
    )
    dk = _fit(
        panel,
        REOptions(cov_type="dk", dk_time="time"),
        x=("x1", "xi"),
        two_way=False,
    )

    assert list(plain.n_groups) == ["entity"]
    assert list(dk.n_groups) == ["entity"]
    assert plain.hausman_statistic is not None


def test_one_way_accepts_time_only_regressor_like_plm(panel):
    """1-wayでも、時点間でのみ変わる列（`xt`、年トレンド等）を含められる。
    バランスパネルでは個体平均が一定になるためbetween回帰から落ち、plmと同じ
    推定値になる。Hausman検定は`x̃t`が識別できないため`x1`だけを検定する。"""
    res = _fit(
        panel, REOptions(cov_type="classical"), x=("x1", "xt"), two_way=False
    )

    for field in ("params", "std_errors"):
        assert_dict_close(
            getattr(res, field),
            _ONE_WAY_REF[field],
            field,
            rtol=RTOL_PLM,
            atol=0.0,
        )
    assert res.df_resid == 21
    assert res.hausman_df == 1


# plm（`ercomp`）の準偏差変換の重み。`y ~ x1 + xt`（1-way、全エンティティで共通の
# `1 - sqrt(σ_ε² / (T·σ_u² + σ_ε²))`）と`y ~ x1 + xi + xt`（2-way: id, time, total。plmの値）。
_ONE_WAY_REF = json.loads(
    (BENCHMARKS_DIR / "re_time_invariant.json").read_text()
)["synthetic"]["small_hand_time_only"]["classical"]
_TWO_WAY_REF = json.loads((BENCHMARKS_DIR / "re_two_way.json").read_text())[
    "synthetic"
]["small_hand_all"]["classical"]
THETA_ONE_WAY_X1_XT = 1 - math.sqrt(
    _ONE_WAY_REF["sigma2_eps"]
    / (4 * _ONE_WAY_REF["sigma2_u"] + _ONE_WAY_REF["sigma2_eps"])
)
THETA_TWO_WAY = (
    _TWO_WAY_REF["theta_entity"],
    _TWO_WAY_REF["theta_time"],
    _TWO_WAY_REF["theta_total"],
)


def _group_mean(df: pl.DataFrame, col: str, by: str) -> np.ndarray:
    return df.select(pl.col(col).mean().over(by)).to_series().to_numpy()


def _transformed_design(df, x, thetas, two_way):
    """plmの重みで準偏差変換した`y`と設計行列（切片は`1 - θ…`倍）。"""

    def transform(col):
        v = df[col].to_numpy()
        if not two_way:
            return v - thetas * _group_mean(df, col, "entity")
        t1, t2, t3 = thetas
        return (
            v
            - t1 * _group_mean(df, col, "entity")
            - t2 * _group_mean(df, col, "time")
            + t3 * df[col].mean()
        )

    y = transform("y")
    const = (
        np.full(df.height, 1 - thetas)
        if not two_way
        else np.full(df.height, 1 - thetas[0] - thetas[1] + thetas[2])
    )
    design = np.column_stack([const] + [transform(c) for c in x])
    return y, design


@pytest.mark.parametrize(
    ("cov_type", "sm_kwargs"),
    [
        ("classical", {}),
        ("hc1", {"cov_type": "HC1"}),
        ("hc2", {"cov_type": "HC2"}),
        ("hc3", {"cov_type": "HC3"}),
    ],
)
@pytest.mark.parametrize(
    ("two_way", "x", "thetas"),
    [
        (False, ("x1", "xt"), THETA_ONE_WAY_X1_XT),
        (True, ("x1", "xi", "xt"), THETA_TWO_WAY),
    ],
)
def test_standard_errors_match_ols_on_the_plm_transformed_data(
    panel, two_way, x, thetas, cov_type, sm_kwargs
):
    """plmの重みで変換した`y`・`x`を切片込みの回帰（statsmodels）に当てはめた
    係数・標準誤差・t値・p値が一致する。1-wayの時点間のみ変わる列（`xt`）と
    2-wayの一次元でしか変わらない列を含む。HC2・HC3は素のレバレッジ。"""
    options = REOptions(
        cov_type=cov_type,
        cluster="entity" if cov_type == "cluster" else None,
    )
    res = _fit(panel, options, x=x, two_way=two_way)

    y, design = _transformed_design(panel, x, thetas, two_way)
    ref = sm.OLS(y, design).fit(use_t=True, **sm_kwargs)
    names = res.param_names
    for field, values in (
        ("params", ref.params),
        ("std_errors", ref.bse),
        ("test_stats", ref.tvalues),
        ("p_values", ref.pvalues),
    ):
        assert_dict_close(
            getattr(res, field),
            dict(zip(names, values, strict=True)),
            field,
            rtol=RTOL_STATSMODELS,
            atol=0.0,
        )


@pytest.mark.parametrize(
    ("two_way", "x", "thetas"),
    [
        (False, ("x1", "xt"), THETA_ONE_WAY_X1_XT),
        (True, ("x1", "xi", "xt"), THETA_TWO_WAY),
    ],
)
def test_cluster_standard_errors_match_ols_on_the_plm_transformed_data(
    panel, two_way, x, thetas
):
    """クラスター標準誤差（entityクラスター）も変換後の回帰と一致する。"""
    res = _fit(
        panel,
        REOptions(cov_type="cluster", cluster="entity"),
        x=x,
        two_way=two_way,
    )
    y, design = _transformed_design(panel, x, thetas, two_way)
    groups = panel["entity"].to_numpy()
    ref = sm.OLS(y, design).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True},
        use_t=True,
    )
    names = res.param_names
    # t統計量・p値・信頼区間・F検定とその自由度（`G - 1`）はstatsmodelsがネイティブに計算する
    # （plmはz検定のため、`G - 1`の規約を独立に確かめられるのはここだけ）。
    ref_ci = ref.conf_int()
    for field, ours, values in (
        ("std_errors", res.std_errors, ref.bse),
        ("test_stats", res.test_stats, ref.tvalues),
        ("p_values", res.p_values, ref.pvalues),
        ("conf_lower", {n: res.conf_int[n][0] for n in names}, ref_ci[:, 0]),
        ("conf_upper", {n: res.conf_int[n][1] for n in names}, ref_ci[:, 1]),
    ):
        assert_dict_close(
            ours,
            dict(zip(names, values, strict=True)),
            field,
            rtol=RTOL_STATSMODELS,
            atol=0.0,
        )
    k = len(names) - 1
    slopes = np.hstack([np.zeros((k, 1)), np.eye(k)])
    wald = ref.wald_test(slopes, use_f=True, scalar=True)
    assert res.stat_df == int(wald.df_denom) == len(set(groups)) - 1
    assert res.f_df_denom == res.stat_df
    assert_close(
        res.f_statistic,
        float(wald.statistic),
        "f_statistic",
        rtol=RTOL_STATSMODELS,
        atol=0.0,
    )
    assert_close(
        res.f_p_value,
        float(wald.pvalue),
        "f_p_value",
        rtol=RTOL_STATSMODELS,
        atol=0.0,
    )


def test_two_way_driscoll_kraay_without_lags_equals_time_clusters(panel):
    """`dk_bandwidth=0`のDriscoll-Kraayは、`dk_time`でクラスタリングした
    cluster（`cluster="time"`）と同じ標準誤差になる。"""
    # Hausmanの補助回帰がクラスター数（4）を要するため、`x1`だけで比べる。
    dk = _fit(
        panel,
        REOptions(cov_type="dk", dk_time="time", dk_bandwidth=0),
        x=("x1",),
    )
    clustered = _fit(
        panel,
        REOptions(cov_type="cluster", cluster="time"),
        x=("x1",),
    )
    assert_dict_close(
        dk.std_errors,
        clustered.std_errors,
        "std_errors",
        rtol=RTOL_INVARIANT,
        atol=0.0,
    )


@pytest.mark.parametrize("cov_type", ["hc1", "hc2", "hc3", "cluster", "dk"])
def test_two_way_runs_with_every_cov_type(panel, cov_type):
    kwargs = {
        "dk": {"dk_time": "time"},
        "cluster": {"cluster": "entity"},
    }.get(cov_type, {})
    res = _fit(panel, REOptions(cov_type=cov_type, **kwargs))
    assert all(math.isfinite(v) and v > 0 for v in res.std_errors.values())


@pytest.mark.parametrize("x", [("xi", "xt"), ("xt",), ("xi",)])
def test_two_way_accepts_regressors_that_vary_in_only_one_dimension(panel, x):
    """時間変化のある列が無くても（内部の2-way FEが説明変数0個でも）推定できる。"""
    res = _fit(panel, REOptions(), x=x)
    assert res.n_groups["time"] == 4
    assert all(math.isfinite(v) for v in res.params.values())


def _shape(df: pl.DataFrame, unbalanced: bool) -> pl.DataFrame:
    """`unbalanced`なら先頭の1行を落として不均衡パネル（対称平方根の経路）にする。"""
    return df.slice(1) if unbalanced else df


_SHAPES = pytest.mark.parametrize(
    "unbalanced", [False, True], ids=["balanced", "unbalanced"]
)


@_SHAPES
def test_two_way_constant_column_raises_computation_error(panel, unbalanced):
    """切片と共線な定数列は、between回帰では落ちて最終回帰が特異になる。"""
    df = _shape(panel, unbalanced).with_columns(c=pl.lit(2.0))
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, stage="QUASI_DEMEANED_REGRESSION"
    ):
        _fit(df, REOptions(), x=("x1", "c"))


def _baseline() -> pl.DataFrame:
    """`baseline`（40エンティティ×6時点）に一次元の列`xi`・`xt`を足したもの。"""
    e = pl.col("entity").str.slice(1).cast(pl.Int64)
    t = pl.col("time").str.slice(1).cast(pl.Int64)
    return pl.read_csv(DATA_DIR / "fe_baseline.csv").with_columns(
        xi=e * 0.3 + (e % 5), xt=t * 0.5 + (t % 3)
    )


@_SHAPES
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
    df = _shape(_baseline().with_columns(**columns), unbalanced)
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR, stage=stage):
        _fit(df, REOptions(), x=x)


@pytest.mark.parametrize("cov_type", ["classical", "cluster"])
def test_two_way_is_invariant_to_the_units_of_the_regressors(cov_type):
    """説明変数のスケールが極端に異なる（x1を`*1e6`、x2を`*1e-3`）2-wayでも失敗せず、
    単位を揃えたデータと同じ全体F統計量・p値になり、係数と標準誤差は列の倍率に従う。
    内部の2-way FEの全体F検定が、相関スケール化した部分行列で判定するため単位に依らない。"""
    df = _baseline().with_columns(
        x1=1e6 * pl.col("x1"), x2=1e-3 * pl.col("x2")
    )
    assert_unit_change_invariant(
        lambda d: _fit(d, _options(cov_type), x=("x1", "x2")),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )


@_SHAPES
def test_two_way_noiseless_data_is_a_perfect_fit(unbalanced):
    """誤差の無いデータ（`σ_ε² = 0`）は、分散成分を求める内部の2-way within回帰が
    完全フィット（`PERFECT_FIT`）として止まる。標準誤差が定義できない（残差が丸め誤差の
    範囲で0）ため、OLS・FEと同じく拒否する。"""
    df = _shape(_baseline(), unbalanced).with_columns(
        y=1.0 + 2.0 * pl.col("x1") - 1.0 * pl.col("x2")
    )
    with raises_error(
        ErrorCode.PERFECT_FIT, stage="VARIANCE_COMPONENT_WITHIN_REGRESSION"
    ):
        _fit(df, REOptions(), x=("x1", "x2"))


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
        _fit(df, REOptions(), x=("x1",))


@_SHAPES
def test_two_way_with_many_regressors_raises_because_time_means_cannot_be_fitted(
    unbalanced,
):
    """`k = 20`・`T = 6`: 時点平均のbetween回帰が`T <= K_b + 1`で失敗する。"""
    many = _shape(pl.read_csv(DATA_DIR / "fe_many_regressors.csv"), unbalanced)
    with raises_error(
        ErrorCode.EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS,
        stage="BETWEEN_REGRESSION_TIME",
        column="time",
        n_groups=6,
    ):
        _fit(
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
    res = _fit(df, REOptions(cov_type="classical"), x=("x1",))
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


def test_two_way_results_do_not_depend_on_the_row_order(panel):
    """行をシャッフルしても係数・標準誤差・Hausman検定は同じで、`residuals`は入力の
    行順に並ぶ（個体平均・時点平均を行コードで取るため、取り違えの回帰ガード）。"""
    options = REOptions(cov_type="hc1")
    base = _fit(panel, options, x=("x1", "xi", "xt"))
    order = np.random.default_rng(7).permutation(panel.height)
    shuffled_df = panel[order.tolist()]
    shuffled = _fit(shuffled_df, options, x=("x1", "xi", "xt"))

    for field in ("params", "std_errors"):
        assert_dict_close(
            getattr(shuffled, field),
            getattr(base, field),
            field,
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )
    assert_close(
        shuffled.hausman_statistic,
        base.hausman_statistic,
        "hausman_statistic",
        rtol=RTOL_INVARIANT,
        atol=0.0,
    )
    assert_dict_close(
        indexed(shuffled.residuals),
        indexed(base.residuals.to_numpy()[order]),
        "residuals",
        rtol=RTOL_INVARIANT,
        atol=ATOL_INVARIANT_RESIDUAL,
    )


def test_two_way_residuals_match_hand_computed(panel):
    """`residuals`は準偏差変換した回帰の残差（入力の行順）。"""
    res = _fit(panel, REOptions(cov_type="classical"), x=("x1", "xi"))
    hand = hand_computed(panel, ["x1", "xi"], "classical", two_way=True)
    assert_dict_close(
        indexed(res.residuals),
        indexed(hand["residuals"]),
        "residuals",
        rtol=RTOL_HAND,
        atol=ATOL_HAND_RESIDUAL,
    )


def test_two_way_without_variance_components_equals_pooled_ols(panel):
    """`σ_u² = σ_λ² = 0`なら全ての重みが0でpooled OLS（切片あり）に一致する。"""
    df = panel.with_columns(
        y=2.0 * pl.col("x1")
        + pl.Series([0.1 * ((r * 7) % 5) for r in range(24)])
    )
    res = _fit(df, REOptions(cov_type="classical"), x=("x1", "xi"))
    assert res.sigma2_u == 0.0
    assert res.sigma2_lambda == 0.0
    design = sm.add_constant(df.select("x1", "xi").to_numpy())
    ols = sm.OLS(df["y"].to_numpy(), design).fit()
    _assert_matches_statsmodels(res, ols)


def _assert_matches_statsmodels(res, ols) -> None:
    """係数・標準誤差が`statsmodels`のOLS（列は`res.param_names`の順）と一致する。"""
    for field, values in (("params", ols.params), ("std_errors", ols.bse)):
        assert_dict_close(
            getattr(res, field),
            dict(zip(res.param_names, values, strict=True)),
            field,
            rtol=RTOL_STATSMODELS,
            atol=0.0,
        )


@pytest.mark.parametrize("zero", ["entity", "time"])
def test_two_way_with_one_zero_component_equals_the_one_component_gls(zero):
    """片方の分散成分だけが0に切り上げられると、残った成分だけのGLS
    （`σ_u² = 0`なら時点、`σ_λ² = 0`ならエンティティ）に一致する。手で準偏差変換した
    `y`・`X`（切片列は`1 - θ`倍）へのOLSと比べる。"""
    n_e, n_t = 30, 8
    entity = np.repeat(np.arange(n_e), n_t)
    time = np.tile(np.arange(n_t), n_e)
    for seed in range(100):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n_e * n_t)
        # `zero`の側の効果を持たないDGP（標本の揺れで、その成分が0に切り上げられる
        # 乱数の種を探す）。
        effect = (
            3.0 * rng.normal(size=n_t)[time]
            if zero == "entity"
            else 3.0 * rng.normal(size=n_e)[entity]
        )
        y = 1.0 + 0.5 * x + effect + rng.normal(size=n_e * n_t)
        df = pl.DataFrame(
            {
                "entity": [f"e{i:02d}" for i in entity],
                "time": time,
                "y": y,
                "x": x,
            }
        )
        res = RE(
            df,
            y="y",
            x=["x"],
            effects=["entity", "time"],
            options=REOptions(cov_type="classical"),
        ).fit()
        if (res.sigma2_u if zero == "entity" else res.sigma2_lambda) == 0.0:
            break
    else:
        pytest.fail("no seed produced the zero variance component")
    assert (res.sigma2_u if zero == "entity" else res.sigma2_lambda) == 0.0
    assert (res.sigma2_lambda if zero == "entity" else res.sigma2_u) > 0.0
    zeroed, kept = (
        (levels_to_dict(res.theta_entity), levels_to_dict(res.theta_time))
        if zero == "entity"
        else (levels_to_dict(res.theta_time), levels_to_dict(res.theta_entity))
    )
    assert set(zeroed.values()) == {0.0}
    (theta,) = set(kept.values())
    group = time if zero == "entity" else entity

    def quasi(v):
        means = np.bincount(group, weights=v) / np.bincount(group)
        return v - theta * means[group]

    design = np.column_stack([np.full(n_e * n_t, 1.0 - theta), quasi(x)])
    ols = sm.OLS(quasi(y), design).fit()
    _assert_matches_statsmodels(res, ols)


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


def test_one_way_time_only_column_on_unbalanced_panel_is_tested(panel):
    """1行欠けた不均衡パネルでは、時点間でのみ変わる列も個体平均が一定でなく、
    ハウスマン検定の対象に残る（バランスなら`hausman_df == 1`）。"""
    unbalanced = panel.with_row_index().filter(pl.col("index") != 5)
    balanced = _fit(
        panel, REOptions(cov_type="classical"), x=("x1", "xt"), two_way=False
    )
    res = _fit(
        unbalanced,
        REOptions(cov_type="classical"),
        x=("x1", "xt"),
        two_way=False,
    )
    assert balanced.hausman_df == 1
    assert res.hausman_df == 2


def test_dk_time_is_independent_of_time(panel):
    """2-wayでも`cov_type="dk"`は`dk_time`が必須で、`time`は借用されない。
    `dk_time`が`time`と同じ列でも指定できる。"""
    with raises_error(ErrorCode.DK_TIME_REQUIRED):
        _fit(panel, REOptions(cov_type="dk"), x=("x1", "xi"))

    res = _fit(
        panel,
        REOptions(cov_type="dk", dk_time="time"),
        x=("x1", "xi"),
    )
    assert res.n_groups["time"] == 4
    assert res.dk_bandwidth_used == 1


# ── 不均衡パネル ─────────────────────────────────────────────────


def _dense_gls(res, df: pl.DataFrame, x: tuple[str, ...]) -> np.ndarray:
    """推定された分散成分から密な`Ω`を組んだGLSの係数。"""
    ratio_u = res.sigma2_u / res.sigma2_eps
    ratio_lambda = res.sigma2_lambda / res.sigma2_eps
    entity = df["entity"].to_numpy()
    time = df["time"].to_numpy()
    omega = (
        np.eye(df.height)
        + ratio_u * (entity[:, None] == entity[None, :])
        + ratio_lambda * (time[:, None] == time[None, :])
    )
    design = np.column_stack(
        [np.ones(df.height)] + [df[c].to_numpy() for c in x]
    )
    weighted = np.linalg.solve(omega, design)
    return np.linalg.solve(weighted.T @ design, weighted.T @ df["y"])


@pytest.mark.parametrize("variance_method", ["swamy_arora", "wallace_hussain"])
@pytest.mark.parametrize(
    "rows",
    [
        # 1行欠け
        list(range(1, 24)),
        # 行数は全組合せの数と同じだが、組合せが重複して別の組合せが欠ける
        [*range(1, 24), 5],
    ],
    ids=["missing", "repeated"],
)
def test_unbalanced_panel_is_estimated_by_exact_gls(
    panel, rows, variance_method
):
    """不均衡パネル（重複行を含む）の係数は、推定した分散成分の厳密なGLS。"""
    df = panel[rows]
    options = REOptions(variance_method=variance_method)
    res = _fit(df, options, x=("x1",))
    assert res.n_obs == df.height
    assert_dict_close(
        res.params,
        dict(zip(res.param_names, _dense_gls(res, df, ("x1",)), strict=True)),
        "params",
        rtol=RTOL_HAND,
        atol=0.0,
    )


def test_unbalanced_weights_follow_the_group_sizes(panel):
    """不均衡パネルの`theta_entity`・`theta_time`は、水準の観測数ごとの値。"""
    df = panel[list(range(1, 24))]
    res = _fit(df, REOptions(), x=("x1",))
    for weights, column, sigma2 in (
        (levels_to_dict(res.theta_entity), "entity", res.sigma2_u),
        (levels_to_dict(res.theta_time), "time", res.sigma2_lambda),
    ):
        counts = dict(
            df.group_by(column)
            .len()
            .select(pl.col(column).cast(pl.String), "len")
            .iter_rows()
        )
        want = {
            level: 1
            - math.sqrt(res.sigma2_eps / (n * sigma2 + res.sigma2_eps))
            for level, n in counts.items()
        }
        assert_dict_close(weights, want, column, rtol=RTOL_IDENTITY, atol=0.0)


def test_unbalanced_fit_does_not_depend_on_the_row_order(panel):
    df = panel[list(range(1, 24))]
    forward = _fit(df, REOptions(), x=("x1",))
    backward = _fit(df.reverse(), REOptions(), x=("x1",))
    for field in ("params", "std_errors"):
        assert_dict_close(
            getattr(backward, field),
            getattr(forward, field),
            field,
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )
    assert_dict_close(
        indexed(backward.residuals.reverse()),
        indexed(forward.residuals),
        "residuals",
        rtol=0.0,
        atol=ATOL_INVARIANT_RESIDUAL,
    )


def test_absorption_options_apply_only_to_unbalanced_panels(panel):
    """`tol`・`max_iter`はバランスパネルと1-wayでは使わず、不均衡の2-wayでは
    交互射影の収束の失敗が分散成分の推定の段階として報告される。"""
    tight = REOptions(max_iter=1)
    assert _fit(panel, tight, x=("x1",)).n_obs == 24
    unbalanced = panel[list(range(1, 24))]
    assert _fit(unbalanced, tight, x=("x1",), two_way=False).n_obs == 23
    with raises_error(
        ErrorCode.ABSORPTION_NOT_CONVERGED,
        stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
    ):
        _fit(unbalanced, tight, x=("x1",))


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
        _fit(
            _shape(panel, unbalanced),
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
        _fit(
            _shape(panel, unbalanced),
            REOptions(max_iter=max_iter),
            x=("x1",),
            two_way=two_way,
        )


@pytest.mark.parametrize("max_iter", [1, 10_000])
def test_absorption_max_iter_range_ends_are_accepted(panel, max_iter):
    """範囲の両端はバランスパネル（交互射影を使わない）で受理される。"""
    assert _fit(panel, REOptions(max_iter=max_iter), x=("x1",)).n_obs == 24


def test_absorption_tol_controls_the_alternating_projections(panel):
    """既定の`tol`では3回の反復で収束しないパネルが、緩い`tol`では収束する。"""
    unbalanced = panel.slice(1)
    with raises_error(ErrorCode.ABSORPTION_NOT_CONVERGED, n_sweeps=3):
        _fit(unbalanced, REOptions(max_iter=3), x=("x1",))
    loose = _fit(unbalanced, REOptions(max_iter=3, tol=0.1), x=("x1",))
    assert loose.n_obs == 23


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
            _fit(df, REOptions(variance_method=method), x=("x1",))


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
    res = _fit(five_rows, options, x=("x1",))
    assert res.df_resid == 3
    assert_dict_close(
        res.params,
        dict(
            zip(
                res.param_names,
                _dense_gls(res, five_rows, ("x1",)),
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
        _fit(five_rows, options, x=("x1", "x2"))


def test_unbalanced_pooled_regression_failure_is_a_computation_error(panel):
    """個体間でのみ変わる列とその定数倍で、Wallace-HussainのプールドOLSが特異に
    なる。"""
    df = panel.slice(1).with_columns(xi2=2.0 * pl.col("xi"))
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, stage="POOLED_REGRESSION"
    ):
        _fit(
            df,
            REOptions(variance_method="wallace_hussain"),
            x=("x1", "xi", "xi2"),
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
        _fit(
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
        _fit(
            panel.slice(1),
            REOptions(
                cov_type="dk",
                dk_time="dk3",
                dk_bandwidth=1,
                variance_method="wallace_hussain",
            ),
            x=("x1", "xi", "xt"),
        )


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
        _fit(df, REOptions(), x=("x1",))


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
        _fit(_two_per_level_chain(3001), REOptions(), x=("x1",))


def test_singletons_are_reported_before_the_dimension_limit():
    df = _two_per_level_chain(3001)
    singleton = df.tail(1).with_columns(entity=pl.lit(9999, dtype=pl.Int64))
    with raises_error(
        ErrorCode.SINGLETON_GROUP, column="entity", group="9999"
    ):
        _fit(pl.concat([df, singleton]), REOptions(), x=("x1",))


def test_the_dimension_limit_does_not_apply_to_one_way():
    df = _two_per_level_chain(3001)
    res = _fit(df, REOptions(), x=("x1",), two_way=False)
    assert res.n_groups["entity"] == 3001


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
        _fit(df, REOptions(), x=("x1",))
    assert info.value.params["variance_ratio"] > 1e20


def test_unbalanced_amemiya_rejects_one_dimensional_columns(panel):
    """不均衡パネルでも、片方の次元でしか変わらない列があるAmemiyaは列名を示して拒否する。"""
    options = REOptions(variance_method="amemiya")
    with raises_error(
        ErrorCode.AMEMIYA_REQUIRES_WITHIN_VARIATION,
        argument="x",
        data_argument="data",
        columns=["xi", "xt"],
    ):
        _fit(panel[list(range(1, 24))], options, x=("x1", "xi", "xt"))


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
        _fit(df, REOptions(variance_method="wallace_hussain"), x=("x1",))
    assert info.value.params["sigma2_eps"] < 0


def test_unbalanced_panel_is_allowed_for_one_way(panel):
    df = panel.slice(1, panel.height - 1)
    assert (
        _fit(
            df, REOptions(cov_type="classical"), x=("x1",), two_way=False
        ).n_obs
        == 23
    )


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
        _fit(panel.filter(keep), REOptions(), x=("x1",))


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
        _fit(panel.filter(keep), REOptions(), x=("x1",))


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
        _fit(df, REOptions())
