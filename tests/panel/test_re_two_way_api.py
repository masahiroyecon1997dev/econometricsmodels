"""2-way RE（`effects`に個体列と時点列を渡す）の成功パス・構造・手計算との一致のテスト。

参照実装（plm）・仕様どおりの手計算との網羅的な数値照合（全`cov_type`・複数シナリオ・
実データ）は`test_re_two_way_reference.py`（不均衡パネルは
`test_re_two_way_unbalanced_reference.py`）が担う。ここでは小さなバランスパネル
（`re_two_way_small.csv`、`_re_two_way_helpers.py`）とそこから行を落とした不均衡パネルで、
`n_groups`・自由度・分散成分と重みの構造・Hausman検定・不変条件を確認する。
`ValidationError`/`ComputationError`は`test_re_two_way_validation.py`。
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
from _constants import BENCHMARKS_DIR
from _helpers import levels_to_dict
from _re_oracle import hand_computed
from _re_two_way_helpers import (
    dense_gls,
    fit_two_way,
    two_way_baseline,
    two_way_options,
    two_way_oracle,
    two_way_small_panel,
)
from _tolerances import TOLERANCES
from econometricsmodels import (
    RE,
    REOptions,
)

from benchmark.panel.re_cases import (
    HAUSMAN_COV_TYPES,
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
    return two_way_small_panel()


# ── 成功パス・結果型 ──────────────────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["hc1", "hc2", "hc3", "cluster", "dk"])
def test_two_way_runs_with_every_cov_type(panel, cov_type):
    kwargs = {
        "dk": {"dk_time": "time"},
        "cluster": {"cluster": "entity"},
    }.get(cov_type, {})
    res = fit_two_way(panel, REOptions(cov_type=cov_type, **kwargs))
    assert all(math.isfinite(v) and v > 0 for v in res.std_errors.values())


@pytest.mark.parametrize("x", [("xi", "xt"), ("xt",), ("xi",)])
def test_two_way_accepts_regressors_that_vary_in_only_one_dimension(panel, x):
    """時間変化のある列が無くても（内部の2-way FEが説明変数0個でも）推定できる。"""
    res = fit_two_way(panel, REOptions(), x=x)
    assert res.n_groups["time"] == 4
    assert all(math.isfinite(v) for v in res.params.values())


def test_unbalanced_panel_is_allowed_for_one_way(panel):
    df = panel.slice(1, panel.height - 1)
    assert (
        fit_two_way(
            df, REOptions(cov_type="classical"), x=("x1",), two_way=False
        ).n_obs
        == 23
    )


# ── API構造 ────────────────────────────────────────────────────────


def test_two_way_reports_degrees_of_freedom(panel):
    """`df_resid = n - k`、`df_model = k + 1`（切片込み）。classicalのF検定の
    分母自由度は`df_resid`、clusterは`G - 1`（plmとの数値照合は
    `test_re_two_way_reference.py`）。"""
    classical = fit_two_way(panel, REOptions(cov_type="classical"))
    cluster = fit_two_way(
        panel, REOptions(cov_type="cluster", cluster="entity")
    )
    assert classical.df_resid == 20
    assert classical.df_model == 4
    assert classical.f_df_denom == 20
    assert cluster.f_df_denom == 5  # G - 1


def test_two_way_reports_n_groups(panel):
    res = fit_two_way(panel, REOptions(cov_type="classical"))

    assert res.n_groups == {"entity": 6, "time": 4}


def test_one_way_has_no_n_periods(panel):
    """`effects`が1要素の1-wayは`n_groups`に`time`を含まず、`dk_time`だけの指定でも同じ。"""
    plain = fit_two_way(
        panel,
        REOptions(cov_type="classical"),
        x=("x1", "xi"),
        two_way=False,
    )
    dk = fit_two_way(
        panel,
        REOptions(cov_type="dk", dk_time="time"),
        x=("x1", "xi"),
        two_way=False,
    )

    assert list(plain.n_groups) == ["entity"]
    assert list(dk.n_groups) == ["entity"]
    assert plain.hausman_statistic is not None


# ── 分散成分と重み ────────────────────────────────────────────────────


def test_two_way_exposes_variance_components_and_weights(panel):
    """2-wayは`sigma2_lambda`と方向ごとの重みを持ち、バランスパネルでは全個体が
    `θ₁ = 1 - σ_ε/σ₁`、全時点が`θ₂ = 1 - σ_ε/σ₂`（値のplm::ercompとの照合は
    `test_re_two_way_reference.py`）。"""
    res = fit_two_way(panel, REOptions(), x=("x1", "xi", "xt"))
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
    res = fit_two_way(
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
    res = fit_two_way(df, REOptions(), x=("x1",))
    assert res.sigma2_u == 0.0
    assert res.sigma2_lambda == 0.0
    assert set(levels_to_dict(res.theta_entity).values()) == {0.0}
    assert set(levels_to_dict(res.theta_time).values()) == {0.0}


def test_unbalanced_weights_follow_the_group_sizes(panel):
    """不均衡パネルの`theta_entity`・`theta_time`は、水準の観測数ごとの値。"""
    df = panel[list(range(1, 24))]
    res = fit_two_way(df, REOptions(), x=("x1",))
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


# ── ハウスマン検定 ────────────────────────────────────────────────────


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
    res = fit_two_way(panel, two_way_options(cov_type), x=x)
    hand = two_way_oracle(panel, x, cov_type)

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


def test_two_way_hausman_uses_the_cluster_and_dk_time_columns(panel):
    """`cluster`をentityと別の列に、`dk_time`をtimeと別の並び順の列にすると、
    補助回帰の共分散もその列を使う（手計算の補助回帰と一致）。別の列で変わることも
    確かめる（entityクラスター・`time`のDKとは異なる値になる）。"""
    groups = np.unique(panel["grp"].to_numpy(), return_inverse=True)[1]
    clustered = fit_two_way(
        panel,
        REOptions(cov_type="cluster", cluster="grp"),
        x=("x1",),
    )
    hand = two_way_oracle(panel, ("x1",), "cluster", cluster=groups)
    assert_close(
        clustered.hausman_statistic,
        hand["hausman_statistic"],
        "cluster=grp/hausman_statistic",
        rtol=RTOL_HAND,
        atol=0.0,
    )
    default = fit_two_way(panel, two_way_options("cluster"), x=("x1",))
    assert_differs(
        default.hausman_statistic,
        clustered.hausman_statistic,
        "cluster=entity vs grp/hausman_statistic",
        min_rel=MIN_REL_EFFECT,
    )

    for x in [("x1",), ("x1", "xi", "xt")]:
        dk = fit_two_way(
            panel,
            REOptions(cov_type="dk", dk_time="dk_perm", dk_bandwidth=1),
            x=x,
        )
        hand = two_way_oracle(panel, x, "dk", dk_time_col="dk_perm")
        assert_close(
            dk.hausman_statistic,
            hand["hausman_statistic"],
            f"{x}/dk_time=dk_perm/hausman_statistic",
            rtol=RTOL_HAND,
            atol=0.0,
        )
        by_time = fit_two_way(panel, two_way_options("dk"), x=x)
        assert_differs(
            by_time.hausman_statistic,
            dk.hausman_statistic,
            f"{x}/dk_time=time vs dk_perm/hausman_statistic",
            min_rel=MIN_REL_EFFECT,
        )


def test_two_way_hausman_test_is_none_without_two_way_variation(panel):
    """一次元でしか変わらない列だけなら検定できず`None`（`fit()`は成功する）。"""
    res = fit_two_way(panel, REOptions(), x=("xi", "xt"))
    assert res.hausman_statistic is None
    assert res.hausman_p_value is None
    assert res.hausman_df is None
    assert res.r_squared_within == 0.0


def test_one_way_accepts_time_only_regressor_like_plm(panel):
    """1-wayでも、時点間でのみ変わる列（`xt`、年トレンド等）を含められる。
    バランスパネルでは個体平均が一定になるためbetween回帰から落ち、plmと同じ
    推定値になる。Hausman検定は`x̃t`が識別できないため`x1`だけを検定する。"""
    res = fit_two_way(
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


def test_one_way_time_only_column_on_unbalanced_panel_is_tested(panel):
    """1行欠けた不均衡パネルでは、時点間でのみ変わる列も個体平均が一定でなく、
    ハウスマン検定の対象に残る（バランスなら`hausman_df == 1`）。"""
    unbalanced = panel.with_row_index().filter(pl.col("index") != 5)
    balanced = fit_two_way(
        panel, REOptions(cov_type="classical"), x=("x1", "xt"), two_way=False
    )
    res = fit_two_way(
        unbalanced,
        REOptions(cov_type="classical"),
        x=("x1", "xt"),
        two_way=False,
    )
    assert balanced.hausman_df == 1
    assert res.hausman_df == 2


# ── 手計算・変換した回帰との一致 ──────────────────────────────────────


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
    res = fit_two_way(panel, options, x=x, two_way=two_way)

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
    res = fit_two_way(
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


def test_two_way_residuals_match_hand_computed(panel):
    """`residuals`は準偏差変換した回帰の残差（入力の行順）。"""
    res = fit_two_way(panel, REOptions(cov_type="classical"), x=("x1", "xi"))
    hand = hand_computed(panel, ["x1", "xi"], "classical", two_way=True)
    assert_dict_close(
        indexed(res.residuals),
        indexed(hand["residuals"]),
        "residuals",
        rtol=RTOL_HAND,
        atol=ATOL_HAND_RESIDUAL,
    )


def test_two_way_driscoll_kraay_without_lags_equals_time_clusters(panel):
    """`dk_bandwidth=0`のDriscoll-Kraayは、`dk_time`でクラスタリングした
    cluster（`cluster="time"`）と同じ標準誤差になる。"""
    # Hausmanの補助回帰がクラスター数（4）を要するため、`x1`だけで比べる。
    dk = fit_two_way(
        panel,
        REOptions(cov_type="dk", dk_time="time", dk_bandwidth=0),
        x=("x1",),
    )
    clustered = fit_two_way(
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


def test_two_way_without_variance_components_equals_pooled_ols(panel):
    """`σ_u² = σ_λ² = 0`なら全ての重みが0でpooled OLS（切片あり）に一致する。"""
    df = panel.with_columns(
        y=2.0 * pl.col("x1")
        + pl.Series([0.1 * ((r * 7) % 5) for r in range(24)])
    )
    res = fit_two_way(df, REOptions(cov_type="classical"), x=("x1", "xi"))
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
    res = fit_two_way(df, options, x=("x1",))
    assert res.n_obs == df.height
    assert_dict_close(
        res.params,
        dict(zip(res.param_names, dense_gls(res, df, ("x1",)), strict=True)),
        "params",
        rtol=RTOL_HAND,
        atol=0.0,
    )


# ── 行・列の順序と単位への不変性 ──────────────────────────────────────


def test_two_way_results_do_not_depend_on_the_column_order(panel):
    """時間変化のある列が先頭以外にあっても結果は同じ（列の対応づけの回帰ガード）。"""
    base = fit_two_way(
        panel,
        REOptions(cov_type="classical"),
        x=("x1", "xi", "z", "x2"),
    )
    for x in [
        ("xi", "x1", "x2", "z"),
        ("z", "x2", "xi", "x1"),
        ("x2", "z", "x1", "xi"),
    ]:
        res = fit_two_way(panel, REOptions(cov_type="classical"), x=x)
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


def test_two_way_results_do_not_depend_on_the_row_order(panel):
    """行をシャッフルしても係数・標準誤差・Hausman検定は同じで、`residuals`は入力の
    行順に並ぶ（個体平均・時点平均を行コードで取るため、取り違えの回帰ガード）。"""
    options = REOptions(cov_type="hc1")
    base = fit_two_way(panel, options, x=("x1", "xi", "xt"))
    order = np.random.default_rng(7).permutation(panel.height)
    shuffled_df = panel[order.tolist()]
    shuffled = fit_two_way(shuffled_df, options, x=("x1", "xi", "xt"))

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


def test_unbalanced_fit_does_not_depend_on_the_row_order(panel):
    df = panel[list(range(1, 24))]
    forward = fit_two_way(df, REOptions(), x=("x1",))
    backward = fit_two_way(df.reverse(), REOptions(), x=("x1",))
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


@pytest.mark.parametrize("cov_type", ["classical", "cluster"])
def test_two_way_is_invariant_to_the_units_of_the_regressors(cov_type):
    """説明変数のスケールが極端に異なる（x1を`*1e6`、x2を`*1e-3`）2-wayでも失敗せず、
    単位を揃えたデータと同じ全体F統計量・p値になり、係数と標準誤差は列の倍率に従う。
    内部の2-way FEの全体F検定が、相関スケール化した部分行列で判定するため単位に依らない。"""
    df = two_way_baseline().with_columns(
        x1=1e6 * pl.col("x1"), x2=1e-3 * pl.col("x2")
    )
    assert_unit_change_invariant(
        lambda d: fit_two_way(d, two_way_options(cov_type), x=("x1", "x2")),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )
