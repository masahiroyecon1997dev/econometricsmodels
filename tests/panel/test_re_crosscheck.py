"""RE の独立実装（R: plm）とのクロスチェックテスト。

主リファレンス（linearmodels）との厳密比較（classical/hc1、バランスパネル）は
`test_re_reference.py`で行う。classical/hc1もこのファイルのplmで独立に検証する
（全統計量。F統計量はこのファイルが全cov_typeの独立リファレンス）。不均衡パネル
（`unbalanced`）は`linearmodels`とσ_u²の式が違うため、このファイルのplmが
主リファレンスになる（下記「不均衡パネル（unbalanced）」参照）。
ここでは`tests/fixtures/benchmarks/re_crosscheck.json`（`benchmark/panel/
fixtures/generate_re_crosscheck_fixtures.py`で生成）を用いて、linearmodelsとは
独立した実装（R: plm）との一致を確認する。

## このファイルだけが持つ統計量（単一参照実装の例外）

- **hc2/hc3**: `linearmodels.RandomEffects`が提供しないため、plmが唯一の
  参照実装になる（`benchmark/panel/references/linearmodels_ref.py`
  モジュールdoc参照）。
- **cluster/dk**: 本実装の小標本補正がStata・R型（`G/(G-1)·(n-1)/(n-K)`、dkは
  `G`の代わりに時点数、t分布の自由度は`G-1`/`T-1`）で、linearmodels
  （`n/(n-k)`）とは一致しないため、plm（cluster: `vcovHC(method="arellano",
  type="sss")`、dk: `vcovSCC(maxlag=, type="sss")`）が唯一の参照実装になる。
  `test_re_reference.py`はclassical/hc1のみをlinearmodelsと比較する。
- **f_statistic/f_p_value（全cov_type）**: `plm::pwaldtest(test = "F",
  vcov = ...)`の統計量（p値はt検定と同じ分母自由度から再計算）。linearmodelsの
  `f_statistic_robust`はclassical/hc1しか持たない。
- **ハウスマン検定**（`hausman_statistic`/`hausman_p_value`/`hausman_df`）:
  `linearmodels`に専用実装が無いため、`plm::phtest(method = "aux",
  effect = "individual")`（回帰ベース）が唯一の参照実装（panel-common.md
  5.3節）。比較は常に1-wayで`REOptions.dk_time`の有無によらない
  （`generate_re_crosscheck_fixtures.py`モジュールdoc参照）。

## 不均衡パネル（unbalanced）

本実装の1-wayのSwamy-Arora分散成分はplmの`swar`（不均衡では`dfcor = 3`のトレース形）と
同じ式なので、`unbalanced`も他のシナリオと同じくplm自身のRE・`phtest`と機械精度で
比べる。分散成分（`sigma2_eps`・`sigma2_u`）も全シナリオでplmの`ercomp`と比べる
（`test_variance_components_match_plm`）。`linearmodels`の`RandomEffects`も
`fit(small_sample=True)`なら同じトレース形になり、classical・hc1は`test_re_reference.py`が
不均衡パネルでも比べる（既定の`small_sample=False`は重みなしのbetween回帰と調和平均で、
σ_u²が違う）。

## dkの明示バンド幅・時点数の境界・実データ

- **明示バンド幅**: 既定式は`T=6`でも`T=25`でも2になるため、`dk_bandwidth`を
  0・2・3（`T=25`のシナリオは12も）で明示して`vcovSCC(maxlag=)`と比べる。
- **時点数の境界**: ハウスマン検定の対象数`k=2`に対し`T=k+1=3`の成功パス
  （`baseline.dk_three_periods`）。`T<=k`は`test_re_validation.py`の
  `ValidationError`。
- **wagepan**（と、行を落とした不均衡版`wagepan_unbalanced`。観測数2・4・7・8）: `T=8`、
  検定対象3個（`T-1=7`）でdkも標準誤差・ハウスマン検定の
  両方をplmと比べる（時点列は`year`）。

## ハウスマン統計量の方式について

補助回帰版は統計量が構造的に非負になるため符号処理は不要。`plm`は補助回帰の
定数項に準偏差変換前の`1`を使い、本実装もこれに合わせている。バランス・不均衡とも
機械精度で一致する。

役割分担:
    - 構造・API: `test_re_api.py`
    - `ValidationError`/`ComputationError` パス: `test_re_validation.py`
    - 主リファレンス（linearmodels、classical/hc1）との数値照合:
      `test_re_reference.py`
    - 独立実装（R: plm）とのクロスチェック（hc2/hc3・cluster/dk・
      ハウスマン検定）: このファイル
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close, assert_inference_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _errors import raises_error
from _fixture_cov import load_fixtures_with_cov
from _helpers import load_wooldridge_dataset
from _panel_helpers import bandwidth_cases, x_columns
from _tolerances import TOLERANCES
from econometricsmodels import (
    RE,
    ErrorCode,
    REOptions,
)

from benchmark.common import (
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_X,
    WAGEPAN_Y,
)
from benchmark.panel.cluster_cases import (
    CLUSTER_IMBALANCED_CSV,
    K1_CSV,
    cluster_g3_groups,
    cluster_imbalanced_groups,
)
from benchmark.panel.constants import (
    HAUSMAN_KEY,
)
from benchmark.panel.fe_cases import NUMERIC_SCENARIOS, dk_three_periods_frame
from benchmark.panel.re_cases import (
    CROSSCHECK_COV_TYPES,
    DK_EXPLICIT_BANDWIDTH_KEY,
    DK_EXPLICIT_BANDWIDTHS,
    HAUSMAN_COV_TYPES,
    HAUSMAN_DK_BANDWIDTH_KEY,
    SCENARIO_COV_TYPES,
    WAGEPAN_CROSSCHECK_COV_TYPES,
    WAGEPAN_CROSSCHECK_DATASETS,
    WAGEPAN_UNBALANCED,
    wagepan_unbalanced,
)

FIXTURE_PATH = BENCHMARKS_DIR / "re_crosscheck.json"

RTOL = TOLERANCES["re_crosscheck"]["rtol"]
ATOL = TOLERANCES["re_crosscheck"]["atol"]
RTOL_P_VALUE = TOLERANCES["re_crosscheck"]["rtol_p_value"]
RTOL_HAUSMAN = TOLERANCES["re_crosscheck"]["rtol_hausman"]
RTOL_INVARIANT = TOLERANCES["re_crosscheck"]["rtol_invariant"]
ATOL_HAUSMAN = TOLERANCES["re_crosscheck"]["atol_hausman"]
RTOL_HAUSMAN_ILL_CONDITIONED = TOLERANCES["re_crosscheck"][
    "rtol_hausman_ill_conditioned"
]
ATOL_HAUSMAN_P_VALUE = TOLERANCES["re_crosscheck"]["atol_hausman_p_value"]

# 条件数が大きく、ハウスマン統計量にだけ専用の緩めたrtol
# （`rtol_hausman_ill_conditioned`）を使うシナリオ。
_ILL_CONDITIONED_HAUSMAN_SCENARIO = "high_condition_number"


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


_assert_close = partial(assert_close, atol=ATOL)
_assert_dict_close = partial(assert_dict_close, atol=ATOL)


def _assert_p_close(ours: float, ref: float, label: str) -> None:
    """p値の比較。絶対誤差の下限を設けない（下限があると、参照値が1e-8未満の
    裾のp値が0.0でも通ってしまう）。"""
    assert_close(ours, ref, label, rtol=RTOL_P_VALUE, atol=0.0)


ALL_CASES = [
    (scenario, cov_type)
    for scenario in NUMERIC_SCENARIOS
    for cov_type in SCENARIO_COV_TYPES.get(scenario, CROSSCHECK_COV_TYPES)
]


def _check_result(
    res,
    ref: dict,
    label: str,
) -> None:
    def p_value_check(
        ours: dict[str, float], ref_p: dict[str, float], p_label: str
    ) -> None:
        for name, p_ref in ref_p.items():
            _assert_p_close(ours[name], p_ref, f"{p_label}/{name}")

    assert_inference_close(
        res,
        ref,
        label,
        rtol=RTOL,
        atol=ATOL,
        p_value_check=p_value_check,
    )

    # F統計量はcov_typeに連動するWald検定（plm::pwaldtest(vcov=...)の統計量と
    # t検定と同じ分母自由度から計算したp値）。
    _assert_close(
        res.f_statistic,
        ref["f_statistic"],
        f"{label}/f_statistic",
        rtol=RTOL,
    )
    _assert_p_close(res.f_p_value, ref["f_p_value"], f"{label}/f_p_value")


def _check_hausman(
    res,
    ref: dict,
    label: str,
    *,
    scenario: str | None = None,
) -> None:
    rtol_hausman = (
        RTOL_HAUSMAN_ILL_CONDITIONED
        if scenario == _ILL_CONDITIONED_HAUSMAN_SCENARIO
        else RTOL_HAUSMAN
    )
    assert_close(
        res.hausman_statistic,
        ref["hausman_statistic"],
        f"{label}/hausman_statistic",
        rtol=rtol_hausman,
        atol=ATOL_HAUSMAN,
    )
    assert_close(
        res.hausman_p_value,
        ref["hausman_p_value"],
        f"{label}/hausman_p_value",
        rtol=rtol_hausman,
        atol=ATOL_HAUSMAN_P_VALUE,
    )
    assert res.hausman_df == ref["hausman_df"], f"{label}/hausman_df"


# ── 凍結フィクスチャとの数値照合（合成データ） ───────────────────────


def _re_options(
    cov_type: str,
    *,
    entity: str = "entity",
    dk_time: str = "time",
    dk_bandwidth: int | None = None,
) -> REOptions:
    # dk_time・dk_bandwidthはdkのときだけ指定できる（REOptionsの検証）。
    if cov_type == "dk":
        return REOptions(
            cov_type="dk", dk_time=dk_time, dk_bandwidth=dk_bandwidth
        )
    cluster = entity if cov_type == "cluster" else None
    return REOptions(cov_type=cov_type, cluster=cluster)


@pytest.mark.parametrize("scenario, cov_type", ALL_CASES)
def test_matches_plm(crosscheck, scenario, cov_type):
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    x_cols = x_columns(df)
    res = RE(
        df,
        y="y",
        x=x_cols,
        effects=["entity"],
        options=_re_options(cov_type),
    ).fit()

    _check_result(
        res,
        crosscheck["synthetic"][scenario][cov_type],
        f"{scenario}/{cov_type} vs plm",
    )


@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_variance_components_match_plm(crosscheck, scenario):
    """分散成分（`sigma2_eps`・`sigma2_u`）がplmの`ercomp(method = "swar")`と一致する。
    不均衡パネル（`unbalanced`）では`dfcor = 3`のトレース形（`T_i`重みのbetween回帰）で、
    `linearmodels`の値とは異なる。分散成分は`cov_type`によらないのでclassicalで比べる。"""
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    res = RE(
        df,
        y="y",
        x=x_columns(df),
        effects=["entity"],
        options=_re_options("classical"),
    ).fit()
    ref = crosscheck["synthetic"][scenario]["classical"]
    for name in ("sigma2_eps", "sigma2_u"):
        assert_close(
            getattr(res, name),
            ref[name],
            f"{scenario}/{name} vs plm",
            rtol=RTOL,
            atol=ATOL,
        )


def _fit_with_cluster_column(csv_name: str, x_cols: list[str], groups):
    df = pl.read_csv(DATA_DIR / csv_name).with_columns(
        pl.Series("cluster_group", groups)
    )
    return RE(
        df,
        y="y",
        x=x_cols,
        effects=["entity"],
        options=REOptions(cov_type="cluster", cluster="cluster_group"),
    ).fit()


def test_cluster_imbalanced_matches_plm_based_reference(crosscheck):
    """クラスター不均衡（サイズ[2,3,5,10,30,50]のタイル、entityとは無関係な
    専用クラスター列）。plmはgroup/timeしかクラスターにできないため、参照値は
    plmの準偏差変換済みデータに`lm` + `sandwich::vcovCL`を当てたもの
    （`run_plm_benchmark.R`モジュールコメント参照）。`stat_df`はentity数ではなく
    クラスター数`G-1`になる。バランスパネルのため機械精度で比較する。
    """
    groups = cluster_imbalanced_groups()
    res = _fit_with_cluster_column(
        CLUSTER_IMBALANCED_CSV, ["x1", "x2"], groups
    )

    _check_result(
        res,
        crosscheck["synthetic"]["baseline"]["cluster_imbalanced"],
        "baseline/cluster_imbalanced",
    )
    assert res.stat_df == len(set(groups)) - 1


def test_cluster_g3_boundary_matches_plm_based_reference(crosscheck):
    """クラスター数の境界の成功パス。REはハウスマン検定の補助回帰の傾き係数
    `2k`に対し`G > 2k`が必要なため、`k=1`・`G=3`（`G = 2k+1`）が最小の成功パス
    （`G=2`は`test_hausman_cluster_count_equal_to_auxiliary_slopes_raises`系の
    `ValidationError`）。
    """
    res = _fit_with_cluster_column(K1_CSV, ["x1"], cluster_g3_groups())

    _check_result(
        res,
        crosscheck["synthetic"]["baseline"]["cluster_g3"],
        "baseline/cluster_g3",
    )
    assert res.stat_df == 2


# ── dkの明示バンド幅 ──────────────────────────────────────────────────


DK_BANDWIDTH_CASES = bandwidth_cases(DK_EXPLICIT_BANDWIDTHS)


@pytest.mark.parametrize("scenario, bandwidth", DK_BANDWIDTH_CASES)
def test_dk_explicit_bandwidth_matches_plm(crosscheck, scenario, bandwidth):
    """`dk_bandwidth`を明示指定した場合の標準誤差・推論統計量も
    `vcovSCC(maxlag=bandwidth)`と機械精度で一致する。

    参照値は、balancedではplm自身のRE、`unbalanced`では`linearmodels`の分散成分
    を与えて準偏差変換したデータへのplmの`vcovSCC`（モジュールdoc参照）。後者は
    係数・共分散行列・小標本補正までをplmが検証し、θの式・傾きだけのWald F・
    t検定への変換は手書きなので、検証できるのはバンド幅の扱いと小標本補正に
    限られる（等価性は生成時にplm自身の分散成分で確認済み）。バンド幅の扱いは
    wagepan（実データ）のplm自身のREでも確かめている。"""
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    res = RE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=_re_options("dk", dk_bandwidth=bandwidth),
    ).fit()

    assert res.dk_bandwidth_used == bandwidth
    _check_result(
        res,
        crosscheck["synthetic"][scenario][DK_EXPLICIT_BANDWIDTH_KEY][
            str(bandwidth)
        ],
        f"{scenario}/dk/bandwidth={bandwidth} vs plm",
    )


# ── 境界値（dkの時点数） ──────────────────────────────────────────────


def _fit_dk_three_periods():
    return RE(
        dk_three_periods_frame(),
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=_re_options("dk"),
    ).fit()


def test_dk_three_periods_matches_plm(crosscheck):
    """Driscoll-Kraayの時点数`T = k+1`（k=2、分母自由度`T-1 = k`）の境界の
    成功パス。REは`fit()`のハウスマン検定の対象数`k`に対し`T > k`が必要で、
    `T = 3`が`k = 2`での最小の時点数（`T <= k`は`ValidationError`、
    `test_hausman_dk_too_few_periods_raises`）。"""
    res = _fit_dk_three_periods()

    assert res.stat_df == 2
    _check_result(
        res,
        crosscheck["synthetic"]["baseline"]["dk_three_periods"],
        "baseline/dk_three_periods",
    )


def test_dk_three_periods_hausman_matches_plm(crosscheck):
    """`T = k+1`境界のハウスマン検定（補助回帰の傾き`2k`個ではなく検定対象
    `k`個に対しDK共分散のrank`T-1`が足りるかが境界を決める。`re-spec.md`
    3.7節）。"""
    _check_hausman(
        _fit_dk_three_periods(),
        crosscheck["synthetic"]["baseline"]["dk_three_periods_hausman"],
        "baseline/dk_three_periods",
    )


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge wagepan） ───────


def _wagepan_frame(dataset: str) -> pl.DataFrame:
    df = load_wooldridge_dataset("wagepan")
    return wagepan_unbalanced(df) if dataset == WAGEPAN_UNBALANCED else df


@pytest.mark.parametrize("cov_type", WAGEPAN_CROSSCHECK_COV_TYPES)
@pytest.mark.parametrize("dataset", WAGEPAN_CROSSCHECK_DATASETS)
def test_wagepan_matches_plm(crosscheck, dataset, cov_type):
    df = _wagepan_frame(dataset)
    options = _re_options(
        cov_type, entity=WAGEPAN_ENTITY, dk_time=WAGEPAN_TIME
    )
    res = RE(
        df, y=WAGEPAN_Y, x=WAGEPAN_X, effects=[WAGEPAN_ENTITY], options=options
    ).fit()

    _check_result(
        res,
        crosscheck["wooldridge"][dataset][cov_type],
        f"{dataset}/{cov_type}",
    )


@pytest.mark.parametrize("dataset", WAGEPAN_CROSSCHECK_DATASETS)
def test_wagepan_variance_components_match_plm(crosscheck, dataset):
    """実データの分散成分がplmの`ercomp`と一致する（不均衡版はトレース形）。"""
    df = _wagepan_frame(dataset)
    res = RE(
        df,
        y=WAGEPAN_Y,
        x=WAGEPAN_X,
        effects=[WAGEPAN_ENTITY],
        options=_re_options("classical"),
    ).fit()
    ref = crosscheck["wooldridge"][dataset]["classical"]
    for name in ("sigma2_eps", "sigma2_u"):
        assert_close(
            getattr(res, name),
            ref[name],
            f"{dataset}/{name} vs plm",
            rtol=RTOL,
            atol=ATOL,
        )


# ── ハウスマン検定（RE本体のcov_typeに連動、plm::phtest(method="aux", vcov=...)） ──


@pytest.mark.parametrize("cov_type", HAUSMAN_COV_TYPES)
@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_hausman_matches_plm(crosscheck, scenario, cov_type):
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    x_cols = x_columns(df)
    model = RE(
        df,
        y="y",
        x=x_cols,
        effects=["entity"],
        options=_re_options(cov_type),
    )
    ref = crosscheck["synthetic"][scenario][HAUSMAN_KEY][cov_type]
    if ref is None:
        # ロバスト共分散が構造的に特異でplmに参照値が無いケース
        # （`generate_re_crosscheck_fixtures.py`の`_STRUCTURALLY_SINGULAR`）。
        # 本実装は`None`ではなくfit()が入力から判定できる`ValidationError`に
        # なる（cluster: `G <= 2k`、dk: `T <= k`。`re-spec.md`3.7節）。
        k = len(x_cols)
        code, params = {
            "cluster": (
                ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
                {
                    "setting": "cov_type",
                    "n_clusters": df["entity"].n_unique(),
                    "n_slopes": 2 * k,
                    "min_clusters": 2 * k + 1,
                    "stage": "HAUSMAN_REGRESSION",
                },
            ),
            "dk": (
                ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
                {
                    "n_periods": df["time"].n_unique(),
                    "n_coefficients": k,
                    "min_periods": k + 1,
                    "stage": "OVERALL_F_TEST",
                },
            ),
        }[cov_type]
        with raises_error(code, **params):
            model.fit()
        return

    _check_hausman(
        model.fit(),
        ref,
        f"{scenario}/{cov_type} vs plm",
        scenario=scenario,
    )


@pytest.mark.parametrize("cov_type", HAUSMAN_COV_TYPES)
@pytest.mark.parametrize("dataset", WAGEPAN_CROSSCHECK_DATASETS)
def test_wagepan_hausman_matches_plm(crosscheck, dataset, cov_type):
    df = _wagepan_frame(dataset)
    options = (
        REOptions(cov_type="dk", dk_time="year")
        if cov_type == "dk"
        else REOptions(
            cov_type=cov_type,
            cluster=WAGEPAN_ENTITY if cov_type == "cluster" else None,
        )
    )
    res = RE(
        df, y=WAGEPAN_Y, x=WAGEPAN_X, effects=[WAGEPAN_ENTITY], options=options
    ).fit()

    _check_hausman(
        res,
        crosscheck["wooldridge"][dataset][HAUSMAN_KEY][cov_type],
        f"{dataset}/{cov_type}",
    )


@pytest.mark.parametrize("scenario, bandwidth", DK_BANDWIDTH_CASES)
def test_hausman_dk_explicit_bandwidth_matches_plm(
    crosscheck, scenario, bandwidth
):
    """`dk_bandwidth`を明示指定した場合も`vcovSCC(maxlag=bandwidth)`と一致する。
    `unbalanced`でもバンド幅2と3（統計量の差は約2%）を判別できる。"""
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    res = RE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=REOptions(
            cov_type="dk", dk_time="time", dk_bandwidth=bandwidth
        ),
    ).fit()

    _check_hausman(
        res,
        crosscheck["synthetic"][scenario][HAUSMAN_DK_BANDWIDTH_KEY][
            str(bandwidth)
        ],
        f"{scenario}/dk/bandwidth={bandwidth} vs plm",
        scenario=scenario,
    )


# ── plmにリファレンスが無いケース・失敗パスの最小再現 ──────────────────


def test_hausman_cluster_with_non_entity_column():
    """`cluster`にentity以外の列を指定できる（plmはgroup/timeしかクラスターに
    できずリファレンスが無いため、entityと同値の別名列で一致・別のグルーピングで
    不一致になることのみ確認する。数値の手計算検証はengineのテスト）。
    """
    df = pl.read_csv(DATA_DIR / "fe_baseline.csv").with_columns(
        pl.col("entity").alias("entity_copy"),
        (pl.col("entity").rank("dense") % 10).alias("group10"),
    )

    def fit(cluster: str):
        return RE(
            df,
            y="y",
            x=["x1", "x2"],
            effects=["entity"],
            options=REOptions(cov_type="cluster", cluster=cluster),
        ).fit()

    default = fit("entity")
    assert_close(
        fit("entity_copy").hausman_statistic,
        default.hausman_statistic,
        "cluster=entity_copy/hausman_statistic",
        rtol=RTOL_INVARIANT,
        atol=0.0,
    )
    other = fit("group10")
    assert other.hausman_df == 2
    assert other.hausman_statistic != default.hausman_statistic


def _tiny_panel(n_entities: int, n_periods: int) -> pl.DataFrame:
    import numpy as np

    rng = np.random.default_rng(0)
    n = n_entities * n_periods
    return pl.DataFrame(
        {
            "entity": np.repeat(np.arange(n_entities), n_periods),
            "time": np.tile(np.arange(n_periods), n_entities),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "y": rng.normal(size=n),
        }
    )


def test_hausman_cluster_count_equal_to_auxiliary_slopes_raises():
    """RE本体は`G=4 > q=2`で成功するが、補助回帰の傾き係数`2k=4`に対し
    `G <= 2k`（境界ちょうど）のためfit()が`ValidationError`で失敗する。
    """
    df = _tiny_panel(n_entities=4, n_periods=6)
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        n_clusters=4,
        n_slopes=4,
        min_clusters=5,
        stage="HAUSMAN_REGRESSION",
    ):
        RE(
            df,
            y="y",
            x=["x1", "x2"],
            effects=["entity"],
            options=REOptions(cov_type="cluster", cluster="entity"),
        ).fit()
    # G=5 > 2k=4なら成功する（境界の成功パス）。
    ok = RE(
        _tiny_panel(n_entities=5, n_periods=6),
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=REOptions(cov_type="cluster", cluster="entity"),
    ).fit()
    assert ok.hausman_df == 2


def test_hausman_dk_too_few_periods_raises():
    """`T=2`ではDK共分散のrankが`T-1=1`で検定対象`k=2`個に足りず、
    fit()が補助回帰を待たず`ValidationError`で失敗する。
    """
    df = _tiny_panel(n_entities=20, n_periods=2)
    with raises_error(
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
        n_periods=2,
        n_coefficients=2,
        min_periods=3,
        stage="OVERALL_F_TEST",
    ):
        RE(
            df,
            y="y",
            x=["x1", "x2"],
            effects=["entity"],
            options=REOptions(cov_type="dk", dk_time="time", dk_bandwidth=0),
        ).fit()
