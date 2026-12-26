"""FE-2SLS（`FEIV`）のフィクスチャのケース定義。

フィクスチャを生成するスクリプト（`fixtures/generate_fe_iv_*.py`）と、それを読むテスト
（`tests/panel/test_fe_iv_*.py`）が同じ定義を使う（ケースのキーが生成側とテスト側でずれないように、
ここを唯一の定義元にする）。

1つのケース（`Case`）は、データのシナリオ・固定効果・外生変数・`cov_type`の組で、フィクスチャの
JSONでは`path`（キーの並び）で指す。

- `<scenario>/<cov>`: 1-way（`effects=["entity"]`）。全シナリオ。
- `two_way/<scenario>/<cov>`: 2-way（`["entity", "time"]`）。`TWO_WAY_SCENARIOS`。
- `three_way/<cov>`: 3-way（`["entity", "time", "sector"]`）。`three_way`シナリオ。
- `x_exog_empty/<cov>`: `baseline`で`x_exog=[]`。
- `confidence_level/<cov>`: `baseline`で信頼水準0.90。

`<cov>`は`CovCase.key`。`cluster_time`・`cluster_region`・`cluster_region_uneven`は固定効果の外の列
（または次元そのものの列）でのクラスタリング、`dk`は本実装の既定バンド幅、`dk_bw1`・`dk_bw3`は明示バンド幅1・3、`dk_bw_max`は`T-2`（fixestが落とす最終ラグ`T-1`の手前の上限）。
"""

from __future__ import annotations

from typing import NamedTuple

import polars as pl

from benchmark.common import DATA_DIR, hac_auto_lag
from benchmark.panel.fe_iv_datasets import SCENARIOS, scenario_columns
from benchmark.panel.fe_iv_real import (
    REAL_DATASETS,
    real_columns,
    real_csv_path,
)

CONFIDENCE_LEVEL_NON_DEFAULT = 0.90

# 2-wayを回すシナリオ（不均衡と、内生変数・時点数が違うもの）。
TWO_WAY_SCENARIOS = [
    "baseline",
    "unbalanced",
    "multi_endog",
    "long_panel",
    "unbalanced_disconnected",
    "df1_boundary_two_way",
]

# クラスター数が`k`（傾き係数の数）以下になる組は`ValidationError`になるため、作らない。
# `short_panel`は時点3、`small_n`は個体8・時点4・region2つ、`long_panel`はregion3つ。
_MIN_CLUSTERS_MARGIN = 1

# DKのバンド幅の網羅（既定式の他に、明示した1・3・`T-2`）を行うシナリオ。`T-2`はfixestが落とす最終ラグ
# （`T-1`）の手前の上限。時点が少ないシナリオでは、既定式が1になり`dk_bw1`と同一になる。
_DK_BANDWIDTH_SWEEP_SCENARIOS = ("baseline", "long_panel")
_DK_EXPLICIT_BANDWIDTH = 3
_DK_MIN_PERIODS = 3


class CovCase(NamedTuple):
    """`cov_type`の1ケース。`cluster`はクラスター列、`dk_bandwidth`は`dk`の明示バンド幅
    （`None`なら本実装の既定式）。"""

    key: str
    cov_type: str
    cluster: str | None = None
    dk_bandwidth: int | None = None


CLASSICAL = CovCase("classical", "classical")
HC1 = CovCase("hc1", "hc1")
CLUSTER_ENTITY = CovCase("cluster", "cluster", "entity")
CLUSTER_TIME = CovCase("cluster_time", "cluster", "time")
CLUSTER_REGION = CovCase("cluster_region", "cluster", "region")
CLUSTER_REGION_UNEVEN = CovCase(
    "cluster_region_uneven", "cluster", "region_uneven"
)
CLUSTER_SECTOR = CovCase("cluster_sector", "cluster", "sector")
DK = CovCase("dk", "dk")
DK_BW1 = CovCase("dk_bw1", "dk", dk_bandwidth=1)
DK_BW3 = CovCase("dk_bw3", "dk", dk_bandwidth=_DK_EXPLICIT_BANDWIDTH)


class Case(NamedTuple):
    """フィクスチャの1ケース。`path`はJSONでのキーの並び。"""

    path: tuple[str, ...]
    scenario: str
    effects: tuple[str, ...]
    x_exog: tuple[str, ...]
    x_endog: tuple[str, ...]
    instruments: tuple[str, ...]
    cov: CovCase
    confidence_level: float = 0.95

    @property
    def label(self) -> str:
        return "/".join(self.path)

    @property
    def csv_path(self):
        """データのCSV。合成データは凍結CSV、実データ（`REAL_DATASETS`）は都度導出した一時CSV。"""
        if self.scenario in REAL_DATASETS:
            return real_csv_path(self.scenario)
        return DATA_DIR / f"fe_iv_{self.scenario}.csv"

    @property
    def is_real(self) -> bool:
        """実データ（`wooldridge`パッケージ）のケースか。フィクスチャでは`wooldridge`の下に置く。"""
        return self.scenario in REAL_DATASETS

    @property
    def n_effects(self) -> int:
        return len(self.effects)


def _dimensions(scenario: str) -> tuple[int, int]:
    """シナリオの個体数と時点数（CSVを読まずに、生成側の規模から決める）。"""
    return {
        "short_panel": (60, 3),
        "long_panel": (12, 20),
        "small_n": (8, 4),
        "df1_boundary": (4, 2),
        "df1_boundary_two_way": (3, 3),
    }.get(scenario, (40, 6))


def _k(scenario: str) -> int:
    """傾き係数の数（外生＋内生）。"""
    cols = scenario_columns(scenario)
    return len(cols["x_exog"]) + len(cols["x_endog"])


def _n_regions(n_entities: int) -> int:
    return -(-n_entities // 5)


def cov_cases(scenario: str, n_effects: int) -> list[CovCase]:
    """シナリオと固定効果の数で作れる`cov_type`のケース。

    Args:
        scenario: データのシナリオ。
        n_effects: 固定効果の列の数（1・2・3）。
    """
    n_entities, n_periods = _dimensions(scenario)
    k = _k(scenario)
    cases = [CLASSICAL, HC1, CLUSTER_ENTITY]
    # 時点でのクラスター（個体の固定効果の外。2-wayでは固定効果の次元そのもの）。
    if n_periods >= k + _MIN_CLUSTERS_MARGIN:
        cases.append(CLUSTER_TIME)
    if n_effects <= 2:
        if _n_regions(n_entities) >= k + _MIN_CLUSTERS_MARGIN:
            cases.append(CLUSTER_REGION)
        # 偏ったクラスター（`region_uneven`。大きさ2・3・5・10・20で、合計は`baseline`の40個体）は、1-wayと
        # 2-wayのbaselineに足す（3-wayは下の`else`で足す）。他のシナリオの個体数とは合わない。
        if scenario == "baseline":
            cases.append(CLUSTER_REGION_UNEVEN)
    else:
        # 3-wayでは、3つ目の効果の列でのクラスタリングと、偏ったクラスター（上と同じ40個体の`three_way`）も加える。
        cases.append(CLUSTER_REGION)
        cases.append(CLUSTER_SECTOR)
        cases.append(CLUSTER_REGION_UNEVEN)
    # DKは2時点で退化し（時点スコアが恒等的にゼロ）、時点数が傾き係数の数以下だと検定の部分行列が
    # 特異になる（`ValidationError`）ので、`T > max(2, k)`のときだけ作る。
    dk_valid = n_periods > max(_DK_MIN_PERIODS - 1, k)
    if dk_valid:
        cases.append(DK)
    # 既定式のバンド幅が1のとき（時点が少ない）は、明示した1と同じなので足さない。
    if dk_valid and hac_auto_lag(n_periods) != 1:
        cases.append(DK_BW1)
    if dk_valid and scenario in _DK_BANDWIDTH_SWEEP_SCENARIOS:
        cases.append(DK_BW3)
        cases.append(CovCase("dk_bw_max", "dk", dk_bandwidth=n_periods - 2))
    return cases


def _case(
    path: tuple[str, ...],
    scenario: str,
    effects: tuple[str, ...],
    cov: CovCase,
    *,
    x_exog: tuple[str, ...] | None = None,
    confidence_level: float = 0.95,
) -> Case:
    cols = scenario_columns(scenario)
    return Case(
        path=path,
        scenario=scenario,
        effects=effects,
        x_exog=tuple(cols["x_exog"]) if x_exog is None else x_exog,
        x_endog=tuple(cols["x_endog"]),
        instruments=tuple(cols["instruments"]),
        cov=cov,
        confidence_level=confidence_level,
    )


def fixest_cases() -> list[Case]:
    """主リファレンス（fixest）のケース。HC2・HC3はfixestがIVで提供しないため含めない。"""
    cases: list[Case] = []
    for scenario in SCENARIOS:
        if scenario == "three_way":
            continue
        for cov in cov_cases(scenario, 1):
            cases.append(
                _case((scenario, cov.key), scenario, ("entity",), cov)
            )
    for scenario in TWO_WAY_SCENARIOS:
        for cov in cov_cases(scenario, 2):
            cases.append(
                _case(
                    ("two_way", scenario, cov.key),
                    scenario,
                    ("entity", "time"),
                    cov,
                )
            )
    for cov in cov_cases("three_way", 3):
        cases.append(
            _case(
                ("three_way", cov.key),
                "three_way",
                ("entity", "time", "sector"),
                cov,
            )
        )
    for cov in (CLASSICAL, HC1, CLUSTER_ENTITY):
        cases.append(
            _case(
                ("x_exog_empty", cov.key),
                "baseline",
                ("entity",),
                cov,
                x_exog=(),
            )
        )
    for cov in (CLASSICAL, HC1, CLUSTER_ENTITY, DK):
        cases.append(
            _case(
                ("confidence_level", cov.key),
                "baseline",
                ("entity",),
                cov,
                confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
            )
        )
    return cases


HC2 = CovCase("hc2", "hc2")
HC3 = CovCase("hc3", "hc3")


def _with_cov(case: Case, cov: CovCase) -> Case:
    return case._replace(path=(*case.path[:-1], cov.key), cov=cov)


def dummy_cases() -> list[Case]:
    """ダミー変数を明示した2SLS（linearmodels・numpy）のケース。

    classical・hc1と、1-wayの個体FE × 時点クラスター、全構造のHC2・HC3（R `ivreg` + `sandwich`が参照）。
    個体クラスターと2-wayのクラスターは、`K`の数え方がlinearmodelsと違うため含めない
    （`dummy_2sls_ref.py`のモジュールdoc）。
    """
    cases: list[Case] = []
    for case in fixest_cases():
        if case.path[0] == "confidence_level":
            continue
        key = case.cov.key
        is_cluster_time = key == "cluster_time" and case.n_effects == 1
        if key in ("classical", "hc1") or is_cluster_time:
            cases.append(case)
        if key == "classical":
            cases.extend([_with_cov(case, HC2), _with_cov(case, HC3)])
    return cases


def first_stage_hc_cases() -> list[Case]:
    """fixestの第一段階（通常の`feols`）のWald Fを参照にするHC2・HC3のケース。

    `dummy_cases()`のHC2・HC3のうち、内生変数が1個のもの。内生変数が複数のときのrk Wald Fは
    第一段階のWald Fに等しくないため、含めない。
    """
    return [
        case
        for case in dummy_cases()
        if case.cov.cov_type in ("hc2", "hc3") and len(case.x_endog) == 1
    ]


def plm_cases() -> list[Case]:
    """plm（`model = "within"`）のケース。1-wayの個体FE、classical・hc1・個体クラスター・DK（既定式と明示のバンド幅）。

    plmは2-wayのwithinに対するクラスター・SCC共分散行列を持たず、クラスター列も個体・時点
    しか指定できない。
    """
    keep = {
        "classical",
        "hc1",
        "cluster",
        "dk",
        "dk_bw1",
        "dk_bw3",
        "dk_bw_max",
    }
    return [
        case
        for case in fixest_cases()
        if case.n_effects == 1
        and case.cov.key in keep
        and case.path[0] not in ("x_exog_empty", "confidence_level")
    ]


# ivDiagと比べる、`sector`でのクラスターのシナリオ。`sector`は行ごとに無作為な4水準で、どの個体・時点も
# 複数の`sector`に現れる（固定効果がクラスターにネストしない）。ネストしない列を使うのは、ivDiag（lfe）が
# クラスターにネストした固定効果を1つでも含むと、他の固定効果も自由度から外すため（`ivdiag_cases()`）。
_IVDIAG_SECTOR_CLUSTER_SCENARIOS = ("baseline", "unbalanced", "long_panel")
# ivDiagと2-wayで比べないシナリオ。連結成分が複数あると、lfeは階数を正確に数えて本実装・fixestと
# 自由度が1ずれる（`unbalanced_disconnected`）。連結している`df1_boundary_two_way`（3×3）は、lfeの階数が
# `n_absorbed`と一致し、実測で一致したので比べる。
_IVDIAG_TWO_WAY_EXCLUDED = ("unbalanced_disconnected",)


def ivdiag_cases() -> list[Case]:
    """ivDiagのケース。内生変数が1個のシナリオの、1-wayのclassical・hc1・クラスターと、
    2-wayのclassical・hc1・`sector`クラスター。

    ivDiagはクラスター頑健共分散をlfeの`felm`で計算し、固定効果のうち1つでもクラスター列にネスト
    していれば、ネストしない固定効果も自由度`K`から外す（fixestと本実装は、ネストした固定効果だけを
    外す）。このため、2-wayでどちらかの効果（個体・時点）がクラスター列（個体・時点・region）に
    ネストするケースは、F・有効Fがともに`(N - K_lfe) / (N - K)`倍ずれ、ivDiagとは比べない。
    1-wayは、ネストしても`K`が一致し（ネストした1つの効果を切片1個と数える）、全クラスターで一致する。
    2-wayでは、どの固定効果もネストしない`sector`のクラスターだけが比べられる。
    """
    keep_one_way = {
        "classical",
        "hc1",
        "cluster",
        "cluster_time",
        "cluster_region",
        "cluster_region_uneven",
    }
    cases = []
    for case in fixest_cases():
        if len(case.x_endog) != 1 or case.path[0] in (
            "confidence_level",
            "x_exog_empty",
            "three_way",
        ):
            continue
        if case.n_effects == 2 and case.scenario in _IVDIAG_TWO_WAY_EXCLUDED:
            continue
        keep = (
            keep_one_way
            if case.n_effects == 1
            else {"classical", "hc1"}
            if case.n_effects == 2
            else set()
        )
        if case.cov.key in keep:
            cases.append(case)
        if (
            case.cov.key == "cluster"
            and case.n_effects in (1, 2)
            and case.scenario in _IVDIAG_SECTOR_CLUSTER_SCENARIOS
        ):
            cases.append(_with_cov(case, CLUSTER_SECTOR))
    return cases


def ivreg2r_dk_cases() -> list[Case]:
    """R `ivreg2r`のケース。`fixest_cases()`のDriscoll-Kraay（既定・明示のバンド幅）の全ケース。

    1-way・2-way・3-way、内生変数が複数のシナリオ・不均衡なパネルを含む。ivreg2rが返すのはrk LM
    とrk Wald Fで、有効Fは返さない。
    """
    return [
        case
        for case in fixest_cases()
        if case.cov.cov_type == "dk" and case.path[0] != "confidence_level"
    ]


# 過剰識別の自由度が2以上のケースの`cov_type`。
_OVERID_DF2_COVS = (CLASSICAL, HC1, CLUSTER_ENTITY, CLUSTER_REGION)


def overid_df2_cases() -> list[Case]:
    """過剰識別の自由度が2のケース（`multi_endog`の凍結CSVで、内生変数を`endog1`だけにし、操作変数
    3本をそのまま使う）。

    `fixest_cases()`の過剰識別は全て自由度1で、過剰識別検定の統計量の重み行列の非対角成分を外部の
    参照と比べられないため、足す。`fixest_cases()`には入れない（`fixest_cases()`から作るFE-GMM等の
    ケースを増やさない）。主リファレンスは`fixest_cases()`と同じ生成・テストで、ダミー変数を明示した
    2SLSのクロスチェックは`classical`・`hc1`を比べる。
    """
    base = _case(("overid_df2",), "multi_endog", ("entity",), CLASSICAL)
    return [
        base._replace(
            path=("overid_df2", cov.key), x_endog=("endog1",), cov=cov
        )
        for cov in _OVERID_DF2_COVS
    ]


def cluster_overid_cases() -> list[Case]:
    """過剰識別検定だけを、ダミー変数を明示した2SLSのscore検定（numpy）と比べるクラスターのケース。

    `fixest_cases()`と`overid_df2_cases()`の過剰識別のクラスターの全ケース。score検定はクラスターの
    小標本補正の`K`に依らないので、標準誤差のクロスチェック（`dummy_cases()`）と違い、固定効果が
    クラスターに入れ子のケースも比べられる。
    """
    return [
        case
        for case in [*fixest_cases(), *overid_df2_cases()]
        if case.cov.cov_type == "cluster"
        and len(case.instruments) > len(case.x_endog)
    ]


# 実データ（`fe_iv_real.py`）のケース。個体の固定効果（1-way）。DKと時点でのクラスターは、時点数が傾き係数の数
# 以下で全体の検定の部分行列が特異になるので作らない。`region`・`sector`の列も無い。
_REAL_COVS = {
    "fixest": (CLASSICAL, HC1, CLUSTER_ENTITY),
    "dummy": (CLASSICAL, HC1),
    "plm": (CLASSICAL, HC1, CLUSTER_ENTITY),
    "ivdiag": (CLASSICAL, HC1, CLUSTER_ENTITY),
}


def case_columns(scenario: str) -> dict[str, list[str]]:
    """シナリオ（合成データ）または実データの、説明変数・内生変数・操作変数の列。"""
    if scenario in REAL_DATASETS:
        return real_columns(scenario)
    return scenario_columns(scenario)


def _real_case(name: str, cov: CovCase) -> Case:
    cols = real_columns(name)
    return Case(
        path=(name, cov.key),
        scenario=name,
        effects=("entity",),
        x_exog=tuple(cols["x_exog"]),
        x_endog=tuple(cols["x_endog"]),
        instruments=tuple(cols["instruments"]),
        cov=cov,
    )


def real_cases(reference: str = "fixest") -> list[Case]:
    """実データのケース。`reference`は`fixest`・`dummy`（ダミー変数を明示した2SLS。HC2・HC3も）・
    `plm`・`ivdiag`で、参照ごとに作れる`cov_type`が違う（`fixest_cases()`と同じ区別）。"""
    cases = [
        _real_case(name, cov)
        for name in REAL_DATASETS
        for cov in _REAL_COVS[reference]
    ]
    if reference == "dummy":
        cases += [
            _with_cov(case, hc)
            for case in cases
            if case.cov.key == "classical"
            for hc in (HC2, HC3)
        ]
    return cases


def formula(case: Case) -> str:
    """fixestの`feols`の式（固定効果・操作変数構文）。"""
    exog = " + ".join(case.x_exog) if case.x_exog else "1"
    fe = " + ".join(case.effects)
    endog = " + ".join(case.x_endog)
    inst = " + ".join(case.instruments)
    return f"y ~ {exog} | {fe} | {endog} ~ {inst}"


def first_stage_formula(case: Case) -> str:
    """fixestの第一段階の式（内生変数を外生変数と除外操作変数・固定効果に回す通常の`feols`）。

    内生変数が1個のケースだけで使う。
    """
    rhs = " + ".join([*case.x_exog, *case.instruments])
    return f"{case.x_endog[0]} ~ {rhs} | {' + '.join(case.effects)}"


def n_rows(case: Case) -> int:
    return pl.scan_csv(case.csv_path).select(pl.len()).collect().item()
