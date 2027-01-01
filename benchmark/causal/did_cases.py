"""DIDの参照値のケース（生成側とテスト側で共有する）。

1つのケースは`(対照群, 予期の期数, 相対時点の数え方, cov_type)`。フィクスチャの葉は
`[synthetic|wooldridge][データ名][option_key][cov_type]`に置く。共変量の有無はデータで
決まる（`datasets.covariates_of`）。

データの形ごとの代表（`FULL_GRID_SCENARIOS`）は全ての組み合わせを、ほかのシナリオは
対照群×`cov_type`を調べる。共変量のあるシナリオのうち、元のシナリオと同じ形のもの
（`DR_BASE_DESIGNS`）は、予期の期数で基準期（使う共変量の値の時点）が変わるので、
対照群×予期の期数×`cov_type`を調べる。相対時点の数え方は代表だけで調べる（時点が
1刻みのデータでは、2つの数え方が同じ値になる）。
"""

from __future__ import annotations

from itertools import product

from benchmark.causal.datasets import (
    DR_BASE_DESIGNS,
    DR_DESIGNS,
    PANEL_DESIGNS,
    RCS_DESIGNS,
    REAL_COVARIATES,
    REAL_DATASETS,
    UNBALANCED_DESIGNS,
    covariates_of,
)

CONTROL_GROUPS = ("never_treated", "not_yet_treated")
ANTICIPATIONS = (0, 1)
# 2期の予期も調べるシナリオ（バランス・不均衡・反復クロスセクションの代表。どの群にも
# 基準期がある）。
LONG_ANTICIPATION_SCENARIOS = ("baseline", "unbalanced", "rcs_baseline")
LONG_ANTICIPATION = 2
RELATIVE_TIMES = ("periods", "values")
COV_TYPES = ("robust", "cluster")

SCENARIOS = (*PANEL_DESIGNS, *UNBALANCED_DESIGNS, *RCS_DESIGNS, *DR_DESIGNS)

# 全ての組み合わせを調べるシナリオ（バランス・不均衡・反復クロスセクションと、時点が
# 不等間隔で`relative_time`の2つの値が異なる形）。
FULL_GRID_SCENARIOS = (
    "baseline",
    "unequal_spacing",
    "coinciding_relative_time",
    "unbalanced",
    "rcs_baseline",
)

# 処置されない個体が無く、`control_group="never_treated"`が使えないシナリオ。
NOT_YET_TREATED_ONLY = ("no_never_treated",)

# 予期の期数を足すと基準期が無くなるシナリオ・実データ。
NO_ANTICIPATION = (
    "two_by_two",
    "kielmc",
    "injury_ky",
    "jtrain_hrsemp",
    "jtrain_lscrap",
    "dr_kielmc",
    "dr_injury_ky",
    "dr_jtrain_lscrap",
    "dr_jtrain_hrsemp",
)

# 相対時点を時点の値で数えるケースも調べる実データ。
REAL_VALUES_RELATIVE_TIME = ("kielmc",)

DEFAULT_CONFIDENCE_LEVEL = 0.95
# 既定以外の信頼区間の水準を調べるシナリオと値（`cov_type`ごと）。
CONFIDENCE_LEVEL_SCENARIO = "baseline"
CONFIDENCE_LEVEL = 0.9
CONFIDENCE_LEVEL_KEY = "confidence_level"

# 処置時点が1つで、`fixest`のTWFEイベントスタディと点推定・標準誤差が一致するもの。
CROSSCHECK_SCENARIOS = (
    "two_by_two",
    "common_timing",
    "rcs_common_timing",
    "kielmc",
    "injury_ky",
)


def data_type(name: str) -> str:
    """データの形（`panel`・`unbalanced`・`rcs`）。"""
    if name in DR_DESIGNS:
        name = DR_DESIGNS[name].base
    if name in PANEL_DESIGNS:
        return "panel"
    if name in UNBALANCED_DESIGNS:
        return "unbalanced"
    if name in RCS_DESIGNS:
        return "rcs"
    return REAL_DATASETS[name][1]


# `did`の`att_gt`が受け付けないシナリオ（共変量があると、対照群が小さいデータを拒否する）。
# 不均衡パネルと同じく、(g,t)ごとに`DRDID::drdid_panel`を呼んで参照値を作る。
PER_CELL_REFERENCE = ("dr_small_n",)


def reference_data_type(name: str) -> str:
    """参照値の作り方（`run_did.R`に渡すデータの形）。"""
    return "unbalanced" if name in PER_CELL_REFERENCE else data_type(name)


def option_key(
    control_group: str, anticipation: int, relative_time: str
) -> str:
    """フィクスチャの、`cov_type`以外のオプションのキー。"""
    return f"{control_group}/a{anticipation}/{relative_time}"


def cases(name: str) -> list[dict[str, object]]:
    """データ`name`のケース。各ケースは`key`（`cov_type`以外のキー）と推定の指定。"""
    # 共変量のあるシナリオは、元のシナリオの指定の範囲を使う。
    base = DR_BASE_DESIGNS[name].base if name in DR_BASE_DESIGNS else name
    controls = (
        ("not_yet_treated",)
        if base in NOT_YET_TREATED_ONLY
        else CONTROL_GROUPS
    )
    anticipations: tuple[int, ...] = (0,)
    relative_times: tuple[str, ...] = ("periods",)
    if base in FULL_GRID_SCENARIOS:
        anticipations, relative_times = ANTICIPATIONS, RELATIVE_TIMES
        if base in LONG_ANTICIPATION_SCENARIOS:
            anticipations = (*ANTICIPATIONS, LONG_ANTICIPATION)
    elif name in DR_BASE_DESIGNS:
        if base not in NO_ANTICIPATION:
            anticipations = ANTICIPATIONS
    elif name in REAL_DATASETS:
        if name not in NO_ANTICIPATION:
            anticipations = ANTICIPATIONS
        if name in REAL_VALUES_RELATIVE_TIME:
            relative_times = RELATIVE_TIMES
    result = [
        {
            "key": option_key(control_group, anticipation, relative_time),
            "control_group": control_group,
            "anticipation": anticipation,
            "relative_time": relative_time,
            "cov_type": cov_type,
            "confidence_level": DEFAULT_CONFIDENCE_LEVEL,
        }
        for control_group, anticipation, relative_time, cov_type in product(
            controls, anticipations, relative_times, COV_TYPES
        )
    ]
    if name == CONFIDENCE_LEVEL_SCENARIO:
        result += [
            {
                "key": CONFIDENCE_LEVEL_KEY,
                "control_group": "never_treated",
                "anticipation": 0,
                "relative_time": "periods",
                "cov_type": cov_type,
                "confidence_level": CONFIDENCE_LEVEL,
            }
            for cov_type in COV_TYPES
        ]
    covariates = list(covariates_of(name))
    return [{**case, "covariates": covariates} for case in result]


# 共変量のあるDIDを、独立実装（`differences`・`diff-diff`）と照合するデータ。不均衡パネルは
# 推定の定義が異なり、打ち切りが起きるデータは打ち切りの扱いが異なるので除く。
DR_CROSSCHECK_SCENARIOS = tuple(
    name
    for name in (*DR_DESIGNS, *REAL_COVARIATES)
    if data_type(name) != "unbalanced"
    and not (name in DR_DESIGNS and DR_DESIGNS[name].kind == "trimming")
)


def dr_crosscheck_cases(name: str) -> list[dict[str, object]]:
    """[`DR_CROSSCHECK_SCENARIOS`]のデータ`name`のケース。ATT(g,t)は相対時点の数え方に
    依らないので`"periods"`だけで、分散は`robust`だけ。"""
    return [
        case
        for case in cases(name)
        if case["relative_time"] == "periods" and case["cov_type"] == "robust"
    ]
