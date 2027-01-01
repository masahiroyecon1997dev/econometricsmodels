"""DIDの参照値のケース（生成側とテスト側で共有する）。

1つのケースは`(対照群, 予期の期数, 相対時点の数え方, cov_type)`。フィクスチャの葉は
`[synthetic|wooldridge][データ名][option_key][cov_type]`に置く。

データの形ごとの代表（`FULL_GRID_SCENARIOS`）は全ての組み合わせを、ほかのシナリオは
対照群×`cov_type`を調べる。
"""

from __future__ import annotations

from itertools import product

from benchmark.causal.datasets import (
    PANEL_DESIGNS,
    RCS_DESIGNS,
    REAL_DATASETS,
    UNBALANCED_DESIGNS,
)

CONTROL_GROUPS = ("never_treated", "not_yet_treated")
ANTICIPATIONS = (0, 1)
# 2期の予期も調べるシナリオ（バランス・不均衡・反復クロスセクションの代表。どの群にも
# 基準期がある）。
LONG_ANTICIPATION_SCENARIOS = ("baseline", "unbalanced", "rcs_baseline")
LONG_ANTICIPATION = 2
RELATIVE_TIMES = ("periods", "values")
COV_TYPES = ("robust", "cluster")

SCENARIOS = (*PANEL_DESIGNS, *UNBALANCED_DESIGNS, *RCS_DESIGNS)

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
    if name in PANEL_DESIGNS:
        return "panel"
    if name in UNBALANCED_DESIGNS:
        return "unbalanced"
    if name in RCS_DESIGNS:
        return "rcs"
    return REAL_DATASETS[name][1]


def option_key(
    control_group: str, anticipation: int, relative_time: str
) -> str:
    """フィクスチャの、`cov_type`以外のオプションのキー。"""
    return f"{control_group}/a{anticipation}/{relative_time}"


def cases(name: str) -> list[dict[str, object]]:
    """データ`name`のケース。各ケースは`key`（`cov_type`以外のキー）と推定の指定。"""
    controls = (
        ("not_yet_treated",)
        if name in NOT_YET_TREATED_ONLY
        else CONTROL_GROUPS
    )
    anticipations: tuple[int, ...] = (0,)
    relative_times: tuple[str, ...] = ("periods",)
    if name in FULL_GRID_SCENARIOS:
        anticipations, relative_times = ANTICIPATIONS, RELATIVE_TIMES
        if name in LONG_ANTICIPATION_SCENARIOS:
            anticipations = (*ANTICIPATIONS, LONG_ANTICIPATION)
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
    return result
