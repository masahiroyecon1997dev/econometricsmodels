"""Heckman の参照値フィクスチャのケース定義（生成スクリプトとテストが共有する）。

1ケースは「入力データ・列の役割・オプション」の組で、フィクスチャのツリーの位置
（`group`と`key`）を持つ。生成スクリプトは`case_data`のデータを R に渡し、テストは同じ
データを本実装に渡すので、両者の入力はずれない。

- `group`: 合成データのシナリオ名か、`no_intercept`・`confidence_level`・`mroz`
- `key`: `cov_type`か、クラスターの組み方を足した名前（`cluster_imbalanced`・`cluster_g3`）
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from benchmark.common import (
    MROZ_X,
    balanced_cluster_groups,
    imbalanced_cluster_groups,
    load_frozen_dataset,
    three_group_labels,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    HECKMAN_BASELINE_SCENARIO,
    HECKMAN_COV_TYPES,
    HECKMAN_NO_INTERCEPT_SCENARIO,
)
from benchmark.nonlinear.datasets import HECKMAN_SCENARIOS, heckman_columns


def _with_an_unselected_cluster(data: pl.DataFrame) -> list[str]:
    """選択された行が1つも無いクラスターを含む組み方（非選択の先頭40行と、残りの10群）。"""
    unselected = [i for i, s in enumerate(data["s"].to_list()) if s == 0][:40]
    alone = set(unselected)
    return [
        "none_selected" if i in alone else str(i % 10)
        for i in range(data.height)
    ]


# クラスターの列名と、ケースのキーごとのグループの組み方。`cluster_g3`はアウトカム式の
# 傾きが2個のときの最小のクラスター数。
CLUSTER_COLUMN = "cluster_group"
CLUSTER_GROUPS: dict[str, Callable[[pl.DataFrame], list]] = {
    "cluster": lambda data: balanced_cluster_groups(data.height),
    "cluster_imbalanced": lambda data: imbalanced_cluster_groups(data.height),
    "cluster_g3": lambda data: three_group_labels(data.height),
    "cluster_unselected": _with_an_unselected_cluster,
}

# mroz のクラスターは年齢（31群）。自然な群の列が無いため（`city`は2群で、傾きの数以下になる）。
MROZ_CLUSTER = "age"

# Wooldridge mroz（Example 17.5 の賃金と就業）。
MROZ_OUTCOME_X = ["educ", "exper", "expersq"]

_NON_CLUSTER_COV_TYPES = [c for c in HECKMAN_COV_TYPES if c != "cluster"]


@dataclass(frozen=True)
class HeckmanCase:
    """参照値の1ケース。"""

    group: str
    key: str
    dataset: str
    cov_type: str
    include_intercept: bool = True
    confidence_level: float = 0.95

    @property
    def is_real_data(self) -> bool:
        return self.dataset == "mroz"

    @property
    def y(self) -> str:
        return "lwage" if self.is_real_data else "y"

    @property
    def selected(self) -> str:
        return "inlf" if self.is_real_data else "s"

    @property
    def x(self) -> list[str]:
        if self.is_real_data:
            return list(MROZ_OUTCOME_X)
        return heckman_columns(self.dataset)[0]

    @property
    def x_select(self) -> list[str]:
        if self.is_real_data:
            return list(MROZ_X)
        return heckman_columns(self.dataset)[1]

    @property
    def cluster(self) -> str | None:
        if self.cov_type != "cluster":
            return None
        return MROZ_CLUSTER if self.is_real_data else CLUSTER_COLUMN


def case_data(case: HeckmanCase) -> pl.DataFrame:
    """ケースの入力データ。クラスターのケースはグループの列を持つ。"""
    if case.is_real_data:
        data = load_wooldridge("mroz")
    else:
        data, _ = load_frozen_dataset("heckman", case.dataset)
    if case.cluster != CLUSTER_COLUMN:
        return data
    groups = CLUSTER_GROUPS[case.key](data)
    return data.with_columns(pl.Series(CLUSTER_COLUMN, groups))


def _cases() -> list[HeckmanCase]:
    cases = [
        HeckmanCase(scenario, cov_type, scenario, cov_type)
        for scenario in HECKMAN_SCENARIOS
        for cov_type in _NON_CLUSTER_COV_TYPES
    ]
    baseline = HECKMAN_BASELINE_SCENARIO
    cases += [
        HeckmanCase(baseline, key, baseline, "cluster")
        for key in CLUSTER_GROUPS
    ]
    cases += [
        HeckmanCase(
            "no_intercept",
            cov_type,
            HECKMAN_NO_INTERCEPT_SCENARIO,
            cov_type,
            include_intercept=False,
        )
        for cov_type in HECKMAN_COV_TYPES
    ]
    cases += [
        HeckmanCase(
            "confidence_level",
            cov_type,
            baseline,
            cov_type,
            confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        )
        for cov_type in HECKMAN_COV_TYPES
    ]
    cases += [
        HeckmanCase("mroz", cov_type, "mroz", cov_type)
        for cov_type in HECKMAN_COV_TYPES
    ]
    return cases


# 独立な R の計算と照合する全ケース。
CROSSCHECK_CASES = _cases()

# `sampleSelection`と照合するケース（`classical`だけ。`confidence_level`は`sampleSelection`の
# 値に現れないので除く）。
REFERENCE_CASES = [
    c
    for c in CROSSCHECK_CASES
    if c.cov_type == "classical" and c.group != "confidence_level"
]

# `momentfit`と照合するケース（`hc0`とクラスター）。
MOMENTFIT_CASES = [
    c
    for c in CROSSCHECK_CASES
    if c.cov_type in ("hc0", "cluster") and c.group != "confidence_level"
]

# `ρ̂`が`[-1, 1]`の外に出るシナリオ。`sampleSelection`は丸めないので、アウトカム式の
# 分散と`sigma`・`rho`は本実装と比べられない。
TRUNCATED_SCENARIOS = ["truncated_positive", "truncated_negative"]
