"""Heckman の参照値フィクスチャのケース定義（生成スクリプトとテストが共有する）。

1ケースは「入力データ・列の役割・オプション」の組で、フィクスチャのツリーの位置
（`group`と`key`）を持つ。生成スクリプトは`case_data`のデータを R に渡し、テストは同じ
データを本実装に渡すので、両者の入力はずれない。

- `group`: 合成データのシナリオ名か、`no_intercept`・`confidence_level`・`mroz`
- `key`: `cov_type`か、クラスターの組み方を足した名前（`cluster_imbalanced`・`cluster_g3`）

two-stepと最尤推定は参照値の計算が別なので、ケースの一覧も分ける（`MLE_`で始まる名前が最尤推定）。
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
    MLE_COV_TYPES,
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


@dataclass(frozen=True)
class HeckmanCase:
    """参照値の1ケース。"""

    group: str
    key: str
    dataset: str
    cov_type: str
    include_intercept: bool = True
    confidence_level: float = 0.95
    estimator: str = "two_step"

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


def _cases(
    estimator: str, all_cov_types: list[str], scenarios: list[str]
) -> list[HeckmanCase]:
    def case(group: str, key: str, dataset: str, cov_type: str, **options):
        return HeckmanCase(
            group, key, dataset, cov_type, estimator=estimator, **options
        )

    cases = [
        case(scenario, cov_type, scenario, cov_type)
        for scenario in scenarios
        for cov_type in all_cov_types
        if cov_type != "cluster"
    ]
    baseline = HECKMAN_BASELINE_SCENARIO
    cases += [
        case(baseline, key, baseline, "cluster") for key in CLUSTER_GROUPS
    ]
    cases += [
        case(
            "no_intercept",
            cov_type,
            HECKMAN_NO_INTERCEPT_SCENARIO,
            cov_type,
            include_intercept=False,
        )
        for cov_type in all_cov_types
    ]
    cases += [
        case(
            "confidence_level",
            cov_type,
            baseline,
            cov_type,
            confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        )
        for cov_type in all_cov_types
    ]
    cases += [
        case("mroz", cov_type, "mroz", cov_type) for cov_type in all_cov_types
    ]
    return cases


# 独立な R の計算と照合する全ケース。
CROSSCHECK_CASES = _cases("two_step", HECKMAN_COV_TYPES, HECKMAN_SCENARIOS)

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

# 最尤推定の照合から除くシナリオ。`truncated_negative`・`boundary_df1`は`ρ̂`が`±1`に向かう
# （境界解のエラーになる）。`truncated_positive`は尤度が多峰で、本実装はtwo-stepの初期値から
# 内点の局所解に達するが、参照実装（`sampleSelection`と独立な計算）は境界へ向かうため、比べる
# 相手が無い。
MLE_EXCLUDED_SCENARIOS = [
    "truncated_positive",
    "truncated_negative",
    "boundary_df1",
]

# 最尤推定を独立な R の計算と照合する全ケース。
MLE_CROSSCHECK_CASES = _cases(
    "mle",
    MLE_COV_TYPES,
    [s for s in HECKMAN_SCENARIOS if s not in MLE_EXCLUDED_SCENARIOS],
)

# 最尤推定を`sampleSelection`と照合するケース（`confidence_level`は`sampleSelection`の値に
# 現れないので除く）。
MLE_REFERENCE_CASES = [
    c for c in MLE_CROSSCHECK_CASES if c.group != "confidence_level"
]

# `ρ̂`が`[-1, 1]`の外に出るシナリオ。`sampleSelection`は丸めないので、アウトカム式の
# 分散と`sigma`・`rho`は本実装と比べられない。
TRUNCATED_SCENARIOS = ["truncated_positive", "truncated_negative"]
