"""多元固定効果の`FE`のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

from typing import NamedTuple

from benchmark.panel.multi_way_datasets import MULTI_WAY_SCENARIOS

# 固定効果の列（式の`| ...`）と、シナリオの効果の列の一覧。
EFFECT_COLUMNS = {
    scenario: [
        "entity",
        "time",
        "c",
        *(["d"] if scenario == "four_way" else []),
    ]
    for scenario in MULTI_WAY_SCENARIOS
}


class CovCase(NamedTuple):
    """フィクスチャの1ケース。`cluster`はクラスター列、`dk_bandwidth`は`dk`の明示バンド幅
    （`None`なら本実装の既定式）。"""

    key: str
    cov_type: str
    cluster: str | None = None
    dk_bandwidth: int | None = None


# `cluster_c`・`cluster_time`は効果の次元そのものの列でのクラスタリング、`cluster_region`は
# 効果の外にある列（個体の入れ子。`nested`では個体と`c`の両方が入れ子）でのクラスタリング。
COV_CASES = [
    CovCase("classical", "classical"),
    CovCase("hc1", "hc1"),
    CovCase("hc2", "hc2"),
    CovCase("hc3", "hc3"),
    CovCase("cluster", "cluster", "entity"),
    CovCase("cluster_c", "cluster", "c"),
    CovCase("cluster_time", "cluster", "time"),
    CovCase("cluster_region", "cluster", "region"),
    CovCase("dk", "dk"),
    CovCase("dk_bw1", "dk", dk_bandwidth=1),
]

# 水準が2つしかない列でのクラスタリングは、クラスター数が傾き係数の数以下になり
# 本実装が`ValidationError`にするため、`small`（`c`が2水準）では除く。
SKIPPED_CASES = {"small": {"cluster_c"}}


def cov_cases(scenario: str) -> list[CovCase]:
    """シナリオに対応するケース。"""
    skipped = SKIPPED_CASES.get(scenario, set())
    return [case for case in COV_CASES if case.key not in skipped]


# fixestのHC2/HC3は固定効果のダミー行列のCholesky分解を使うため、`c`が個体にネストして
# ダミーが線形従属になるシナリオでは失敗する（leading principal minor is not positive）。
# このシナリオのHC2/HC3だけは、列空間が同じ`entity + time`の式で求めた値を参照にする
# （`c`のダミーは個体のダミーの和なので、ダミー全体の列空間もハット行列も変わらない）。
NESTED_HC_FALLBACK_COV_TYPES = {"hc2", "hc3"}

# 本実装のcov_typeと`AbsorbingLS.fit`の`cov_type`の対応。
COV_TYPES = {"classical": "unadjusted", "hc1": "robust"}
