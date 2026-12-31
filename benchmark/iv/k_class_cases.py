"""LIML・Fuller・k-class（`estimator="liml"`・`"kclass"`）のケース定義。

フィクスチャの生成スクリプト（linearmodels主・ivreg2rクロスチェック）とテストが、同じ
データ・列・推定量の設定を参照する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl

from benchmark.common import (
    balanced_cluster_groups,
    imbalanced_cluster_groups,
    load_frozen_dataset,
    two_group_labels,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_REGION_COLUMN,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CLUSTER_ILL_CONDITIONED_SCENARIOS,
    CONFIDENCE_LEVEL_NON_DEFAULT,
    LINEARMODELS_COV_TYPES,
)
from benchmark.iv.datasets import (
    MULTI_ENDOG_SCENARIOS,
    NO_INTERCEPT_SCENARIOS,
    NUMERIC_SCENARIOS,
    THREE_ENDOG_INSTRUMENTS,
    THREE_ENDOG_X_ENDOG,
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
    with_card_region,
)

# 推定量の設定（`IVOptions`のキーワード引数）。`kclass`の`kappa`は、2SLS（1）ともOLS（0）とも
# 違う値で、どのシナリオでも`X'(I − κM_Z)X`が正定値になる値にする。
K_CLASS_ESTIMATORS: dict[str, dict] = {
    "liml": {"estimator": "liml"},
    "fuller1": {"estimator": "liml", "fuller_alpha": 1.0},
    "fuller4": {"estimator": "liml", "fuller_alpha": 4.0},
    "kclass": {"estimator": "kclass", "kappa": 0.5},
}

# クラスター列の名前（合成データに付ける疑似グループ）。
CLUSTER_COLUMN = "cluster_group"
# 重みの列名。値は行番号だけで決まる（`load_case_frame`）。
WEIGHT_COLUMN = "w"
# HACの時系列順の列名（行番号）。
TIME_COLUMN = "t"


@dataclass(frozen=True)
class KClassCase:
    """1つのデータと列の組。`cov_types`ごと・推定量ごとに値を持つ。"""

    dataset: str
    x_exog: list[str]
    x_endog: list[str]
    instruments: list[str]
    cov_types: list[str]
    y: str = "y"
    source: str = "synthetic"
    include_intercept: bool = True
    # `"balanced"`・`"imbalanced"`・`"g2"`・`"region"`（クラスターを使うケースだけ）。
    groups: str | None = None
    weighted: bool = False
    confidence_level: float = 0.95
    # このケースで値を持つ推定量の設定名（`K_CLASS_ESTIMATORS`のキー）。
    estimators: tuple[str, ...] = tuple(K_CLASS_ESTIMATORS)

    @property
    def cluster(self) -> str | None:
        if self.groups is None:
            return None
        return (
            CARD_REGION_COLUMN if self.groups == "region" else CLUSTER_COLUMN
        )


def _synthetic(scenario: str, **kwargs) -> KClassCase:
    return KClassCase(
        dataset=scenario,
        x_exog=scenario_x_exog(scenario),
        x_endog=["endog1"],
        instruments=scenario_instruments(scenario),
        **kwargs,
    )


def _multi_endog(scenario: str, **kwargs) -> KClassCase:
    return KClassCase(
        dataset=f"{scenario}_multi_endog",
        x_exog=["x1"],
        x_endog=["endog1", "endog2"],
        instruments=multi_endog_instruments(scenario),
        **kwargs,
    )


def _card(**kwargs) -> KClassCase:
    return KClassCase(
        dataset="card",
        x_exog=CARD_X_EXOG,
        x_endog=CARD_X_ENDOG,
        instruments=CARD_INSTRUMENTS,
        y=CARD_Y,
        source="wooldridge",
        **kwargs,
    )


def _cases() -> dict[str, KClassCase]:
    cov = LINEARMODELS_COV_TYPES
    cluster = ["cluster"]
    cases = {s: _synthetic(s, cov_types=cov) for s in NUMERIC_SCENARIOS}
    cases.update(
        {
            f"multi_endog_{s}": _multi_endog(s, cov_types=cov)
            for s in MULTI_ENDOG_SCENARIOS
        }
    )
    cases["three_endog"] = KClassCase(
        dataset="baseline_three_endog",
        x_exog=["x1"],
        x_endog=THREE_ENDOG_X_ENDOG,
        instruments=THREE_ENDOG_INSTRUMENTS,
        cov_types=cov,
    )
    cases["card"] = _card(cov_types=cov)
    # 自由度1の境界。linearmodelsの`IVLIML`は、丁度識別でも`κ_LIML`の計算に観測数を
    # 1つ多く要るので、κを指定する推定だけを持つ（LIMLが2SLSに一致することは
    # `tests/iv/test_iv_k_class.py`が確認する）。
    cases["df1"] = KClassCase(
        estimators=("kclass",),
        dataset="baseline_df1",
        x_exog=[],
        x_endog=["endog1"],
        instruments=["z1"],
        cov_types=cov,
    )
    for name, spec in NO_INTERCEPT_SCENARIOS.items():
        cases[f"no_intercept_{name}"] = KClassCase(
            dataset=spec["dataset"],
            x_exog=spec["x_exog"],
            x_endog=spec["x_endog"],
            instruments=spec["instruments"],
            cov_types=cov,
            include_intercept=False,
        )
    # クラスター。
    cases["cluster"] = _synthetic(
        "baseline", cov_types=cluster, groups="balanced"
    )
    cases["cluster_imbalanced"] = _synthetic(
        "baseline", cov_types=cluster, groups="imbalanced"
    )
    cases["cluster_g2"] = KClassCase(
        dataset="baseline_g2",
        x_exog=[],
        x_endog=["endog1"],
        instruments=["z1"],
        cov_types=cluster,
        groups="g2",
    )
    cases["cluster_multi_endog"] = _multi_endog(
        "baseline", cov_types=cluster, groups="balanced"
    )
    for scenario in CLUSTER_ILL_CONDITIONED_SCENARIOS:
        cases[f"cluster_{scenario}"] = _synthetic(
            scenario, cov_types=cluster, groups="balanced"
        )
    cases["cluster_card"] = _card(cov_types=cluster, groups="region")
    cases["cluster_no_intercept"] = _synthetic(
        "baseline",
        cov_types=cluster,
        groups="balanced",
        include_intercept=False,
    )
    # 重み・信頼水準。
    cases["weighted"] = _synthetic(
        "heteroskedastic", cov_types=cov, weighted=True
    )
    cases["weighted_cluster"] = _multi_endog(
        "baseline", cov_types=cluster, groups="balanced", weighted=True
    )
    cases["confidence_level"] = _synthetic(
        "baseline",
        cov_types=cov,
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )
    # クラスターの臨界値は自由度がG-1なので、別に持つ。
    cases["confidence_level_cluster"] = _synthetic(
        "baseline",
        cov_types=cluster,
        groups="balanced",
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )
    return cases


K_CLASS_CASES: dict[str, KClassCase] = _cases()


def load_case_frame(case: KClassCase) -> pl.DataFrame:
    """ケースのデータ。時系列順の列`t`と、必要ならクラスター列・重みの列を足して返す。"""
    if case.source == "wooldridge":
        df = with_card_region(load_wooldridge(case.dataset))
    else:
        df, _ = load_frozen_dataset("iv", case.dataset)
    n = df.height
    df = df.with_columns(pl.Series(TIME_COLUMN, range(n)))
    groups = {
        "balanced": balanced_cluster_groups,
        "imbalanced": imbalanced_cluster_groups,
        "g2": two_group_labels,
    }.get(case.groups or "")
    if groups is not None:
        df = df.with_columns(pl.Series(CLUSTER_COLUMN, groups(n)))
    if case.weighted:
        weights = [math.exp(math.sin(float(i))) for i in range(n)]
        df = df.with_columns(pl.Series(WEIGHT_COLUMN, weights))
    return df
