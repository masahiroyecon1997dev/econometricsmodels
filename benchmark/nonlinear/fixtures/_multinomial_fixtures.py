"""MultinomialLogitの2つのフィクスチャ生成スクリプトが共有する、ケースの組み立て。

主リファレンス（statsmodels `MNLogit`、`generate_multinomial_logit_fixtures.py`）と
クロスチェック（R `nnet::multinom`、`generate_multinomial_logit_crosscheck_fixtures.py`）は
同じケースを持ち、違うのは参照実装の呼び出しと`cov_type`の集合だけ。
"""

from __future__ import annotations

from collections.abc import Callable

import polars as pl

from benchmark.common import (
    ALCOHOL_CLUSTER,
    balanced_cluster_groups,
    imbalanced_cluster_groups,
    load_frozen_dataset,
)
from benchmark.common.load_wooldridge import load_alcohol_status
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    MULTINOMIAL_BASE_CATEGORY,
    MULTINOMIAL_BOUNDARY_CLUSTERS,
    MULTINOMIAL_CLUSTERS,
)
from benchmark.nonlinear.datasets import (
    MULTINOMIAL_NUMERIC_SCENARIOS,
    MULTINOMIAL_X_SCALES,
)

PREFIX = "multinomial_logit"


def load_scenario(scenario: str) -> tuple[pl.DataFrame, list[str]]:
    """凍結CSVを読み、`(df, x列)`を返す。"""
    df, _ = load_frozen_dataset(PREFIX, scenario)
    return df, [c for c in df.columns if c != "y"]


def baseline_cluster_groups(n: int) -> dict[str, list]:
    """baselineのクラスターの派生（葉の名前 → クラスターの値）。"""
    return {
        "cluster": balanced_cluster_groups(n, MULTINOMIAL_CLUSTERS),
        "cluster_imbalanced": imbalanced_cluster_groups(n),
        "cluster_g10": balanced_cluster_groups(
            n, MULTINOMIAL_BOUNDARY_CLUSTERS
        ),
    }


def build_tree(run: Callable[..., dict], cov_types: list[str]) -> dict:
    """ケースの木を作る。

    Args:
        run: `run(df, x_cols, cov_type, **options)`で1ケースの結果を返す参照実装の呼び出し。
            `options`は`groups`・`confidence_level`・`base_category`・`include_intercept`・
            `x_scales`・`with_predict`のうち、そのケースで指定するもの。
        cov_types: `cluster`以外の`cov_type`。
    """
    fixtures: dict = {}
    for scenario in MULTINOMIAL_NUMERIC_SCENARIOS:
        df, x_cols = load_scenario(scenario)
        scales = MULTINOMIAL_X_SCALES.get(scenario)
        fixtures[scenario] = {
            cov_type: run(
                df,
                x_cols,
                cov_type,
                x_scales=scales,
                with_predict=(
                    scenario == "baseline" and cov_type == "classical"
                ),
            )
            for cov_type in cov_types
        }

    df, x_cols = load_scenario("baseline")
    clusters = baseline_cluster_groups(df.height)
    baseline = fixtures["baseline"]
    for name, groups in clusters.items():
        baseline[name] = run(df, x_cols, "cluster", groups=groups)
    # オプションの派生は、全`cov_type`と均等なクラスターで確かめる。
    for name, options in (
        (
            "confidence_level",
            {"confidence_level": CONFIDENCE_LEVEL_NON_DEFAULT},
        ),
        ("no_intercept", {"include_intercept": False}),
        ("base_category", {"base_category": MULTINOMIAL_BASE_CATEGORY}),
    ):
        baseline[name] = {
            cov_type: run(df, x_cols, cov_type, **options)
            for cov_type in cov_types
        }
        baseline[name]["cluster"] = run(
            df, x_cols, "cluster", groups=clusters["cluster"], **options
        )

    alcohol = load_alcohol_status()
    alcohol_x = [c for c in alcohol.columns if c != "y"]
    fixtures["alcohol"] = {
        cov_type: run(alcohol, alcohol_x, cov_type) for cov_type in cov_types
    }
    fixtures["alcohol"]["cluster"] = run(
        alcohol,
        alcohol_x,
        "cluster",
        groups=alcohol[ALCOHOL_CLUSTER].to_list(),
    )
    return fixtures
