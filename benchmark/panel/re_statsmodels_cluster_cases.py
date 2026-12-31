"""REのクラスター共分散のstatsmodels照合のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

import polars as pl

from benchmark.common import DATA_DIR
from benchmark.panel.cluster_cases import (
    CLUSTER_IMBALANCED_CSV,
    cluster_imbalanced_groups,
)
from benchmark.panel.fe_cases import NUMERIC_SCENARIOS

# many_regressorsはREのclusterが構造的に特異でValidationErrorになる。
EXCLUDED_SCENARIOS = ["many_regressors"]

SCENARIOS = [s for s in NUMERIC_SCENARIOS if s not in EXCLUDED_SCENARIOS]


def shuffled_cluster_imbalanced_frame() -> pl.DataFrame:
    """`cluster_imbalanced`と同じデータの行順を固定seedでシャッフルし、
    `cluster_group`列（行位置に対するサイズ[2,3,5,10,30,50]のタイル）を付けたもの。

    元データの行順がentity・時点でソート済みでないとき、`source_row`による
    クラスター列の対応づけが効くことを確認するために使う（ソート済みでは
    恒等写像でも順序入れ替えでも同じ結果になり、取り違えを検出できない）。
    """
    df = pl.read_csv(DATA_DIR / CLUSTER_IMBALANCED_CSV)
    df = df.sample(fraction=1.0, shuffle=True, seed=7)
    return df.with_columns(
        pl.Series("cluster_group", cluster_imbalanced_groups())
    )
