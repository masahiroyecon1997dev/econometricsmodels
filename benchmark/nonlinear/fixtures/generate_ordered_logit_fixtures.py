"""OrderedLogit の主リファレンス（statsmodels `OrderedModel`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/ordered_logit.json`（統計量）を書く。係数の分散共分散行列は
同じ`build_fixtures()`から`generate_ordered_logit_cov_fixtures.py`が
`ordered_logit_cov.json`に書く。

statsmodels は `method="newton"`（既定の`nm`は使わない）で、閾値（`τ_1`と`log`増分）と
共分散を直接の`τ`の尺度へデルタ法で変換する（`benchmark/nonlinear/references/ordered.py`）。
`cov_type`は`classical`・`hc0`・`cluster`（statsmodels の`HC1`は補正の無い`HC0`と同じ値で、
`opg`は無いので、`hc1`・`opg`は R の`ordered_logit_crosscheck.json`が主リファレンス）。

ケース:
- 合成データ: `NUMERIC_SCENARIOS`×`ORDERED_STATSMODELS_COV_TYPES`。`baseline`の`classical`は学習データの
  カテゴリ別確率（`predict`）も持つ。`baseline`の派生として`cluster`（G=10）・
  `cluster_imbalanced`・`cluster_g4`（G=q+1、q=3）・`confidence_level`（0.90）。
- 実データ: `happiness`（`classical`・`hc0`・`cluster`（`region`、G=9））と`beauty`
  （`classical`・`hc0`）。
- `scale_variance`は列の尺度を戻したデータで推定して元の尺度へ変換する（`ORDERED_X_SCALES`）。
- `bfgs`/`lbfgs`は同じシナリオの`newton`の葉と比べるので、solver 別の葉は持たない。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import statsmodels

from benchmark.common import (
    BEAUTY_X,
    BENCHMARKS_DIR,
    HAPPINESS_CLUSTER,
    HAPPINESS_X,
    balanced_cluster_groups,
    group_by_dataset_source,
    imbalanced_cluster_groups,
    load_frozen_dataset,
    run_fixture_cli,
)
from benchmark.common.cov_fixtures import strip_cov_params
from benchmark.common.dgp_constants import (
    SCALE_VARIANCE_X1_SCALE,
    SCALE_VARIANCE_X2_SCALE,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.common.load_wooldridge import load_happiness_ordered
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    ORDERED_STATSMODELS_COV_TYPES,
)
from benchmark.nonlinear.references.ordered import run_statsmodels_ordered

DATASET_PREFIX = "ordered_logit"

# 参照と照合する合成データのシナリオ（`ORDERED_SCENARIOS`から、有限のMLEが存在しない・
# 設計行列が特異な`ORDERED_ERROR_PATH_SCENARIOS`を除いたもの）。
NUMERIC_SCENARIOS = [
    "baseline",
    "small_n",
    "moderate_multicollinearity",
    "high_condition_number",
    "near_separation",
    "scale_variance",
    "many_regressors",
    "outlier_regressor",
    "k_min",
    "k_max",
    "sparse_category",
    "boundary_df1",
    "large_means",
    "heteroskedastic",
]

# 参照実装を尺度を戻したデータで回すシナリオと、凍結CSVの列に掛かっている倍率
# （`benchmark/nonlinear/references/ordered.py`のモジュール docstring 参照）。
ORDERED_X_SCALES = {
    "scale_variance": {
        "x1": SCALE_VARIANCE_X1_SCALE,
        "x2": SCALE_VARIANCE_X2_SCALE,
    },
}

WOOLDRIDGE_DATASETS = ["happiness", "beauty"]

# baseline の均等クラスターの数（Logit/Probit と同じ）と、境界の G=q+1。
BALANCED_CLUSTERS = 10
BOUNDARY_CLUSTERS = 4


def load_scenario(scenario: str) -> tuple[pl.DataFrame, list[str]]:
    """凍結CSVを読み、`(df, x列)`を返す。"""
    df, _ = load_frozen_dataset(DATASET_PREFIX, scenario)
    return df, [c for c in df.columns if c != "y"]


def baseline_cluster_groups(n: int) -> dict[str, list]:
    """baseline のクラスターの派生（葉の名前 → クラスターの値）。"""
    return {
        "cluster": balanced_cluster_groups(n, BALANCED_CLUSTERS),
        "cluster_imbalanced": imbalanced_cluster_groups(n),
        "cluster_g4": balanced_cluster_groups(n, BOUNDARY_CLUSTERS),
    }


def load_beauty() -> pl.DataFrame:
    """Wooldridge `beauty`を`y`（= `looks`）と`BEAUTY_X`だけの形にする。"""
    return load_wooldridge("beauty").select(
        pl.col("looks").alias("y"), *BEAUTY_X
    )


def build_fixtures() -> dict:
    fixtures: dict = {}
    for scenario in NUMERIC_SCENARIOS:
        df, x_cols = load_scenario(scenario)
        scales = ORDERED_X_SCALES.get(scenario)
        fixtures[scenario] = {
            cov_type: run_statsmodels_ordered(
                df,
                x_cols,
                cov_type,
                x_scales=scales,
                with_predict=(
                    scenario == "baseline" and cov_type == "classical"
                ),
            )
            for cov_type in ORDERED_STATSMODELS_COV_TYPES
        }

    df, x_cols = load_scenario("baseline")
    clusters = baseline_cluster_groups(df.height)
    for name, groups in clusters.items():
        fixtures["baseline"][name] = run_statsmodels_ordered(
            df, x_cols, "cluster", groups=groups
        )
    fixtures["baseline"]["confidence_level"] = {
        cov_type: run_statsmodels_ordered(
            df,
            x_cols,
            cov_type,
            confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        )
        for cov_type in ORDERED_STATSMODELS_COV_TYPES
    }
    fixtures["baseline"]["confidence_level"]["cluster"] = (
        run_statsmodels_ordered(
            df,
            x_cols,
            "cluster",
            groups=clusters["cluster"],
            confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        )
    )

    happiness = load_happiness_ordered()
    happiness_x = happiness.drop(HAPPINESS_CLUSTER)
    fixtures["happiness"] = {
        cov_type: run_statsmodels_ordered(happiness_x, HAPPINESS_X, cov_type)
        for cov_type in ORDERED_STATSMODELS_COV_TYPES
    }
    fixtures["happiness"]["cluster"] = run_statsmodels_ordered(
        happiness_x,
        HAPPINESS_X,
        "cluster",
        groups=happiness[HAPPINESS_CLUSTER].to_list(),
    )
    beauty = load_beauty()
    fixtures["beauty"] = {
        cov_type: run_statsmodels_ordered(beauty, BEAUTY_X, cov_type)
        for cov_type in ORDERED_STATSMODELS_COV_TYPES
    }

    fixtures["_meta"] = {
        "method": "ordered_logit",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "statsmodels OrderedModel (distr='logit', method='newton')",
        "statsmodels_version": statsmodels.__version__,
        "note": (
            "statsmodelsの閾値（τ_1とlog(τ_j-τ_{j-1})）を累積和で直接のτに戻し、共分散は"
            "ヤコビアンJでJVJ'に変換した。閾値のz・p値・信頼区間は変換後のSEから作った"
            "（正規分布）。newtonの収束判定はtol=1e-14。statsmodelsのHessian・スコアは"
            "数値微分なので、SE・cov_paramsには数値微分の誤差が乗る。scale_varianceは"
            "x1を1e6、x2を1e-3で割って戻したデータで推定し、βと共分散をdiag(1/s)で"
            "元の尺度に戻した。pred_tableはstatsmodelsの表からAllの行・列を落とし、"
            "位置のラベルをyのコードに読み替えた。cov_typeはclassical・hc0・cluster"
            "（hc1・opgはordered_logit_crosscheck.jsonのRが主リファレンス）。"
            "happinessのyはhappyを1=not too happy・2=pretty happy・3=very happyに直し、"
            "使う列の欠損行を除いた。beautyのyはlooks。"
        ),
    }
    return group_by_dataset_source(fixtures, WOOLDRIDGE_DATASETS)


if __name__ == "__main__":
    run_fixture_cli(
        lambda: strip_cov_params(build_fixtures()),
        BENCHMARKS_DIR / "ordered_logit.json",
        description=__doc__,
    )
