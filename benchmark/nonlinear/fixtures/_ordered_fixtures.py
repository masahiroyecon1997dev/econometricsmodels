"""順序モデル（OrderedLogit・OrderedProbit）のフィクスチャの共通ビルダー。

両手法の違いは潜在誤差の分布（`link`）・凍結CSVの接頭辞（`ordered_<link>`）・`_meta`の
文面だけなので、生成ロジックをここに1つにまとめ、`generate_ordered_{logit,probit}*_fixtures.py`
（各4本）が`link`を渡して薄く呼び出す（Tobit の`_tobit_fixtures.py`と同じ形）。

- `build_statsmodels_fixtures`: 主リファレンス statsmodels `OrderedModel`（`method="newton"`）。
  閾値（`τ_1`と`log`増分）と共分散を直接の`τ`の尺度へデルタ法で変換する
  （`benchmark/nonlinear/references/ordered.py`）。`cov_type`は`classical`・`hc0`・`cluster`
  （statsmodels の`HC1`は補正の無い`HC0`と同じ値で、`opg`は無いので、`hc1`・`opg`は R が
  主リファレンス）。
- `build_polr_fixtures`: クロスチェック R `MASS::polr` + `sandwich`（`hc1`・`opg`は主リファレンス）。
  `polr`の設定（Hessianの差分幅・再fit・説明変数の中心化）と理由は
  `benchmark/nonlinear/references/run_polr_crosscheck.R`の冒頭。

ケース（両者で同じ木）:
- 合成データ: `NUMERIC_SCENARIOS`×`cov_type`。statsmodels の`baseline`の`classical`は学習データの
  カテゴリ別確率（`predict`）も持つ。R はカテゴリ別確率の先頭10行・列和・`new_data`（各説明変数の
  平均±1標準偏差）を持つ。`baseline`の派生として`cluster`（G=10）・`cluster_imbalanced`・
  `cluster_g4`（G=q+1、q=3）・`confidence_level`（0.90）。
- 実データ: `happiness`（全`cov_type`と`cluster`（`region`、G=9））と`beauty`（`cluster`以外）。
- `scale_variance`は列の尺度を戻したデータで推定して元の尺度へ変換する（`ORDERED_X_SCALES`）。
- `bfgs`/`lbfgs`は同じシナリオの`newton`の葉と比べるので、solver 別の葉は持たない。
"""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import statsmodels

from benchmark.common import (
    BEAUTY_X,
    HAPPINESS_CLUSTER,
    HAPPINESS_X,
    balanced_cluster_groups,
    group_by_dataset_source,
    imbalanced_cluster_groups,
    load_frozen_dataset,
)
from benchmark.common.dgp_constants import (
    SCALE_VARIANCE_X1_SCALE,
    SCALE_VARIANCE_X2_SCALE,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.common.load_wooldridge import load_happiness_ordered
from benchmark.nonlinear.constants import (
    BOUNDARY_COV_TYPES,
    CONFIDENCE_LEVEL_NON_DEFAULT,
    NON_CLUSTER_COV_TYPES,
    ORDERED_STATSMODELS_COV_TYPES,
)
from benchmark.nonlinear.datasets import ORDERED_BOUNDARY_SCENARIOS
from benchmark.nonlinear.references.ordered import (
    polr_reference_settings,
    polr_reference_versions,
    run_polr_r,
    run_statsmodels_ordered,
)

LINKS = ("logit", "probit")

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

# 観測数が総パラメータ数に等しく、`BOUNDARY_COV_TYPES`だけで比べるシナリオ
# （`ORDERED_BOUNDARY_SCENARIOS`。`NUMERIC_SCENARIOS`の全`cov_type`の対象外）。
BOUNDARY_SCENARIOS = list(ORDERED_BOUNDARY_SCENARIOS)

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

_STATSMODELS_NOTE = (
    "statsmodelsの閾値（τ_1とlog(τ_j-τ_{j-1})）を累積和で直接のτに戻し、共分散は"
    "ヤコビアンJでJVJ'に変換した。閾値のz・p値・信頼区間は変換後のSEから作った"
    "（正規分布）。newtonの収束判定はtol=1e-14。statsmodelsのHessian・スコアは"
    "数値微分なので、SE・cov_paramsには数値微分の誤差が乗る。scale_varianceは"
    "x1を1e6、x2を1e-3で割って戻したデータで推定し、βと共分散をdiag(1/s)で"
    "元の尺度に戻した。pred_tableはstatsmodelsの表からAllの行・列を落とし、"
    "位置のラベルをyのコードに読み替えた。cov_typeはclassical・hc0・cluster"
    "（hc1・opgは{prefix}_crosscheck.jsonのRが主リファレンス）。"
    "boundary_df0（n=k+K-1、残差自由度0）はclassicalとhc0だけで比べた"
    "（hc1・cluster・opgはn>pを要する）。"
    "happinessのyはhappyを1=not too happy・2=pretty happy・3=very happyに直し、"
    "使う列の欠損行を除いた。beautyのyはlooks。"
)

_POLR_NOTE = (
    "polrのHessianはoptim(hessian=TRUE)がlog増分のパラメータでpolrの解析勾配を"
    "差分したもの（ndepsを1e-5に締めた）。説明変数は平均を引いてからpolrに渡し、"
    "共分散はvcov(polr)をそのまま使って、閾値にx̄'βを足す線形写像で元の尺度に戻した"
    "（平均の大きい列をそのまま渡すと、vcov.polrのginvが小さな特異値を落とすため）。"
    "polrの最適化はBFGS固定で、startに前回の推定値を渡す再fitを繰り返しても点推定は"
    "1e-7〜1e-6程度までしか締まらない（refit_count・refit_max_rel_changeに記録）。"
    "hc0・hc1はsandwich(bread.=n·classical, meat.=meat(adjust=FALSE/TRUE))、opgは"
    "vcovOPG（estfun.polrの解析スコア）、clusterはmeatCL(type='HC1', cadjust=TRUE)。"
    "z・p値・信頼区間は正規分布で作った。AIC・BICはpolrのlogLik（df=傾き+閾値）から。"
    "pred_tableはpredict(type='class')と実際のカテゴリのクロス集計。scale_varianceは"
    "x1を1e6、x2を1e-3で割って戻したデータで推定し、βと共分散をdiag(1/s)で"
    "元の尺度に戻した（new_xも元の尺度）。"
    "margeffはmarginaleffects（overallはavg_slopes、mean・medianはdatagridの"
    "FUN_numeric・FUN_integerを指定したslopes）にtype='probs'と名前を付けたvcov"
    "（polrの係数は閾値・傾きの順で、名前が無いとずれる）を渡し、効果の刻みは"
    "変数ごとに1e-4·sd(x)、デルタ法はnumderiv=fdcenter（eps=1e-4）。"
    "margeff_ererはerer::ocME（rev.dum=FALSE）の平均点の効果と解析的なデルタ法の"
    "SEで、classicalかつ説明変数が2つ以上のときだけ（他はnull）。"
    "scale_varianceの限界効果は効果・SE・信頼区間を1/s倍で元の尺度に戻した。"
    "boundary_df0（n=k+K-1、残差自由度0）はclassicalとhc0だけで比べた。"
)

# リンクごとに`_meta`の`note`の末尾へ足す文（logit は既存のフィクスチャの文面を保つため空）。
_POLR_NOTE_SUFFIX = {"logit": "", "probit": "polrはmethod='probit'。"}


def dataset_prefix(link: str) -> str:
    """凍結CSV・フィクスチャJSONの接頭辞（`ordered_logit`・`ordered_probit`）。"""
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}, got {link!r}")
    return f"ordered_{link}"


def load_scenario(link: str, scenario: str) -> tuple[pl.DataFrame, list[str]]:
    """凍結CSVを読み、`(df, x列)`を返す。"""
    df, _ = load_frozen_dataset(dataset_prefix(link), scenario)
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


def build_statsmodels_fixtures(link: str) -> dict:
    """主リファレンス（statsmodels）のフィクスチャの木（`cov_params`を含む）。"""
    prefix = dataset_prefix(link)
    fixtures: dict = {}
    for scenario in NUMERIC_SCENARIOS:
        df, x_cols = load_scenario(link, scenario)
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
                link=link,
            )
            for cov_type in ORDERED_STATSMODELS_COV_TYPES
        }

    for scenario in BOUNDARY_SCENARIOS:
        df, x_cols = load_scenario(link, scenario)
        fixtures[scenario] = {
            cov_type: run_statsmodels_ordered(df, x_cols, cov_type, link=link)
            for cov_type in BOUNDARY_COV_TYPES
        }

    df, x_cols = load_scenario(link, "baseline")
    clusters = baseline_cluster_groups(df.height)
    for name, groups in clusters.items():
        fixtures["baseline"][name] = run_statsmodels_ordered(
            df, x_cols, "cluster", groups=groups, link=link
        )
    fixtures["baseline"]["confidence_level"] = {
        cov_type: run_statsmodels_ordered(
            df,
            x_cols,
            cov_type,
            confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
            link=link,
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
            link=link,
        )
    )

    happiness = load_happiness_ordered()
    happiness_x = happiness.drop(HAPPINESS_CLUSTER)
    fixtures["happiness"] = {
        cov_type: run_statsmodels_ordered(
            happiness_x, HAPPINESS_X, cov_type, link=link
        )
        for cov_type in ORDERED_STATSMODELS_COV_TYPES
    }
    fixtures["happiness"]["cluster"] = run_statsmodels_ordered(
        happiness_x,
        HAPPINESS_X,
        "cluster",
        groups=happiness[HAPPINESS_CLUSTER].to_list(),
        link=link,
    )
    beauty = load_beauty()
    fixtures["beauty"] = {
        cov_type: run_statsmodels_ordered(
            beauty, BEAUTY_X, cov_type, link=link
        )
        for cov_type in ORDERED_STATSMODELS_COV_TYPES
    }

    fixtures["_meta"] = {
        "method": prefix,
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": (
            f"statsmodels OrderedModel (distr='{link}', method='newton')"
        ),
        "statsmodels_version": statsmodels.__version__,
        "note": _STATSMODELS_NOTE.replace("{prefix}", prefix),
    }
    return group_by_dataset_source(fixtures, WOOLDRIDGE_DATASETS)


def build_polr_fixtures(link: str) -> dict:
    """クロスチェック（R `polr` + `sandwich`）のフィクスチャの木（`cov_params`を含む）。"""
    fixtures: dict = {}
    for scenario in NUMERIC_SCENARIOS:
        df, _ = load_scenario(link, scenario)
        scales = ORDERED_X_SCALES.get(scenario)
        fixtures[scenario] = {
            cov_type: run_polr_r(df, cov_type, x_scales=scales, link=link)
            for cov_type in NON_CLUSTER_COV_TYPES
        }

    for scenario in BOUNDARY_SCENARIOS:
        df, _ = load_scenario(link, scenario)
        fixtures[scenario] = {
            cov_type: run_polr_r(df, cov_type, link=link)
            for cov_type in BOUNDARY_COV_TYPES
        }

    df, _ = load_scenario(link, "baseline")
    clusters = baseline_cluster_groups(df.height)
    for name, groups in clusters.items():
        fixtures["baseline"][name] = run_polr_r(
            df, "cluster", groups=groups, link=link
        )
    fixtures["baseline"]["confidence_level"] = {
        cov_type: run_polr_r(
            df,
            cov_type,
            confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
            link=link,
        )
        for cov_type in NON_CLUSTER_COV_TYPES
    }
    fixtures["baseline"]["confidence_level"]["cluster"] = run_polr_r(
        df,
        "cluster",
        groups=clusters["cluster"],
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        link=link,
    )

    happiness = load_happiness_ordered()
    happiness_x = happiness.drop(HAPPINESS_CLUSTER)
    fixtures["happiness"] = {
        cov_type: run_polr_r(happiness_x, cov_type, link=link)
        for cov_type in NON_CLUSTER_COV_TYPES
    }
    fixtures["happiness"]["cluster"] = run_polr_r(
        happiness_x,
        "cluster",
        groups=happiness[HAPPINESS_CLUSTER].to_list(),
        link=link,
    )
    beauty = load_beauty()
    fixtures["beauty"] = {
        cov_type: run_polr_r(beauty, cov_type, link=link)
        for cov_type in NON_CLUSTER_COV_TYPES
    }

    fixtures["_meta"] = {
        "method": dataset_prefix(link),
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": (
            "r-MASS-polr-sandwich (hc1, opg); r-marginaleffects (margeff)"
        ),
        "role": (
            "crosscheck (classical, hc0, cluster); primary (hc1, opg, "
            "margeff); crosscheck of margeff (margeff_erer)"
        ),
        **polr_reference_versions(),
        "polr_reference_settings": polr_reference_settings(),
        "note": _POLR_NOTE + _POLR_NOTE_SUFFIX[link],
    }
    return group_by_dataset_source(fixtures, WOOLDRIDGE_DATASETS)
