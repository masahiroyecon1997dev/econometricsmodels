"""FE（`FE`）のフィクスチャのケース定義（シナリオ・`cov_type`・データの加工）。

主リファレンス（`REFERENCE_*`）、fixestのクロスチェック（`CROSSCHECK_*`）、plmの
クロスチェック（`PLM_*`）の生成スクリプトと、テストが同じ定義を使う。
"""

from __future__ import annotations

from typing import NamedTuple

import polars as pl

from benchmark.common import DATA_DIR, imbalanced_cluster_groups
from benchmark.panel.cluster_cases import CLUSTER_IMBALANCED_CSV

# classical/hc1のみlinearmodelsと比較する。hc2/hc3はlinearmodels.PanelOLSが
# 提供しないため対象外（fixestクロスチェック側のみで検証する単一参照実装の例外、
# `linearmodels_ref.py`モジュールdoc参照）。cluster/dkは本実装の小標本補正が
# fixest・Stata型（`G/(G-1)·(n-1)/(n-K)`、t分布の自由度`G-1`/`T-1`）に変わり
# linearmodelsの`n/(n-extra_df-k)`とは一致しなくなったため、linearmodelsでは
# なくfixestのみで検証する（`generate_fe_crosscheck_fixtures.py`、
# `docs/spec/fe-spec.md`4章）。
REFERENCE_COV_TYPES = ["classical", "hc1"]

# singleton_entity/singleton_time/zero_variance_regressorはここに含まない（いずれも
# ValidationErrorの発生確認のみ、testing-policy.md「テストの3系統」参照。テストコード側で対応）。
# unbalanced_two_way（先頭1行だけ欠ける）は数値比較ではなく、2-wayで推定できる成功パスの確認用。

# 組合せが欠ける不均衡パネル。1-wayも2-way（交互射影）も数値比較する。RE（2-wayは不均衡を拒否する）と
# plm（2-wayに非対応）の数値比較の対象でもある。
UNBALANCED_SCENARIOS = ["unbalanced"]

# 不均衡パネルのうちFE（linearmodels・fixest）だけで数値比較するシナリオ。疎なパネルと、個体と時点の
# つながりが2つの連結成分に分かれるパネル（`benchmark/panel/datasets.py`参照）。
UNBALANCED_FE_ONLY_SCENARIOS = ["unbalanced_sparse", "unbalanced_disconnected"]

# バランスパネル。1-way/2-way両方で数値比較する。
TWO_WAY_SCENARIOS = [
    "baseline",
    "small_panel",
    "heteroskedastic",
    "autocorrelated",
    "cross_sectionally_correlated",
    "moderate_multicollinearity",
    "high_condition_number",
    "scale_variance_mild",
    "many_regressors",
    "outlier_regressor",
    "high_variance",
]

NUMERIC_SCENARIOS = UNBALANCED_SCENARIOS + TWO_WAY_SCENARIOS

# FEの数値比較（linearmodels・fixest）の対象。全て1-way・2-wayの両方で比べる。
FE_SCENARIOS = NUMERIC_SCENARIOS + UNBALANCED_FE_ONLY_SCENARIOS

# 実データ（Wooldridge wagepan）。
WAGEPAN_REFERENCE_COV_TYPES = ["classical", "hc1"]

# hc2/hc3はfixestのクロスチェックでのみ検証する（`fe.json`の`REFERENCE_COV_TYPES`は
# classical/hc1のみ）。cluster/dkも同じ（`generate_fe_crosscheck_fixtures.py`の
# モジュールdoc「cluster/dkはfixestが唯一の参照実装」）。
CROSSCHECK_COV_TYPES = ["classical", "hc1", "hc2", "hc3", "cluster", "dk"]

# many_regressors（k=20、T=6）はk>T-1のためdkの同時検定が構造的に特異
# （本実装は`ValidationError`、`generate_fe_crosscheck_fixtures.py`のモジュールdoc参照）。
SCENARIO_COV_TYPES: dict[str, list[str]] = {
    "many_regressors": [c for c in CROSSCHECK_COV_TYPES if c != "dk"],
}

# wagepan（T=8）はdkも対象にする。`WAGEPAN_X`は3変数（`T-1=7 > q=3`）で
# dkの同時検定が成立し、時点列は`year`（fixestの`DK(lag) ~ year`）。
# `fe.json`（linearmodels）はdkを持たない。
WAGEPAN_CROSSCHECK_COV_TYPES = [
    "classical",
    "hc1",
    "hc2",
    "hc3",
    "cluster",
    "dk",
]

# dkのバンド幅を既定値以外で明示指定して検証するシナリオとバンド幅。既定式
# `floor(4*(T/100)^(2/9))`はT=6でもT=25でも2になるため、既定より大きい3と、
# 0（ラグ項なし）・1を入れる。系列相関が最も効くautocorrelatedも対象にする。
# fixestは`bandwidth == T-1`で最終ラグを落とす（`fe-spec.md`3.3節）ため
# `T-1`未満に限る（`T-1`はplm側`generate_fe_plm_crosscheck_fixtures.py`が
# 持つ）。T=25のcross_sectionally_correlatedだけは、T=6では動かない
# カーネルの3ラグ超の項を通すため中間の12も加える。2-wayはバランスパネル
# （`FE_SCENARIOS`の2-way）。plmの明示バンド幅も同じ辞書を使う。
DK_EXPLICIT_BANDWIDTHS: dict[str, list[int]] = {
    "baseline": [0, 1, 3],
    "autocorrelated": [0, 1, 3],
    "unbalanced": [0, 1, 3],
    "cross_sectionally_correlated": [0, 1, 3, 12],
}

# df_resid=1境界で追加検証するロバスト系cov_type（classicalは別キーで既存）。
ROBUST_BOUNDARY_COV_TYPES = ["hc1", "hc2", "hc3"]


# 2-wayでentity以外の列でクラスタリングするケース（`baseline.two_way_cluster_*`
# と同じ`fe_baseline*.csv`上の動的列）。ケース名 -> `TwoWayClusterCase`。
# fixestの`K.fixef="nonnested"`が分岐するのはtime（ネストする）とそれ以外
# （ネストしない）の2通りで、g3_boundaryは自由度の境界、imbalancedはサイズの
# 偏りを加える。
#
# - time: 時間効果とネストするクラスター。fixestの`K.fixef="nonnested"`は、
#   クラスターにネストする固定効果を自由度に数えない分岐を踏む（entity効果
#   だけが数えられる）。
# - nonnested: どちらの固定効果ともネストしない列（行番号%4、G=4 > q=2）。
#   固定効果を両方数える分岐を踏む。
# - g3_boundary: ネストしない列でクラスター数`G = q+1`（q=2、分母自由度
#   `G-1 = q`）。fixestの`wald()`が分母自由度を切り上げる境界。
# - imbalanced: サイズが偏ったクラスター（`fe_baseline_cluster_imbalanced.csv`、
#   entity=20×period=10のn=200、サイズ[2,3,5,10,30,50]のタイル）。
class TwoWayClusterCase(NamedTuple):
    csv_name: str
    cluster: str  # クラスター列名
    fixture_key: str  # `fixtures["baseline"]`のキー


TWO_WAY_CLUSTER_CASES: dict[str, TwoWayClusterCase] = {
    "time": TwoWayClusterCase(
        "fe_baseline.csv", "time", "two_way_cluster_time"
    ),
    "nonnested": TwoWayClusterCase(
        "fe_baseline.csv", "cluster_group", "two_way_cluster_nonnested"
    ),
    "g3_boundary": TwoWayClusterCase(
        "fe_baseline.csv", "cluster_group", "two_way_cluster_g3_boundary"
    ),
    "imbalanced": TwoWayClusterCase(
        CLUSTER_IMBALANCED_CSV,
        "cluster_group",
        "two_way_cluster_imbalanced",
    ),
}


def two_way_cluster_frame(case: str) -> tuple[pl.DataFrame, str]:
    """2-wayの非entityクラスター用データと、そのクラスター列名を返す
    （`TWO_WAY_CLUSTER_CASES`）。クラスター列はCSVに含めず都度動的に付与する。
    生成側・テスト側で同じデータを共有する。"""
    csv_name, cluster, _ = TWO_WAY_CLUSTER_CASES[case]
    df = pl.read_csv(DATA_DIR / csv_name)
    if case == "time":
        return df, cluster
    if case == "nonnested":
        groups = [str(i % 4) for i in range(df.height)]
    elif case == "g3_boundary":
        # entityと時点の位置の和%3: どちらの固定効果ともネストしない。
        entity_pos = df["entity"].rank("dense") - 1
        time_pos = df["time"].rank("dense") - 1
        groups = ((entity_pos + time_pos) % 3).cast(pl.String).to_list()
    elif case == "imbalanced":
        groups = imbalanced_cluster_groups(df.height)
    else:
        raise ValueError(f"unknown two-way cluster case: {case}")
    return df.with_columns(pl.Series(cluster, groups)), cluster


def dk_three_periods_frame() -> pl.DataFrame:
    """`fe_baseline.csv`の先頭3時点だけを残した、dkの`T = q+1`（q=2）境界用
    データ。生成側・テスト側で同じ絞り込みを共有する。"""
    df = pl.read_csv(DATA_DIR / "fe_baseline.csv")
    first_three = sorted(df["time"].unique().to_list())[:3]
    return df.filter(pl.col("time").is_in(first_three))


# plmで検証できるのは1-wayのclusterとdkのみ（`generate_fe_plm_crosscheck_fixtures.py`の
# モジュールdoc参照）。
# many_regressors（k=20、T=6）はk>T-1のためdkが対象外（fe_crosscheck.jsonと同じ）。
PLM_COV_TYPES = ["cluster", "dk"]

# wagepan（T=8、`WAGEPAN_X`は3変数で`T-1=7 > q=3`）はdkも対象にする。
WAGEPAN_PLM_COV_TYPES = ["cluster", "dk"]

# `bandwidth == T-1`境界を検証するシナリオ（バランス・不均衡・短いT=4）。
MAX_BANDWIDTH_SCENARIOS = ["baseline", "unbalanced", "small_panel"]

# entityあたりの観測数を偏らせる（先頭から数えた期数）。entityごとに循環して
# 割り当てる（`testing-policy.md`「テスト用データセット」3.の偏ったサイズ）。
SKEWED_ENTITY_SIZES = [2, 3, 5, 10]


def plm_cov_types_for(scenario: str) -> list[str]:
    allowed = SCENARIO_COV_TYPES.get(scenario)
    if allowed is None:
        return PLM_COV_TYPES
    return [c for c in PLM_COV_TYPES if c in allowed]


def first_entities_frame(csv_name: str, n_entities: int) -> pl.DataFrame:
    """先頭`n_entities`個のentityだけを残したデータ（クラスター数の境界用。
    plmのクラスターはentity単位のため、非entityのクラスター列の代わりに
    entity数を絞る）。"""
    df = pl.read_csv(DATA_DIR / csv_name)
    keep = df["entity"].unique(maintain_order=True).to_list()[:n_entities]
    return df.filter(pl.col("entity").is_in(keep))


def skewed_entity_sizes_frame() -> pl.DataFrame:
    """`fe_baseline_cluster_imbalanced.csv`（20 entity × 10期）を、entityごとに
    先頭`SKEWED_ENTITY_SIZES`期（循環）だけ残した、entityあたりの観測数が
    偏った不均衡データ。生成側・テスト側で共有する。"""
    df = pl.read_csv(DATA_DIR / CLUSTER_IMBALANCED_CSV)
    entities = df["entity"].unique(maintain_order=True).to_list()
    size_of = {
        e: SKEWED_ENTITY_SIZES[i % len(SKEWED_ENTITY_SIZES)]
        for i, e in enumerate(entities)
    }
    return df.filter(
        pl.col("time").cum_count().over("entity")
        <= pl.col("entity").replace_strict(size_of)
    )
