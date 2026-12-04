"""RE（`RE`）のフィクスチャのケース定義（シナリオ・`cov_type`・データの加工）。

主リファレンス（`REFERENCE_*`）とクロスチェック（`CROSSCHECK_*`）の生成スクリプトと、
テストが同じ定義を使う。
"""

from __future__ import annotations

import polars as pl

from benchmark.common import WAGEPAN_ENTITY, WAGEPAN_TIME, WAGEPAN_X
from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)
from benchmark.panel.fe_cases import NUMERIC_SCENARIOS
from benchmark.panel.re_time_invariant_cases import WAGEPAN_X_TIME_INVARIANT

# 全cov_typeが対象。hc2/hc3/cluster/dkはplmだけが参照実装
# （`generate_re_crosscheck_fixtures.py`のモジュールdoc「このフィクスチャだけが持つ統計量」
# 参照）。classical/hc1はre.jsonのlinearmodelsでも
# 検証するが、独立実装（plm）でも全統計量を検証する（F統計量を含む）。
CROSSCHECK_COV_TYPES = PANEL_COV_TYPES

# many_regressors（k=20、40エンティティ、T=6）はcluster（補助回帰の傾き係数
# `2k=40`がG=40以下）・dk（検定対象`k=20`がT-1=5超）でハウスマン検定の
# ロバスト共分散が構造的に特異になり、RE本体も`fit()`が`ValidationError`で
# 失敗するため、cluster/dkの標準誤差の対象外にする
# （`generate_re_crosscheck_fixtures.py`の`_STRUCTURALLY_SINGULAR`）。
SCENARIO_COV_TYPES: dict[str, list[str]] = {
    "many_regressors": [
        c for c in CROSSCHECK_COV_TYPES if c not in ("cluster", "dk")
    ],
}

# wagepan（T=8）はdkも対象にする。`WAGEPAN_X`は3変数（ハウスマン検定の対象も
# 3個）で`T-1=7 > 3`のため成立する。時点列は`year`。
WAGEPAN_CROSSCHECK_COV_TYPES = PANEL_COV_TYPES

# ハウスマン検定はRE本体のcov_typeに連動するため、全cov_typeを対象にする
# （`generate_re_crosscheck_fixtures.py`のモジュールdoc「ハウスマン検定」参照）。
HAUSMAN_COV_TYPES = PANEL_COV_TYPES

# `dk_bandwidth`を明示指定した場合の標準誤差・推論統計量とハウスマン検定
# （`vcovSCC`の`maxlag`に対応）。自動選択（`floor(4*(T/100)^(2/9))`）はT=6でも
# T=25でも2に固定されるため、ラグ項なしの0・既定と同じ2・既定より大きい3を
# 確かめる。T=25のcross_sectionally_correlatedだけは、T=6では動かないカーネルの
# 3ラグ超の項を通すため中間の12も加える。
DK_EXPLICIT_BANDWIDTH_KEY = "dk_explicit_bandwidth"

HAUSMAN_DK_BANDWIDTH_KEY = "hausman_dk_bandwidth"

DK_EXPLICIT_BANDWIDTHS: dict[str, list[int]] = {
    "baseline": [0, 2, 3],
    "autocorrelated": [0, 2, 3],
    "unbalanced": [0, 2, 3],
    "cross_sectionally_correlated": [0, 2, 3, 12],
}

WAGEPAN_UNBALANCED = "wagepan_unbalanced"


def wagepan_unbalanced(df: pl.DataFrame) -> pl.DataFrame:
    """wagepanから決まった規則で行を落とした不均衡パネル（不均衡の実データの検証用）。

    個体ID`nr`を4で割った余りで、0なら1980〜1981年（2観測）、1なら1980〜1983年（4観測）、
    2なら1987年を除く7観測、3なら全8観測を残す。観測数が2〜8にばらつき、全個体が2観測以上
    （singletonにならない）。
    """
    group = pl.col(WAGEPAN_ENTITY) % 4
    year = pl.col(WAGEPAN_TIME)
    keep = (
        ((group == 0) & (year <= 1981))
        | ((group == 1) & (year <= 1983))
        | ((group == 2) & (year != 1987))
        | (group == 3)
    )
    return df.filter(keep)


# classical/hc1のみlinearmodelsと比較する。hc2/hc3はlinearmodels.RandomEffectsが
# 提供しないため対象外（plmクロスチェック側のみで検証する単一参照実装の例外、
# `linearmodels_ref.py`モジュールdoc「RE固有の相違点」参照）。cluster/dkは
# 本実装の小標本補正がStata・R型（`G/(G-1)·(n-1)/(n-K)`、t分布の自由度
# `G-1`/`T-1`）に変わりlinearmodelsの`n/(n-k)`とは一致しなくなったため、
# plmのみで検証する（`generate_re_crosscheck_fixtures.py`、
# `docs/spec/re-spec.md`4章）。
REFERENCE_COV_TYPES = ["classical", "hc1"]

# `NUMERIC_SCENARIOS`（unbalanced + baseline/small_panel/heteroskedastic/
# autocorrelated/cross_sectionally_correlated）はFE（`fe_cases.py`）
# のものをそのまま再利用する。REは常にentity方向のみ（1-way相当、`re-spec.md`5章）
# なのでFEのような1-way/2-wayの区別が無い。singleton_entity/singleton_time/
# unbalanced_two_way/unbalanced_sparse/unbalanced_disconnected/
# zero_variance_regressorは含めない（FEのシナリオ。REの2-wayは不均衡を拒否する）。
# linearmodelsは`small_sample=True`で、不均衡パネルでも本実装と同じトレース形の
# Swamy-Aroraになる（`linearmodels_ref.py`モジュールdoc「RE固有の相違点」5参照）。
#
# 時間不変の列を含むシナリオ（`re_time_invariant_cases.py`と同じCSV・列）も
# 加える。linearmodels 7.1は時間不変の列をwithin回帰の自由度に数えず、σ_ε²・σ_u²とも
# 本実装・plmと機械精度で一致する（バランスの`zero_variance_regressor`と、`T_i`が2〜10に
# 偏る`time_invariant_multi_unbalanced`を含めて実測確認済み）。
TIME_INVARIANT_SCENARIOS = [
    "zero_variance_regressor",
    "time_invariant_unbalanced",
    "time_invariant_multi_unbalanced",
]

SCENARIOS = [*NUMERIC_SCENARIOS, *TIME_INVARIANT_SCENARIOS]

# 不均衡パネルのシナリオ（実データは`WAGEPAN_UNBALANCED`）。linearmodelsの
# `rsquared_between`は個体を重み付けしない（本実装は`T_i`で重み付けする）ため、
# テストはこれらで`r_squared_between`を比べない。
UNBALANCED_SCENARIOS = [
    "unbalanced",
    "time_invariant_unbalanced",
    "time_invariant_multi_unbalanced",
]

# 実データ（Wooldridge wagepan）。FEと同じ変数選定
# （benchmark/common/constants.pyのWAGEPAN_X参照）。行を落とした不均衡版
# （`wagepan_unbalanced`、観測数2・4・7・8）と、時間不変の`educ`・`black`・`hisp`を
# 加えた版（`wagepan_time_invariant`、`re_time_invariant_cases.py`の
# wagepanと同じ列）も同じ形で持つ。
WAGEPAN_TIME_INVARIANT = "wagepan_time_invariant"

# クロスチェック（`re_crosscheck.json`）が持つ実データ。時間不変の列を含む版は
# `re_time_invariant_cases.py`のクロスチェックが持つ。
WAGEPAN_CROSSCHECK_DATASETS = ["wagepan", WAGEPAN_UNBALANCED]

WAGEPAN_DATASETS = [*WAGEPAN_CROSSCHECK_DATASETS, WAGEPAN_TIME_INVARIANT]

WAGEPAN_REFERENCE_COV_TYPES = ["classical", "hc1"]


def wagepan_dataset(
    wagepan: pl.DataFrame, dataset: str
) -> tuple[pl.DataFrame, list[str]]:
    """`WAGEPAN_DATASETS`の1つについて、データと説明変数を返す（テストと共用）。"""
    if dataset == WAGEPAN_UNBALANCED:
        return wagepan_unbalanced(wagepan), WAGEPAN_X
    if dataset == WAGEPAN_TIME_INVARIANT:
        return wagepan, WAGEPAN_X_TIME_INVARIANT
    return wagepan, WAGEPAN_X
