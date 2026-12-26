"""iv系統（2SLS/GMM）で共有する定数。

フィクスチャ生成スクリプトとテストが同じ値を参照することで、値のズレが原理的に
起こらないようにする（`benchmark/linear/constants.py`と同じ方針）。シナリオ
（データセット）の構成は`benchmark/iv/datasets.py`に置く。
"""

from __future__ import annotations

# `cov_type`の集合は次の3段階で絞る（7種→6種→4種）。
#   IV_COV_TYPES（IVが受け付ける全体）
#     → NON_CLUSTER_COV_TYPES（`cluster`列を使わないもの。ivregと照合できる）
#       → LINEARMODELS_COV_TYPES（linearmodelsにも実装があるもの）

# IVが受け付ける`cov_type`の全体。`cluster`は`cluster`列の指定が別途必要。
IV_COV_TYPES = ["classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"]

# `cluster`列を使わない`cov_type`。クラスターはbaselineのみ、`cluster`専用の
# ケース（フィクスチャ生成の`_run_cluster_case`等）で個別に扱う
# （OLS/WLSと同じ書き方）。
NON_CLUSTER_COV_TYPES = [c for c in IV_COV_TYPES if c != "cluster"]

# `hc2`/`hc3`はlinearmodelsに対応する実装が無く、ivreg（`vcovHC(type="HC2"/"HC3")`）
# だけが参照になる。
IVREG_ONLY_COV_TYPES = ["hc2", "hc3"]

# linearmodels（主リファレンス）と照合できる`cov_type`（クラスターを除く）。
# 2SLS・GMMのフィクスチャ生成・テストと、切片なしのクロスチェックが共通に使う。
# GMMのRクロスチェック（momentfit）もhc2/hc3に対応しないため同じ集合を使う。
LINEARMODELS_COV_TYPES = [
    c for c in NON_CLUSTER_COV_TYPES if c not in IVREG_ONLY_COV_TYPES
]

# `confidence_level`を既定（0.95）から変えたときの数値照合用の値
# （`benchmark/linear/constants.py`と同じ0.90）。
CONFIDENCE_LEVEL_NON_DEFAULT = 0.90

# クラスターロバストSEとの組み合わせを確認する悪条件・多重共線性のシナリオ
# （OLS/WLSの`cluster_ill_conditioned`と同じ2つ）。クラスター共分散は他のcov_type
# と`(X'X)⁻¹`を共有するため、悪条件との組み合わせでの数値的挙動もクラスターで確認する。
CLUSTER_ILL_CONDITIONED_SCENARIOS = [
    "high_condition_number",
    "moderate_multicollinearity",
]

# Wooldridge card（Card 1995の教育収益率推定、大学近接ダミーnearc2/nearc4を
# 操作変数として教育年数educの内生性を補正する教科書的定番例）の列構成。
CARD_Y = "lwage"
CARD_X_ENDOG = ["educ"]
CARD_INSTRUMENTS = ["nearc2", "nearc4"]
CARD_X_EXOG = ["exper", "expersq", "black", "smsa", "south"]

# cardの実カテゴリ列（1966年の居住地域、9地域）のダミー。互いに排他的で、各観測は
# ちょうど1つが1になる（群の大きさは85〜627の不均衡）。実データでのクラスターロバスト
# SEのグループ列として使う（フィクスチャ生成とテストが同じ定義を参照する）。
CARD_REGION_DUMMIES = [f"reg66{i}" for i in range(1, 10)]
CARD_REGION_COLUMN = "region"

# ── GMMの重み行列（`gmm_weight_type`）と`cov_type`の組 ──

# `weight_type`と`cov_type`が独立な軸であることの確認用（baselineのみ）。
OTHER_WEIGHT_TYPES = ["robust", "cluster", "hac"]
# `weight_type`と`cov_type`が両方とも非既定かつ異なる組み合わせ（baselineのみ）。
# `[weight_type][cov_type]`の位置に格納する。型が一致する`hac`×`hac`は
# `hac_weight_hac_cov`で別途持つ。実装は常に一般形のサンドイッチ
# `B⁻¹(X'ZWΩ̂WZ'X)B⁻¹`で重みと共分散の型が一致する場合の特別分岐を持たないため、
# 構造上のリスクは低いが、1点だけの裏付けにならないよう複数点を持つ。
CROSS_WEIGHT_COV_COMBINATIONS = [("cluster", "hac"), ("hac", "cluster")]
# 実データ（Wooldridge card）でclassical重みに加えて持つ重み。classical重みは全cov_type
# （居住地域の列`CARD_REGION_COLUMN`でのクラスター共分散を含む）、他の重みはclassical
# 共分散のみ（合成データのbaselineと同じ絞り方）。cluster重みは含めない。
CARD_OTHER_WEIGHT_TYPES = ["robust", "hac"]
# 過剰識別の棄却シナリオ（invalid_instrument）でclassical重みに加えて持つ重み
# （cov_type=classical）。classical重みの点推定は2SLSと同じで、Hansen Jが2SLSの
# Sargan統計量と一致する。robust重みが「不均一分散に頑健なHansen J」という本来の
# 用途で、これが棄却されることを確認する。
OVERID_REJECTION_WEIGHT_TYPES = ["robust", "hac"]
# 複数内生変数（MULTI_ENDOG_SCENARIOS）でclassical重み（全cov_type）に加えて持つ重み
# （cov_type=classical）。丁度識別（just_identified）は重みによらず点推定が2SLSと
# 同じなので持たない。cluster/hac重みはbaselineの1ケースずつに絞る。
MULTI_ENDOG_OTHER_WEIGHT_TYPES = {
    "baseline": ["robust", "cluster", "hac"],
    "just_identified": [],
    "weak_instruments": ["robust"],
    "heteroskedastic": ["robust"],
    # 自己相関のある誤差ではHAC重みが本来の使い方。
    "autocorrelated": ["hac"],
    "small_n": [],
}

# C統計量のRクロスチェック（momentfit）の検定の定義。フィクスチャ生成とテストが同じ定義を
# 参照する。各エントリは`(検定する内生変数, 検定する除外操作変数)`で、`IVResults.c_stat()`の
# `variables`・`instruments`に当たる。検定する操作変数を外しても過剰識別でなくてよい
# （外した後が丁度識別なら`J_c = 0`）が、操作変数が足りなくなる検定は含めない。
C_STAT_SINGLE_ENDOG_TESTS = {
    "endogeneity": (["endog1"], []),
    "orthogonality": ([], ["z2"]),
}
# 操作変数が1本のシナリオ（`just_identified`）は、外生性だけ検定できる。
C_STAT_SINGLE_ENDOG_TESTS_JUST_IDENTIFIED = {
    "endogeneity": (["endog1"], []),
}
C_STAT_MULTI_ENDOG_TESTS = {
    "endog1": (["endog1"], []),
    "endog_both": (["endog1", "endog2"], []),
    "orthogonality": ([], ["z3"]),
    "endog1_and_orthogonality": (["endog1"], ["z3"]),
}
# `just_identified`の複数内生変数のシナリオは操作変数が`z1`・`z2`の2本。
C_STAT_MULTI_ENDOG_TESTS_JUST_IDENTIFIED = {
    "endog1": (["endog1"], []),
    "endog_both": (["endog1", "endog2"], []),
}
C_STAT_CARD_TESTS = {
    "endogeneity": (CARD_X_ENDOG, []),
    "orthogonality": ([], ["nearc4"]),
}
# `gmm_type`の反復回数。1-step（`iter_limit=1`）と、iterated GMM（3以上の固定回数
# モード）の成功パス確認用（既定値2以外）。
GMM_ITERATIONS_SCENARIOS = [1, 3]

# 重み（`gmm_weight_type`）。`cluster`はクラスター列が要るので別に扱う。HACのラグ数は固定。
C_STAT_WEIGHTS = ["classical", "robust", "hac"]
C_STAT_HAC_LAGS = 2

# Stock-Yogoの臨界値表のクロスチェック（R ivreg2r）の範囲。内生変数の数は1〜3（相対バイアスの表の最大。
# サイズの表は2まで）、除外操作変数の数は内生変数の数以上30まで（本実装の表の最大。ivreg2rは100まで持つ）。
STOCK_YOGO_MAX_N_ENDOG = 3
STOCK_YOGO_MAX_EXCLUDED = 30


# ── Windmeijer補正の外部照合（`plm::pgmm`）──
# `pgmm`の式: 標準の非collapseのArellano-Bond操作変数（`y`の2期以上前の全ラグ）。
PGMM_FORMULA = "y ~ lag(y, 1) + x | lag(y, 2:99)"
# `pgmm`の係数名 → 本実装に写した階差式の列名（`x_exog=["dx"]`・`x_endog=["dy_lag"]`）。
PGMM_COEFFICIENT_NAMES = {"lag(y, 1)": "dy_lag", "x": "dx"}
# 本実装の`param_names`の並び（`x_exog`の後に`x_endog`）。
PGMM_PARAM_ORDER = ["dx", "dy_lag"]
# 比べる段階: 1段階（`pgmm`の`onestep`。`gmm_type="one_step"`）と2段階（`twosteps`。
# Windmeijer補正済み。`gmm_type="two_step"`・`windmeijer=True`）。
PGMM_MODELS = {"one_step": "onestep", "two_step": "twosteps"}


# ── 連続更新GMM（`gmm_type="cue"`）──
# 重みの種類ごとに、点推定と同じケースで持つ`cov_type`。`weight_type`と`cov_type`は独立な軸で
# （CUEの共分散は`β̂_cue`・`W = S(β̂_cue)⁻¹`で評価した一般形のサンドイッチ）、baselineは
# 全ての重みで`classical`・`hc1`と、重みに対応する`cov_type`（`cluster`・`hac`）を持つ。
CUE_BASELINE_COV_TYPES = {
    "classical": ["classical", "hc1"],
    "robust": ["hc0", "hc1"],
    "cluster": ["hc1", "cluster"],
    "hac": ["hc1", "hac"],
}
# 単一の内生変数のシナリオ（baseline以外）で持つ重み×`cov_type`。目的関数が平坦になりやすい
# 弱操作変数・小標本、自己相関（HAC重み）、不均一分散（robust重み）、丁度識別（点推定が2SLSと同じで
# 最適化しない）を選ぶ。
CUE_SCENARIOS = {
    "heteroskedastic": {"robust": ["hc0", "hc1"]},
    "autocorrelated": {"hac": ["hac"]},
    "small_n": {"robust": ["hc1"]},
    "weak_instruments": {"robust": ["hc1"]},
    "just_identified": {"robust": ["hc1"]},
    # 目的関数が平坦で最適化に依存しやすい領域（悪条件・高次元・外れ値）。古典的な重みは`IVLIML`の
    # 厳密なオラクルがあるので一緒に持つ。
    "high_condition_number": {"classical": ["classical"], "robust": ["hc1"]},
    "many_regressors": {"classical": ["classical"], "robust": ["hc1"]},
    "outlier_regressor": {"classical": ["classical"], "robust": ["hc1"]},
}
# 不均衡なクラスター（`imbalanced_cluster_groups`）で持つ重み×`cov_type`（baselineのデータ）。
CUE_CLUSTER_IMBALANCED = {"cluster": ["cluster"]}
# 複数内生変数（`MULTI_ENDOG_SCENARIOS`の一部）で持つ重み×`cov_type`。
CUE_MULTI_ENDOG_SCENARIOS = {"baseline": {"robust": ["hc1"]}}
# 実データ（Wooldridge card）で持つ重み×`cov_type`。
CUE_CARD_WEIGHT_COV_TYPES = {"classical": ["classical"], "robust": ["hc1"]}
# R momentfitのクロスチェックに含めない重み。momentfitの`iid`の分散は残差を中心化し（`centeredVcov = FALSE`
# でも）、`β`ごとに更新される`σ̂²(β)`が本実装（非中心化）と別の目的関数になり、LIMLと一致しない。
# 古典的な重みのCUEは`IVLIML`との照合（`iv_cue.json`の`liml_params`）で検証する。
CUE_MOMENTFIT_EXCLUDED_WEIGHTS = ["classical"]
