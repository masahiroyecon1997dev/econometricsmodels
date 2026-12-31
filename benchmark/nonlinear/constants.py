"""nonlinear系統（Logit/Probit/Tobit）で共有する定数。

フィクスチャ生成スクリプトとテストが同じ値を参照することで、値のズレが原理的に
起こらないようにする（`benchmark/linear/constants.py`と同じ方針）。シナリオ
（データセット）の構成は各手法の生成スクリプト・`benchmark/nonlinear/datasets.py`に置く。
"""

from __future__ import annotations

# `cov_type`の集合は次の2段階で絞る（5種→4種→3種）。
#   MLE_COV_TYPES（Logit/Probit/Tobitが受け付ける全体）
#     → NON_CLUSTER_COV_TYPES（`cluster`列を使わないもの。Rと照合できる）
#       → STATSMODELS_COV_TYPES（Logit/Probitでstatsmodelsにも実装があるもの）

# Logit/Probit/Tobitが受け付ける`cov_type`の全体。`cluster`は`cluster`列の指定が
# 別途必要。
MLE_COV_TYPES = ["classical", "opg", "hc0", "hc1", "cluster"]

# Logit/Probit/Tobitが受け付ける`solver`の全体（正規形）。
MLE_SOLVERS = ["newton", "bfgs", "lbfgs"]

# newton以外の`solver`。主リファレンスとの数値照合を、`solver`ごとに追加で行う対象。
NON_NEWTON_SOLVERS = [s for s in MLE_SOLVERS if s != "newton"]

# `marginal_effects(at=...)`が受け付ける値の全体。リファレンス実装のアダプタと
# テストが同じ値を参照する（`run_tobit_crosscheck.R`の`margeff_ats`はRなので手で揃える）。
MARGEFF_AT = ["overall", "mean", "median"]

# `cluster`列を使わない`cov_type`。クラスターはグルーピングの動作確認が目的で
# シナリオ非依存のため、baselineのみ`cluster`専用のケースで個別に確認する
# （OLS/WLSと同じ書き方）。
NON_CLUSTER_COV_TYPES = [c for c in MLE_COV_TYPES if c != "cluster"]

# Logit/Probitの主リファレンス（statsmodels）で照合できる`cov_type`。`hc1`は
# statsmodelsのdiscrete modelに実装が無く、R（`sandwich::vcovHC`）が主リファレンスを
# 担う（`benchmark/nonlinear/references/statsmodels_ref.py`のモジュールdoc参照）。
STATSMODELS_COV_TYPES = ["classical", "opg", "hc0"]

# OrderedLogitの主リファレンス（statsmodels `OrderedModel`）で照合できる`cov_type`
# （cluster列を使わないもの）。`OrderedModel`は`opg`を持たず、スコアが数値微分なので
# Logit/Probitのようにスコアから手計算しない。`opg`・`hc1`はRが主リファレンス。
ORDERED_STATSMODELS_COV_TYPES = ["classical", "hc0"]

# 観測数が総パラメータ数以下の境界シナリオ（Tobitの`boundary_df0`・順序モデルの`boundary_df0`）で
# 比べる`cov_type`。`hc1`・`cluster`は小標本補正、`opg`はスコアの外積和（MLEではスコアの和が0で階数が`n-1`以下）が
# `n>p`を要するので、観測情報行列に基づく2つだけにする。
BOUNDARY_COV_TYPES = ["classical", "hc0"]

# MultinomialLogitの主リファレンス（statsmodels `MNLogit`）で照合する`cov_type`（cluster列を
# 使わないもの）。`hc1`はHC0と同じ値を返し、`opg`は実装が無いので、この2つはR（`nnet`＋
# `sandwich`）が主リファレンス。
MULTINOMIAL_STATSMODELS_COV_TYPES = ["classical", "hc0"]

# MultinomialLogitのbaselineのクラスター数。境界は G = q + 1（傾きの数 q = (J-1)·k = 9）。
MULTINOMIAL_CLUSTERS = 20
MULTINOMIAL_BOUNDARY_CLUSTERS = 10

# `base_category`を指定するフィクスチャの基準カテゴリのコード（baselineのコードは1〜4）。
MULTINOMIAL_BASE_CATEGORY = 3

# `confidence_level`の非既定値のフィクスチャ（係数と限界効果の信頼区間）に使う値。
# オプションの配線自体の確認が目的のため、baselineシナリオのみで全`cov_type`
# （`NON_CLUSTER_COV_TYPES` + cluster）と組み合わせる。0.95（既定）・0.99/0.80
# （`test_logit_api.py`等の幅の単調性テストで使用済み）とは異なる値として0.90を選ぶ
# （`benchmark/linear/constants.py`・`benchmark/iv/constants.py`と同じ値）。
CONFIDENCE_LEVEL_NON_DEFAULT = 0.90

# Heckman（two-step）が受け付ける`cov_type`の全体。`opg`は無い。最尤推定は`MLE_COV_TYPES`。
HECKMAN_COV_TYPES = ["classical", "hc0", "hc1", "cluster"]

# Heckmanのクラスター・solver・`confidence_level`のケースに使う合成シナリオと、切片なしの
# ケースに使うシナリオ（切片ありで作ったデータを切片なしで推定すると`ρ̂`が丸められる）。
HECKMAN_BASELINE_SCENARIO = "baseline"
HECKMAN_NO_INTERCEPT_SCENARIO = "zero_intercepts"
