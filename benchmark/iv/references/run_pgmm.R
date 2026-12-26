#!/usr/bin/env Rscript
# plm::pgmm（R）によるWindmeijer補正のクロスチェック用スクリプト（IV系統、engine::iv::gmm）。
#
# 静的な線形IVの2段階GMMのWindmeijer（2005）補正を出す静的IV用のパッケージは無く、`plm::pgmm`
# （階差GMM）が補正の実装を持つ唯一の導入済みのパッケージなので、階差式の推定問題を
# `IV(estimator="gmm")`に写して比べる。`pgmm`の階差式は通常の線形IVの問題（`Δy`を`Δy_{t-1}`・`Δx`で
# 説明し、操作変数は`y_{1..t-2}`と`Δx`）なので、本実装の`gmm_type="two_step"`・`gmm_weight_type="cluster"`
# （クラスター = 個体）・`cov_type="cluster"`・`windmeijer=True`と同じ推定量になる。
#
# 引数: <panel.csv> <pgmm形式のformula> <model>
#   panel.csv: 列`id`・`t`・`y`・`x`の動的パネル。
#   formula: `y ~ lag(y, 1) + x | lag(y, 2:99)`（標準の非collapseのArellano-Bond操作変数）。
#   model: `onestep`・`twosteps`
#
# ## 本実装と揃えるための設定
#
# 1. `fsm = "I"`: 1段階目の重みを単位行列（`W₀ = (Σ Z_i'Z_i)⁻¹ = (Z'Z)⁻¹`）にする。`pgmm`の既定は
#    階差式の誤差の構造を使う`"G"`で、本実装の1段階目（`(Z'Z)⁻¹`）と点推定が変わる。
# 2. `effect = "individual"`・`transformation = "d"`: 期の固定効果を入れず、階差式だけで推定する。
# 3. 標準誤差: `vcovHC(model)`。2段階はWindmeijer補正済み、1段階は個体でクラスターしたロバストな分散。
#    `pgmm`は`(G/(G-1))((n-1)/(n-k))`のような小標本補正を掛けない。本実装の`cov_type="cluster"`は掛けるので、
#    比較では本実装の分散を`c`で割る（`c`は`tests/iv/test_iv_windmeijer_crosscheck.py`）。
# 4. 全体のWald統計量: `summary(fit, robust = TRUE)$wald.coef`（係数が全て0のカイ二乗検定、切片なしなので
#    係数の数が自由度）。分散が小標本補正なしなので、本実装の`wald_statistic`は補正係数`c`で割った値に当たる。
# 5. 2段階のSargan統計量（`sargan()`）は、1段階目の残差で作った重みで評価したHansen J統計量で、
#    本実装の`overid_statistic`と同じ定義。

suppressMessages({
  library(plm)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
panel <- read.csv(args[1])
f <- as.formula(args[2])
model <- args[3]

fit <- pgmm(
  f,
  data = pdata.frame(panel, index = c("id", "t")),
  effect = "individual", model = model, transformation = "d", fsm = "I"
)
v <- vcovHC(fit)
beta <- coef(fit)
se <- sqrt(diag(v))
# jsonliteは名前つきの行列を配列にするので、係数名をキーにした入れ子のリストへ直す。
cov <- lapply(seq_along(beta), function(i) as.list(setNames(v[i, ], names(beta))))
names(cov) <- names(beta)
sg <- sargan(fit)
wald <- summary(fit, robust = TRUE)$wald.coef

cat(toJSON(list(
  params = as.list(beta),
  std_errors = as.list(setNames(se, names(beta))),
  cov_params = cov,
  nobs = nobs(fit),
  hansen_j_statistic = unname(sg$statistic),
  hansen_j_df = unname(sg$parameter),
  wald_statistic = unname(wald$statistic),
  wald_df = unname(wald$parameter)
), digits = NA, auto_unbox = TRUE))
