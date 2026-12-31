#!/usr/bin/env Rscript
# plm::pgmm（R）による、固定効果つき2段階GMMのWindmeijer（2005）補正のクロスチェック。
#
# `FEIV`のGMMは、固定効果をwithin変換で除いた列への定数項なしの線形GMMなので、除いた後の列を階差に持つ
# 擬似パネルを作れば、`pgmm`の階差GMMが同じ推定量になる（擬似パネルの組み立ては`within_pgmm_r.py`）。
#
# 引数: <pseudo_panel.csv> <pgmm形式の3部の式>
#   式: `y ~ 説明変数 | lag(q, 0) | 1本目を除く操作変数`。`q`は1本目の除外操作変数の水準の列（GMM型の
#   操作変数は差分を取らない）、3部目はそれ以外の操作変数（`pgmm`が階差を取る）。
#
# ## 設定
#
# - `fsm = "I"`: 1段階目の重みを`(Z'Z)⁻¹`にする。
# - `collapse = TRUE`: `lag(q, 0)`を期ごとに分けず、1本の操作変数にする。
# - `lost.ts = 2`: 擬似パネルの先頭の0の行の階差を落とす。指定しないと、ラグ項の無い式では`pgmm`内部の
#   `x[-seq_len(0), ]`が空になって失敗する。
# - `vcovHC`は2段階ではWindmeijer補正済みで、小標本補正を掛けない（本実装の定義には`within_pgmm_r.py`が直す）。

suppressMessages({
  library(plm)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
panel <- read.csv(args[1])
f <- as.formula(args[2])

fit <- pgmm(
  f,
  data = pdata.frame(panel, index = c("id", "t")),
  effect = "individual", model = "twosteps", transformation = "d",
  fsm = "I", collapse = TRUE, lost.ts = 2
)
v <- vcovHC(fit)
beta <- coef(fit)
cov <- lapply(seq_along(beta), function(i) as.list(setNames(v[i, ], names(beta))))
names(cov) <- names(beta)
sg <- sargan(fit)
# 全体のWaldは`summary()`を使わない（AR検定も計算するため、期の少ない擬似パネルで失敗する）。
wald <- as.numeric(t(beta) %*% solve(v, beta))

cat(toJSON(list(
  params = as.list(beta),
  cov_params = cov,
  nobs = nobs(fit),
  hansen_j_statistic = unname(sg$statistic),
  hansen_j_df = unname(sg$parameter),
  wald_statistic = wald
), digits = NA, auto_unbox = TRUE))
