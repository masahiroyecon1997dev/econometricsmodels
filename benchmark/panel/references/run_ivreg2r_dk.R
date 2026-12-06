#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）によるFE-2SLSのDriscoll-Kraayの弱操作変数診断の独立クロスチェック。
#
# 固定効果は、全水準のダミー変数（1つ目の効果は全水準、2つ目以降は最初の水準を落とす）を外生変数に
# 入れて表す（Python側の`ivreg2r_ref.py`がCSVに足す）。ダミーが全水準でないと一致しない。式は3部式
# `y ~ x_exog + ダミー - 1 | x_endog | instruments`（定数項なし）。
#
# 返す量（`diagnostics()`の行）:
# - rk LM（`underid`）: 統計量・自由度・p値。
# - rk Wald F（`weak_id_robust`）: Kleibergen-Paapのrk Wald F。
#
# DKのバンド幅は`dkraay = 本実装のバンド幅 + 1`で渡す（ivreg2のBartlettの重みは`1 - j/bw`、本実装は
# バンド幅`b`で`1 - j/(b + 1)`）。`tvar`・`ivar`は数値の列が要るので、`time`・`entity`を水準の番号に
# 直す。`dofminus`・`small`はこの2つの診断の値に影響しない。
#
# 位置引数: <data.csv> <formula> <cov_type: dk> <bw: ivreg2のdkraayの値>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("usage: Rscript run_ivreg2r_dk.R <data.csv> <formula> dk <bw>")
}
if (tolower(args[3]) != "dk") {
  stop("only cov_type = dk is supported")
}

suppressMessages(library(ivreg2r))
suppressMessages(library(jsonlite))

df <- read.csv(args[1], check.names = FALSE)
df$time <- as.numeric(factor(df$time))
df$entity <- as.numeric(factor(df$entity))

model <- suppressWarnings(ivreg2(
  as.formula(args[2]), data = df, dkraay = as.numeric(args[4]),
  tvar = "time", ivar = "entity"
))
diag <- diagnostics(model)
lm_row <- diag[diag$test == "underid", ]
f_row <- diag[diag$test == "weak_id_robust", ]

cat(toJSON(list(
  rk_lm_statistic = lm_row$statistic,
  rk_lm_df = lm_row$df,
  rk_lm_p_value = lm_row$p_value,
  rk_wald_f = f_row$statistic
), auto_unbox = TRUE, digits = NA))
