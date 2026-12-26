#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）によるFE-2SLSのDriscoll-Kraay（Bartlett・Parzen・Quadratic Spectral）の
# 係数・共分散行列・全体のWald統計量の独立クロスチェック。
#
# 固定効果は、全水準のダミー変数を外生変数に入れて表す（`run_ivreg2r_dk.R`と同じ。Python側の
# `ivreg2r_ref.py`がCSVに足す）。式は3部式`y ~ x_exog + ダミー - 1 | x_endog | instruments`。
# `small = TRUE`にすると、ダミーを含む列数Kと時点数Tで`T/(T-1)·(n-1)/(n-K)`相当の補正が掛かり、
# 本実装の小標本補正と一致する（スクリプトに係数を書かない）。
#
# バンド幅の対応（`dkraay = bw`）: Bartlett・Parzenは`bw = 本実装のバンド幅 + 1`（重みが`1 - j/bw`・
# `z = j/bw`）、QSは`bw = 本実装のバンド幅`。`bw <= T - 1`が条件なので、Bartlett・Parzenで本実装の
# バンド幅が`T - 1`のケースは作れない（呼び出し側が除く）。
#
# `ivreg2r`の`model_f`はダミーを含む全係数のF検定なので使わない。全体のWaldは、`ivreg2r`の係数と共分散行列の
# うち傾きの係数だけを取り、`F = b' V^-1 b / q`（`q`は傾きの数）で作る。
#
# 位置引数: <data.csv> <formula> <kernel: bartlett|parzen|qs> <bw: ivreg2のdkraayの値> <傾きの係数名（カンマ区切り）>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("usage: Rscript run_ivreg2r_dk_kernel.R <data.csv> <formula> <kernel> <bw> <slopes>")
}
kernel <- tolower(args[3])
if (!(kernel %in% c("bartlett", "parzen", "qs"))) stop("unknown kernel: ", kernel)

suppressMessages(library(ivreg2r))
suppressMessages(library(jsonlite))

df <- read.csv(args[1], check.names = FALSE)
df$time <- as.numeric(factor(df$time))
df$entity <- as.numeric(factor(df$entity))
slopes <- strsplit(args[5], ",")[[1]]

model <- suppressWarnings(ivreg2(
  as.formula(args[2]), data = df, dkraay = as.numeric(args[4]), kernel = kernel,
  tvar = "time", ivar = "entity", small = TRUE
))
if (!all(slopes %in% names(coef(model)))) {
  stop("slope names not in the ivreg2r coefficients: ", paste(setdiff(slopes, names(coef(model))), collapse = ", "))
}
coefs <- coef(model)[slopes]
vcov_slopes <- model$vcov[slopes, slopes, drop = FALSE]
q <- length(slopes)
wald_f <- as.numeric(t(coefs) %*% solve(vcov_slopes) %*% coefs) / q

as_named <- function(x) as.list(setNames(as.numeric(x), names(x)))
cov_list <- lapply(slopes, function(r) as_named(vcov_slopes[r, ]))
names(cov_list) <- slopes
cat(toJSON(list(
  params = as_named(coefs),
  std_errors = as_named(sqrt(diag(vcov_slopes))),
  cov_params = cov_list,
  wald_statistic = wald_f,
  wald_df_num = q
), auto_unbox = TRUE, digits = NA))
