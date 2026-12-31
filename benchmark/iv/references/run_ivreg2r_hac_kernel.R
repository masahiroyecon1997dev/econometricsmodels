#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）による、IVのHAC（Parzen・Quadratic Spectral）の独立クロスチェック。
#
# `vcov = "HAC"`（`small = FALSE`。本実装の`hac`は小標本補正なし）。2SLSは係数・標準誤差・
# 共分散行列・過剰識別検定（Hansen J）。2段階GMM（`method = "gmm2s"`）は係数とHansen J
# （`ivreg2r`のGMMの標準誤差は効率的GMMの形で、本実装の一般形のサンドイッチと定義が違う）。
# `bw`は、Parzenは`本実装のバンド幅 + 1`、QSは`本実装のバンド幅`（`bw <= n - 1`が条件）。
# 時間順は行順。
#
# 位置引数: <data.csv> <y> <x_exog> <x_endog> <instruments> <kernel: parzen|qs> <bw>
# （列名の一覧はカンマ区切り）

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 7) {
  stop("usage: Rscript run_ivreg2r_hac_kernel.R <data.csv> <y> <x_exog> <x_endog> <instruments> <kernel> <bw>")
}
suppressMessages(library(ivreg2r))
suppressMessages(library(jsonlite))

df <- read.csv(args[1], check.names = FALSE)
df$.time <- seq_len(nrow(df))
split <- function(s) strsplit(s, ",", fixed = TRUE)[[1]]
x_exog <- split(args[3])
x_endog <- split(args[4])
instruments <- split(args[5])
kernel <- switch(args[6], parzen = "parzen", qs = "quadratic spectral", stop("unknown kernel: ", args[6]))
formula <- as.formula(paste0(
  args[2], " ~ ", paste(x_exog, collapse = " + "), " | ",
  paste(x_endog, collapse = " + "), " | ", paste(instruments, collapse = " + ")
))
fit <- function(...) {
  ivreg2(formula, data = df, vcov = "HAC", kernel = kernel, bw = as.numeric(args[7]), tvar = ".time", ...)
}

rename <- function(n) replace(n, n == "(Intercept)", "const")
as_named <- function(x, names_out) as.list(setNames(as.numeric(x), names_out))
names_model <- c("(Intercept)", x_exog, x_endog)
names_out <- rename(names_model)

two_sls <- fit()
v <- two_sls$vcov[names_model, names_model]
gmm <- fit(method = "gmm2s")
cat(toJSON(list(
  "2sls" = list(
    params = as_named(coef(two_sls)[names_model], names_out),
    std_errors = as_named(sqrt(diag(v)), names_out),
    cov_params = setNames(
      lapply(seq_along(names_out), function(i) as_named(v[i, ], names_out)), names_out
    ),
    overid_statistic = two_sls$diagnostics$overid$stat,
    overid_p_value = two_sls$diagnostics$overid$p
  ),
  gmm = list(
    params = as_named(coef(gmm)[names_model], names_out),
    overid_statistic = gmm$diagnostics$overid$stat,
    overid_p_value = gmm$diagnostics$overid$p
  )
), auto_unbox = TRUE, digits = NA))
