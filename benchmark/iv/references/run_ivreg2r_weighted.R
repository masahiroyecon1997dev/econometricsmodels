#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）による重み付き2SLSの値（analytic weight）。
#
# 位置引数: <csv> <y> <x_exog(カンマ区切り)> <x_endog(カンマ区切り)> <instruments(カンマ区切り)> <weight列>
# 出力（標準出力のJSON）: classical・robustの2通りについて
#   coef: 係数（`(Intercept)`と各変数）
#   se_small: `small=TRUE`の標準誤差（本実装の`classical`・`hc1`と同じ有限標本補正）
#   overid: 過剰識別検定（classicalはSargan、robustはHansen J）の統計量
#   weak_cd: Cragg-Donaldの Wald F（`diagnostics$weak_id`）
#   underid_lm: 識別不足の検定の統計量（robustはKleibergen-Paap rk LM、classicalはAnderson LM）
# 重みの尺度の違い（ivreg2rの内部の正規化）は、これらの統計量に影響しない。

suppressMessages({
  library(ivreg2r)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop("usage: Rscript run_ivreg2r_weighted.R <csv> <y> <x_exog> <x_endog> <instruments> <weight>")
d <- read.csv(args[1])
split <- function(s) strsplit(s, ",", fixed = TRUE)[[1]]
x_exog <- split(args[3])
x_endog <- split(args[4])
instruments <- split(args[5])
f <- as.formula(paste0(
  args[2], " ~ ", paste(x_exog, collapse = " + "), " | ",
  paste(x_endog, collapse = " + "), " | ", paste(instruments, collapse = " + ")
))
w <- d[[args[6]]]

run <- function(vcov) {
  call_args <- list(f, data = d, weights = w)
  if (vcov == "robust") call_args$vcov <- "robust"
  m <- do.call(ivreg2, call_args)
  ms <- do.call(ivreg2, c(call_args, list(small = TRUE)))
  dg <- m$diagnostics
  list(
    coef = as.list(coef(m)),
    se_small = as.list(sqrt(diag(ms$vcov))),
    overid = dg$overid$stat,
    weak_cd = dg$weak_id$stat,
    underid_lm = dg$underid$stat
  )
}
out <- list(classical = run("classical"), robust = run("robust"))
cat(toJSON(out, auto_unbox = TRUE, digits = NA))
