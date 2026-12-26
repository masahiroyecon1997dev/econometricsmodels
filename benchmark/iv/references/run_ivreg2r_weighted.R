#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）による重み付き2SLSの値（analytic weight）。
#
# 位置引数: <csv> <y> <x_exog(カンマ区切り)> <x_endog(カンマ区切り)> <instruments(カンマ区切り)> <設定のJSONファイル>
#
# 設定のJSONは名前をキーにした辞書で、各値は次のキーを持つ:
#   weight: 重みの列名
#   vcov: "classical"・"robust"・"cluster"・"HAC"
#   cluster: クラスターの列名（vcov="cluster"のとき）
#   bw・tvar: HACのバンド幅（ラグ数+1）と時間の列名（vcov="HAC"のとき）
#   noconstant: trueなら切片なし
#
# 出力（標準出力のJSON）: 設定ごとに
#   coef: 係数（切片ありは`(Intercept)`）
#   se: 標準誤差。HAC以外は`small=TRUE`（本実装のclassical・hc1・clusterと同じ有限標本補正）、
#       HACは補正なし（本実装のhacと同じ）
#   r_squared: 切片ありは中心化したR²（`r2c`）、切片なしは非中心化（`r2u`）
#   overid: 過剰識別検定（classicalはSargan、それ以外はHansen J）の統計量
#   weak_cd: Cragg-Donaldの Wald F（`diagnostics$weak_id`）
#   underid_lm: 識別不足の検定の統計量（classicalはAnderson LM、robustはKleibergen-Paap rk LM）
# 重みの尺度の違い（ivreg2rの内部の正規化）は、これらの統計量に影響しない。

suppressMessages({
  library(ivreg2r)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop("usage: Rscript run_ivreg2r_weighted.R <csv> <y> <x_exog> <x_endog> <instruments> <configs.json>")
d <- read.csv(args[1])
split <- function(s) strsplit(s, ",", fixed = TRUE)[[1]]
x_exog <- split(args[3])
x_endog <- split(args[4])
instruments <- split(args[5])
configs <- fromJSON(args[6], simplifyVector = FALSE)

run <- function(cfg) {
  rhs <- paste(x_exog, collapse = " + ")
  if (isTRUE(cfg$noconstant)) rhs <- paste(rhs, "- 1")
  f <- as.formula(paste0(
    args[2], " ~ ", rhs, " | ",
    paste(x_endog, collapse = " + "), " | ", paste(instruments, collapse = " + ")
  ))
  call_args <- list(f, data = d, weights = d[[cfg$weight]])
  if (cfg$vcov == "robust") call_args$vcov <- "robust"
  if (cfg$vcov == "cluster") call_args$clusters <- as.formula(paste0("~", cfg$cluster))
  if (cfg$vcov == "HAC") {
    call_args$vcov <- "HAC"
    call_args$kernel <- "bartlett"
    call_args$bw <- cfg$bw
    call_args$tvar <- cfg$tvar
  }
  m <- do.call(ivreg2, call_args)
  ms <- if (cfg$vcov == "HAC") m else do.call(ivreg2, c(call_args, list(small = TRUE)))
  dg <- m$diagnostics
  list(
    coef = as.list(coef(m)),
    se = as.list(sqrt(diag(ms$vcov))),
    r_squared = if (isTRUE(cfg$noconstant)) m$r2u else m$r2c,
    overid = dg$overid$stat,
    weak_cd = dg$weak_id$stat,
    underid_lm = dg$underid$stat
  )
}
cat(toJSON(lapply(configs, run), auto_unbox = TRUE, digits = NA))
