#!/usr/bin/env Rscript
# R `sampleSelection::selection(method = "ml")`（Heckman の最尤推定の主リファレンス）。
#
# 引数: <data.csv> <y> <x> <selected> <x_select> <include_intercept: TRUE|FALSE> <cluster 列|NA>
#   x・x_select はカンマ区切りの列名。
#
# 出力（JSON）: 係数 [outcome, selection, rho, sigma] の順の値・対数尤度・cov_type ごとの共分散
# （行を並べた平坦な配列）。classical は観測情報行列の逆行列（vcov）、opg は観測ごとのスコア
# （estfun）の外積和の逆行列、hc0 は sandwich、cluster は vcovCL の HC1 型
# （G/(G-1)・(n-1)/(n-k) の補正）。

suppressMessages({
  library(sampleSelection)
  library(sandwich)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], check.names = FALSE)
y <- args[2]
x <- strsplit(args[3], ",")[[1]]
selected <- args[4]
x_select <- strsplit(args[5], ",")[[1]]
include_intercept <- as.logical(args[6])
cluster <- args[7]

make_formula <- function(lhs, rhs) {
  text <- paste(lhs, "~", paste(rhs, collapse = " + "))
  if (!include_intercept) text <- paste(text, "- 1")
  as.formula(text)
}
# 収束の判定を、相対的な改善量ではなく勾配で止まるところまで厳しくする。
model <- selection(
  make_formula(selected, x_select), make_formula(y, x),
  data = data, method = "ml",
  gradtol = 1e-12, reltol = 0, tol = 0, iterlim = 500
)
stopifnot(model$code %in% c(1, 2, 3))

# sampleSelection の並びは [selection, outcome, sigma, rho]。
index <- model$param$index
order <- c(
  index$betaO, index$betaS, index$errTerms[["rho"]], index$errTerms[["sigma"]]
)
stopifnot(length(order) == length(coef(model)))
flat <- function(v) as.vector(t(v[order, order]))

covariances <- list(
  classical = flat(vcov(model)),
  opg = flat(solve(crossprod(estfun(model)))),
  hc0 = flat(sandwich(model))
)
if (cluster != "NA") {
  covariances$cluster <- flat(
    vcovCL(model, cluster = data[[cluster]], type = "HC1")
  )
}
cat(toJSON(
  list(
    params = unname(coef(model)[order]),
    log_likelihood = as.numeric(logLik(model)),
    max_abs_score = max(abs(colSums(estfun(model)))),
    cov_params = covariances
  ),
  auto_unbox = TRUE, digits = NA
))
