#!/usr/bin/env Rscript
# R `sampleSelection::selection(method = "2step")`（Heckman の主リファレンス）。
#
# 引数: <data.csv> <y> <x> <selected> <x_select> <include_intercept: TRUE|FALSE>
#   x・x_select はカンマ区切りの列名。
#
# 出力（JSON）: 方程式ごとの係数・標準誤差・分散共分散行列、sigma・rho、予測値（全行）。
# 係数名は "outcome:<名前>"・"selection:<名前>"・"auxiliary:inverse_mills_ratio"（切片は const）。
#
# sampleSelection の two-step が返さないもの・本実装と定義が違うもの:
#   - 方程式をまたぐ分散は NA、sigma・rho の分散も NA。
#   - rho が [-1, 1] の外に出ても丸めないので、そのときのアウトカム式の分散は本実装と違う
#     （呼び出し側がアウトカム式の標準誤差と sigma・rho を比較の対象から外す）。
#   - 頑健な共分散は無い。

suppressMessages({
  library(sampleSelection)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], check.names = FALSE)
y <- args[2]
x <- strsplit(args[3], ",")[[1]]
selected <- args[4]
x_select <- strsplit(args[5], ",")[[1]]
include_intercept <- as.logical(args[6])

make_formula <- function(lhs, rhs) {
  text <- paste(lhs, "~", paste(rhs, collapse = " + "))
  if (!include_intercept) text <- paste(text, "- 1")
  as.formula(text)
}
model <- selection(
  make_formula(selected, x_select), make_formula(y, x),
  data = data, method = "2step"
)

index <- model$param$index
coefficients <- coef(model)
covariance <- vcov(model)
clean <- function(names) sub("^\\(Intercept\\)$", "const", sub("^[SO]:", "", names))

block <- function(positions, keys) {
  values <- unname(coefficients[positions])
  v <- unname(covariance[positions, positions, drop = FALSE])
  rows <- lapply(seq_along(keys), function(i) as.list(setNames(v[i, ], keys)))
  list(
    params = as.list(setNames(values, keys)),
    std_errors = as.list(setNames(sqrt(diag(v)), keys)),
    cov_params = setNames(rows, keys)
  )
}
outcome_keys <- c(
  paste0("outcome:", clean(names(coefficients)[index$betaO])),
  "auxiliary:inverse_mills_ratio"
)
selection_keys <- paste0("selection:", clean(names(coefficients)[index$betaS]))

# 学習データの predict() は選択されない行を NA にするので、全行の予測値は newdata で求める。
# アウトカム列の欠損で行が落ちないように 0 を入れる（予測値には使われない）。
newdata <- data
newdata[[y]] <- 0
predicted <- function(part, type) {
  predict(model, newdata = newdata, part = part, type = type)
}
conditional <- predicted("outcome", "conditional")
result <- list(
  n_obs = nrow(data),
  n_selected = sum(data[[selected]] == 1),
  outcome = block(c(index$betaO, index$Mills), outcome_keys),
  selection = block(index$betaS, selection_keys),
  sigma = unname(model$sigma),
  rho = unname(model$rho),
  predictions = list(
    expected_latent = unname(predicted("outcome", "unconditional")),
    expected_selected = unname(conditional[, "E[yo|ys=1]"]),
    prob_selected = unname(predicted("selection", "response"))
  )
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
