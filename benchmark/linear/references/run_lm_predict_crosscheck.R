#!/usr/bin/env Rscript
# 学習データに対する予測値（fitted）・新規データに対する予測値（predict）と、その
# 信頼区間・予測区間（`predict.lm(interval = ...)`）のRクロスチェック用スクリプト。
# run_lm_crosscheck.R（標準誤差・適合度統計量のクロスチェック）とは別に、OLS/WLSの
# fitted_values/predict()/augment(interval=...)（docs/spec/ols-spec.md「predict()」
# 「augment()」、docs/spec/wls-spec.md「区間」）専用に用意する。
#
# 事前準備: install.packages("jsonlite")
#
# 使い方:
#   Rscript run_lm_predict_crosscheck.R <data.csv> <formula> [newdata.csv|-] [weight_col|-] [levels]
#
#   newdata.csv : 新規データ（指定すると新規データの予測値と区間も出す。"-"で省略）。
#   weight_col  : 指定するとWLS（lm(weights=)）。新規データの区間には、newdata.csvの
#                 同名の列を新規観測の重みとして`predict(weights=)`に渡す（"-"で省略）。
#   levels      : 区間の信頼水準のコンマ区切り（既定"0.95"）。
#
# 区間はclassicalの共分散（`predict.lm`が使う`sigma^2 (X'WX)^-1`）だけ。ロバストな共分散の
# 区間を`predict.lm`は持たないので、クロスチェックの対象にしない（本実装の信頼区間は
# `cov_type`に従うが、予測区間は`classical`限定）。

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("usage: Rscript run_lm_predict_crosscheck.R <data.csv> <formula> [newdata.csv|-] [weight_col|-] [levels]")
}
optional_arg <- function(i) {
  if (length(args) >= i && args[i] != "-") args[i] else NULL
}
data_path <- args[1]
formula_str <- args[2]
new_path <- optional_arg(3)
weight_col <- optional_arg(4)
levels_arg <- optional_arg(5)
levels <- if (is.null(levels_arg)) 0.95 else as.numeric(strsplit(levels_arg, ",")[[1]])

# check.names=FALSE: run_lm_crosscheck.Rと同じ理由
# （Python側で書き出した列名をmake.names()による書き換えなしでそのまま使う）。
df <- read.csv(data_path, check.names = FALSE)
if (is.null(weight_col)) {
  model <- lm(as.formula(formula_str), data = df)
} else {
  fit_weights <- df[[weight_col]]
  model <- lm(as.formula(formula_str), data = df, weights = fit_weights)
}

# 学習データに対する予測値（predict(new_data=None)相当）。
result <- list(fitted = as.numeric(fitted(model)))

new_df <- NULL
new_weights <- NULL
if (!is.null(new_path)) {
  new_df <- read.csv(new_path, check.names = FALSE)
  # 新規データの予測値（predict(new_data=...)相当）。
  result$predicted <- as.numeric(predict(model, newdata = new_df))
  if (!is.null(weight_col)) {
    new_weights <- new_df[[weight_col]]
  }
}

# 信頼区間（平均）と予測区間（新規観測）の下限・上限。学習データでは、WLSの予測区間は
# `predict.lm`がモデルの重みを使う。新規データのWLSの予測区間は、新規観測の重み
# （`weights=`）で誤差分散を`sigma^2 / w0`にする。
interval_pair <- function(newdata, level) {
  pair <- list()
  for (kind in c("confidence", "prediction")) {
    if (is.null(newdata)) {
      p <- suppressWarnings(predict(model, interval = kind, level = level))
    } else if (is.null(new_weights)) {
      p <- predict(model, newdata = newdata, interval = kind, level = level)
    } else {
      p <- predict(model, newdata = newdata, interval = kind, level = level,
                   weights = new_weights)
    }
    pair[[kind]] <- list(lower = as.numeric(p[, "lwr"]), upper = as.numeric(p[, "upr"]))
  }
  pair
}

intervals <- list()
for (level in levels) {
  entry <- list(training = interval_pair(NULL, level))
  if (!is.null(new_df)) {
    entry$new <- interval_pair(new_df, level)
  }
  intervals[[as.character(level)]] <- entry
}
result$intervals <- intervals

library(jsonlite)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
