#!/usr/bin/env Rscript
# OLSのDurbin-Watson検定（`OLSResults.durbin_watson_test()`、docs/spec/ols-spec.md）の
# Rクロスチェック用スクリプト。lmtest::dwtestを、厳密なp値（exact = TRUE）と正規近似
# （exact = FALSE）の両方で、3つの対立仮説（greater・less・two.sided）について呼ぶ。
# データは時間順に並んでいる前提（order.byは使わない）。
#
# 事前準備: install.packages(c("lmtest", "jsonlite"))
#
# 使用例:
#   Rscript run_dw_crosscheck.R data.csv "y ~ x1 + x2"

suppressMessages(library(lmtest))
suppressMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("usage: Rscript run_dw_crosscheck.R <data.csv> <model formula>")
}

# check.names=FALSE: run_lm_crosscheck.Rと同じ理由（列名をそのまま使う）。
df <- read.csv(args[1], check.names = FALSE)
formula <- as.formula(args[2])

by_method <- list()
statistic <- NA
for (exact in c(TRUE, FALSE)) {
  by_alternative <- list()
  for (alt in c("greater", "less", "two.sided")) {
    test <- dwtest(formula, alternative = alt, exact = exact, data = df)
    statistic <- as.numeric(test$statistic)
    by_alternative[[alt]] <- as.numeric(test$p.value)
  }
  by_method[[if (exact) "exact" else "normal"]] <- by_alternative
}

result <- list(
  n_obs = nrow(df),
  statistic = statistic,
  p_values = by_method
)
result[["_meta"]] <- list(
  reference = "R lmtest::dwtest",
  r_version = R.version.string,
  lmtest_version = as.character(packageVersion("lmtest")),
  jsonlite_version = as.character(packageVersion("jsonlite"))
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
