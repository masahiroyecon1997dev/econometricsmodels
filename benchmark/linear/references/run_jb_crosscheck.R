#!/usr/bin/env Rscript
# OLSのJarque-Bera検定（`OLSResults.jarque_bera_test()`、docs/spec/ols-spec.md）のRクロスチェック用
# スクリプト。`lm`の残差に`tseries::jarque.bera.test`を適用し、統計量とp値を得る。
#
# `tseries::jarque.bera.test`のp値は`1 - pchisq(統計量, 2)`で計算され、裾が桁落ちする（強く
# 非正規な残差では0に潰れる）。そのため`p_value`は`tseries`の統計量から`pchisq(...,
# lower.tail = FALSE)`で求め、`tseries`自身のp値は`p_value_tseries`に別に残す。
#
# `tseries::jarque.bera.test`は歪度・尖度を返さないので、それらは残差を平均で中心化した
# 標本モーメントから計算する（`skewness = m3 / m2^1.5`、`kurtosis = m4 / m2^2`。統計量・p値の
# 検証は`tseries`が独立に担い、この2つは定義式による確認に留まる）。
#
# 事前準備: install.packages(c("tseries", "jsonlite"))
#
# 使用例:
#   Rscript run_jb_crosscheck.R data.csv "y ~ x1 + x2"

suppressMessages(library(tseries))
suppressMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("usage: Rscript run_jb_crosscheck.R <data.csv> <model formula>")
}

# check.names=FALSE: run_lm_crosscheck.Rと同じ理由（列名をそのまま使う）。
df <- read.csv(args[1], check.names = FALSE)
model <- lm(as.formula(args[2]), data = df)
u <- as.numeric(resid(model))

jb <- jarque.bera.test(u)

d <- u - mean(u)
m2 <- mean(d^2)
result <- list(
  jb = as.numeric(jb$statistic),
  p_value = pchisq(as.numeric(jb$statistic), df = 2, lower.tail = FALSE),
  p_value_tseries = as.numeric(jb$p.value),
  skewness = mean(d^3) / m2^1.5,
  kurtosis = mean(d^4) / m2^2,
  n_obs = length(u)
)
# フィクスチャにリファレンス実装のバージョンを残す（benchmark-fixtures「ベンチマーク値の
# フィクスチャ化」）。
result[["_meta"]] <- list(
  reference = "R tseries::jarque.bera.test + lm",
  r_version = R.version.string,
  tseries_version = as.character(packageVersion("tseries")),
  jsonlite_version = as.character(packageVersion("jsonlite"))
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
