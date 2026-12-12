#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）による、FE-GMMのHansen JとC統計量の独立クロスチェック。
#
# 固定効果を除いた（within変換した）列に、定数項なしの2段階GMM（`method = "gmm2s"`）を当てる。
# 本実装の`classical`・`robust`重みは、吸収した効果の数だけ`S`を`n/(n − n_absorbed)`倍する（Stataの
# `xtivreg2, fe`と同じ規則。`xtivreg2`は`dofminus`に個体数を渡す）ので、`dofminus = 吸収した効果の数`で
# 揃える。`cluster`重みは補正しない（`ivreg2`の`cluster`は`dofminus`の影響を受けない）。
#
# 返す量:
# - `overid`: 元のモデル（検定する変数・操作変数を使わない）のHansen J（統計量・自由度・p値）。
# - `endogeneity`: `endog =`のC統計量（内生変数を外生として扱ったときの差。Stataの`endog()`）。
# - `orthog`: `orthog =`のC統計量（操作変数の直交性。Stataの`orthog()`）。
# `orthog`は内生変数を指せないので、内生変数と操作変数の同時の検定は、検定する内生変数を外生変数側に
# 移した式（`y ~ 外生 + 検定する内生変数 | 残りの内生変数 | 操作変数`）に`orthog`を当てる（Python側が式を
# 組む。他の内生変数が残るときだけ作れる）。
#
# 位置引数: <data.csv> <formula> <weight: classical|robust|cluster> <dofminus> <cluster列|-> <endog検定|-> <orthog検定|->
# （検定は列名のカンマ区切り。`-`は無し。`classical`重みは`vcov`を指定しない）

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 7) {
  stop("usage: Rscript run_ivreg2r_gmm.R <data.csv> <formula> <weight> <dofminus> <cluster|-> <endog|-> <orthog|->")
}

suppressMessages(library(ivreg2r))
suppressMessages(library(jsonlite))

df <- read.csv(args[1], check.names = FALSE)
weight <- tolower(args[3])
split_names <- function(s) if (s == "-") NULL else strsplit(s, ",")[[1]]

base <- list(as.formula(args[2]), data = df, method = "gmm2s", dofminus = as.numeric(args[4]))
base <- c(base, switch(weight,
  classical = list(),
  robust = list(vcov = "robust"),
  cluster = list(clusters = as.formula(paste0("~", args[5]))),
  stop("weight must be classical, robust or cluster")
))

row_of <- function(model, test) {
  diag <- diagnostics(model)
  row <- diag[diag$test == test, ]
  list(statistic = row$statistic, df = row$df, p_value = row$p_value)
}

result <- list()
model <- suppressWarnings(do.call(ivreg2, base))
result$overid <- row_of(model, "overid")
endog <- split_names(args[6])
if (!is.null(endog)) {
  result$endogeneity <- row_of(suppressWarnings(do.call(ivreg2, c(base, list(endog = endog)))), "endogeneity")
}
orthog <- split_names(args[7])
if (!is.null(orthog)) {
  result$orthog <- row_of(suppressWarnings(do.call(ivreg2, c(base, list(orthog = orthog)))), "orthog")
}
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
