#!/usr/bin/env Rscript
# Driscoll-Kraay型パネルHACのカーネル（Parzen・Quadratic Spectral）の独立クロスチェック
# （plm＋sandwich）。
#
# `plm::vcovSCC`はラグの重みを関数`wj(j, maxlag)`で受け取るので、`sandwich::kweights`の
# カーネルを渡す（重みの定義式はこのスクリプトに書かない）。
#
# - parzen: `kweights(j / (L + 1), "Parzen")`、`maxlag = L`（`L`は整数）
# - qs: `kweights(j / L, "Quadratic Spectral")`、`maxlag = T - 1`（打ち切りが無い。`L`は非整数も取る）
#
# ## modelと小標本補正（Bartlettの各スクリプトと同じ規約）
#
# - fe（1-way within）: `vcovSCC(type = "HC0")`に`T/(T-1) · (n-1)/(n-k-G)`を手計算で掛ける
#   （`run_plm_fe_benchmark.R`）。
# - re（Swamy-Aroraの変量効果）: `vcovSCC(type = "sss")`（`run_plm_benchmark.R`）。
# - fe_iv（1-way within の操作変数推定）: `vcovSCC(type = "HC0")`に同じ補正を掛ける
#   （`run_plm_fe_iv_benchmark.R`）。
# - hausman: `phtest(method = "aux", vcov = vcovSCC(type = "sss"))`
#   （`run_plm_hausman_benchmark.R`）。
#
# t検定の自由度は`T-1`。F（Wald/q）は`pwaldtest(test = "F", vcov = vc)`の統計量で、p値は
# 同じ分母自由度から`pf()`で計算し直す。
#
# 事前準備: plm・sandwich・jsonlite（.devcontainer/Dockerfileに導入済み）
#
# 使用例:
#   Rscript run_plm_dk_kernel.R data.csv "y ~ x1 + x2" fe parzen entity time 2

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script_path), "..", "_plm_common.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 7) {
  stop(
    "usage: Rscript run_plm_dk_kernel.R <data.csv> <formula> ",
    "<model: fe|re|fe_iv|hausman> <kernel: parzen|qs> <entity_col> <time_col> <bandwidth>"
  )
}
data_path <- args[1]
formula_str <- args[2]
model_name <- args[3]
kernel <- args[4]
entity_col <- args[5]
time_col <- args[6]
bandwidth <- as.numeric(args[7])

df <- read.csv(data_path, check.names = FALSE)

suppressMessages(library(plm))
suppressMessages(library(sandwich))
suppressMessages(library(jsonlite))
pdf <- pdata.frame(df, index = c(entity_col, time_col))

n_obs <- nrow(df)
n_groups <- length(unique(df[[entity_col]]))
n_periods <- length(unique(df[[time_col]]))

if (kernel == "parzen") {
  maxlag <- bandwidth
  wj <- function(j, maxlag) kweights(j / (bandwidth + 1), "Parzen")
} else if (kernel == "qs") {
  stopifnot(bandwidth > 0)
  maxlag <- n_periods - 1
  wj <- function(j, maxlag) kweights(j / bandwidth, "Quadratic Spectral")
} else {
  stop(paste("unknown kernel:", kernel))
}
scc <- function(x, type) vcovSCC(x, type = type, maxlag = maxlag, wj = wj)

if (model_name == "hausman") {
  ph <- phtest(
    as.formula(formula_str),
    data = pdf,
    method = "aux",
    effect = "individual",
    vcov = function(x) scc(x, "sss")
  )
  cat(toJSON(list(
    hausman_statistic = as.numeric(ph$statistic),
    hausman_df = as.numeric(ph$parameter),
    hausman_p_value = as.numeric(ph$p.value)
  ), auto_unbox = TRUE, digits = NA))
  quit(status = 0)
}

model <- if (model_name == "re") {
  plm(as.formula(formula_str), data = pdf, model = "random")
} else {
  plm(as.formula(formula_str), data = pdf, model = "within")
}
coefs <- coef(model)

vc <- if (model_name == "re") {
  scc(model, "sss")
} else {
  scc(model, "HC0") * (n_periods / (n_periods - 1)) *
    ((n_obs - 1) / (n_obs - length(coefs) - n_groups))
}
t_df <- n_periods - 1

ses <- sqrt(diag(vc))
inference <- plm_t_inference(coefs, ses, t_df)
result <- list(
  params = as.list(coefs),
  std_errors = as.list(ses),
  cov_params = plm_cov_params(vc, names(coefs)),
  test_stats = as.list(inference$test_stats),
  p_values = as.list(inference$p_values),
  conf_int = mapply(
    function(lo, hi) list(lo, hi),
    inference$conf_lower,
    inference$conf_upper,
    SIMPLIFY = FALSE
  ),
  stat_df = t_df
)

# F統計量（FE・RE）。plmの操作変数モデルのF検定は対象外（主リファレンス側で計算する）。
if (model_name != "fe_iv") {
  # pwaldtestは`vcov`にclusterの属性が無いと分母自由度を調整しない旨の警告を出す。
  # p値は下で`t_df`から計算し直すため無視する。
  wald_f <- suppressWarnings(pwaldtest(model, test = "F", vcov = vc))
  result$f_statistic <- unname(wald_f$statistic)
  result$f_p_value <- unname(pf(
    wald_f$statistic,
    as.numeric(wald_f$parameter[1]),
    t_df,
    lower.tail = FALSE
  ))
}
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
