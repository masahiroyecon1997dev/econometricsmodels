#!/usr/bin/env Rscript
# plmによる、説明変数の無いRE（`y ~ 1`）のクロスチェック用スクリプト。
#
# 推定法は`random.method = "walhus"`に固定する。`swar`と`amemiya`は、説明変数の無いwithin回帰を
# 作れず`empty model`で失敗するため（Swamy-Aroraはlinearmodelsと手計算を参照にする。このモデルでは
# Wallace-HussainとAmemiyaは同じ値になる）。
#
# 係数の共分散と自由度の規約は他のplmスクリプトと同じ（`_plm_common.R`）。F統計量は傾きが無いので
# 出さない。
#
# 使用例:
#   Rscript run_plm_re_null_model.R data.csv "y ~ 1" classical entity time individual
#   Rscript run_plm_re_null_model.R data.csv "y ~ 1" dk entity time twoways 1

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script_path), "..", "_plm_common.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  stop(
    "usage: Rscript run_plm_re_null_model.R <data.csv> <formula> ",
    "<cov_type: classical|hc1|hc2|hc3|cluster|dk> <entity_col> <time_col> ",
    "<effect: individual|twoways> [maxlag (dk only)]"
  )
}
data_path <- args[1]
formula_str <- args[2]
cov_type <- tolower(args[3])
entity_col <- args[4]
time_col <- args[5]
effect <- args[6]

df <- read.csv(data_path, check.names = FALSE)

suppressMessages(library(plm))
suppressMessages(library(sandwich))
pdf <- pdata.frame(df, index = c(entity_col, time_col))

model <- plm(
  as.formula(formula_str),
  data = pdf,
  model = "random",
  effect = effect,
  random.method = "walhus"
)

maxlag <- if (length(args) >= 7) as.integer(args[7]) else NA
vc <- plm_vcov_function(cov_type, maxlag)(model)
t_df <- plm_t_df(
  cov_type,
  df.residual(model),
  length(unique(df[[entity_col]])),
  length(unique(df[[time_col]]))
)

coefs <- coef(model)
ses <- setNames(sqrt(diag(vc)), names(coefs))
inference <- plm_t_inference(coefs, ses, t_df)

sigma2 <- ercomp(model)$sigma2

library(jsonlite)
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
  sigma2_eps = unname(sigma2["idios"]),
  sigma2_u = unname(sigma2["id"])
)
if (effect == "twoways") {
  result$sigma2_lambda <- unname(sigma2["time"])
}
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
