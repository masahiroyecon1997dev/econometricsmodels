#!/usr/bin/env Rscript
# plmによる不均衡パネルの2-way REのクロスチェック用スクリプト。
#
# 不均衡パネルの2-wayでは、plmの変量効果モデルの`vcov`が`σ_ε²`を掛けておらず、F統計量・
# `phtest`も使えない。そこでplmから使うのは、次の値だけ。
#
# - `estimate`: 係数と、`ercomp`の分散成分（σ_ε², σ_u², σ_λ²）・水準ごとの重み（`theta`）。分散成分の推定法は環境変数
#   `PLM_RANDOM_METHOD`（`swar`・`walhus`・`amemiya`）。
# - `dk`: Driscoll-Kraayの共分散。呼び出し側がplmの分散成分から密行列の対称平方根で変換した列
#   （`y`・定数列`c`・説明変数`x0`…・2-way within変換した`w0`…）を受け取り、plmのpooling
#   モデルに`vcovSCC(type = "sss")`を当てる。ハウスマン検定は、`y`を`[1, x, w]`に回帰して
#   `w`の係数をWald検定する（`x - w`が定数になる列と、`lm`が別名として落とす列は外す）。
#
# 使用例:
#   Rscript run_plm_re_two_way_unbalanced_benchmark.R data.csv "y ~ x1 + x2" estimate entity time
#   Rscript run_plm_re_two_way_unbalanced_benchmark.R star.csv "" dk entity time 1

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script_path), "..", "_plm_common.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop(
    "usage: Rscript run_plm_re_two_way_unbalanced_benchmark.R <data.csv> ",
    "<formula> <mode: estimate|dk> <entity_col> <time_col> [maxlag (dk only)]"
  )
}
data_path <- args[1]
formula_str <- args[2]
mode <- args[3]
entity_col <- args[4]
time_col <- args[5]

df <- read.csv(data_path, check.names = FALSE)

suppressMessages(library(plm))
suppressMessages(library(sandwich))
suppressMessages(library(jsonlite))
pdf <- pdata.frame(df, index = c(entity_col, time_col))
row.names(pdf) <- NULL

if (mode == "estimate") {
  model <- plm(
    as.formula(formula_str),
    data = pdf,
    model = "random",
    effect = "twoways",
    random.method = Sys.getenv("PLM_RANDOM_METHOD", "swar")
  )
  components <- ercomp(model)
  sigma2 <- components$sigma2
  # 重みは観測ごとのベクトル（名前は個体・時点）で返るので、水準ごとの値にする。
  per_level <- function(v) as.list(v[!duplicated(names(v))])
  result <- list(
    theta_entity = per_level(components$theta$id),
    theta_time = per_level(components$theta$time),
    params = as.list(coef(model)),
    sigma2_eps = unname(sigma2["idios"]),
    sigma2_u = unname(sigma2["id"]),
    sigma2_lambda = unname(sigma2["time"])
  )
} else if (mode == "dk") {
  maxlag <- as.integer(args[6])
  x_names <- grep("^x[0-9]+$", names(df), value = TRUE)
  w_names <- grep("^w[0-9]+$", names(df), value = TRUE)
  vc_fun <- plm_vcov_function("dk", maxlag)

  main <- plm(
    as.formula(paste("y ~ 0 + c +", paste(x_names, collapse = " + "))),
    data = pdf,
    model = "pooling"
  )
  vc <- vc_fun(main)
  coefs <- coef(main)
  result <- list(
    params = as.list(coefs),
    std_errors = as.list(sqrt(diag(vc))),
    cov_params = plm_cov_params(vc, names(coefs)),
    hausman_statistic = NA,
    hausman_df = NA,
    hausman_p_value = NA
  )

  keep <- Filter(function(w) {
    x <- df[[sub("^w", "x", w)]]
    d <- x - df[[w]]
    (max(d) - min(d)) > 1e-9 * max(1, max(abs(x)))
  }, w_names)
  if (length(keep) > 0) {
    aux <- plm(
      as.formula(paste("y ~", paste(c(x_names, keep), collapse = " + "))),
      data = pdf,
      model = "pooling"
    )
    idx <- match(keep, names(coef(aux)))
    idx <- idx[!is.na(idx)]
    if (length(idx) > 0) {
      aux_vc <- vc_fun(aux)[idx, idx, drop = FALSE]
      beta <- coef(aux)[idx]
      stat <- as.numeric(crossprod(beta, solve(aux_vc, beta)))
      result$hausman_statistic <- stat
      result$hausman_df <- length(idx)
      result$hausman_p_value <- pchisq(stat, df = length(idx), lower.tail = FALSE)
    }
  }
} else {
  stop(paste("unknown mode:", mode))
}
cat(toJSON(result, auto_unbox = TRUE, digits = NA, null = "null"))
