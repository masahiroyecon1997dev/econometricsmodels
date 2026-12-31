#!/usr/bin/env Rscript
# plmによるRE（変量効果）の`residuals`のクロスチェック用スクリプト。
#
# `residuals(model)`は、plmが変量効果モデルで返す準偏差変換後の回帰の残差
# （`y* - X*b`）。本実装の`residuals`と同じ量で、`y - Xb`ではない。
# 分散成分の推定法は`swar`（本実装の既定）。
#
# 引数の契約は他のplmスクリプトと同じ位置（`<data.csv> <formula> <effect>`）で、3番目に
# `cov_type`の代わりに`oneway`か`twoways`を取る（残差は`cov_type`に依らない）。
#
# 出力: 行ごとの残差`residuals`（CSVの行の順）。
#
# 使用例:
#   Rscript run_plm_re_residuals.R data.csv "y ~ x1 + x2" twoways entity time

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("usage: Rscript run_plm_re_residuals.R <data.csv> <formula> ",
       "<effect: oneway|twoways> <entity_col> <time_col>")
}
data_path <- args[1]
formula_str <- args[2]
effect <- if (args[3] == "oneway") "individual" else "twoways"
entity_col <- args[4]
time_col <- args[5]

suppressMessages(library(plm))
suppressMessages(library(jsonlite))
df <- read.csv(data_path, check.names = FALSE)
keys <- paste(df[[entity_col]], df[[time_col]], sep = "-")
if (anyDuplicated(keys)) stop("(entity, time) is not unique")

pdf <- pdata.frame(df, index = c(entity_col, time_col))
model <- plm(as.formula(formula_str), data = pdf, model = "random",
             effect = effect, random.method = "swar")
res <- residuals(model)
# plmは行を並べ替えることがあるので、名前（"entity-time"）でCSVの行の順に戻す。
res <- as.numeric(res[match(keys, names(res))])
if (anyNA(res)) stop("residuals could not be matched to the rows")

cat(toJSON(list(residuals = res), digits = NA, auto_unbox = TRUE))
