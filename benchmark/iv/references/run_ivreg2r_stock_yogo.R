#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）の`diagnostics()`が返すStock-Yogo（2005）の臨界値表（IVの相対バイアスとサイズ）。
#
# 臨界値は内生変数の数nと除外操作変数の数K2だけで決まり、データに依らない。そこで各（n, K2）に、
# 識別される合成データの2SLSを`ivreg2`で当て、`weak_id_sy`の行を読む。表に無いセルは行が出ない（NAではなく
# 行が無い）ので、`null`にする。水準は`threshold`の文字列（"5%"等）から小数にする。
#
# 位置引数: <最大のn> <最大のK2>
# 出力: `{"cells": [{"n_endog", "n_excluded", "bias": {"0.05": 値|null, ...}, "size": {...}}, ...]}`

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript run_ivreg2r_stock_yogo.R <max_n_endog> <max_n_excluded>")
max_n <- as.integer(args[1])
max_k2 <- as.integer(args[2])

suppressMessages(library(ivreg2r))
suppressMessages(library(jsonlite))

levels_of <- list(
  bias = c("5%" = "0.05", "10%" = "0.1", "20%" = "0.2", "30%" = "0.3"),
  size = c("10%" = "0.1", "15%" = "0.15", "20%" = "0.2", "25%" = "0.25")
)
type_of <- c(bias = "IV relative bias", size = "IV size")

# 識別される合成データ。内生変数jは操作変数j（K2より多ければ巡回）と誤差に依り、操作変数は互いに独立。
fit_cell <- function(n_endog, k2) {
  set.seed(1000 * n_endog + k2)
  n <- 500
  z <- matrix(rnorm(n * k2), n, k2)
  colnames(z) <- paste0("z", seq_len(k2))
  d <- data.frame(z, x1 = rnorm(n))
  u <- rnorm(n)
  for (j in seq_len(n_endog)) {
    d[[paste0("e", j)]] <- 0.6 * z[, ((j - 1) %% k2) + 1] + 0.3 * rnorm(n) + 0.3 * u
  }
  d$y <- 0.5 * d$x1 + u
  f <- as.formula(paste0(
    "y ~ x1 | ", paste0("e", seq_len(n_endog), collapse = " + "),
    " | ", paste(colnames(z), collapse = " + ")
  ))
  suppressWarnings(ivreg2(f, data = d))
}

pick <- function(table, kind) {
  out <- setNames(as.list(rep(NA_real_, 4)), unname(levels_of[[kind]]))
  rows <- table[table$type == type_of[[kind]], , drop = FALSE]
  if (!all(rows$threshold %in% names(levels_of[[kind]]))) {
    stop("unexpected thresholds in weak_id_sy: ", paste(rows$threshold, collapse = ", "))
  }
  for (i in seq_len(nrow(rows))) {
    out[[levels_of[[kind]][[rows$threshold[i]]]]] <- rows$critical_value[i]
  }
  out
}

cells <- list()
for (n_endog in seq_len(max_n)) {
  for (k2 in n_endog:max_k2) {
    table <- as.data.frame(fit_cell(n_endog, k2)$diagnostics$weak_id_sy)
    cells[[length(cells) + 1]] <- list(
      n_endog = n_endog, n_excluded = k2,
      bias = pick(table, "bias"), size = pick(table, "size")
    )
  }
}
# 表の型の名前や形式が変わって全セルが空になっても、黙って`null`を書かない。
if (!any(vapply(cells, function(c) !is.na(c$size[[1]]) || !is.na(c$bias[[1]]), logical(1)))) {
  stop("no critical value was read from weak_id_sy (did the table labels change?)")
}
out <- list(
  ivreg2r_version = as.character(packageVersion("ivreg2r")),
  cells = cells
)
cat(toJSON(out, auto_unbox = TRUE, digits = NA, na = "null"))
