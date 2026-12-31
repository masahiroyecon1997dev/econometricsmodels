#!/usr/bin/env Rscript
# R sandwichによる、OLS・WLSのHAC（Parzen・Quadratic Spectral）の独立クロスチェック。
#
# `vcovHAC`のラグの重みに`kweights`を渡す（`prewhite = FALSE`・`adjust = FALSE`で、小標本
# 補正のない本実装の`hac`と同じ定義）。`kweights`の引数はラグ / bwで、Parzenは
# `bw = 本実装のバンド幅 + 1`、QSは`bw = 本実装のバンド幅`。時間順は行順。
#
# 位置引数: <data.csv> <formula> <kernel: parzen|qs> <bandwidth: 本実装のバンド幅> [<weight列>]

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("usage: Rscript run_sandwich_hac_kernel.R <data.csv> <formula> <kernel> <bandwidth> [<weight>]")
}
suppressMessages(library(sandwich))
suppressMessages(library(jsonlite))

df <- read.csv(args[1], check.names = FALSE)
formula <- as.formula(args[2])
kernel <- switch(args[3], parzen = "Parzen", qs = "Quadratic Spectral", stop("unknown kernel: ", args[3]))
bandwidth <- as.numeric(args[4])
bw <- if (args[3] == "qs") bandwidth else bandwidth + 1

# `lm`の`weights`は式の環境で評価されるので、列として持たせる。
model <- if (length(args) >= 5 && nzchar(args[5])) {
  df$.weight <- df[[args[5]]]
  lm(formula, data = df, weights = .weight)
} else {
  lm(formula, data = df)
}
n <- nobs(model)
weights <- c(1, kweights(seq_len(n - 1) / bw, kernel = kernel))
v <- vcovHAC(model, order.by = seq_len(n), weights = weights, prewhite = FALSE, adjust = FALSE)

names_out <- names(coef(model))
names_out[names_out == "(Intercept)"] <- "const"
b <- setNames(coef(model), names_out)
dimnames(v) <- list(names_out, names_out)
se <- sqrt(diag(v))
df_resid <- df.residual(model)
t_stats <- b / se
crit <- qt(0.975, df_resid)
slopes <- setdiff(names_out, "const")
q <- length(slopes)
f_statistic <- as.numeric(t(b[slopes]) %*% solve(v[slopes, slopes, drop = FALSE]) %*% b[slopes]) / q

as_named <- function(x) as.list(setNames(as.numeric(x), names(x)))
cat(toJSON(list(
  params = as_named(b),
  std_errors = as_named(se),
  cov_params = setNames(lapply(names_out, function(r) as_named(v[r, ])), names_out),
  test_stats = as_named(t_stats),
  p_values = as_named(2 * pt(-abs(t_stats), df_resid)),
  conf_int = setNames(
    lapply(names_out, function(k) c(b[[k]] - crit * se[[k]], b[[k]] + crit * se[[k]])),
    names_out
  ),
  f_statistic = f_statistic,
  f_p_value = pf(f_statistic, q, df_resid, lower.tail = FALSE)
), auto_unbox = TRUE, digits = NA))
