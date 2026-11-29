# OrderedLogit・OrderedProbit のクロスチェック（および hc1・opg の主リファレンス）: MASS::polr + sandwich。
#
# 使い方:
#   Rscript run_polr_crosscheck.R <csv> <cov_type> [<cluster列>] [--confidence-level=X] [--link=logit|probit]
#   Rscript run_polr_crosscheck.R --settings
#
# CSV は列 y（順序のコード、整数）と説明変数の列を持つ（cluster のときはクラスター列も）。
# 説明変数はクラスター列以外の y 以外の全列。結果は JSON で標準出力に書く。
# --link は潜在誤差の分布（既定 logit。polr の method の "logistic"・"probit"）。設定はリンクによらず同じで、
# probit でも SE は本実装と 2e-6 以内で一致する（estfun.polr はリンクの mu.eta を使うのでリンクに依らない）。
#
# **polr の設定**（参照値の精度のため。`polr_settings` に集約し `--settings` で出す）:
# - polr の Hessian は `optim(hessian = TRUE)` が、log 増分のパラメータ（τ_1 と log(τ_j - τ_{j-1})）で
#   polr 自身の解析勾配を差分したもの。既定の差分幅 `ndeps = 1e-3` では SE が本実装と 1e-7 程度ずれるので、
#   `ndeps = 1e-5` に締める（polr の勾配のままで、Hessian の式を自前で書かない）。
# - polr の最適化は BFGS 固定で、`reltol` を締めても点推定が 1e-7〜1e-6 で止まる。`start` に前回の
#   推定値を渡す再 fit を、係数の最大相対変化が `refit_rel_change_tol` を下回るか `max_refit` 回まで
#   繰り返す（Logit/Probit の `run_glm_crosscheck.R` と同じ考え方）。止まらなかった分は許容誤差で吸収する。
# - 共分散は `vcov.polr` と同じヤコビアン（log 増分 → 直接の τ）で `A H^{-1} A'` を作るが、`ginv` の代わりに
#   `solve` を使う。`ginv` は特異値を `sqrt(.Machine$double.eps)` の相対閾値で落とすので、平均の大きい列
#   （large_means）で Hessian の条件数が大きいと SE が壊れる。式は vcov.polr の本体と同じ 5 行で、
#   違いは逆行列の取り方だけ。
#
# cov_type ごとの共分散（本実装の定義に揃える。docs/methods/ordered-logit 参照）:
# - classical: 上記の A H^{-1} A'（観測情報行列の逆）。
# - hc0 / hc1: sandwich(bread. = n·classical, meat. = meat(adjust = FALSE/TRUE))。
#   `bread.polr` は vcov.polr（ginv）を使うので、bread は上の classical から渡す。
#   hc1 の補正 n/(n-k) の k は estfun の列数（傾き + 閾値の総数）で本実装と同じ。
# - opg: vcovOPG（estfun.polr の解析スコアの外積の逆。Hessian を使わない）。
# - cluster: sandwich(bread. = n·classical, meat. = meatCL(type = "HC1", cadjust = TRUE))
#   = G/(G-1)·(n-1)/(n-k) 倍（本実装・statsmodels と同じ補正）。
#
# z 統計量・p 値・信頼区間は、coef(polr) が閾値を含まないので coeftest を使わず
# est/se・2Φ(-|z|)・est ± z_{1-α/2}·se で作る（正規分布、本実装と同じ）。
# AIC・BIC は polr の logLik（df = 傾き + 閾値）から AIC()/BIC() でそのまま取る。
# 帰無対数尤度は閾値だけのモデル polr(y ~ 1)。

suppressPackageStartupMessages({
  library(MASS)
  library(sandwich)
  library(jsonlite)
})

polr_settings <- list(
  ndeps = 1e-5,
  reltol = 1e-15,
  maxit = 10000L,
  refit_rel_change_tol = 1e-13,
  max_refit = 100L
)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1 && args[1] == "--settings") {
  cat(toJSON(polr_settings, auto_unbox = TRUE, digits = NA))
  quit(status = 0)
}

conf_flag <- grep("^--confidence-level=", args, value = TRUE)
confidence_level <- if (length(conf_flag)) {
  as.numeric(sub("^--confidence-level=", "", conf_flag))
} else {
  0.95
}
args <- setdiff(args, conf_flag)
link_flag <- grep("^--link=", args, value = TRUE)
link <- if (length(link_flag)) sub("^--link=", "", link_flag) else "logit"
polr_method <- switch(link, logit = "logistic", probit = "probit",
                      stop(paste("unknown link:", link)))
args <- setdiff(args, link_flag)
csv_path <- args[1]
cov_type <- args[2]
cluster_col <- if (length(args) >= 3) args[3] else NULL

d <- read.csv(csv_path, stringsAsFactors = FALSE)
codes <- sort(unique(d$y))
d$y <- factor(d$y, levels = codes, ordered = TRUE)
x_cols <- setdiff(names(d), c("y", cluster_col))
formula <- as.formula(paste("y ~", paste(x_cols, collapse = " + ")))
q <- length(codes) - 1L
k <- length(x_cols)
p <- k + q

ctrl <- list(
  reltol = polr_settings$reltol,
  maxit = polr_settings$maxit,
  ndeps = rep(polr_settings$ndeps, p)
)
fit_polr <- function(start = NULL) {
  if (is.null(start)) {
    polr(formula, data = d, Hess = TRUE, method = polr_method, control = ctrl)
  } else {
    polr(formula, data = d, Hess = TRUE, method = polr_method, control = ctrl,
         start = start)
  }
}

model <- fit_polr()
refit_count <- 0L
refit_max_rel_change <- NA_real_
for (r in seq_len(polr_settings$max_refit)) {
  old <- c(coef(model), model$zeta)
  model <- fit_polr(start = old)
  new <- c(coef(model), model$zeta)
  refit_count <- r
  refit_max_rel_change <- max(abs(new - old) / pmax(abs(new), 1e-300))
  if (refit_max_rel_change < polr_settings$refit_rel_change_tol) break
}

est <- c(coef(model), model$zeta)
param_names <- c(names(coef(model)), names(model$zeta))
n <- nrow(d)

log_increment_jacobian <- function(theta) {
  m <- length(theta)
  e <- exp(theta)
  mat <- matrix(0, m, m)
  mat[, 1L] <- 1
  if (m >= 2L) for (i in 2L:m) mat[i:m, i] <- e[i]
  mat
}
theta <- c(model$zeta[1L], log(diff(model$zeta)))
A <- diag(p)
A[k + seq_len(q), k + seq_len(q)] <- log_increment_jacobian(theta)
vc_classical <- A %*% solve(model$Hessian) %*% t(A)
bread_obs <- n * vc_classical

vc <- switch(
  cov_type,
  classical = vc_classical,
  hc0 = sandwich(model, bread. = bread_obs, meat. = meat(model, adjust = FALSE)),
  hc1 = sandwich(model, bread. = bread_obs, meat. = meat(model, adjust = TRUE)),
  opg = vcovOPG(model),
  cluster = sandwich(
    model,
    bread. = bread_obs,
    meat. = meatCL(model, cluster = d[[cluster_col]], type = "HC1",
                   cadjust = TRUE)
  ),
  stop(paste("unknown cov_type:", cov_type))
)
vc <- unname(as.matrix(vc))
se <- sqrt(diag(vc))
z <- est / se
crit <- qnorm(1 - (1 - confidence_level) / 2)

named <- function(v) setNames(as.list(unname(v)), param_names)
cov_list <- lapply(seq_len(p), function(i) named(vc[i, ]))
names(cov_list) <- param_names

ll <- as.numeric(logLik(model))
null_model <- polr(y ~ 1, data = d, method = polr_method,
                   control = list(reltol = polr_settings$reltol,
                                  maxit = polr_settings$maxit))
ll_null <- as.numeric(logLik(null_model))
lr <- 2 * (ll - ll_null)

# 的中表: polr の predict(type = "class")（最大確率のカテゴリ）と実際のカテゴリのクロス集計。
# 予測されなかったカテゴリの列も 0 で残す（levels を揃えた table）。
predicted_class <- predict(model, type = "class")
tab <- table(factor(d$y, levels = codes), factor(predicted_class, levels = codes))
pred_table <- lapply(seq_along(codes), function(i) {
  row <- list(actual = codes[i])
  for (j in seq_along(codes)) row[[paste0("predicted_", codes[j])]] <- tab[i, j]
  row
})

probs <- predict(model, type = "probs")
code_names <- as.character(codes)
by_code <- function(mat) {
  out <- lapply(seq_along(codes), function(j) unname(mat[, j]))
  names(out) <- code_names
  out
}
# new_data: 各説明変数の平均 ± 1 標準偏差（Logit/Probit の run_glm_crosscheck.R と同じ形）。
means <- sapply(d[x_cols], mean)
sds <- sapply(d[x_cols], sd)
new_x <- as.data.frame(rbind(means - sds, means, means + sds))
names(new_x) <- x_cols
probs_new <- predict(model, newdata = new_x, type = "probs")

result <- list(
  params = named(est),
  std_errors = named(se),
  test_stats = named(z),
  p_values = named(2 * pnorm(-abs(z))),
  conf_low = named(est - crit * se),
  conf_high = named(est + crit * se),
  cov_params = cov_list,
  log_likelihood = ll,
  log_likelihood_null = ll_null,
  lr_statistic = lr,
  lr_p_value = pchisq(lr, df = k, lower.tail = FALSE),
  pseudo_r_squared = 1 - ll / ll_null,
  aic = AIC(model),
  bic = BIC(model),
  n_obs = n,
  converged = model$convergence == 0L,
  refit_count = refit_count,
  refit_max_rel_change = refit_max_rel_change,
  pred_table = pred_table,
  predict_head = by_code(probs[seq_len(min(10L, n)), , drop = FALSE]),
  predict_sum = setNames(as.list(unname(colSums(probs))), code_names),
  predict_new_data = by_code(probs_new),
  new_x = as.list(new_x)
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
