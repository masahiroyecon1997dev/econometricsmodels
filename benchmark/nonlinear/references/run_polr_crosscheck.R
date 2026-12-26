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
#
# 限界効果（margeff、主リファレンス）: marginaleffects の avg_slopes（overall）・slopes（mean/median、
# datagrid の FUN_numeric・FUN_integer・FUN_binary を全て指定する。既定では整数の列を丸め、0/1 の列を
# 最頻値にするので、mean の代表点が他の列の効果ごとずれる）に type = "probs" と
# 上の vc を渡す。行は（説明変数, カテゴリ）で、`group` がカテゴリのコード。
# - **vc には名前を付けて渡す**: marginaleffects は polr の係数を（閾値, 傾き）の順に並べるので、名前の無い
#   行列は（傾き, 閾値）の順の vc とずれ、警告だけで誤った SE になる。
# - **0/1 の列は +1 ずらしたモデルで評価する**: marginaleffects は値が 0/1 の列を、無効にする引数なしに
#   離散差分（1 - 0）で計算する（本実装は全列を微分する）。0/1 の列を +1 ずらすと連続の列として扱われ、
#   傾きは同じで閾値が `τ' = τ + Σβ_m`（ずらした列の和）になる。`T` をこの線形写像として、推定値 `T·θ` を
#   start に `maxit = 0` で polr を作り（再最適化しないので推定値は厳密に一致する）、共分散は `T vc T'`。
#   微分は列の平行移動で変わらず、mean・median の代表点もずれた分だけ動くので、効果と SE は元のモデルと同じ。
# - 数値微分の刻み: 効果は変数ごとに `eps = margeff_eps_sd_factor·sd(x)`、デルタ法のヤコビアンは
#   `numderiv = list("fdcenter", eps = margeff_numderiv_eps)`。run_glm_crosscheck.R の設定（1e-5·sd・既定の
#   numderiv）では SE の相対誤差が 4e-3〜0.12（30 カテゴリでは 3.3）になる。
# 限界効果（margeff_erer、クロスチェック）: erer::ocME（解析的なデルタ法）。代表点は平均だけで、共分散は
# vcov(polr)（ginv）を自分で呼ぶので classical のときだけ出す。rev.dum = FALSE（既定は 0/1 の列を離散差分に
# 置き換える）、digits は丸めないよう大きくする。p 値は t 分布なので出さない。説明変数が 1 つだとエラーに
# なるので、そのときは null。

suppressPackageStartupMessages(suppressMessages({
  library(MASS)
  library(sandwich)
  library(jsonlite)
  library(marginaleffects)
  library(erer)
}))

polr_settings <- list(
  ndeps = 1e-5,
  reltol = 1e-15,
  maxit = 10000L,
  refit_rel_change_tol = 1e-13,
  max_refit = 100L,
  margeff_eps_sd_factor = 1e-4,
  margeff_numderiv_eps = 1e-4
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

# 限界効果（ファイル冒頭のコメント参照）。
binary_cols <- x_cols[vapply(x_cols, function(v) all(d[[v]] %in% c(0, 1)), logical(1))]
shift_map <- diag(p)
for (v in binary_cols) shift_map[k + seq_len(q), match(v, x_cols)] <- 1
model_me <- model
if (length(binary_cols)) {
  d_me <- d
  d_me[binary_cols] <- d_me[binary_cols] + 1
  est_me <- drop(shift_map %*% est)
  model_me <- suppressWarnings(polr(
    formula, data = d_me, method = polr_method, start = est_me,
    control = list(maxit = 0L)
  ))
  # 閾値は polr の内部で log 増分を往復するので、丸め誤差だけ許す。
  start_gap <- max(abs(c(coef(model_me), model_me$zeta) - est_me) / pmax(abs(est_me), 1))
  if (start_gap > 1e-13) stop(paste("polr(maxit = 0) moved the estimates:", start_gap))
}
vc_named <- shift_map %*% vc %*% t(shift_map)
dimnames(vc_named) <- list(param_names, param_names)
margeff_args <- function(v) {
  list(
    model_me,
    variables = v,
    vcov = vc_named,
    type = "probs",
    eps = polr_settings$margeff_eps_sd_factor * sd(d[[v]]),
    numderiv = list("fdcenter", eps = polr_settings$margeff_numderiv_eps),
    conf_level = confidence_level
  )
}
format_ordered_margeff <- function(me_df) {
  out <- list()
  for (i in seq_len(nrow(me_df))) {
    term <- as.character(me_df$term[i])
    if (is.null(out[[term]])) out[[term]] <- list()
    out[[term]][[as.character(me_df$group[i])]] <- list(
      effect = me_df$estimate[i],
      std_error = me_df$std.error[i],
      test_stat = me_df$statistic[i],
      p_value = me_df$p.value[i],
      conf_lower = me_df$conf.low[i],
      conf_upper = me_df$conf.high[i]
    )
  }
  out
}
margeff_by_var <- function(call_fun) {
  format_ordered_margeff(as.data.frame(do.call(rbind, lapply(x_cols, call_fun))))
}
at_point <- function(fun) {
  function(v) {
    do.call(slopes, c(margeff_args(v), list(
      newdata = datagrid(model = model_me, FUN_numeric = fun, FUN_integer = fun,
                         FUN_binary = fun)
    )))
  }
}
margeff <- list(
  overall = margeff_by_var(function(v) do.call(avg_slopes, margeff_args(v))),
  mean = margeff_by_var(at_point(mean)),
  median = margeff_by_var(at_point(median))
)

margeff_erer <- NA  # JSON の null（NULL は {} になる）
if (cov_type == "classical" && k >= 2L) {
  me <- ocME(w = model, rev.dum = FALSE, digits = 15)$out
  margeff_erer <- list()
  for (v in x_cols) {
    margeff_erer[[v]] <- list()
    for (j in seq_along(codes)) {
      tab <- me[[paste0("ME.", j)]]
      margeff_erer[[v]][[code_names[j]]] <- list(
        effect = unname(tab[v, "effect"]),
        std_error = unname(tab[v, "error"])
      )
    }
  }
}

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
  new_x = as.list(new_x),
  margeff = margeff,
  margeff_erer = margeff_erer
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
