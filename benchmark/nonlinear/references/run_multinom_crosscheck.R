# MultinomialLogit のクロスチェック（および hc1・opg の主リファレンス）: nnet::multinom + sandwich。
#
# 使い方:
#   Rscript run_multinom_crosscheck.R <csv> <cov_type> [<cluster列>] [--confidence-level=X]
#     [--base=CODE] [--no-intercept]
#   Rscript run_multinom_crosscheck.R --settings
#
# CSV は列 y（カテゴリのコード、整数）と説明変数の列を持つ（cluster のときはクラスター列も）。
# 説明変数はクラスター列以外の y 以外の全列。基準カテゴリは最小のコード（--base で relevel する）。
# 結果は JSON で標準出力に書く。パラメータの名前は "<コード>:<列>"（切片は "<コード>:const"）で、
# 基準以外のコードの昇順が外側。
#
# **multinom の設定**（`multinom_settings`。`--settings` で出す）: nnet の最適化は BFGS で、収束許容を
# 締めても点推定が 1e-7〜1e-6 で止まる。そこから Newton の仕上げ（θ ← θ + H⁻¹·Σ sᵢ。H は nnet の
# 解析的な観測情報行列、sᵢ は estfun.multinom のスコア）を、変化が `polish_rel_change_tol`（SE に対する
# 相対）を下回るか `max_polish` 回まで繰り返す（`polish_count`・`polish_max_rel_change` に記録する）。
# 仕上げた係数のモデルは `multinom(Wts = , maxit = 0)` で作る。
#
# cov_type ごとの共分散（本実装の定義に揃える）:
# - classical: 観測情報行列の逆 solve(model$Hessian)。vcov.multinom は小さい固有値を落とす擬似逆行列
#   なので、平均の大きい列（large_means）で SE が壊れる。
# - hc0 / hc1: sandwich(bread. = n·classical, meat. = meat(adjust = FALSE/TRUE))。
#   hc1 の補正 n/(n-p) の p は estfun の列数（全カテゴリの係数の総数）で本実装と同じ。
# - opg: vcovOPG（estfun.multinom の解析スコアの外積の逆。Hessian を使わない）。
# - cluster: sandwich(bread. = n·classical, meat. = meatCL(type = "HC1", cadjust = TRUE))
#   = G/(G-1)·(n-1)/(n-p) 倍。
#
# z 統計量・p 値・信頼区間は est/se・2Φ(-|z|)・est ± z_{1-α/2}·se（正規分布、本実装と同じ）。
# AIC・BIC は multinom の logLik（df = 係数の総数）から AIC()/BIC() で取る。帰無対数尤度は
# 切片だけのモデル multinom(y ~ 1)。
#
# 限界効果は marginaleffects の avg_slopes（overall）・slopes（mean/median。datagrid の
# FUN_numeric・FUN_integer・FUN_binary を全て指定する）に type = "probs" と上の vc（名前付き）を渡す。
# 行は（説明変数, カテゴリ）で、`group` がカテゴリのコード。
# - **列を平均0にずらしたモデルで評価する**（切片があるとき）: 微分は列の平行移動で変わらず、代表点も
#   ずれた分だけ動くので、効果と SE は元のモデルと同じ。傾きは同じで、切片が `a' = a + Σb_v·mean(v)` になる。
#   理由は2つ: marginaleffects は値が 0/1 の列を無効にできない離散差分で計算する（本実装は全列を微分する）
#   ことと、平均の大きい列（large_means）では数値微分のデルタ法の SE が 1e-4 程度ずれること。
#   切片が無いと同じモデルにならないので、切片なしではずらさない（0/1 の列との組は扱わない）。
# - 数値微分の刻み: run_polr_crosscheck.R と同じ（効果は `margeff_eps_sd_factor·sd(x)`、デルタ法の
#   ヤコビアンは中心差分 `margeff_numderiv_eps`）。

suppressPackageStartupMessages(suppressMessages({
  library(nnet)
  library(sandwich)
  library(jsonlite)
  library(marginaleffects)
}))

multinom_settings <- list(
  reltol = 1e-16,
  abstol = 0,
  maxit = 10000L,
  polish_rel_change_tol = 1e-10,
  max_polish = 10L,
  margeff_eps_sd_factor = 1e-4,
  margeff_numderiv_eps = 1e-4
)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1 && args[1] == "--settings") {
  cat(toJSON(multinom_settings, auto_unbox = TRUE, digits = NA))
  quit(status = 0)
}

take_flag <- function(prefix) {
  hit <- grep(paste0("^", prefix), args, value = TRUE)
  args <<- setdiff(args, hit)
  if (length(hit)) sub(paste0("^", prefix), "", hit) else NULL
}
level_flag <- take_flag("--confidence-level=")
confidence_level <- if (is.null(level_flag)) 0.95 else as.numeric(level_flag)
base_flag <- take_flag("--base=")
no_intercept <- !is.null(take_flag("--no-intercept"))
csv_path <- args[1]
cov_type <- args[2]
cluster_col <- if (length(args) >= 3) args[3] else NULL

d <- read.csv(csv_path, stringsAsFactors = FALSE, check.names = FALSE)
codes <- sort(unique(d$y))
base <- if (is.null(base_flag)) codes[1] else as.integer(base_flag)
equations <- codes[codes != base]
d$y <- relevel(factor(d$y, levels = codes), ref = as.character(base))
x_cols <- setdiff(names(d), c("y", cluster_col))
rhs <- paste(x_cols, collapse = " + ")
formula <- as.formula(paste("y ~", rhs, if (no_intercept) "- 1" else ""))
n <- nrow(d)

classical_cov <- function(m) solve(m$Hessian)

fit_multinom <- function(data) {
  fit_args <- list(
    formula, data = data, trace = FALSE, Hess = TRUE,
    reltol = multinom_settings$reltol, abstol = multinom_settings$abstol,
    maxit = multinom_settings$maxit
  )
  model <- do.call(multinom, fit_args)
  converged <- model$convergence == 0L
  polish_count <- 0L
  max_rel_change <- NA_real_
  for (r in seq_len(multinom_settings$max_polish)) {
    v <- classical_cov(model)
    step <- drop(v %*% colSums(estfun(model)))
    max_rel_change <- max(abs(step) / sqrt(diag(v)))
    if (max_rel_change < multinom_settings$polish_rel_change_tol) break
    # wts はカテゴリごとに（bias, モデル行列の列）で、基準カテゴリと bias は 0 のまま。
    weights <- matrix(model$wts, nrow = length(codes), byrow = TRUE)
    weights[-1L, -1L] <- weights[-1L, -1L] +
      matrix(step, nrow = length(codes) - 1L, byrow = TRUE)
    fit_args$Wts <- as.vector(t(weights))
    fit_args$maxit <- 0L
    model <- do.call(multinom, fit_args)
    polish_count <- r
  }
  # marginaleffects・sandwich が呼び直す式の中身を、呼び出し時の値に固定する。
  model$call$formula <- formula
  list(model = model, converged = converged, polish_count = polish_count,
       polish_max_rel_change = max_rel_change)
}

fitted <- fit_multinom(d)
model <- fitted$model
# coef は (J-1)×k の行列（行が基準以外のコードの昇順）。
coef_matrix <- function(m) matrix(t(coef(m)), ncol = 1L)
term_names <- colnames(coef(model))
term_names[term_names == "(Intercept)"] <- "const"
param_names <- as.vector(sapply(equations, function(code) paste(code, term_names, sep = ":")))
est <- as.vector(coef_matrix(model))
p <- length(est)

covariance <- function(m) {
  classical <- classical_cov(m)
  bread_obs <- n * classical
  v <- switch(
    cov_type,
    classical = classical,
    hc0 = sandwich(m, bread. = bread_obs, meat. = meat(m, adjust = FALSE)),
    hc1 = sandwich(m, bread. = bread_obs, meat. = meat(m, adjust = TRUE)),
    opg = vcovOPG(m),
    cluster = sandwich(
      m,
      bread. = bread_obs,
      meat. = meatCL(m, cluster = d[[cluster_col]], type = "HC1", cadjust = TRUE)
    ),
    stop(paste("unknown cov_type:", cov_type))
  )
  v <- unname(as.matrix(v))
  dimnames(v) <- dimnames(vcov(m))
  v
}
vc_dimnamed <- covariance(model)
vc <- unname(vc_dimnamed)
se <- sqrt(diag(vc))
z <- est / se
crit <- qnorm(1 - (1 - confidence_level) / 2)

named <- function(v) setNames(as.list(unname(v)), param_names)
cov_list <- lapply(seq_len(p), function(i) named(vc[i, ]))
names(cov_list) <- param_names

ll <- as.numeric(logLik(model))
null_model <- multinom(y ~ 1, data = d, trace = FALSE,
                       reltol = multinom_settings$reltol,
                       abstol = multinom_settings$abstol,
                       maxit = multinom_settings$maxit)
ll_null <- as.numeric(logLik(null_model))
lr <- 2 * (ll - ll_null)
df_model <- (length(codes) - 1L) * (length(term_names) - 1L)

# 確率は、コードの昇順の列に並べ替える（relevel した factor の順は基準が先頭）。
code_names <- as.character(codes)
probabilities <- function(newdata = NULL) {
  m <- if (is.null(newdata)) fitted(model) else predict(model, newdata = newdata, type = "probs")
  m <- matrix(m, ncol = length(codes), dimnames = list(NULL, colnames(fitted(model))))
  m[, code_names, drop = FALSE]
}
by_code <- function(m) {
  setNames(lapply(seq_along(codes), function(j) unname(m[, j])), code_names)
}
probs <- probabilities()
# 的中表: 最大確率のカテゴリ（同点は小さいコード）と実際のカテゴリのクロス集計。
predicted <- codes[max.col(probs, ties.method = "first")]
actual <- codes[match(as.character(d$y), code_names)]
tab <- table(factor(actual, levels = codes), factor(predicted, levels = codes))
pred_table <- lapply(seq_along(codes), function(i) {
  row <- list(actual = codes[i])
  for (j in seq_along(codes)) row[[paste0("predicted_", codes[j])]] <- tab[i, j]
  row
})
# new_data: 各説明変数の平均 ± 1 標準偏差（他の手法の R スクリプトと同じ形）。
means <- sapply(d[x_cols], mean)
sds <- sapply(d[x_cols], sd)
new_x <- as.data.frame(rbind(means - sds, means, means + sds))
names(new_x) <- x_cols

# 限界効果（ファイル冒頭のコメント参照）。
d_me <- d
model_me <- model
vc_me <- vc_dimnamed
if (!no_intercept) {
  x_means <- sapply(d[x_cols], mean)
  d_me[x_cols] <- sweep(d[x_cols], 2L, x_means)
  shift <- diag(length(term_names))
  shift[1L, match(x_cols, term_names)] <- x_means[x_cols]
  shift_map <- kronecker(diag(length(equations)), shift)
  model_me <- fit_multinom(d_me)$model
  vc_me <- shift_map %*% vc %*% t(shift_map)
  dimnames(vc_me) <- dimnames(vc_dimnamed)
  gap <- max(abs(as.vector(coef_matrix(model_me)) - drop(shift_map %*% est)) /
               sqrt(diag(vc_me)))
  if (gap > 1e-6) stop(paste("the centered model has different estimates:", gap))
} else if (any(vapply(x_cols, function(v) all(d[[v]] %in% c(0, 1)), logical(1)))) {
  stop("0/1 columns need an intercept for the marginal effects")
}
margeff_args <- function(v) {
  list(
    model_me,
    variables = v,
    vcov = vc_me,
    type = "probs",
    eps = multinom_settings$margeff_eps_sd_factor * sd(d[[v]]),
    numderiv = list("fdcenter", eps = multinom_settings$margeff_numderiv_eps),
    conf_level = confidence_level
  )
}
format_margeff <- function(me_df) {
  out <- list()
  for (i in seq_len(nrow(me_df))) {
    key <- paste0(me_df$term[i], "[", me_df$group[i], "]")
    out[[key]] <- list(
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
  format_margeff(as.data.frame(do.call(rbind, lapply(x_cols, call_fun))))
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
  lr_p_value = pchisq(lr, df = df_model, lower.tail = FALSE),
  pseudo_r_squared = 1 - ll / ll_null,
  aic = AIC(model),
  bic = BIC(model),
  n_obs = n,
  df_model = df_model,
  df_resid = n - p,
  converged = fitted$converged,
  polish_count = fitted$polish_count,
  polish_max_rel_change = fitted$polish_max_rel_change,
  pred_table = pred_table,
  predict_head = by_code(probs[seq_len(min(10L, n)), , drop = FALSE]),
  predict_sum = setNames(as.list(unname(colSums(probs))), code_names),
  predict_new_data = by_code(probabilities(new_x)),
  new_x = as.list(new_x),
  margeff = margeff
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
