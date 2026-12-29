#!/usr/bin/env Rscript
# Heckman の two-step 推定量を、定義の式から R で独立に組む計算（本実装のクロスチェック）。
# sampleSelection が返さない量（方程式をまたぐ分散、rho を丸める場合、頑健な共分散、
# 限界効果、Wald 統計量）の参照値になる。
#
# 引数: <data.csv> <y> <x> <selected> <x_select> <include_intercept: TRUE|FALSE>
#       <cov_type: classical|hc0|hc1|cluster> <cluster列|NA> <confidence_level>
#   x・x_select はカンマ区切りの列名。
#
# 出力（JSON）: 係数の並びは [outcome(β), selection(γ), auxiliary(β_λ)]。係数名は
# "outcome:<名前>"・"selection:<名前>"・"auxiliary:inverse_mills_ratio"（切片は const）。
#
# 本実装と同じ式を書いている箇所の独立性は、式に依らない次の手段で確かめる（stopifnot）。
#   - Probit の解析的な Hessian を numDeriv::hessian と照合する（列の単位を揃えた座標で）。
#   - classical の方程式間の分散を、残差 0 の当てはめ値に対する2段目の係数の γ についての
#     numDeriv::jacobian と照合する。
#   - 頑健な共分散の bread は numDeriv::jacobian だけで作る（解析的な微分を使わない）。
#   - 限界効果の解析式を、予測値を説明変数について数値微分した値と照合する。
#     限界効果のデルタ法のヤコビアンは numDeriv::jacobian で作る。

suppressMessages({
  library(numDeriv)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], check.names = FALSE)
y_name <- args[2]
x_names <- strsplit(args[3], ",")[[1]]
selected_name <- args[4]
z_names <- strsplit(args[5], ",")[[1]]
include_intercept <- as.logical(args[6])
cov_type <- args[7]
cluster_name <- args[8]
level <- as.numeric(args[9])

design <- function(frame, names) {
  matrix <- as.matrix(frame[, names, drop = FALSE])
  if (include_intercept) matrix <- cbind(const = 1, matrix)
  matrix
}
X_all <- design(data, x_names)
Z <- design(data, z_names)
s <- data[[selected_name]]
rows <- which(s == 1)
n <- nrow(data)
n1 <- length(rows)
X <- X_all[rows, , drop = FALSE]
y <- data[[y_name]][rows]
k_x <- ncol(X)
k_z <- ncol(Z)

# 逆ミルズ比 φ(η)/Φ(η)。裾でも桁落ちしないように対数で作る。
mills <- function(eta) exp(dnorm(eta, log = TRUE) - pnorm(eta, log.p = TRUE))
# Probit の一般化残差。
generalized_residual <- function(eta) {
  q <- 2 * s - 1
  q * mills(q * eta)
}

# ── 1段目: Probit（観測情報行列の Newton 法） ───────────────────────────
log_likelihood <- function(g) sum(pnorm((2 * s - 1) * drop(Z %*% g), log.p = TRUE))
hessian_at <- function(g) {
  eta <- drop(Z %*% g)
  r <- generalized_residual(eta)
  -crossprod(Z, Z * (r * (r + eta)))
}
gamma <- rep(0, k_z)
for (iteration in 1:200) {
  step <- solve(hessian_at(gamma), crossprod(Z, generalized_residual(drop(Z %*% gamma))))
  gamma <- gamma - drop(step)
  if (max(abs(step)) < 1e-13) break
}
stopifnot(max(abs(step)) < 1e-10)
V_gamma <- solve(-hessian_at(gamma))
# 数値微分の刻みが列の単位に依らないように、最大絶対値を1にした座標で照合する。
column_scale <- apply(abs(Z), 2, max)
Z_unit <- sweep(Z, 2, column_scale, "/")
stopifnot(isTRUE(all.equal(
  unname(hessian_at(gamma) / outer(column_scale, column_scale)),
  numDeriv::hessian(
    function(g) sum(pnorm((2 * s - 1) * drop(Z_unit %*% g), log.p = TRUE)),
    gamma * column_scale
  ),
  tolerance = 1e-5
)))

# ── 2段目: y を [X, λ] に最小二乗 ──────────────────────────────────────
eta <- drop(Z %*% gamma)
lambda <- mills(eta[rows])
delta <- lambda * (lambda + eta[rows])
W <- cbind(X, lambda = lambda)
fit <- lm.fit(W, y)
b <- unname(fit$coefficients)
e <- unname(fit$residuals)
b_lambda <- b[k_x + 1]
variance <- sum(e^2) / n1 + b_lambda^2 * mean(delta)
sigma <- sqrt(variance)
rho <- b_lambda / sigma
truncated <- abs(rho) > 1
if (truncated) {
  rho <- sign(b_lambda)
  sigma <- abs(b_lambda)
  variance <- b_lambda^2
}

# ── 共分散（[β, β_λ] の順の b と γ で作り、公開の並びへ組み替える） ─────
if (cov_type == "classical") {
  WtW_inv <- solve(crossprod(W))
  WDZ <- crossprod(W, delta * Z[rows, , drop = FALSE])
  middle <- crossprod(W, (variance - b_lambda^2 * delta) * W) +
    b_lambda^2 * WDZ %*% V_gamma %*% t(WDZ)
  V_b <- WtW_inv %*% middle %*% WtW_inv
  V_cross <- b_lambda * WtW_inv %*% WDZ %*% V_gamma
  # 当てはめ値を固定して γ を動かすと、2段目の係数の変化は β_λ (W'W)⁻¹ W'ΔZ になる
  # （残差が 0 なので厳密）。γ は列の単位を揃えた座標で動かす。
  fitted_values <- drop(W %*% b)
  jacobian_unit <- numDeriv::jacobian(function(g) {
    lm.fit(cbind(X, mills(drop(Z_unit %*% g)[rows])), fitted_values)$coefficients
  }, gamma * column_scale)
  stopifnot(isTRUE(all.equal(
    unname(sweep(jacobian_unit, 2, column_scale, "*") %*% V_gamma),
    unname(V_cross),
    tolerance = 1e-6
  )))
  V_stacked <- rbind(cbind(V_gamma, t(V_cross)), cbind(V_cross, V_b))
} else {
  # 積み上げたモーメント条件。θ = (γ, b)。
  moments <- function(theta) {
    g <- theta[1:k_z]
    coefficients <- theta[k_z + 1:(k_x + 1)]
    eta <- drop(Z %*% g)
    w <- cbind(X, mills(eta[rows]))
    second <- matrix(0, n, k_x + 1)
    second[rows, ] <- w * drop(y - w %*% coefficients)
    cbind(Z * generalized_residual(eta), second)
  }
  theta <- c(gamma, b)
  bread <- numDeriv::jacobian(function(t) colSums(moments(t)), theta,
    method.args = list(r = 6)
  )
  contributions <- moments(theta)
  p <- length(theta)
  if (cov_type == "cluster") {
    groups <- data[[cluster_name]]
    contributions <- rowsum(contributions, groups)
    G <- nrow(contributions)
    correction <- G / (G - 1) * (n - 1) / (n - p)
  } else {
    correction <- switch(cov_type,
      hc0 = 1,
      hc1 = n / (n - p)
    )
  }
  inverse <- solve(bread)
  V_stacked <- correction * inverse %*% crossprod(contributions) %*% t(inverse)
}

# 公開の並び [β, γ, β_λ] へ。V_stacked の並びは [γ, β, β_λ]。
order_public <- c(k_z + 1:k_x, 1:k_z, k_z + k_x + 1)
V <- unname((V_stacked[order_public, order_public] +
  t(V_stacked[order_public, order_public])) / 2)
params <- c(b[1:k_x], gamma, b_lambda)
keys <- c(
  paste0("outcome:", colnames(X_all)),
  paste0("selection:", colnames(Z)),
  "auxiliary:inverse_mills_ratio"
)

# ── 推論 ────────────────────────────────────────────────────────────
crit <- qnorm(1 - (1 - level) / 2)
std_errors <- sqrt(diag(V))
test_stats <- params / std_errors
p_values <- 2 * pnorm(-abs(test_stats))
slopes <- if (include_intercept) 2:k_x else 1:k_x
wald <- drop(t(params[slopes]) %*% solve(V[slopes, slopes], params[slopes]))
named <- function(values) as.list(setNames(values, keys))
matrix_list <- function(m, names) {
  setNames(lapply(seq_along(names), function(i) as.list(setNames(m[i, ], names))), names)
}

# ── 予測値（全行） ─────────────────────────────────────────────────────
beta <- params[1:k_x]
predictions_for <- function(X_new, Z_new) {
  eta_new <- drop(Z_new %*% gamma)
  latent <- drop(X_new %*% beta)
  list(
    expected_latent = unname(latent),
    expected_selected = unname(latent + b_lambda * mills(eta_new)),
    prob_selected = unname(pnorm(eta_new))
  )
}
predictions <- predictions_for(X_all, Z)
all_columns <- unique(c(x_names, z_names))
new_x <- as.data.frame(lapply(setNames(all_columns, all_columns), function(name) {
  mean(data[[name]]) + c(-1, 1) * sd(data[[name]])
}))
new_predictions <- predictions_for(design(new_x, x_names), design(new_x, z_names))

predicted <- predictions$prob_selected > 0.5
pred_table <- lapply(0:1, function(actual) {
  list(sum(s == actual & !predicted), sum(s == actual & predicted))
})

# ── 限界効果 ────────────────────────────────────────────────────────
x_slopes <- setdiff(colnames(X_all), "const")
z_slopes <- setdiff(colnames(Z), "const")
variables <- list(
  expected_latent = x_slopes,
  expected_selected = union(x_slopes, z_slopes),
  prob_selected = z_slopes
)
evaluation_rows <- function(at) {
  switch(at,
    overall = Z,
    mean = matrix(colMeans(Z), 1),
    median = matrix(apply(Z, 2, median), 1)
  )
}
effects_at <- function(theta, target, at) {
  b_x <- setNames(theta[1:k_x], colnames(X_all))
  g <- setNames(theta[k_x + 1:k_z], colnames(Z))
  b_mills <- theta[k_x + k_z + 1]
  eta_at <- drop(evaluation_rows(at) %*% g)
  vapply(variables[[target]], function(v) {
    direct <- if (v %in% x_slopes) b_x[[v]] else 0
    through <- if (v %in% z_slopes) g[[v]] else 0
    switch(target,
      expected_latent = direct,
      prob_selected = through * mean(dnorm(eta_at)),
      expected_selected = {
        ratio <- mills(eta_at)
        direct - b_mills * through * mean(ratio * (ratio + eta_at))
      }
    )
  }, numeric(1))
}
# 解析式の限界効果を、予測値を説明変数について中心差分した値と照合する。overall は全行の
# 差分の平均、mean・median は代表点（説明変数の平均・中央値の1行）での差分。
for (at in c("overall", "mean", "median")) {
  columns <- unique(c(x_names, z_names))
  evaluation <- switch(at,
    overall = data[, columns, drop = FALSE],
    mean = as.data.frame(lapply(data[columns], mean)),
    median = as.data.frame(lapply(data[columns], median))
  )
  for (target in c("expected_selected", "prob_selected")) {
    for (v in variables[[target]]) {
      h <- 1e-5 * sd(data[[v]])
      shifted <- function(sign) {
        moved <- evaluation
        moved[[v]] <- moved[[v]] + sign * h
        predictions_for(design(moved, x_names), design(moved, z_names))[[target]]
      }
      numeric_effect <- mean(shifted(1) - shifted(-1)) / (2 * h)
      analytic <- effects_at(params, target, at)[[v]]
      stopifnot(isTRUE(all.equal(analytic, numeric_effect, tolerance = 1e-5)))
    }
  }
}
margeff <- lapply(setNames(nm = names(variables)), function(target) {
  lapply(setNames(nm = c("overall", "mean", "median")), function(at) {
    effect <- effects_at(params, target, at)
    jac <- numDeriv::jacobian(effects_at, params,
      method.args = list(r = 6), target = target, at = at
    )
    se <- sqrt(diag(jac %*% V %*% t(jac)))
    z <- effect / se
    setNames(lapply(seq_along(effect), function(i) {
      list(
        effect = unname(effect[i]), std_error = unname(se[i]),
        test_stat = unname(z[i]), p_value = unname(2 * pnorm(-abs(z[i]))),
        conf_lower = unname(effect[i] - crit * se[i]),
        conf_upper = unname(effect[i] + crit * se[i])
      )
    }), variables[[target]])
  })
})

result <- list(
  n_obs = n,
  n_selected = n1,
  df_model = length(slopes),
  params = named(params),
  std_errors = named(std_errors),
  cov_params = matrix_list(V, keys),
  test_stats = named(test_stats),
  p_values = named(p_values),
  conf_int = setNames(lapply(seq_along(keys), function(i) {
    list(params[i] - crit * std_errors[i], params[i] + crit * std_errors[i])
  }), keys),
  sigma = sigma,
  rho = rho,
  rho_truncated = truncated,
  wald_statistic = wald,
  wald_p_value = pchisq(wald, length(slopes), lower.tail = FALSE),
  selection_bias_statistic = test_stats[length(keys)],
  selection_bias_p_value = p_values[length(keys)],
  predictions = predictions,
  new_x = new_x,
  predict_new_data = new_predictions,
  pred_table = pred_table,
  margeff = margeff
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA, dataframe = "columns"))
