#!/usr/bin/env Rscript
# Heckman の最尤推定量を、定義の式から R で独立に組む計算（本実装のクロスチェック）。
# sampleSelection が返さない量（限界効果、予測値、Wald 統計量、選択バイアスの検定）の
# 参照値になる。
#
# 引数: <data.csv> <y> <x> <selected> <x_select> <include_intercept: TRUE|FALSE>
#       <cov_type: classical|opg|hc0|hc1|cluster> <cluster列|NA> <confidence_level>
#   x・x_select はカンマ区切りの列名。
#
# 出力（JSON）: 係数の並びは [outcome(β), selection(γ), auxiliary(ρ, σ)]。係数名は
# "outcome:<名前>"・"selection:<名前>"・"auxiliary:rho"・"auxiliary:sigma"（切片は const）。
#
# 本実装は (γ, β, atanh ρ, ln σ) で最適化してデルタ法で戻すが、ここでは公開の
# パラメータ (β, γ, ρ, σ) で直接最大化して共分散を作る。式に依らない次の手段でも確かめる
# （stopifnot）。
#   - 解析的なスコアを、対数尤度の numDeriv::grad と照合する。
#   - Hessian はスコアの numDeriv::jacobian だけで作る（解析的な2階微分を書かない）。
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
p <- k_x + k_z + 2
Z1 <- Z[rows, , drop = FALSE]
Z0 <- Z[-rows, , drop = FALSE]

# 逆ミルズ比 φ(η)/Φ(η)。裾でも桁落ちしないように対数で作る。
mills <- function(eta) exp(dnorm(eta, log = TRUE) - pnorm(eta, log.p = TRUE))

# ── 尤度とスコア。θ = (β, γ, ρ, σ) ──────────────────────────────────
parts <- function(theta) {
  list(
    beta = theta[1:k_x], gamma = theta[k_x + 1:k_z],
    rho = theta[k_x + k_z + 1], sigma = theta[k_x + k_z + 2]
  )
}
log_likelihood <- function(theta) {
  t <- parts(theta)
  r <- drop(y - X %*% t$beta) / t$sigma
  w <- (drop(Z1 %*% t$gamma) + t$rho * r) / sqrt(1 - t$rho^2)
  sum(pnorm(-drop(Z0 %*% t$gamma), log.p = TRUE)) +
    sum(dnorm(r, log = TRUE) - log(t$sigma) + pnorm(w, log.p = TRUE))
}
# 全行の観測ごとのスコア（n 行 p 列）。
scores <- function(theta) {
  t <- parts(theta)
  r <- drop(y - X %*% t$beta) / t$sigma
  c1 <- 1 / sqrt(1 - t$rho^2)
  eta1 <- drop(Z1 %*% t$gamma)
  w <- c1 * (eta1 + t$rho * r)
  m <- mills(w)
  result <- matrix(0, n, p)
  result[-rows, k_x + 1:k_z] <- -Z0 * mills(-drop(Z0 %*% t$gamma))
  result[rows, 1:k_x] <- X * (r - m * c1 * t$rho) / t$sigma
  result[rows, k_x + 1:k_z] <- Z1 * (m * c1)
  result[rows, k_x + k_z + 1] <- m * c1^3 * (r + t$rho * eta1)
  result[rows, k_x + k_z + 2] <- (r^2 - 1 - m * c1 * t$rho * r) / t$sigma
  result
}
score <- function(theta) colSums(scores(theta))
# ρ が ±1 に近くても差分の点が定義域を出ないように、刻みを小さくする。
derivative_args <- list(d = 1e-3, r = 6)
hessian_at <- function(theta) {
  h <- numDeriv::jacobian(score, theta, method.args = derivative_args)
  (h + t(h)) / 2
}

# ── 最大化（Newton 法）。初期値は Probit と2段目の最小二乗 ──────────────
probit <- glm.fit(Z, s, family = binomial("probit"))
gamma0 <- unname(probit$coefficients)
lambda <- mills(drop(Z1 %*% gamma0))
second <- lm.fit(cbind(X, lambda), y)
b <- unname(second$coefficients)
sigma0 <- sqrt(mean(second$residuals^2) +
  b[k_x + 1]^2 * mean(lambda * (lambda + drop(Z1 %*% gamma0))))
rho0 <- max(-0.9, min(0.9, b[k_x + 1] / sigma0))
theta <- c(b[1:k_x], gamma0, rho0, sigma0)
# 差分の点（相対的な刻み 1e-3）が定義域に収まる範囲。
in_domain <- function(t) {
  abs(t[k_x + k_z + 1]) < 0.998 && t[k_x + k_z + 2] > 0
}
converged <- FALSE
for (iteration in 1:200) {
  gradient <- score(theta)
  curvature <- -hessian_at(theta)
  step <- tryCatch(solve(curvature, gradient), error = function(e) NULL)
  # Hessian が負定値でない点では、対角を足して上り方向にする。
  damping <- 1e-4
  while (is.null(step) || sum(step * gradient) <= 0) {
    step <- tryCatch(
      solve(curvature + damping * diag(diag(crossprod(scores(theta)))), gradient),
      error = function(e) NULL
    )
    damping <- damping * 10
  }
  if (max(abs(step) / pmax(abs(theta), 1)) < 1e-10) {
    theta <- theta + step
    converged <- TRUE
    break
  }
  current <- log_likelihood(theta)
  size <- 1
  repeat {
    candidate <- theta + size * step
    if (in_domain(candidate) && log_likelihood(candidate) >= current - 1e-10) break
    size <- size / 2
    stopifnot(size > 1e-10)
  }
  theta <- candidate
}
stopifnot(converged)

# 解析的なスコアを、対数尤度の数値微分と照合する（収束点からずらした点で、値が0でない）。
probe <- theta
probe[1:(k_x + k_z)] <- probe[1:(k_x + k_z)] * 1.01
stopifnot(isTRUE(all.equal(
  unname(score(probe)),
  numDeriv::grad(log_likelihood, probe, method.args = derivative_args),
  tolerance = 1e-5
)))

# ── 共分散 ──────────────────────────────────────────────────────────
contributions <- scores(theta)
A <- solve(-hessian_at(theta))
V <- switch(cov_type,
  classical = A,
  opg = solve(crossprod(contributions)),
  hc0 = A %*% crossprod(contributions) %*% A,
  hc1 = n / (n - p) * A %*% crossprod(contributions) %*% A,
  cluster = {
    grouped <- rowsum(contributions, data[[cluster_name]])
    G <- nrow(grouped)
    G / (G - 1) * (n - 1) / (n - p) * A %*% crossprod(grouped) %*% A
  }
)
V <- unname((V + t(V)) / 2)

beta <- theta[1:k_x]
gamma <- theta[k_x + 1:k_z]
rho <- theta[k_x + k_z + 1]
sigma <- theta[k_x + k_z + 2]
params <- unname(theta)
keys <- c(
  paste0("outcome:", colnames(X_all)),
  paste0("selection:", colnames(Z)),
  "auxiliary:rho", "auxiliary:sigma"
)

# ── 推論 ────────────────────────────────────────────────────────────
crit <- qnorm(1 - (1 - level) / 2)
std_errors <- sqrt(diag(V))
test_stats <- params / std_errors
p_values <- 2 * pnorm(-abs(test_stats))
slopes <- if (include_intercept) 2:k_x else 1:k_x
wald <- drop(t(params[slopes]) %*% solve(V[slopes, slopes], params[slopes]))
# 選択バイアスの検定は atanh ρ の Wald 検定。
i_rho <- k_x + k_z + 1
bias_statistic <- atanh(unname(rho)) / (std_errors[i_rho] / (1 - unname(rho)^2))
named <- function(values) as.list(setNames(values, keys))
matrix_list <- function(m, names) {
  setNames(lapply(seq_along(names), function(i) as.list(setNames(m[i, ], names))), names)
}

# ── 予測値（全行） ─────────────────────────────────────────────────────
predictions_for <- function(X_new, Z_new) {
  eta_new <- drop(Z_new %*% gamma)
  latent <- drop(X_new %*% beta)
  list(
    expected_latent = unname(latent),
    expected_selected = unname(latent + rho * sigma * mills(eta_new)),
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
  b_mills <- theta[[k_x + k_z + 1]] * theta[[k_x + k_z + 2]]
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
# 解析式の限界効果を、予測値を説明変数について中心差分した値と照合する。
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
      method.args = derivative_args, target = target, at = at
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

value <- log_likelihood(theta)
result <- list(
  n_obs = n,
  n_selected = n1,
  df_model = length(slopes),
  df_resid = n - p,
  log_likelihood = value,
  aic = -2 * value + 2 * p,
  bic = -2 * value + log(n) * p,
  params = named(params),
  std_errors = named(std_errors),
  cov_params = matrix_list(V, keys),
  test_stats = named(test_stats),
  p_values = named(p_values),
  conf_int = setNames(lapply(seq_along(keys), function(i) {
    list(params[i] - crit * std_errors[i], params[i] + crit * std_errors[i])
  }), keys),
  sigma = unname(sigma),
  rho = unname(rho),
  rho_truncated = FALSE,
  wald_statistic = wald,
  wald_p_value = pchisq(wald, length(slopes), lower.tail = FALSE),
  selection_bias_statistic = unname(bias_statistic),
  selection_bias_p_value = unname(2 * pnorm(-abs(bias_statistic))),
  predictions = predictions,
  new_x = new_x,
  predict_new_data = new_predictions,
  pred_table = pred_table,
  margeff = margeff
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA, dataframe = "columns"))
