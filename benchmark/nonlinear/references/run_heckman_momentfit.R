#!/usr/bin/env Rscript
# momentfit（R）による Heckman two-step の頑健な共分散のクロスチェック。
# 1段目の Probit のスコアと2段目の正規方程式を積み上げた丁度識別の GMM として推定する。
# 微分は momentfit の数値微分、サンドイッチの組み立ては momentfit の実装。
# モーメントの式はここで書き、初期値は glm と最小二乗の解（離れた初期値からは収束しない）。
# 確かめられるのは微分とサンドイッチの組み立てまでで、点推定は独立な推定ではない。
#
# 引数: <data.csv> <y> <x> <selected> <x_select> <include_intercept: TRUE|FALSE>
#       <cov_type: hc0|cluster> <cluster列|NA>
#
# cluster の小標本補正は G/(G-1) * (n-1)/(n-p)（n は全行数、p は全パラメータ数）。G/(G-1) は
# momentfit の cadjust = TRUE が掛け、momentfit に無い (n-1)/(n-p) だけをここで掛ける。

suppressMessages({
  library(momentfit)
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

design <- function(names) {
  matrix <- as.matrix(data[, names, drop = FALSE])
  if (include_intercept) matrix <- cbind(const = 1, matrix)
  matrix
}
X <- design(x_names)
Z <- design(z_names)
s <- data[[selected_name]]
y <- ifelse(s == 1, data[[y_name]], 0)
n <- nrow(data)
k_x <- ncol(X)
k_z <- ncol(Z)
mills <- function(eta) exp(dnorm(eta, log = TRUE) - pnorm(eta, log.p = TRUE))

# 初期値（glm の Probit と最小二乗）。推定値は momentfit が解き直す。
probit <- glm(s ~ Z - 1,
  family = binomial("probit"),
  control = list(epsilon = 1e-14, maxit = 100)
)
gamma <- unname(coef(probit))
W <- cbind(X, mills(drop(Z %*% gamma)))
b <- unname(lm.fit(W[s == 1, ], y[s == 1])$coefficients)
theta0 <- setNames(c(gamma, b), paste0("p", seq_len(k_z + k_x + 1)))

moments <- function(theta, x) {
  eta <- drop(Z %*% theta[1:k_z])
  q <- 2 * s - 1
  w <- cbind(X, mills(eta))
  residual <- y - drop(w %*% theta[k_z + 1:(k_x + 1)])
  cbind(Z * (q * mills(q * eta)), w * (s * residual))
}

frame <- data.frame(id = seq_len(n))
options <- list(g = moments, theta0 = theta0, x = frame, vcov = "MDS")
if (cov_type == "cluster") {
  frame$group <- data[[cluster_name]]
  options$x <- frame
  options$data <- frame
  options$vcov <- "CL"
  options$vcovOptions <- list(
    cluster = ~group, type = "HC0", cadjust = TRUE, multi0 = FALSE
  )
}
model <- do.call(momentModel, options)
fit <- gmmFit(model, type = "onestep", initW = "ident")
V <- unname(vcov(fit))
p <- length(theta0)
if (cov_type == "cluster") V <- V * (n - 1) / (n - p)
# モーメント条件が解けていること（列の単位に依らないように、各列の大きさで割る）。
at_solution <- moments(coef(fit), NULL)
stopifnot(max(abs(colSums(at_solution)) / sqrt(colSums(at_solution^2))) < 1e-4)

order_public <- c(k_z + 1:k_x, 1:k_z, k_z + k_x + 1)
V <- V[order_public, order_public]
params <- unname(coef(fit))[order_public]
keys <- c(
  paste0("outcome:", colnames(X)),
  paste0("selection:", colnames(Z)),
  "auxiliary:inverse_mills_ratio"
)
result <- list(
  params = as.list(setNames(params, keys)),
  std_errors = as.list(setNames(sqrt(diag(V)), keys)),
  cov_params = setNames(
    lapply(seq_along(keys), function(i) as.list(setNames(V[i, ], keys))), keys
  )
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
