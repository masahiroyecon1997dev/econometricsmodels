#!/usr/bin/env Rscript
# ivreg2r（Stataのivreg2の移植）によるLIML・Fuller・k-classの値。
#
# 位置引数: <csv> <y> <x_exog(カンマ区切り。空文字は無し)> <x_endog(カンマ区切り)> <instruments(カンマ区切り)> <設定のJSONファイル>
#
# 設定のJSONは名前をキーにした辞書で、各値は次のキーを持つ:
#   estimator: "liml"（fuller_alphaがあればFuller修正）・"kclass"（kappa必須）
#   fuller_alpha・kappa: 上のとおり
#   cov_type: "classical"・"hc0"・"hc1"・"cluster"・"hac"
#   cluster: クラスターの列名（cov_type="cluster"のとき）
#   bw・tvar: HACのバンド幅（ivreg2rの`bw`。Bartlett・Parzenはラグ数+1、QSは尺度そのもの）と
#     時間の列名（cov_type="hac"のとき）
#   kernel: HACのカーネル（"bartlett"（省略時）・"parzen"・"qs"）
#   weight: 重みの列名（無ければ重みなし）
#   noconstant: trueなら切片なし
#   confidence_level: 信頼区間の水準
#
# 出力（標準出力のJSON）: 設定ごとに
#   coef・vcov: 係数と分散共分散行列（切片ありは`(Intercept)`）。有限標本補正は本実装と揃える
#     （classical・hc1・clusterは`small=TRUE`、hc0・hacは`small=FALSE`）
#   kappa: 使ったκ（`kclass_value`）
#   r_squared: 切片ありは中心化したR²（`r2c`）、切片なしは非中心化（`r2u`）
#   overid・overid_p: 過剰識別検定（classicalはSargan、それ以外はHansen J）。丁度識別はnull
#   adj_r_squared・nobs: 調整済みR²と観測数
#   inference: `small=TRUE`の設定（classical・hc1・cluster）だけで、それ以外はnull。hc0・hacの
#     `small=FALSE`のt値・p値・信頼区間は正規分布で、本実装（t分布）と定義が違う。全体検定は
#     `small`によらず有限標本補正が入るので、同じ理由で比べない。中身は係数表のt値・p値、
#     信頼区間、全体のF値とそのp値、t分布の自由度

suppressMessages({
  library(ivreg2r)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop("usage: Rscript run_ivreg2r_k_class.R <csv> <y> <x_exog> <x_endog> <instruments> <configs.json>")
d <- read.csv(args[1])
split <- function(s) if (nzchar(s)) strsplit(s, ",", fixed = TRUE)[[1]] else character(0)
x_exog <- split(args[3])
x_endog <- split(args[4])
instruments <- split(args[5])
configs <- fromJSON(args[6], simplifyVector = FALSE)

run <- function(cfg) {
  rhs <- if (length(x_exog) > 0) paste(x_exog, collapse = " + ") else "1"
  if (isTRUE(cfg$noconstant)) rhs <- if (length(x_exog) > 0) paste(rhs, "- 1") else "0"
  f <- as.formula(paste0(
    args[2], " ~ ", rhs, " | ",
    paste(x_endog, collapse = " + "), " | ", paste(instruments, collapse = " + ")
  ))
  call_args <- list(f, data = d, small = cfg$cov_type %in% c("classical", "hc1", "cluster"))
  if (cfg$estimator == "kclass") {
    call_args$kclass <- cfg$kappa
  } else if (!is.null(cfg$fuller_alpha)) {
    call_args$fuller <- cfg$fuller_alpha
  } else {
    call_args$method <- "liml"
  }
  if (!is.null(cfg$weight)) call_args$weights <- d[[cfg$weight]]
  if (cfg$cov_type %in% c("hc0", "hc1")) call_args$vcov <- "robust"
  if (cfg$cov_type == "cluster") call_args$clusters <- as.formula(paste0("~", cfg$cluster))
  if (cfg$cov_type == "hac") {
    call_args$vcov <- "HAC"
    kernel <- if (is.null(cfg$kernel)) "bartlett" else cfg$kernel
    call_args$kernel <- switch(kernel,
      bartlett = "bartlett", parzen = "parzen", qs = "quadratic spectral",
      stop("unknown kernel: ", kernel)
    )
    call_args$bw <- cfg$bw
    call_args$tvar <- cfg$tvar
  }
  m <- do.call(ivreg2, call_args)
  vcov <- m$vcov
  row_of <- function(r) as.list(setNames(vcov[r, ], colnames(vcov)))
  dg <- m$diagnostics
  overidentified <- length(instruments) > length(x_endog)
  inference <- if (isTRUE(call_args$small)) {
    table <- summary(m)$coef_table
    interval <- confint(m, level = cfg$confidence_level)
    # 係数が1個だと行列の列を取り出すときに名前が落ちるので、行名を付け直す。
    column_of <- function(x, j) as.list(setNames(x[, j], rownames(x)))
    list(
      test_stats = column_of(table, 3),
      p_values = column_of(table, 4),
      conf_lower = column_of(interval, 1),
      conf_upper = column_of(interval, 2),
      f_statistic = m$model_f,
      f_p_value = m$model_f_p,
      stat_df = m$df.residual
    )
  }
  list(
    adj_r_squared = m$adj.r.squared,
    nobs = m$nobs,
    inference = inference,
    coef = as.list(coef(m)),
    # 係数が1個でも行が名前つきのまま出るように、列名を付け直す。
    vcov = lapply(setNames(rownames(vcov), rownames(vcov)), row_of),
    kappa = m$kclass_value,
    r_squared = if (isTRUE(cfg$noconstant)) m$r2u else m$r2c,
    overid = if (overidentified) dg$overid$stat else NULL,
    overid_p = if (overidentified) dg$overid$p else NULL
  )
}
cat(toJSON(lapply(configs, run), auto_unbox = TRUE, digits = NA, null = "null"))
