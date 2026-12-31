#!/usr/bin/env Rscript
# momentfit（R）によるGMMクロスチェック用スクリプト（IV系統、engine::iv::gmm）。
#
# 2SLSのクロスチェック（run_ivreg.R）と同じ役割分担で、linearmodels（Python主
# リファレンス）とは独立の実装によるクロスチェックとしてmomentfitを使う。
# ivregはGMMに対応していないため、GMMのRクロスチェックにはmomentfit
# （Pierre Chaussé作、gmmパッケージの後継）を採用した。gmmパッケージは1段階目の
# 重みが単位行列で固定（linearmodelsの(Z'Z)^-1と異なる）ため採用しなかった。
#
# 引数: <data.csv> <ivreg形式のformula> <weight_type> <cov_type> <cluster列|NA> <hac_lag|NA>
#       [<推定方式> [<hacのカーネル: bartlett|parzen|qs>]]
#   formula: `y ~ x_exog + x_endog | x_exog + instruments`（run_ivreg.Rと同じ書式。
#            `|`の左がmomentfitの構造式g、右が操作変数のx）。
#   weight_type: classical / robust / cluster / hac（点推定の重み行列）
#   cov_type: classical / hc0 / hc1 / cluster / hac（報告用の標準誤差、weight_typeとは独立）
#
# ## momentfitを本実装・linearmodelsと揃えるための設定（実機調査で確定）
#
# 以下は全てnaive呼び出しでは一致しない原因と対処。flowは
# 「2SLS → S = モーメント共分散 → W = S^-1 → 再推定」。
#
# 1. 初期重み: `initW = "tsls"`（既定の"ident"は1段階目の重みが単位行列で、
#    頑健な重みの係数が約1e-6ずれる）。`centeredVcov = FALSE`（既定TRUEは
#    モーメントを中心化するが、linearmodels・本実装は非中心化）。
#
# 2. momentfit 1.0-1以上が必要: 1.0は、HAC・クラスター重みで`evalWeights()`が保持する
#    `chol(pivot=TRUE)`の因子のピボットを`quadra()`が取り出せず（`attr(w@w, "pivot")`で
#    なく`attr(w, "pivot")`を見ていた）、置換された行列で解いて係数が誤った（HACで約1e-2）。
#    1.0-1で修正されたため、切片ありの2段階推定はiid・MDSと同じく、重みの作成から
#    推定までmomentfitに任せる（`gmmFit(type = "twostep", initW = "tsls")`）。
#
# 3. HACのカーネル設定: momentfitの`bw`はBartlettの分母で、linearmodels・本実装の
#    ラグ数に1を足した値（ラグ5なら`bw = 6`）。既定は`prewhite = 1`、QSカーネル、
#    `adjust = TRUE`のため、`kernel = "Bartlett"`、`prewhite = FALSE`、
#    `adjust = FALSE`を明示する（`adjust = TRUE`はSを全成分に`n/(n-q)`倍するだけで
#    係数は変わらないがHansen Jが変わる）。Parzen・QS（8番目の引数）の`bw`は、Parzenは
#    Bartlettと同じく本実装のバンド幅に1を足した値、QSは本実装のバンド幅そのもの（非整数も可）。
#
# 4. Hansen J: `specTest()`の既定は最終推定値の残差で重みを作り直すが、linearmodels・
#    本実装は推定に実際に使った重みを使う。`specTest(fit, wObj = <推定時の重み>)`で
#    指定する（切片ありの2段階推定は`evalWeights(model, 2SLS係数, "optimal")`、
#    重み行列を明示的に渡す経路（下の8.と1段階・反復）はその行列）。
#
# 5. 標準誤差の小標本補正（本実装・linearmodelsの`debiased`に対応）:
#    - classical共分散: momentfitの`iid`は`sigma^2 = sd(e)^2`（中心化して`n-1`で割る）。
#      本実装・linearmodelsは中心化した残差二乗和を`n-k`で割る。重みの型によらず
#      一般サンドイッチ（`sandwich = TRUE`、meatは`iid`モデル）の標準誤差に
#      `sqrt((n-1)/(n-k))`を掛けると一致する（`df.adj`は使わない）。
#    - hc0: `modelVcov = "MDS"`、補正なし。hc1: 同じく`df.adj = TRUE`（`n/(n-k)`）。
#    - cluster: `cadjust = TRUE`（`G/(G-1)`）に加え`sqrt((n-1)/(n-k))`を掛ける
#      （linearmodelsの`G/(G-1) * (n-1)/(n-k)`、Stata流）。
#    - hac: `adjust = FALSE`、補正なし（linearmodelsは`debiased = False`）。
#    補正係数は本スクリプト内の手計算（スカラー）で、独立検証として効くのは
#    係数・共分散行列本体（S、ブレッド、ミート）の方である。
#
# 6. 検定分布: GMMは常にz分布・カイ二乗形式（qで割らない）。z値・p値・信頼区間・
#    Wald統計量は係数・標準誤差・共分散行列から本スクリプトで計算する
#    （momentfitがネイティブに出す統計量ではない）。
#
# 7. 比較しない統計量: 弱操作変数F・R²（2SLSのivregクロスチェックと重複するため）、
#    hc2/hc3（linearmodels・momentfitとも対応なし）。反復GMMは、IV本体のフィクスチャでは
#    classical重みのみで反復しても2SLSと同じ結果になるため使わない（収束判定も実装ごとに異なる）。
#    固定効果つきGMMのクロスチェックは、7番目の引数で1段階・反復（回数を固定）も測る。
#    その経路のうち、1段階の重み`(Z'Z/n)^-1`・classical重みの`mean(e^2) * Z'Z/n`・反復のループは
#    このスクリプトの手書きで、momentfitの`vcov(model, theta)`でモーメント共分散を作るのは
#    robust・cluster重みだけ。
#
# 8. 切片なし（`0 +`）の扱い: momentfitの`tsls()`と`initW = "tsls"`は切片なしだと
#    本来の2SLS（重み(Z'Z/n)^-1）と一致しない（実測: 過剰識別で係数が約7%ずれる。
#    丁度識別は一致）。切片ありでは一致するため原因は未特定。このため切片なしでは、
#    2SLSを重み(Z'Z/n)^-1を明示した1段階推定で得て、classical重みも
#    S = mean(e0^2) * Z'Z/n（定数項ありで`evalWeights`が使うのと同じ非中心化の分散）を
#    明示的に渡す。robust・cluster・hac重みは、2SLS係数を正しく得た上で
#    `S = vcov(model, 2SLS係数)`から`solve(S)`を作り、`gmmFit(model, weights = <行列>,
#    type = "onestep")`で推定する（Sはmomentfit自身の計算）。
#
# 9. 連続更新GMM（`cue`）の最適化: momentfitは`optim`のBFGSを既定設定（`reltol`約1.5e-8・数値勾配の
#    刻み`ndeps = 1e-3`）で回すため、最小値の手前で止まる（悪条件のデータで係数が相対1e-3前後ずれる）。
#    `control`で`reltol = 1e-15`・`ndeps = 1e-6`を渡す。`reltol`だけでは改善しない。

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  stop("usage: Rscript run_momentfit.R <data.csv> <formula> <weight_type> <cov_type> <cluster|NA> <hac_lag|NA>")
}
data_path <- args[1]
formula_str <- args[2]
weight_type <- tolower(args[3])
cov_type <- tolower(args[4])
cluster_col <- if (args[5] == "NA") NA_character_ else args[5]
hac_lag <- if (args[6] == "NA") NA_real_ else as.numeric(args[6])
# 7番目の引数（省略可）: 推定方式。`twostep`（既定。省略時と同じ）・`onestep`・`iterated:<回数>`
# （初期推定を数えた推定の回数）・`cue`（連続更新GMM）。1段階・反復は固定効果つきGMM（`FEIV`）の
# クロスチェックで使う。`cue`は`gmmFit(type = "cue", initW = "tsls")`（`centeredVcov = FALSE`は
# モデルに設定済み。既定のTRUEは中心化したモーメントで`S`を作り、本実装と`J`が一致しない）で、
# Hansen Jと共分散の重みは`β̂`で作った`S`（`evalWeights(model, β̂, "optimal")`）。切片ありだけ使う。
gmm_type <- if (length(args) >= 7) tolower(args[7]) else "twostep"

# check.names=FALSE: Python側で書き出した列名をそのまま使う（run_ivreg.Rと同じ理由）。
df <- read.csv(data_path, check.names = FALSE)

suppressMessages({
  library(momentfit)
  library(jsonlite)
})

parts <- strsplit(formula_str, "|", fixed = TRUE)[[1]]
if (length(parts) != 2) {
  stop("formula must be `y ~ x_exog + x_endog | x_exog + instruments`")
}
g_formula <- as.formula(trimws(parts[1]))
x_formula <- as.formula(paste("~", trimws(parts[2])))

n <- nrow(df)
cluster_formula <- if (is.na(cluster_col)) NULL else as.formula(paste("~", cluster_col))
# 8番目の引数（省略可）: HACのカーネル。省略時はBartlett。
hac_kernel <- if (length(args) >= 8) tolower(args[8]) else "bartlett"
kernel_name <- switch(hac_kernel,
  bartlett = "Bartlett", parzen = "Parzen", qs = "Quadratic Spectral",
  stop(paste("unknown hac kernel:", hac_kernel))
)
# momentfitのbwはBartlett・Parzenでは分母（ラグ数 + 1）、QSでは尺度そのもの。ヘッダコメント3.参照。
hac_options <- function() {
  list(
    kernel = kernel_name, bw = if (hac_kernel == "qs") hac_lag else hac_lag + 1, prewhite = FALSE,
    ar.method = "ols", approx = "AR(1)", tol = 1e-7, adjust = FALSE
  )
}

make_model <- function(kind, hc_cadjust = FALSE) {
  opts <- switch(kind,
    iid = list(),
    MDS = list(),
    CL = list(cluster = cluster_formula, cadjust = hc_cadjust, type = "HC0"),
    HAC = hac_options()
  )
  momentModel(g_formula, x_formula, data = df, vcov = kind, vcovOptions = opts, centeredVcov = FALSE)
}

weight_kind <- switch(weight_type,
  classical = "iid", robust = "MDS", cluster = "CL", hac = "HAC",
  stop(paste("unknown weight_type:", weight_type))
)
model <- make_model(weight_kind)
dims <- modelDims(model)
k <- dims$k
n_moments <- dims$q
# 切片なし（式に`0 +`）かどうか。ヘッダコメント8.参照。
has_intercept <- attr(terms(g_formula), "intercept") == 1
if (has_intercept) {
  theta_tsls <- coef(tsls(model))
} else {
  # 切片なしでは`tsls()`と`initW = "tsls"`が本来の2SLS（重み(Z'Z/n)^-1）と
  # 一致しない値を返すため、重みを明示した1段階推定で2SLSを得る。
  z_mat <- model.matrix(x_formula, df)
  theta_tsls <- coef(gmmFit(model, weights = solve(crossprod(z_mat) / n), type = "onestep"))
}

# 推定とHansen J用の重み（ヘッダコメント1.・2.・4.・8.参照）。
if (gmm_type == "cue") {
  # `optim`（BFGS）の収束判定と数値勾配の刻みを締める（ヘッダコメント9.参照）。
  cue_control <- list(
    reltol = 1e-15, maxit = 10000,
    ndeps = rep(1e-6, ncol(model.matrix(g_formula, df)))
  )
  if (has_intercept) {
    fit <- gmmFit(model, type = "cue", initW = "tsls", control = cue_control)
  } else {
    # 切片なしでは`initW = "tsls"`が本来の2SLSにならないので、明示した2SLSの係数から始める。
    fit <- gmmFit(model, type = "cue", theta0 = theta_tsls, control = cue_control)
  }
  w_obj <- evalWeights(model, coef(fit), "optimal")
} else if (gmm_type != "twostep") {
  # 1段階・反復。重みの作り方は2段階目と同じで、その重みを作る残差だけ、直前の推定のものにする。
  # 反復は、初期推定（重み`(Z'Z/n)^-1`）から`回数 - 1`回、重みを作り直して再推定する。
  # Hansen Jは、最終推定に使った重みで作る。`onestep`は重み`(Z'Z/n)^-1`で推定するが、Jは
  # classicalの`S = mean(e^2) * Z'Z/n`（Sargan）で作る。
  y_vec <- model.response(model.frame(g_formula, df))
  x_mat <- model.matrix(g_formula, df)
  z_all <- model.matrix(x_formula, df)
  weight_from <- function(theta) {
    if (weight_kind == "iid") {
      e <- as.numeric(y_vec - x_mat %*% theta)
      solve(mean(e^2) * crossprod(z_all) / n)
    } else {
      solve(vcov(model, theta)[, , drop = FALSE])
    }
  }
  w_mat <- solve(crossprod(z_all) / n)
  fit <- gmmFit(model, weights = w_mat, type = "onestep")
  n_estimations <- if (gmm_type == "onestep") 1 else as.integer(sub("^iterated:", "", gmm_type))
  if (is.na(n_estimations) || n_estimations < 1) stop(paste("unknown gmm_type:", gmm_type))
  if (gmm_type == "onestep") {
    e <- as.numeric(y_vec - x_mat %*% coef(fit))
    w_obj <- evalWeights(model, w = solve(mean(e^2) * crossprod(z_all) / n))
  } else {
    for (i in seq_len(n_estimations - 1)) {
      w_mat <- weight_from(coef(fit))
      fit <- gmmFit(model, weights = w_mat, type = "onestep")
    }
    w_obj <- evalWeights(model, w = w_mat)
  }
} else if (weight_kind == "iid" && !has_intercept) {
  # S = sigma2_0 * Z'Z/n（sigma2_0 = mean(e0^2)、定数項ありのとき`evalWeights(..., "optimal")`が
  # 実際に使うのと同じ非中心化の分散。momentfitのiid共分散`vcov()`は中心化・n-1の分散
  # を使うため、ここでは使わない）。
  y_vec <- model.response(model.frame(g_formula, df))
  e0 <- as.numeric(y_vec - model.matrix(g_formula, df) %*% theta_tsls)
  w_mat <- solve(mean(e0^2) * crossprod(z_mat) / n)
  fit <- gmmFit(model, weights = w_mat, type = "onestep")
  w_obj <- evalWeights(model, w = w_mat)
} else if (has_intercept) {
  # 全ての重みの型でmomentfitに重みを作らせる（ヘッダコメント2.）。
  fit <- gmmFit(model, type = "twostep", initW = "tsls")
  w_obj <- evalWeights(model, theta_tsls, "optimal")
} else {
  s_mat <- vcov(model, theta_tsls)[, , drop = FALSE]
  w_mat <- solve(s_mat)
  fit <- gmmFit(model, weights = w_mat, type = "onestep")
  w_obj <- evalWeights(model, w = w_mat)
}
coefs <- coef(fit)

# 共分散行列（ヘッダコメント5.参照）。一般サンドイッチ（sandwich = TRUE）で、meatを
# 計算するモデルだけをcov_typeに合わせて差し替える。
fit_cov <- fit
if (cov_type == "classical") {
  fit_cov@model <- make_model("iid")
  vc <- vcov(fit_cov, sandwich = TRUE) * ((n - 1) / (n - k))
} else if (cov_type == "hc0") {
  fit_cov@model <- make_model("MDS")
  vc <- vcov(fit_cov, sandwich = TRUE)
} else if (cov_type == "hc1") {
  fit_cov@model <- make_model("MDS")
  vc <- vcov(fit_cov, sandwich = TRUE, df.adj = TRUE)
} else if (cov_type == "cluster") {
  if (is.na(cluster_col)) stop("cluster cov_type requires <cluster>")
  fit_cov@model <- make_model("CL", hc_cadjust = TRUE)
  vc <- vcov(fit_cov, sandwich = TRUE) * ((n - 1) / (n - k))
} else if (cov_type == "hac") {
  if (is.na(hac_lag)) stop("hac cov_type requires <hac_lag>")
  fit_cov@model <- make_model("HAC")
  vc <- vcov(fit_cov, sandwich = TRUE)
} else {
  stop(paste("unknown cov_type:", cov_type))
}
# drop = FALSE: 係数が1個（x_exog=[]かつ切片なし）でも行列のまま扱う。
vc <- unclass(vc)[, , drop = FALSE]
ses <- sqrt(diag(vc))

# 係数の分散共分散行列（標準誤差の元になった`vc`そのもの）を`{行: {列: 値}}`で出す。
# 行・列の名前は係数名に揃える。
cov_names <- names(coefs)
cov_params <- setNames(
  lapply(seq_along(cov_names), function(i) {
    setNames(as.list(as.numeric(vc[i, ])), cov_names)
  }),
  cov_names
)

# z分布（ヘッダコメント6.参照）。
test_stats <- coefs / ses
p_values <- 2 * pnorm(-abs(test_stats))
crit <- qnorm(0.975)
conf_lower <- coefs - crit * ses
conf_upper <- coefs + crit * ses

# ロバストWald検定（カイ二乗形式、傾き係数のみ、qで割らない）。
slope_idx <- which(names(coefs) != "(Intercept)")
b_slopes <- coefs[slope_idx]
v_slopes <- vc[slope_idx, slope_idx, drop = FALSE]
wald_statistic <- as.numeric(t(b_slopes) %*% solve(v_slopes, b_slopes))
wald_p_value <- pchisq(wald_statistic, df = length(slope_idx), lower.tail = FALSE)

# Hansen J（過剰識別のときのみ。丁度識別はNA）。
if (n_moments > k) {
  j_test <- specTest(fit, wObj = w_obj)@test
  hansen_j_statistic <- unname(j_test[1, "Statistics"])
  hansen_j_p_value <- unname(j_test[1, "pvalue"])
} else {
  hansen_j_statistic <- NA_real_
  hansen_j_p_value <- NA_real_
}

result <- list(
  params = as.list(coefs),
  std_errors = as.list(ses),
  cov_params = cov_params,
  test_stats = as.list(test_stats),
  p_values = as.list(p_values),
  conf_int = mapply(
    function(lo, hi) list(lo, hi),
    conf_lower,
    conf_upper,
    SIMPLIFY = FALSE
  ),
  nobs = n,
  df_resid = n - k,
  f_statistic = wald_statistic,
  f_p_value = wald_p_value,
  hansen_j_statistic = hansen_j_statistic,
  hansen_j_p_value = hansen_j_p_value
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA, na = "null"))
