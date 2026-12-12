#!/usr/bin/env Rscript
# WLSの事後診断（`WLSResults.white_test()`等、docs/spec/wls-spec.md）のRクロスチェック用
# スクリプト。White・Breusch-Pagan・Breusch-Godfrey・Jarque-Bera・RESET・Durbin-Watsonを、
# 重み付き残差`sqrt(w) * u`で計算する。
#
# 【重要】Rの`lmtest`の検定を重み付きの`lm(weights = )`に直接当てた値は使わない。重みの扱いが
# 検定ごとに異なり、WLSの重み付き残差での検定とは別物になる（確認済み）:
#   - `bptest`: 重みを独自に扱う（元スケールの残差の二乗を、重み付き最小二乗で補助回帰する）。
#   - `bgtest`: 重みを無視し、重みなしのOLSで再推定する。
#   - `dwtest`: 重み付き回帰を拒否する（"weighted regressions are not supported"）。
#   - `resettest`: 変換後のモデルの値と異なる。
# そこで、`lm(weights = )`から`weighted.residuals()`と`model.matrix()`（Rが重みを扱った値）を取り、
# `sqrt(w)`倍した変換後のデータ（`ys ~ 0 + xs1 + xs2 + ...`、切片は`sqrt(w)`の列）を重みなしの`lm`で
# 当てはめ、その`lm`に各検定を当てる。この`lm`の残差が`weighted.residuals()`と一致することは
# スクリプト内で検査する。`sqrt(w)`倍の構成そのものは本実装と同じ（独立性は検定の計算の分）。
#
# - White・Breusch-Pagan: 補助回帰の説明変数は元の列（重みを掛けない）と定数
#   （`varformula`に元の列を渡す）。White検定は`bptest(studentize = TRUE)`の補助回帰に、元の列・
#   二乗・交差項を渡す。F版は同じ補助回帰の`lm`から計算する。
# - Breusch-Godfrey: `bgtest(fill = 0)`（変換後の設計行列のまま、定数を足さない）。
# - RESET: 変換後のモデルの当てはめ値の冪を足した`lm`を`anova()`で比べる。LM版は2つの`lm`の
#   残差二乗和から計算する。冪が`2:3`のときは`resettest`を`native_*`として残す。
# - Jarque-Bera: `tseries::jarque.bera.test`（p値は統計量から`pchisq`で計算し直す）。
# - Durbin-Watson: `dwtest`。厳密なp値は`n`が大きいと重いので、引数で正規近似だけにできる。
#
# 事前準備: install.packages(c("lmtest", "tseries", "jsonlite"))
#
# 使用例:
#   Rscript run_wls_diagnostics_crosscheck.R data.csv "y ~ x1 + x2" weight \
#       "x1 + x2" "x1 + x2 + I(x1^2) + I(x2^2) + x1:x2" 1,4 2,3 TRUE \
#       "outside=z_extra|mixed=x1 + z_extra" "2;2,4;2,3,4"
#
# 末尾の2つの引数は省略できる。9番目は`<名前>=<補助回帰の右辺>`を`|`でつないだ組で、Breusch-Paganの
# 補助回帰の説明変数を変えた値を`breusch_pagan_variables`に出す（右辺の列は元のデータの列で、重みを
# 掛けない。モデルに無い列でもよい）。10番目はRESETの別の冪の組（`;`区切り。`reset_extra_powers`にキー`"2,4"`の形で出す。
# `resettest`の値は`native_*`で全ての組に残す）。

suppressMessages(library(lmtest))
suppressMessages(library(tseries))
suppressMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 8) {
  stop(paste(
    "usage: Rscript run_wls_diagnostics_crosscheck.R <data.csv> <model formula>",
    "<weight column> <bp auxiliary rhs> <white auxiliary rhs>",
    "<nlags, comma separated> <powers, comma separated> <exact dw TRUE/FALSE>"
  ))
}

# check.names=FALSE: run_lm_crosscheck.Rと同じ理由（列名をそのまま使う）。
df <- read.csv(args[1], check.names = FALSE)
model_formula <- as.formula(args[2])
bp_rhs <- args[4]
white_rhs <- args[5]
nlags <- as.integer(strsplit(args[6], ",")[[1]])
powers <- as.integer(strsplit(args[7], ",")[[1]])
dw_exact <- as.logical(args[8])
bp_variable_sets <- if (length(args) >= 9 && nzchar(args[9])) strsplit(args[9], "|", fixed = TRUE)[[1]] else character(0)
extra_power_sets <- if (length(args) >= 10 && nzchar(args[10])) strsplit(args[10], ";", fixed = TRUE)[[1]] else character(0)

df$.w <- df[[args[3]]]
weighted_fit <- lm(model_formula, data = df, weights = .w)

# 変換後のデータ: sqrt(w) * y と sqrt(w) * X（Rが重みを扱った設計行列。切片列は sqrt(w)）。
sw <- sqrt(df$.w)
X <- model.matrix(weighted_fit)
transformed <- data.frame(.ys = as.numeric(model.response(model.frame(weighted_fit))) * sw)
xs_names <- paste0(".xs", seq_len(ncol(X)))
for (j in seq_len(ncol(X))) transformed[[xs_names[j]]] <- X[, j] * sw
rhs0 <- paste("0 +", paste(xs_names, collapse = " + "))
fit_formula <- as.formula(paste(".ys ~", rhs0))
tfit <- lm(fit_formula, data = transformed)
stopifnot(isTRUE(all.equal(
  unname(residuals(tfit)), unname(weighted.residuals(weighted_fit))
)))

# 補助回帰の説明変数（元の列）と変換後の列を同じデータに持つ。
all_data <- cbind(df, transformed)
all_data$.u2 <- as.numeric(residuals(tfit))^2
n <- nrow(df)

aux_f <- function(rhs) {
  aux <- lm(as.formula(paste(".u2 ~", rhs)), data = all_data)
  fs <- summary(aux)$fstatistic
  list(
    f = as.numeric(fs[["value"]]),
    f_p_value = pf(fs[["value"]], fs[["numdf"]], fs[["dendf"]], lower.tail = FALSE),
    f_df_num = as.numeric(fs[["numdf"]]),
    f_df_denom = as.numeric(fs[["dendf"]])
  )
}

white <- bptest(tfit, as.formula(paste("~", white_rhs)), data = all_data, studentize = TRUE)
bp <- bptest(tfit, as.formula(paste("~", bp_rhs)), data = all_data, studentize = TRUE)
bp_original <- bptest(tfit, as.formula(paste("~", bp_rhs)), data = all_data, studentize = FALSE)

white_result <- c(
  list(lm = as.numeric(white$statistic), lm_p_value = as.numeric(white$p.value),
       df = as.numeric(white$parameter)),
  aux_f(white_rhs)
)
bp_result <- c(
  list(lm = as.numeric(bp$statistic), lm_p_value = as.numeric(bp$p.value),
       lm_original = as.numeric(bp_original$statistic),
       lm_original_p_value = as.numeric(bp_original$p.value),
       df = as.numeric(bp$parameter)),
  aux_f(bp_rhs)
)

bp_variables <- list()
for (entry in bp_variable_sets) {
  parts <- strsplit(entry, "=", fixed = TRUE)[[1]]
  rhs <- parts[2]
  lm_test <- bptest(tfit, as.formula(paste("~", rhs)), data = all_data, studentize = TRUE)
  original <- bptest(tfit, as.formula(paste("~", rhs)), data = all_data, studentize = FALSE)
  bp_variables[[parts[1]]] <- c(
    list(lm = as.numeric(lm_test$statistic), lm_p_value = as.numeric(lm_test$p.value),
         lm_original = as.numeric(original$statistic),
         lm_original_p_value = as.numeric(original$p.value),
         df = as.numeric(lm_test$parameter)),
    aux_f(rhs)
  )
}

by_lag <- list()
for (m in nlags) {
  lm_test <- bgtest(tfit, order = m, type = "Chisq", fill = 0)
  f_test <- bgtest(tfit, order = m, type = "F", fill = 0)
  by_lag[[as.character(m)]] <- list(
    lm = as.numeric(lm_test$statistic),
    lm_p_value = as.numeric(lm_test$p.value),
    df = as.numeric(lm_test$parameter),
    f = as.numeric(f_test$statistic),
    f_p_value = as.numeric(f_test$p.value),
    f_df_num = as.numeric(f_test$parameter[["df1"]]),
    f_df_denom = as.numeric(f_test$parameter[["df2"]])
  )
}

u <- as.numeric(residuals(tfit))
jb <- jarque.bera.test(u)
d <- u - mean(u)
m2 <- mean(d^2)
jb_result <- list(
  jb = as.numeric(jb$statistic),
  p_value = pchisq(as.numeric(jb$statistic), df = 2, lower.tail = FALSE),
  p_value_tseries = as.numeric(jb$p.value),
  skewness = mean(d^3) / m2^1.5,
  kurtosis = mean(d^4) / m2^2
)

all_data$.fit <- as.numeric(fitted(tfit))
base_fit <- lm(fit_formula, data = all_data)
reset_for <- function(powers, native = identical(sort(powers), 2:3)) {
  aug_formula <- paste(".ys ~", rhs0, paste0("+ I(.fit^", powers, ")", collapse = " "))
  aug <- lm(as.formula(aug_formula), data = all_data)
  a <- anova(base_fit, aug)
  rss_r <- sum(resid(base_fit)^2)
  rss_u <- sum(resid(aug)^2)
  q <- as.numeric(a$Df[2])
  reset_lm <- n * (rss_r - rss_u) / rss_r
  result <- list(
    f = as.numeric(a$F[2]),
    f_p_value = as.numeric(a[2, "Pr(>F)"]),
    lm = reset_lm,
    lm_p_value = pchisq(reset_lm, df = q, lower.tail = FALSE),
    df = q,
    f_df_denom = as.numeric(a$Res.Df[2])
  )
  if (native) {
    native <- resettest(base_fit, power = powers, type = "fitted")
    result[["native_f"]] <- as.numeric(native$statistic)
    result[["native_p_value"]] <- as.numeric(native$p.value)
    result[["native_df"]] <- as.numeric(native$parameter[1])
  }
  result
}
reset_result <- reset_for(powers)
# 変換後のモデルは切片列を持たない（`0 + ...`）ので、`resettest`は当てはめ値を中心化せず、連続でない冪でも
# `anova`と一致する。別の冪の組は全て`native_*`を残す。
reset_extra <- list()
for (entry in extra_power_sets) {
  set_powers <- as.integer(strsplit(entry, ",")[[1]])
  reset_extra[[entry]] <- c(list(powers = I(set_powers)), reset_for(set_powers, native = TRUE))
}

by_method <- list()
statistic <- NA
for (exact in if (dw_exact) c(TRUE, FALSE) else c(FALSE)) {
  by_alternative <- list()
  for (alt in c("greater", "less", "two.sided")) {
    test <- dwtest(tfit, alternative = alt, exact = exact)
    statistic <- as.numeric(test$statistic)
    by_alternative[[alt]] <- as.numeric(test$p.value)
  }
  by_method[[if (exact) "exact" else "normal"]] <- by_alternative
}

result <- list(
  n_obs = n,
  white = white_result,
  breusch_pagan = bp_result,
  breusch_godfrey = list(nlags = by_lag),
  jarque_bera = jb_result,
  reset = reset_result,
  durbin_watson = list(statistic = statistic, p_values = by_method)
)
if (length(bp_variables) > 0) result[["breusch_pagan_variables"]] <- bp_variables
if (length(reset_extra) > 0) result[["reset_extra_powers"]] <- reset_extra
# フィクスチャにリファレンス実装のバージョンを残す（benchmark-fixtures「ベンチマーク値の
# フィクスチャ化」）。
result[["_meta"]] <- list(
  reference = paste(
    "R lmtest (bptest, bgtest, resettest, dwtest) and tseries::jarque.bera.test",
    "on lm(sqrt(w) * y ~ 0 + sqrt(w) * X)"
  ),
  r_version = R.version.string,
  lmtest_version = as.character(packageVersion("lmtest")),
  tseries_version = as.character(packageVersion("tseries")),
  jsonlite_version = as.character(packageVersion("jsonlite"))
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
