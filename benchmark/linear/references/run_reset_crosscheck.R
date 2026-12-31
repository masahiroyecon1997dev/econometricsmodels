#!/usr/bin/env Rscript
# OLSのRESET検定（`OLSResults.reset_test()`、docs/spec/ols-spec.md）のRクロスチェック用
# スクリプト。元のモデルの`lm`の当てはめ値の冪`fit^p`を足した`lm`を作り、`anova()`で2つの
# モデルを比べる。`lm`は先の列に従属する列をエイリアス（係数NA）として落とし、`anova`は残差
# 自由度の差で数えるので、自由度は足した列のランクになる（本実装と同じ）。F・p値・自由度は
# `anova`の値。RにはLM版が無いので、`LM = n * (RSS_r - RSS_u) / RSS_r`を2つの`lm`の残差二乗和
# から計算する（式は本実装と同じで、独立性は2つの`lm`の残差二乗和の分）。
#
# `lmtest::resettest`の値は参考として`native_*`に残す。`resettest`は`y`を標準化し、切片ありの
# モデルでは`y`を中心化してから当てはめ値の冪を作る（既定の`2:3`では足した列が張る空間が同じで
# 一致するが、連続でない冪では異なる）。自由度は足した列の本数で数える（従属する列があると
# ランク基準の値と異なる）。このため`native_*`は冪が`2:3`のときだけ記録する。
#
# 事前準備: install.packages(c("lmtest", "jsonlite"))
#
# 使用例:
#   Rscript run_reset_crosscheck.R data.csv "y ~ x1 + x2" 2,3

suppressMessages(library(lmtest))
suppressMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("usage: Rscript run_reset_crosscheck.R <data.csv> <model formula> <powers, comma separated>")
}

# check.names=FALSE: run_lm_crosscheck.Rと同じ理由（列名をそのまま使う）。
df <- read.csv(args[1], check.names = FALSE)
powers <- as.integer(strsplit(args[3], ",")[[1]])
model <- lm(as.formula(args[2]), data = df)
df$.fit <- as.numeric(fitted(model))
aug_formula <- paste(args[2], paste0("+ I(.fit^", powers, ")", collapse = " "))
aug <- lm(as.formula(aug_formula), data = df)
a <- anova(model, aug)

rss_r <- sum(resid(model)^2)
rss_u <- sum(resid(aug)^2)
n <- nrow(df)
q <- as.numeric(a$Df[2])
lm_stat <- n * (rss_r - rss_u) / rss_r

result <- list(
  f = as.numeric(a$F[2]),
  f_p_value = as.numeric(a[2, "Pr(>F)"]),
  lm = lm_stat,
  lm_p_value = pchisq(lm_stat, df = q, lower.tail = FALSE),
  df = q,
  f_df_denom = as.numeric(a$Res.Df[2]),
  n_obs = n
)
if (identical(sort(powers), 2:3)) {
  native <- resettest(as.formula(args[2]), power = powers, type = "fitted", data = df)
  result[["native_f"]] <- as.numeric(native$statistic)
  result[["native_p_value"]] <- as.numeric(native$p.value)
  result[["native_df"]] <- as.numeric(native$parameter[1])
}
# フィクスチャにリファレンス実装のバージョンを残す（benchmark-fixtures「ベンチマーク値の
# フィクスチャ化」）。
result[["_meta"]] <- list(
  reference = "R lm + anova (fitted^p added); lmtest::resettest for powers 2:3",
  r_version = R.version.string,
  lmtest_version = as.character(packageVersion("lmtest")),
  jsonlite_version = as.character(packageVersion("jsonlite"))
)
cat(toJSON(result, auto_unbox = TRUE, digits = NA))
