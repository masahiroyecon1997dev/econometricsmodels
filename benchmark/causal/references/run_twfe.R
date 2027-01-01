# DIDのクロスチェック（R `fixest`のTWFEイベントスタディ）。`did`とは独立の実装。
#
# 使い方: Rscript run_twfe.R <data.csv> <cases.json> <panel|rcs>
#   data.csv・cases.jsonは`run_did.R`と同じ。
#
# 対象は、処置時点が1つで、処置されない個体があるバランスパネルか反復クロスセクション。
# このとき、基準期を除くイベントスタディの回帰の係数はATT(g,t)と一致する。小標本の補正を
# かけない分散（`ssc(K.adj = FALSE, G.adj = FALSE)`）は、影響関数による分散と一致する
# （パネルは個体、反復クロスセクションは行を独立とみなす`robust`が、それぞれ個体で
# クラスターした分散とHC0。`cluster`は指定した列でクラスターした分散）。
# 対照群の2つの指定は、群が1つなら同じ比較になる。
#
# 全体ATTは処置後の係数の平均、事前トレンド検定は予期の期間より前の係数のWald検定を、
# 回帰の係数の分散共分散行列から計算する。

suppressMessages({
  library(fixest)
  library(jsonlite)
})
setFixest_nthreads(1)

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], check.names = FALSE)
cases <- fromJSON(args[2], simplifyVector = FALSE)
data_type <- args[3]
stopifnot(data_type %in% c("panel", "rcs"))

times <- sort(unique(data$t))
data$ti <- match(data$t, times)
starts <- unique(data$start[!is.na(data$start)])
stopifnot(length(starts) == 1, any(data$d == 0))
g <- which(times >= starts)[1]

effect_columns <- function(value, se, level) {
  half <- qnorm(1 - (1 - level) / 2) * se
  list(
    effect = value, std_error = se, test_stat = value / se,
    p_value = 2 * pnorm(-abs(value / se)),
    conf_lower = value - half, conf_upper = value + half
  )
}

run_case <- function(case) {
  base <- g - 1 - case$anticipation
  stopifnot(base >= 1)
  clustered <- case$cov_type == "cluster"
  ssc_none <- ssc(K.adj = FALSE, G.adj = FALSE)
  fit <- if (data_type == "panel") {
    feols(
      y ~ i(ti, d, ref = base) | id + ti, data = data,
      vcov = if (clustered) ~cl else ~id, ssc = ssc_none
    )
  } else {
    feols(
      y ~ i(ti, d, ref = base) + d | ti, data = data,
      vcov = if (clustered) ~cl else "hetero", ssc = ssc_none
    )
  }
  periods <- setdiff(seq_along(times), base)
  names <- sprintf("ti::%d:d", periods)
  stopifnot(all(names %in% names(coef(fit))))
  b <- unname(coef(fit)[names])
  v <- unname(vcov(fit)[names, names, drop = FALSE])

  relative <- if (case$relative_time == "values") {
    times[periods] - times[g]
  } else {
    periods - g
  }
  level <- case$confidence_level
  group_time <- lapply(seq_along(periods), function(i) {
    c(
      list(cohort = times[g], time = times[periods[i]], relative_time = relative[i]),
      effect_columns(b[i], sqrt(v[i, i]), level)
    )
  })
  event_study <- lapply(seq_along(periods), function(i) {
    c(list(relative_time = relative[i]), effect_columns(b[i], sqrt(v[i, i]), level))
  })
  keys <- as.character(relative)
  event_cov <- setNames(lapply(seq_along(keys), function(i) {
    setNames(as.list(v[i, ]), keys)
  }), keys)

  post <- periods >= g
  weight <- ifelse(post, 1 / sum(post), 0)
  att <- sum(weight * b)
  se <- sqrt(as.numeric(t(weight) %*% v %*% weight))
  overall <- effect_columns(att, se, level)

  pre <- which(periods < g - case$anticipation)
  pre_trend <- NULL
  n_sampling <- if (clustered) {
    length(unique(data$cl))
  } else if (data_type == "panel") {
    length(unique(data$id))
  } else {
    nrow(data)
  }
  if (length(pre) > 0 && n_sampling > length(pre)) {
    statistic <- as.numeric(t(b[pre]) %*% solve(v[pre, pre, drop = FALSE], b[pre]))
    pre_trend <- list(
      statistic = statistic,
      p_value = pchisq(statistic, length(pre), lower.tail = FALSE),
      df = length(pre),
      relative_times = as.list(relative[pre])
    )
  }

  list(
    params = list(att = att),
    std_errors = list(att = se),
    test_stats = list(att = overall$test_stat),
    p_values = list(att = overall$p_value),
    conf_int = list(att = list(overall$conf_lower, overall$conf_upper)),
    cov_params = list(att = list(att = se^2)),
    group_time_effects = group_time,
    event_study = event_study,
    event_study_cov = event_cov,
    pre_trend_test = pre_trend
  )
}

results <- lapply(cases, function(case) {
  list(key = case$key, cov_type = case$cov_type, result = run_case(case))
})
cat(toJSON(
  list(
    results = results,
    fixest_version = as.character(packageVersion("fixest")),
    r_version = R.version.string
  ),
  auto_unbox = TRUE, digits = NA, na = "null", null = "null"
))
