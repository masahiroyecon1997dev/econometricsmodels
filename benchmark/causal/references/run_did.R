# DIDの主リファレンス（R `did`）。1つのデータに複数のケースを適用し、JSONを標準出力に書く。
#
# 使い方: Rscript run_did.R <data.csv> <cases.json> <panel|unbalanced|rcs>
#   data.csv: 列`id`（反復クロスセクションには無い）・`t`・`y`・`d`・`start`・`cl`と、
#             共変量の列
#   cases.json: `benchmark/causal/did_cases.py`の`cases()`の出力
#
# `did`は`base_period="universal"`・`bstrap=FALSE`で呼ぶ。本パッケージの定義に合わせて、
# 時点は観測される時点の順の番号にして渡し、処置時点はそれ以降の最初の観測期にする
# （`did`の`anticipation`は時点の値で数え、本パッケージは期の数で数えるため。観測期の
# 間にある処置時点も、`did`は別の群のままにする）。
#
# ATT(g,t)と影響関数は、パネル・反復クロスセクションは`att_gt`の値。不均衡パネルは
# `did`に相当する推定が無い（`allow_unbalanced_panel=TRUE`は全観測のセル平均になる）ので、
# (g,t)ごとに2期とも観測された個体を`DRDID::drdid_panel`に渡す。
#
# 共変量があるケースは、`att_gt`に`xformla`を渡す（`est_method="dr"`は既定）。不均衡パネルの
# `drdid_panel`には、比較する2期のうち早い方の期の値を渡す。打ち切った対照の数
# `n_trimmed`は`did`が返さないので、下の`count_trimmed`が傾向スコアを推定して数える。
#
# 集約（全体・群ごと・イベントスタディ・暦時間）は、下の`aggregate_case`が定義式から計算する。
# 定義: 群をまたぐ平均θは群の大きさ（群の単位の数）で重み付けし、構成比を推定した分として、
# 群gに属する単位の影響関数に`(a_g - θ) / P`（Pは含まれる群の構成比の和）を足す。
# `did::aggte`が同じものを計算できる場合（不均衡でなく、相対時点が同じ定義になる場合）は、
# `aggte`の値と一致することを確かめる。イベントスタディは`aggte`の推定値と影響関数に
# 置き換え、全体・群ごと・暦時間は定義式から計算した値を出力する。

suppressMessages({
  library(did)
  library(DRDID)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], check.names = FALSE)
cases <- fromJSON(args[2], simplifyVector = FALSE)
data_type <- args[3]

# 照合の許容誤差（この中の自前の計算と`aggte`の一致の確認）。
CHECK_TOL <- 1e-9
# 標準誤差が0とみなす相対的なしきい値（このスクリプトのデータには該当が無いことを確かめる）。
ZERO_SE <- 1e-10
# 傾向スコアがこの値以上の対照は打ち切る（`DRDID`の`trim.level`の既定）。
TRIM_LEVEL <- 0.995

times <- sort(unique(data$t))
data$ti <- match(data$t, times)
data$gi <- vapply(
  data$start,
  function(v) if (is.na(v)) 0L else which(times >= v)[1],
  integer(1)
)
data$unit <- if (data_type == "rcs") {
  seq_len(nrow(data))
} else {
  match(data$id, unique(data$id))
}
n_units <- max(data$unit)
first_rows <- match(seq_len(n_units), data$unit)
unit_g <- data$gi[first_rows]
unit_cl <- data$cl[first_rows]
cohorts <- sort(unique(unit_g[unit_g > 0]))
n_times <- length(times)

se_of <- function(psi, cov_type) {
  sum_psi <- if (cov_type == "cluster") rowsum(psi, unit_cl) else psi
  sqrt(colSums(as.matrix(sum_psi)^2)) / n_units
}

check_close <- function(ours, theirs, label) {
  scale <- pmax(abs(theirs), 1)
  if (length(ours) != length(theirs) || any(abs(ours - theirs) / scale > CHECK_TOL)) {
    stop(sprintf(
      "%s differs from did: %s / %s", label,
      paste(format(ours, digits = 12), collapse = " "),
      paste(format(theirs, digits = 12), collapse = " ")
    ))
  }
}

# ── ATT(g,t) ───────────────────────────────────────────────────────

covariates_of <- function(case) as.character(unlist(case$covariates))

run_att_gt <- function(case, t_values, g_values) {
  input <- data.frame(
    y = data$y, unit = data$unit, t = t_values, g = g_values, cl = data$cl
  )
  covariates <- covariates_of(case)
  input[covariates] <- data[covariates]
  att_gt(
    xformla = if (length(covariates) > 0) reformulate(covariates) else NULL,
    yname = "y", tname = "t", idname = "unit", gname = "g", data = input,
    panel = data_type != "rcs",
    control_group = if (case$control_group == "never_treated") "nevertreated" else "notyettreated",
    anticipation = case$anticipation,
    base_period = "universal", bstrap = FALSE, cband = FALSE,
    clustervars = if (case$cov_type == "cluster") "cl" else NULL
  )
}

# `did`は影響関数の行を群の順に並べ替える。行が指す単位の番号（`DIDparams$data`の並び）を
# 返す。パネルは先頭の時点の個体の並び、反復クロスセクションは行の並び。
unit_order <- function(mp) {
  sorted <- as.data.frame(mp$DIDparams$data)
  order <- if (data_type == "rcs") sorted$unit else sorted$unit[sorted$t == min(sorted$t)]
  stopifnot(length(order) == n_units, !anyDuplicated(order))
  order
}

# 影響関数（行が`unit_order`の順）を、単位の番号の順にする。
by_unit <- function(psi, mp) {
  psi <- as.matrix(psi)
  stopifnot(nrow(psi) == n_units)
  result <- psi
  result[unit_order(mp), ] <- psi
  result
}

control_units <- function(case, g, t, base) {
  never <- unit_g == 0
  if (case$control_group == "never_treated") {
    never
  } else {
    (never | unit_g > max(t, base) + case$anticipation) & unit_g != g
  }
}

# 2期とも観測された個体の結果（無ければNA）。
outcome_at <- function(t) {
  y <- rep(NA_real_, n_units)
  rows <- which(data$ti == t)
  y[data$unit[rows]] <- data$y[rows]
  y
}

# 単位ごとの、時点`t`の設計行列（切片と共変量）。
design_at <- function(case, t) {
  x <- matrix(NA_real_, n_units, 1 + length(covariates_of(case)))
  rows <- which(data$ti == t)
  x[data$unit[rows], ] <- cbind(1, as.matrix(data[rows, covariates_of(case), drop = FALSE]))
  x
}

# 打ち切った対照の数。`x`は比較に使う観測の設計行列、`d`は処置群かどうか。
count_trimmed <- function(x, d) {
  score <- glm.fit(x, d, family = binomial(), control = list(epsilon = 1e-12, maxit = 100))
  sum(d == 0 & score$fitted.values >= TRIM_LEVEL)
}

group_time <- function(case, mp) {
  grid <- list()
  for (g in cohorts) {
    base <- g - 1 - case$anticipation
    stopifnot(base >= 1)
    for (t in seq_len(n_times)) {
      row <- list(
        g = g, t = t, att = NA_real_, psi = NULL, n_treated = 0L, n_control = 0L,
        n_trimmed = 0L
      )
      control <- control_units(case, g, t, base)
      treated <- unit_g == g
      if (data_type == "rcs") {
        at_t <- data$ti == t
        row$n_treated <- sum(at_t & treated[data$unit])
        row$n_control <- sum(at_t & control[data$unit])
      } else {
        y1 <- outcome_at(t)
        y0 <- outcome_at(base)
        both <- !is.na(y1) & !is.na(y0)
        row$n_treated <- sum(both & treated)
        row$n_control <- sum(both & control)
      }
      if (t == base) {
        row$att <- 0
      } else if (data_type == "unbalanced") {
        if (row$n_treated > 0 && row$n_control > 0) {
          keep <- both & (treated | control)
          x <- if (length(covariates_of(case)) > 0) {
            design_at(case, min(t, base))[keep, , drop = FALSE]
          } else {
            NULL
          }
          est <- drdid_panel(
            y1 = y1[keep], y0 = y0[keep], D = as.numeric(treated[keep]),
            covariates = x, inffunc = TRUE
          )
          psi <- numeric(n_units)
          psi[keep] <- est$att.inf.func * n_units / sum(keep)
          row$att <- est$ATT
          row$psi <- psi
        }
      } else {
        found <- which(mp$group == g & mp$t == t)
        if (length(found) == 1 && !is.na(mp$att[found])) {
          row$att <- mp$att[found]
          row$psi <- as.vector(by_unit(as.matrix(mp$inffunc)[, found, drop = FALSE], mp))
        } else if (length(covariates_of(case)) > 0) {
          # `did`は、傾向スコアが極端なセル等を推定値なしにする。本パッケージは値を返すので、
          # 参照値のデータにはそのセルを置かない。
          stopifnot(row$n_treated == 0 || row$n_control == 0)
        }
      }
      if (length(covariates_of(case)) > 0 && t != base && !is.null(row$psi)) {
        if (data_type == "rcs") {
          cell <- data$ti %in% c(t, base) & (treated | control)[data$unit]
          x <- cbind(1, as.matrix(data[cell, covariates_of(case), drop = FALSE]))
          row$n_trimmed <- count_trimmed(x, as.numeric(treated[data$unit[cell]]))
        } else {
          keep <- both & (treated | control)
          x <- design_at(case, min(t, base))[keep, , drop = FALSE]
          row$n_trimmed <- count_trimmed(x, as.numeric(treated[keep]))
        }
      }
      grid[[length(grid) + 1]] <- row
    }
  }
  grid
}

# ── 集約 ───────────────────────────────────────────────────────────

# `items`（`g`・`value`・`psi`のリスト。`g`は重複しない）を群の大きさで重み付けする。
by_cohort_size <- function(items) {
  g <- vapply(items, function(x) x$g, numeric(1))
  value <- vapply(items, function(x) x$value, numeric(1))
  sizes <- vapply(g, function(x) sum(unit_g == x), numeric(1))
  weight <- sizes / sum(sizes)
  theta <- sum(weight * value)
  psi <- as.vector(Reduce(`+`, Map(function(x, w) w * x$psi, items, weight)))
  share_sum <- sum(sizes) / n_units
  for (j in seq_along(g)) {
    members <- unit_g == g[j]
    psi[members] <- psi[members] + (value[j] - theta) / share_sum
  }
  list(value = theta, psi = psi, weight = weight)
}

aggregate_case <- function(case, grid) {
  anticipation <- case$anticipation
  base_of <- function(g) g - 1 - anticipation
  estimable <- Filter(function(x) !is.null(x$psi), grid)
  label <- function(x) {
    if (case$relative_time == "values") times[x$t] - times[x$g] else x$t - x$g
  }

  cohort_items <- list()
  for (g in cohorts) {
    post <- Filter(function(x) x$g == g && x$t >= g, estimable)
    if (length(post) == 0) next
    cohort_items[[length(cohort_items) + 1]] <- list(
      g = g,
      value = mean(vapply(post, function(x) x$att, numeric(1))),
      psi = Reduce(`+`, lapply(post, function(x) x$psi)) / length(post),
      n_periods = length(post)
    )
  }
  stopifnot(length(cohort_items) > 0)
  overall <- by_cohort_size(cohort_items)

  labels <- vapply(grid, label, numeric(1))
  event_study <- list()
  for (e in sort(unique(labels))) {
    at_e <- grid[labels == e]
    items <- Filter(function(x) !is.null(x$psi), at_e)
    if (length(items) > 0) {
      agg <- by_cohort_size(lapply(
        items, function(x) list(g = x$g, value = x$att, psi = x$psi)
      ))
      pre <- any(vapply(items, function(x) x$t < x$g - anticipation, logical(1)))
      in_anticipation <- any(vapply(
        items, function(x) x$t >= x$g - anticipation && x$t < x$g, logical(1)
      ))
      event_study[[length(event_study) + 1]] <- list(
        e = e, value = agg$value, psi = agg$psi, n_cohorts = length(items),
        pre = pre, anticipation = in_anticipation
      )
    } else {
      # 基準期の行は、推定できる比較がある群のうち、基準期がこの相対時点のものを数える。
      n <- sum(vapply(at_e, function(x) {
        x$t == base_of(x$g) && any(vapply(estimable, function(z) z$g == x$g, logical(1)))
      }, logical(1)))
      if (n > 0) {
        event_study[[length(event_study) + 1]] <- list(
          e = e, value = 0, psi = NULL, n_cohorts = n, pre = FALSE, anticipation = FALSE
        )
      }
    }
  }

  calendar <- list()
  for (t in seq_len(n_times)) {
    items <- Filter(function(x) x$t == t && x$g <= t, estimable)
    if (length(items) == 0) next
    agg <- by_cohort_size(lapply(
      items, function(x) list(g = x$g, value = x$att, psi = x$psi)
    ))
    calendar[[length(calendar) + 1]] <- list(
      t = t, value = agg$value, psi = agg$psi, n_cohorts = length(items)
    )
  }

  list(
    overall = overall, cohorts = cohort_items, event_study = event_study,
    calendar = calendar
  )
}

# ── `did::aggte`との照合 ───────────────────────────────────────────

# `mp`（`att_gt`の結果）に`aggte`を適用した値を`agg`と照合し、イベントスタディだけを
# `aggte`の値に置き換える。
check_with_aggte <- function(case, agg, mp, compare_event_study) {
  group <- aggte(mp, type = "group", na.rm = TRUE)
  ours <- vapply(agg$cohorts, function(x) x$value, numeric(1))
  check_close(ours, group$att.egt, "cohort effects")
  check_close(agg$overall$value, group$overall.att, "overall ATT")
  check_close(se_of(agg$overall$psi, case$cov_type), group$overall.se, "overall SE")
  cohort_se <- vapply(agg$cohorts, function(x) se_of(x$psi, case$cov_type), numeric(1))
  check_close(cohort_se, group$se.egt, "cohort SEs")

  calendar <- aggte(mp, type = "calendar", na.rm = TRUE)
  check_close(
    vapply(agg$calendar, function(x) x$value, numeric(1)), calendar$att.egt,
    "calendar effects"
  )
  check_close(
    vapply(agg$calendar, function(x) se_of(x$psi, case$cov_type), numeric(1)),
    calendar$se.egt, "calendar SEs"
  )

  if (compare_event_study) {
    dynamic <- aggte(mp, type = "dynamic", na.rm = TRUE)
    es <- agg$event_study
    check_close(vapply(es, function(x) x$e, numeric(1)), dynamic$egt, "relative times")
    check_close(vapply(es, function(x) x$value, numeric(1)), dynamic$att.egt, "event study")
    with_se <- which(!vapply(es, function(x) is.null(x$psi), logical(1)))
    check_close(
      vapply(es[with_se], function(x) se_of(x$psi, case$cov_type), numeric(1)),
      dynamic$se.egt[with_se], "event study SEs"
    )
    # 共分散は`aggte`の影響関数から作る。
    psi <- by_unit(dynamic$inf.function$dynamic.inf.func.e, mp)[, with_se, drop = FALSE]
    for (j in seq_along(with_se)) {
      es[[with_se[j]]]$psi <- psi[, j]
      es[[with_se[j]]]$value <- dynamic$att.egt[with_se[j]]
    }
    agg$event_study <- es
  }
  agg
}

# ── 出力 ───────────────────────────────────────────────────────────

effect_columns <- function(value, se, level) {
  if (is.na(value) || is.na(se)) {
    return(list(
      effect = value, std_error = NA, test_stat = NA, p_value = NA,
      conf_lower = NA, conf_upper = NA
    ))
  }
  half <- qnorm(1 - (1 - level) / 2) * se
  list(
    effect = value, std_error = se, test_stat = value / se,
    p_value = 2 * pnorm(-abs(value / se)),
    conf_lower = value - half, conf_upper = value + half
  )
}

checked_se <- function(psi, value, cov_type) {
  if (is.null(psi)) return(NA_real_)
  se <- se_of(psi, cov_type)
  # このスクリプトのデータは、標準誤差が0になる(g,t)を持たない前提。
  stopifnot(se > ZERO_SE * max(abs(value), 1e-6))
  se
}

run_case <- function(case) {
  idx_t <- data$ti
  idx_g <- data$gi
  mp <- if (data_type == "unbalanced") NULL else run_att_gt(case, idx_t, idx_g)
  grid <- group_time(case, mp)
  agg <- aggregate_case(case, grid)

  if (data_type != "unbalanced") {
    consecutive <- all(diff(times) == 1)
    if (case$relative_time == "periods" || consecutive) {
      agg <- check_with_aggte(case, agg, mp, compare_event_study = TRUE)
    } else if (case$anticipation == 0) {
      # 時点が不等間隔で値で数える場合は、時点の値で`did`を呼んで照合する。基準期と
      # 別の群の推定値が同じ相対時点になると、`did`は基準期の0も平均するので比べない。
      g_values <- ifelse(data$gi == 0, 0, times[pmax(data$gi, 1)])
      mp_values <- run_att_gt(case, data$t, g_values)
      labels <- vapply(grid, function(x) times[x$t] - times[x$g], numeric(1))
      is_base <- vapply(grid, function(x) x$t == x$g - 1, logical(1))
      coincide <- length(intersect(labels[is_base], labels[!is_base])) > 0
      if (!coincide) {
        agg <- check_with_aggte(case, agg, mp_values, compare_event_study = TRUE)
      }
    }
  }

  level <- case$confidence_level
  cov_type <- case$cov_type
  value_of_time <- function(i) times[i]

  group_time_rows <- lapply(grid, function(x) {
    base <- x$g - 1 - case$anticipation
    relative <- if (case$relative_time == "values") times[x$t] - times[x$g] else x$t - x$g
    c(
      list(
        cohort = value_of_time(x$g), time = value_of_time(x$t), relative_time = relative,
        n_treated = x$n_treated, n_control = x$n_control, n_trimmed = x$n_trimmed
      ),
      effect_columns(x$att, checked_se(x$psi, x$att, cov_type), level)
    )
  })
  event_rows <- lapply(agg$event_study, function(x) {
    c(
      list(relative_time = x$e, n_cohorts = x$n_cohorts),
      effect_columns(x$value, checked_se(x$psi, x$value, cov_type), level)
    )
  })
  cohort_rows <- Map(function(x, w) {
    c(
      list(
        cohort = value_of_time(x$g), n_treated = sum(unit_g == x$g), weight = w,
        n_periods = x$n_periods
      ),
      effect_columns(x$value, checked_se(x$psi, x$value, cov_type), level)
    )
  }, agg$cohorts, agg$overall$weight)
  calendar_rows <- lapply(agg$calendar, function(x) {
    c(
      list(time = value_of_time(x$t), n_cohorts = x$n_cohorts),
      effect_columns(x$value, checked_se(x$psi, x$value, cov_type), level)
    )
  })

  tested <- Filter(function(x) !is.null(x$psi), agg$event_study)
  psi <- do.call(cbind, lapply(tested, function(x) x$psi))
  summed <- if (cov_type == "cluster") rowsum(psi, unit_cl) else psi
  cov <- crossprod(summed) / n_units^2
  keys <- vapply(tested, function(x) as.character(x$e), character(1))
  event_cov <- setNames(lapply(seq_along(keys), function(i) {
    setNames(as.list(cov[i, ]), keys)
  }), keys)

  pre <- which(vapply(tested, function(x) x$pre && !x$anticipation, logical(1)))
  mixed <- Filter(function(x) x$pre && x$anticipation, tested)
  # 影響関数の和は0なので、抽出の単位（クラスター、個体、行）の数が係数の数以下なら
  # 共分散は特異。本パッケージはエラーにするので、値ではなく特異であることを残す。
  n_sampling <- if (cov_type == "cluster") length(unique(unit_cl)) else n_units
  pre_trend <- NULL
  if (length(pre) > 0 && n_sampling <= length(pre)) {
    pre_trend <- list(singular = TRUE, df = length(pre))
  } else if (length(pre) > 0) {
    b <- vapply(tested[pre], function(x) x$value, numeric(1))
    statistic <- as.numeric(t(b) %*% solve(cov[pre, pre, drop = FALSE], b))
    pre_trend <- list(
      statistic = statistic,
      p_value = pchisq(statistic, length(pre), lower.tail = FALSE),
      df = length(pre),
      relative_times = as.list(vapply(tested[pre], function(x) x$e, numeric(1))),
      excluded = lapply(mixed, function(x) {
        list(relative_time = x$e, reason = "mixed_with_anticipation")
      })
    )
  }

  att <- agg$overall$value
  se <- checked_se(agg$overall$psi, att, cov_type)
  overall <- effect_columns(att, se, level)
  list(
    params = list(att = att),
    std_errors = list(att = se),
    test_stats = list(att = overall$test_stat),
    p_values = list(att = overall$p_value),
    conf_int = list(att = list(overall$conf_lower, overall$conf_upper)),
    cov_params = list(att = list(att = se^2)),
    group_time_effects = group_time_rows,
    event_study = event_rows,
    cohort_effects = unname(cohort_rows),
    calendar_effects = calendar_rows,
    event_study_cov = event_cov,
    pre_trend_test = pre_trend,
    n_obs = nrow(data),
    n_entities = if (data_type == "rcs") NULL else n_units,
    n_clusters = if (cov_type == "cluster") length(unique(unit_cl)) else NULL
  )
}

results <- lapply(cases, function(case) {
  list(key = case$key, cov_type = case$cov_type, result = run_case(case))
})
cat(toJSON(
  list(
    results = results,
    did_version = as.character(packageVersion("did")),
    DRDID_version = as.character(packageVersion("DRDID")),
    r_version = R.version.string
  ),
  auto_unbox = TRUE, digits = NA, na = "null", null = "null"
))
