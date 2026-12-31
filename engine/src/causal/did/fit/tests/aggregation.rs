//! 集約の挙動。参照値との照合は`aggregate_reference`。

use super::*;
use crate::causal::did::test_support::{formula, staggered, uneven};
use crate::causal::did::{EffectInference, EventStudyEffect};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::{compute_inference_stat, critical_value};
use crate::shared::normal::StandardNormal;

fn fit_with(
    columns: &Columns,
    control_group: ControlGroup,
    anticipation: usize,
    relative_time: RelativeTime,
) -> DidEstimator {
    DidEstimator::fit(
        &columns.input().unwrap(),
        control_group,
        anticipation,
        relative_time,
        &CovType::Robust,
        0.95,
    )
    .unwrap()
}

#[test]
fn cohort_weights_are_the_shares_of_the_cohort_sizes() {
    let result = fit_default(&uneven().0).unwrap();

    let rows: Vec<(usize, usize, usize)> = result
        .cohort_effects()
        .iter()
        .map(|c| (c.cohort, c.n_treated, c.n_periods))
        .collect();
    assert_eq!(rows, vec![(2, 6, 4), (3, 4, 3), (4, 9, 2)]);
    for row in result.cohort_effects() {
        assert!((row.weight - row.n_treated as f64 / 19.0).abs() < 1e-15);
    }
    let weighted: f64 = result
        .cohort_effects()
        .iter()
        .map(|c| c.weight * c.effect)
        .sum();
    assert!((result.overall_att().effect - weighted).abs() < 1e-12);
}

#[test]
fn the_reference_row_of_the_event_study_counts_the_cohorts_without_inference() {
    let result = fit_default(&uneven().0).unwrap();

    let reference = result
        .event_study()
        .iter()
        .find(|r| r.relative_time == -1)
        .unwrap();

    assert_eq!((reference.n_cohorts, reference.effect), (3, 0.0));
    assert_eq!(reference.inference, None);
    assert!(!result.event_study_cov_times().contains(&-1));
}

#[test]
fn the_event_study_covariance_is_symmetric_with_the_variances_on_its_diagonal() {
    let result = fit_default(&uneven().0).unwrap();

    let cov = result.event_study_cov();
    let estimated: Vec<&EventStudyEffect> = result
        .event_study()
        .iter()
        .filter(|r| r.inference.is_some())
        .collect();
    assert_eq!(cov.nrows(), estimated.len());
    for (a, row) in estimated.iter().enumerate() {
        assert_eq!(result.event_study_cov_times()[a], row.relative_time);
        let se = row.inference.unwrap().std_error;
        assert!((cov.get(a, a).sqrt() - se).abs() < 1e-12);
        for b in 0..estimated.len() {
            assert!((cov.get(a, b) - cov.get(b, a)).abs() < 1e-12);
        }
    }
}

#[test]
fn values_count_relative_time_in_the_units_of_the_time_column() {
    let mut biennial = staggered();
    for t in &mut biennial.time {
        *t = 2008 + *t * 2;
    }
    for g in biennial.treatment_time.iter_mut().flatten() {
        *g = 2008 + *g * 2;
    }

    let periods = fit_with(
        &biennial,
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
    );
    let values = fit_with(
        &biennial,
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Values,
    );

    let times = |result: &DidEstimator| -> Vec<i64> {
        result
            .event_study()
            .iter()
            .map(|r| r.relative_time)
            .collect()
    };
    let doubled: Vec<i64> = times(&periods).iter().map(|e| 2 * e).collect();
    assert_eq!(times(&values), doubled);
    for (a, b) in periods.event_study().iter().zip(values.event_study()) {
        assert_eq!(
            (a.effect, a.n_cohorts, a.inference),
            (b.effect, b.n_cohorts, b.inference)
        );
    }
    for cell in values.group_time_effects() {
        let time = values.periods()[cell.time] - values.periods()[cell.cohort];
        assert_eq!(cell.relative_time, time);
    }
}

#[test]
fn an_estimate_replaces_the_reference_period_at_the_same_relative_time() {
    // 時点1・2・4・7・8。時点4の群の基準期は相対時点-2、時点7の群の基準期は-3になり、
    // -3には時点4の群の時点1の推定値もある。
    let times = [1, 2, 4, 7, 8];
    let treatment: Vec<Option<i64>> = (0..9).map(|i| [None, Some(4), Some(7)][i % 3]).collect();
    let outcomes: Vec<Vec<f64>> = (0..9_i64)
        .map(|i| {
            times
                .iter()
                .map(|&t| ((i * 5 + t * 11 + i * t) % 13) as f64)
                .collect()
        })
        .collect();
    let columns = Columns::balanced(&times, &treatment, &outcomes);

    let result = fit_with(
        &columns,
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Values,
    );

    let cell = result
        .group_time_effects()
        .iter()
        .find(|c| c.relative_time == -3 && c.cohort == 2)
        .unwrap();
    let row = result
        .event_study()
        .iter()
        .find(|r| r.relative_time == -3)
        .unwrap();
    assert_eq!((row.n_cohorts, Some(row.effect)), (1, cell.effect));
    assert!(row.inference.is_some());
    let reference = result
        .event_study()
        .iter()
        .find(|r| r.relative_time == -2)
        .unwrap();
    assert_eq!(
        (reference.n_cohorts, reference.effect, reference.inference),
        (1, 0.0, None)
    );
}

#[test]
fn anticipation_periods_stay_out_of_the_post_treatment_aggregations() {
    let columns = uneven().0;

    let result = fit_with(
        &columns,
        ControlGroup::NeverTreated,
        1,
        RelativeTime::Periods,
    );

    let anticipated = result
        .event_study()
        .iter()
        .find(|r| r.relative_time == -1)
        .unwrap();
    assert!(anticipated.inference.is_some());
    assert!(result.event_study_cov_times().contains(&-1));
    assert_eq!(result.calendar_effects()[0].time, 2);
    let periods: Vec<usize> = result
        .cohort_effects()
        .iter()
        .map(|c| c.n_periods)
        .collect();
    assert_eq!(periods, vec![4, 3, 2]);
}

#[test]
fn a_cohort_without_estimable_cells_is_left_out_of_every_aggregation() {
    let mut columns = staggered();
    // 処置されない個体を時点6の群にする。時点6は対照が無く、他の期も対照が無い。
    columns.treated.fill(1.0);
    for g in &mut columns.treatment_time {
        g.get_or_insert(6);
    }

    let result = fit_with(
        &columns,
        ControlGroup::NotYetTreated,
        0,
        RelativeTime::Periods,
    );

    let cohorts: Vec<usize> = result.cohort_effects().iter().map(|c| c.cohort).collect();
    assert_eq!(cohorts, vec![2, 4]);
    let weights: f64 = result.cohort_effects().iter().map(|c| c.weight).sum();
    assert!((weights - 1.0).abs() < 1e-15);
    let reference = result
        .event_study()
        .iter()
        .find(|r| r.relative_time == -1)
        .unwrap();
    assert_eq!(reference.n_cohorts, 2);
    assert!(result.calendar_effects().iter().all(|c| c.time < 5));
}

/// 個体の水準と時点の水準だけの結果に、群ごとに一定の効果を足す。
fn without_noise(effects: [f64; 2]) -> Columns {
    let mut columns = staggered();
    for row in 0..columns.y.len() {
        let (unit, time) = (row / 6, row % 6 + 1);
        let effect = match unit {
            6..12 if time >= 3 => effects[0],
            12.. if time >= 5 => effects[1],
            _ => 0.0,
        };
        columns.y[row] = (unit * 3 + time * 7) as f64 + effect;
    }
    columns
}

#[test]
fn aggregations_of_identical_effects_give_no_inference() {
    let result = fit_default(&without_noise([2.0, 2.0])).unwrap();

    let overall = result.overall_att();
    assert!((overall.effect - 2.0).abs() < 1e-12);
    assert_eq!(overall.inference, None);
    assert!(result.event_study().iter().all(|r| r.inference.is_none()));
    assert!(
        result
            .cohort_effects()
            .iter()
            .all(|r| r.inference.is_none())
    );
    assert!(
        result
            .calendar_effects()
            .iter()
            .all(|r| r.inference.is_none())
    );
}

#[test]
fn different_cohort_effects_leave_the_uncertainty_of_the_weights() {
    let result = fit_default(&without_noise([2.0, 5.0])).unwrap();

    // 群内の偏差は0なので、全体ATTの分散は群の構成比の推定だけから生じる。
    let inference = result.overall_att().inference.unwrap();
    let expected = (6.0 * (2.0 - 3.5_f64).powi(2) + 6.0 * (5.0 - 3.5_f64).powi(2)).sqrt()
        * (18.0 / 12.0)
        / 18.0;
    assert!((inference.std_error - expected).abs() < 1e-12);
    assert!(
        result
            .cohort_effects()
            .iter()
            .all(|r| r.inference.is_none())
    );

    // イベントスタディは、検定できる行とできない行が混ざる。できない行と列は厳密に0。
    let rows: Vec<&EventStudyEffect> = result
        .event_study()
        .iter()
        .filter(|r| result.event_study_cov_times().contains(&r.relative_time))
        .collect();
    let testable: Vec<bool> = rows.iter().map(|r| r.inference.is_some()).collect();
    assert!(testable.contains(&true) && testable.contains(&false));
    let cov = result.event_study_cov();
    for (i, row) in rows.iter().enumerate() {
        if let Some(inference) = row.inference {
            assert!((cov.get(i, i).sqrt() - inference.std_error).abs() < 1e-12);
        }
        for j in 0..rows.len() {
            if !(testable[i] && testable[j]) {
                assert_eq!(*cov.get(i, j), 0.0, "{i} {j}");
            }
        }
    }
}

#[test]
fn zero_std_errors_of_aggregations_do_not_depend_on_the_level_or_unit_of_the_outcome() {
    for (unit, level) in [(1e-12, 0.0), (1.0, 0.0), (1e12, 0.0), (1.0, 1e9)] {
        let rescaled = |mut columns: Columns| {
            for y in &mut columns.y {
                *y = *y * unit + level;
            }
            columns
        };

        let identical = fit_default(&rescaled(without_noise([2.0, 2.0]))).unwrap();
        let different = fit_default(&rescaled(without_noise([2.0, 5.0]))).unwrap();

        assert_eq!(identical.overall_att().inference, None, "{unit} {level}");
        assert!(
            different.overall_att().inference.is_some(),
            "{unit} {level}"
        );
    }
}

#[test]
fn outcomes_that_are_all_zero_give_no_inference() {
    let mut columns = staggered();
    columns.y.fill(0.0);

    let result = fit_default(&columns).unwrap();

    assert_eq!(result.overall_att().inference, None);
    assert!(
        result
            .group_time_effects()
            .iter()
            .all(|c| c.inference.is_none())
    );
}

#[test]
fn event_study_and_calendar_rows_count_their_cohorts() {
    let result = fit_default(&uneven().0).unwrap();

    let calendar: Vec<usize> = result
        .calendar_effects()
        .iter()
        .map(|r| r.n_cohorts)
        .collect();
    assert_eq!(calendar, vec![1, 2, 3, 3]);
    let event_study: Vec<(i64, usize)> = result
        .event_study()
        .iter()
        .map(|r| (r.relative_time, r.n_cohorts))
        .collect();
    assert_eq!(
        event_study,
        vec![
            (-4, 1),
            (-3, 2),
            (-2, 3),
            (-1, 3),
            (0, 3),
            (1, 3),
            (2, 2),
            (3, 1)
        ]
    );
}

#[test]
fn a_single_cohort_gives_the_same_estimates_in_every_aggregation() {
    let treatment: Vec<Option<i64>> = (0..12).map(|i| (i >= 6).then_some(3)).collect();
    let (columns, _) = formula(&[1, 2, 3, 4, 5], &treatment);

    let result = fit_default(&columns).unwrap();

    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
    let std_error = |inference: Option<EffectInference>| inference.unwrap().std_error;
    let cohort = result.cohort_effects()[0];
    assert_eq!((result.cohort_effects().len(), cohort.weight), (1, 1.0));
    close(result.overall_att().effect, cohort.effect);
    close(
        std_error(result.overall_att().inference),
        std_error(cohort.inference),
    );
    let cells = result.group_time_effects();
    for row in result.event_study() {
        let cell = cells
            .iter()
            .find(|c| c.relative_time == row.relative_time)
            .unwrap();
        close(row.effect, cell.effect.unwrap());
        assert_eq!(row.inference.is_some(), cell.inference.is_some());
        if row.inference.is_some() {
            close(std_error(row.inference), std_error(cell.inference));
        }
    }
    for row in result.calendar_effects() {
        let cell = cells[row.time];
        close(row.effect, cell.effect.unwrap());
        close(std_error(row.inference), std_error(cell.inference));
    }
}

#[test]
fn treatment_times_within_the_same_gap_form_one_cohort() {
    let treatment: Vec<Option<i64>> = (0..9)
        .map(|i| [None, Some(2011), Some(2012)][i % 3])
        .collect();
    let (columns, _) = formula(&[2008, 2010, 2012, 2014], &treatment);

    let result = fit_default(&columns).unwrap();

    let cohorts: Vec<(usize, usize)> = result
        .cohort_effects()
        .iter()
        .map(|c| (c.cohort, c.n_treated))
        .collect();
    assert_eq!(cohorts, vec![(2, 6)]);
}

#[test]
fn inference_of_aggregations_uses_the_confidence_level_and_the_normal_distribution() {
    let result = DidEstimator::fit(
        &uneven().0.input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &CovType::Robust,
        0.9,
    )
    .unwrap();

    let overall = result.overall_att();
    let rows = std::iter::once((overall.effect, overall.inference))
        .chain(result.event_study().iter().map(|r| (r.effect, r.inference)))
        .chain(
            result
                .cohort_effects()
                .iter()
                .map(|r| (r.effect, r.inference)),
        )
        .chain(
            result
                .calendar_effects()
                .iter()
                .map(|r| (r.effect, r.inference)),
        );
    let crit = critical_value(&StandardNormal, 0.9);
    let mut tested = 0;
    for (effect, inference) in rows {
        let Some(inference) = inference else { continue };
        tested += 1;
        let se = inference.std_error;
        let expected = compute_inference_stat(&StandardNormal, effect, se, crit);
        assert_eq!(inference.stat, expected);
        let half_width = 1.644_853_626_951_472_7 * se;
        assert!((inference.stat.conf_high - effect - half_width).abs() < 1e-9);
    }
    // 全体1、イベントスタディ7（基準期を除く）、群3、暦時間4。
    assert_eq!(tested, 15);
}

/// 処置群と対照をそれぞれ1つのクラスターにして推定する。
fn fit_by_treatment(columns: &Columns) -> DidEstimator {
    let labels: Vec<String> = columns.treated.iter().map(f64::to_string).collect();
    DidEstimator::fit(
        &columns.input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &CovType::Cluster {
            groups: Some(GroupCodes::from_labels(&labels)),
            column: "state".to_string(),
        },
        0.95,
    )
    .unwrap()
}

#[test]
fn a_cluster_per_arm_leaves_no_inference_and_a_zero_covariance() {
    // 非整数の水準にして、丸め誤差が出るようにする。群ごとの効果は違う。
    let mut columns = without_noise([0.3, 1.7]);
    for y in &mut columns.y {
        *y = *y * 0.1 + 0.7;
    }

    let result = fit_by_treatment(&columns);

    assert_eq!(result.overall_att().inference, None);
    assert!(result.event_study().iter().all(|r| r.inference.is_none()));
    let cov = result.event_study_cov();
    for a in 0..cov.nrows() {
        for b in 0..cov.ncols() {
            assert_eq!(*cov.get(a, b), 0.0);
        }
    }
}

#[test]
fn the_weight_term_stays_zero_up_to_rounding_with_large_cohorts_in_one_cluster() {
    // 処置クラスターの中で、群の構成比の項が打ち消し合う。単位ごとに足したり、まとめた項を
    // 先に足したりすると、件数の分だけ丸め誤差が積み上がる。
    let treatment: Vec<Option<i64>> = (0..270_000)
        .map(|i| match i {
            0..100_000 => Some(2),
            100_000..170_000 => Some(3),
            _ => None,
        })
        .collect();
    let (columns, _) = formula(&[1, 2, 3], &treatment);
    // 行の`(個体, 時点)`と、処置後の効果（処置前と対照は0）。
    let cell = |row: usize| {
        let (unit, time) = (row / 3, row % 3 + 1);
        let effect = match unit {
            0..100_000 if time >= 2 => 1,
            100_000..170_000 if time >= 3 => 2,
            _ => 0,
        };
        (time, effect)
    };
    // セル内が定数の値と、セル内にばらつきのある0/1の値。
    let constant: fn(usize, usize, usize) -> f64 =
        |_, time, effect| time as f64 * 0.1 + [0.0, 0.3, 1.7][effect];
    // 行の番号から作る擬似乱数（SplitMix64）。値の並びが規則的だと誤差が打ち消し合い、
    // 積み上げる実装でも通ってしまう。
    let binary: fn(usize, usize, usize) -> f64 = |row, _, effect| {
        let mut x = (row as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        f64::from(u8::from(x % 1000 < [200, 300, 900][effect]))
    };
    for outcome in [constant, binary] {
        let mut columns = columns.clone();
        for (row, y) in columns.y.iter_mut().enumerate() {
            let (time, effect) = cell(row);
            *y = outcome(row, time, effect);
        }

        let result = fit_by_treatment(&columns);

        assert_eq!(result.overall_att().inference, None);
    }
}

#[test]
fn the_row_order_does_not_change_the_aggregations() {
    let (sorted, _) = uneven();
    let mut reversed = sorted.clone();
    reversed.reverse();

    let a = fit_default(&sorted).unwrap();
    let b = fit_default(&reversed).unwrap();

    let close = |x: f64, y: f64| assert!((x - y).abs() < 1e-12, "{x} {y}");
    close(a.overall_att().effect, b.overall_att().effect);
    for (x, y) in a.event_study().iter().zip(b.event_study()) {
        close(x.effect, y.effect);
    }
    for (x, y) in a.cohort_effects().iter().zip(b.cohort_effects()) {
        close(x.effect, y.effect);
    }
    for (x, y) in a.calendar_effects().iter().zip(b.calendar_effects()) {
        close(x.effect, y.effect);
    }
    let cov = a.event_study_cov();
    for i in 0..cov.nrows() {
        for j in 0..cov.ncols() {
            close(*cov.get(i, j), *b.event_study_cov().get(i, j));
        }
    }
}
