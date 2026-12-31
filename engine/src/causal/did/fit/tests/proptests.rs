//! ランダムな結果変数で成り立つべき性質。

use proptest::prelude::*;

use super::*;
use crate::causal::did::test_support::{staggered, unbalanced};

fn outcomes() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-100.0_f64..100.0, 108)
}

fn shifts() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    (
        prop::collection::vec(-100.0_f64..100.0, 18),
        prop::collection::vec(-100.0_f64..100.0, 6),
    )
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(1.0)
}

fn fit_not_yet_treated(columns: &Columns) -> DidEstimator {
    DidEstimator::fit(
        &columns.input().unwrap(),
        ControlGroup::NotYetTreated,
        0,
        RelativeTime::Periods,
        &CovType::Robust,
        0.95,
    )
    .unwrap()
}

proptest! {
    /// 個体ごと・時点ごとの水準を足しても、差の差は変わらない。不均衡パネルでも、
    /// 2期とも観測された個体の変化を使うので変わらない。
    #[test]
    fn entity_and_time_shifts_leave_effects_and_std_errors_unchanged(
        y in prop::collection::vec(-100.0_f64..100.0, 98),
        (entity_shift, time_shift) in shifts(),
    ) {
        let mut base = unbalanced().0;
        base.y = y;
        let mut shifted = base.clone();
        for row in 0..shifted.y.len() {
            let unit: usize = shifted.entity[row].parse().unwrap();
            let time = shifted.time[row] as usize - 1;
            shifted.y[row] += entity_shift[unit] + time_shift[time];
        }

        let a = fit_not_yet_treated(&base);
        let b = fit_not_yet_treated(&shifted);

        for (x, z) in a.group_time_effects().iter().zip(b.group_time_effects()) {
            prop_assert!(close(x.effect.unwrap(), z.effect.unwrap()));
            if let (Some(i), Some(j)) = (x.inference, z.inference) {
                prop_assert!(close(i.std_error, j.std_error));
            }
        }
    }

    /// すべての個体がすべての時点にあれば、行を抽出の単位にしても点推定は同じになる。
    #[test]
    fn a_balanced_cross_section_has_the_same_effects_as_the_panel(y in outcomes()) {
        let mut columns = staggered();
        columns.y = y;

        let panel = fit_not_yet_treated(&columns);
        let cross_section = DidEstimator::fit(
            &columns.cross_section().unwrap(),
            ControlGroup::NotYetTreated,
            0, RelativeTime::Periods,
            &CovType::Robust,
            0.95,
        )
        .unwrap();

        for (x, z) in panel
            .group_time_effects()
            .iter()
            .zip(cross_section.group_time_effects())
        {
            prop_assert!(close(x.effect.unwrap(), z.effect.unwrap()));
            prop_assert_eq!((x.n_treated, x.n_control), (z.n_treated, z.n_control));
        }
    }

    /// 処置群の処置後の値に定数を足すと、処置後の効果だけがその分増える。
    #[test]
    fn a_constant_effect_is_added_to_the_post_treatment_cells_of_the_cohort(
        y in outcomes(),
        effect in -100.0_f64..100.0,
    ) {
        let mut base = staggered();
        base.y = y;
        let mut treated = base.clone();
        // 個体12-17（時点5からの群）の時点5・6の行。
        for (row, value) in treated.y.iter_mut().enumerate().skip(72) {
            if row % 6 >= 4 {
                *value += effect;
            }
        }

        let a = fit_default(&base).unwrap();
        let b = fit_default(&treated).unwrap();

        for (x, z) in a.group_time_effects().iter().zip(b.group_time_effects()) {
            let added = if x.cohort == 4 && x.time >= 4 { effect } else { 0.0 };
            prop_assert!(close(x.effect.unwrap() + added, z.effect.unwrap()));
        }
    }

    /// 処置群の処置後の値に同じ定数を足すと、処置後の集約はすべてその分増え、処置前は
    /// 変わらない。
    #[test]
    fn a_common_effect_is_added_to_every_post_treatment_aggregation(
        y in outcomes(),
        effect in -100.0_f64..100.0,
    ) {
        let mut base = staggered();
        base.y = y;
        let mut treated = base.clone();
        for (row, value) in treated.y.iter_mut().enumerate() {
            let first = match row / 6 {
                6..12 => 2,
                12.. => 4,
                _ => usize::MAX,
            };
            if row % 6 >= first {
                *value += effect;
            }
        }

        let a = fit_default(&base).unwrap();
        let b = fit_default(&treated).unwrap();

        prop_assert!(close(a.overall_att().effect + effect, b.overall_att().effect));
        for (x, z) in a.cohort_effects().iter().zip(b.cohort_effects()) {
            prop_assert!(close(x.effect + effect, z.effect));
        }
        for (x, z) in a.calendar_effects().iter().zip(b.calendar_effects()) {
            prop_assert!(close(x.effect + effect, z.effect));
        }
        for (x, z) in a.event_study().iter().zip(b.event_study()) {
            let added = if x.relative_time >= 0 { effect } else { 0.0 };
            prop_assert!(close(x.effect + added, z.effect));
        }
    }

    /// 事前トレンド検定の統計量は、結果の単位と行の順に依らない。
    #[test]
    fn pre_trend_test_is_invariant_to_the_units_of_the_outcome_and_the_row_order(
        y in outcomes(),
        scale in 1e-6_f64..1e6,
    ) {
        let mut base = staggered();
        base.y = y;
        let mut changed = base.clone();
        changed.y.iter_mut().for_each(|y| *y *= scale);
        changed.reverse();

        let a = fit_not_yet_treated(&base).pre_trend_test();
        let b = fit_not_yet_treated(&changed).pre_trend_test();

        prop_assert!(a.is_ok() && b.is_ok(), "{a:?} {b:?}");
        let (a, b) = (a.unwrap(), b.unwrap());
        prop_assert_eq!(a.relative_times, b.relative_times);
        prop_assert_eq!(a.excluded, b.excluded);
        prop_assert!(close(a.statistic, b.statistic), "{} {}", a.statistic, b.statistic);
        prop_assert!(close(a.p_value, b.p_value), "{} {}", a.p_value, b.p_value);
    }
}
