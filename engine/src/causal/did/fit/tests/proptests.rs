//! ランダムな結果変数で成り立つべき性質。

use proptest::prelude::*;

use super::*;
use crate::causal::did::test_support::staggered;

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
        &CovType::Robust,
        0.95,
    )
    .unwrap()
}

proptest! {
    /// 個体ごと・時点ごとの水準を足しても、差の差は変わらない。
    #[test]
    fn entity_and_time_shifts_leave_effects_and_std_errors_unchanged(
        y in outcomes(),
        (entity_shift, time_shift) in shifts(),
    ) {
        let mut base = staggered();
        base.y = y;
        let mut shifted = base.clone();
        for (row, value) in shifted.y.iter_mut().enumerate() {
            *value += entity_shift[row / 6] + time_shift[row % 6];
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
}
