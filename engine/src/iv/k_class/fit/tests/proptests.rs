//! property-basedテスト。ケース生成は`common::proptest_support`。

use super::*;
use crate::iv::common::proptest_support::{IvCase, assert_approx_eq, iv_case_strategy};
use crate::iv::two_sls::TwoSlsEstimator;
use crate::shared::test_timeout::proptest_config;
use proptest::prelude::*;
use std::collections::HashMap;

fn by_name(est: &KClassEstimator) -> HashMap<String, (f64, f64)> {
    est.param_names()
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name.clone(),
                (*est.params().get(i, 0), *est.std_errors().get(i, 0)),
            )
        })
        .collect()
}

fn liml(case: &IvCase, order: &[usize], z: &[Vec<f64>], y: &[f64]) -> Option<KClassEstimator> {
    let input = case.build_input(order, z, y).ok()?;
    KClassEstimator::fit(input, KClassSpec::Liml, CovType::Hc1, 0.95).ok()
}

proptest! {
    #![proptest_config(proptest_config(64))]

    /// LIMLは操作変数の張る空間と列名だけで決まる（除外操作変数の可逆な線形変換・`x_exog`の列順に
    /// 不変）。κは1以上。
    #[test]
    fn liml_depends_only_on_the_instrument_space(case in iv_case_strategy(false)) {
        let base = liml(&case, &case.identity_order(), &case.z, &case.y);
        let mixed = liml(&case, &case.shuffled_order(), &case.mixed_instruments(), &case.y);
        prop_assume!(base.is_some() && mixed.is_some());
        let (base, mixed) = (base.unwrap(), mixed.unwrap());

        prop_assert!(base.kappa() >= 1.0);
        assert_approx_eq(mixed.kappa(), base.kappa(), "kappa");
        let mixed_by_name = by_name(&mixed);
        for (name, (param, std_error)) in by_name(&base) {
            assert_approx_eq(mixed_by_name[&name].0, param, &name);
            assert_approx_eq(mixed_by_name[&name].1, std_error, &name);
        }
    }

    /// `κ = 1`は2SLSと同じ係数・標準誤差になる。
    #[test]
    fn kappa_one_matches_two_sls(case in iv_case_strategy(false)) {
        let input = case.input();
        prop_assume!(input.is_ok());
        let k_class = KClassEstimator::fit(
            input.unwrap(), KClassSpec::Fixed { kappa: 1.0 }, CovType::Hc1, 0.95);
        let two_sls = TwoSlsEstimator::fit(case.input().unwrap(), CovType::Hc1, 0.95);
        prop_assume!(k_class.is_ok() && two_sls.is_ok());
        let (k_class, two_sls) = (k_class.unwrap(), two_sls.unwrap());

        for i in 0..two_sls.k() {
            assert_approx_eq(
                *k_class.params().get(i, 0), *two_sls.params().get(i, 0), "params");
            assert_approx_eq(
                *k_class.std_errors().get(i, 0), *two_sls.std_errors().get(i, 0), "std_errors");
        }
    }

    /// LIMLの`κ`は、`y`の定数倍と平行移動に依らない（`W`の列の可逆な変換）。
    #[test]
    fn liml_kappa_is_invariant_to_the_scale_and_shift_of_the_outcome(
        case in iv_case_strategy(false)
    ) {
        let transformed: Vec<f64> = case.y.iter().map(|y| 3.0 * y - 7.0).collect();
        let base = liml(&case, &case.identity_order(), &case.z, &case.y);
        let moved = liml(&case, &case.identity_order(), &case.z, &transformed);
        prop_assume!(base.is_some() && moved.is_some());

        assert_approx_eq(moved.unwrap().kappa(), base.unwrap().kappa(), "kappa");
    }
}
