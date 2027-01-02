//! property-basedテスト。ランダムなパネルで、固定効果の吸収・行の順序・`y`の尺度についての不変性と、
//! 古典的な重みの2段階GMMがFE-2SLSの係数になることを確かめる。

use proptest::prelude::*;

use super::{fit_with, two_step};
use crate::panel::fe::FeCovType;
use crate::panel::fe_iv::common::test_support::proptest_case::{
    FeIvCase, assert_all_approx_eq, fe_iv_case_strategy, fe_iv_cov_strategy, scaled,
};
use crate::panel::fe_iv::gmm::FeWeightType;
use crate::panel::fe_iv::two_sls::FeTwoSlsEstimator;
use crate::shared::test_timeout::proptest_config;

fn weight_strategy() -> impl Strategy<Value = FeWeightType> {
    prop_oneof![Just(FeWeightType::Classical), Just(FeWeightType::Robust)]
}

/// 2段階GMMの係数と標準誤差（`x`、`d`の順）。推定に失敗したら`None`。
fn estimate(
    case: &FeIvCase,
    weight: FeWeightType,
    cov_type: FeCovType,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let est = fit_with(case.input(), case.effects, two_step(weight), cov_type).ok()?;
    Some((scaled(est.params(), 1.0), scaled(est.std_errors(), 1.0)))
}

proptest! {
    #![proptest_config(proptest_config(64))]

    /// `y`に固定効果を足しても、係数と標準誤差は変わらない。
    #[test]
    fn estimates_are_invariant_to_fixed_effects_in_y(
        case in fe_iv_case_strategy(),
        weight in weight_strategy(),
        cov_type in fe_iv_cov_strategy(),
    ) {
        let base = estimate(&case, weight.clone(), cov_type.clone());
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();
        let shifted = estimate(&case.with_fixed_effects_in_y(), weight, cov_type);
        prop_assert!(shifted.is_some());
        let (params2, se2) = shifted.unwrap();

        assert_all_approx_eq(&params2, &params, "params");
        assert_all_approx_eq(&se2, &se, "se");
    }

    /// 行の並べ替えと個体の番号の付け替えで、結果は変わらない。
    #[test]
    fn estimates_are_invariant_to_row_order_and_entity_relabeling(
        case in fe_iv_case_strategy(),
        weight in weight_strategy(),
        cov_type in fe_iv_cov_strategy(),
    ) {
        let base = estimate(&case, weight.clone(), cov_type.clone());
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();
        let permuted = estimate(&case.permuted(), weight, cov_type);
        prop_assert!(permuted.is_some());
        let (params2, se2) = permuted.unwrap();

        assert_all_approx_eq(&params2, &params, "params");
        assert_all_approx_eq(&se2, &se, "se");
    }

    /// `y`を`c`倍すると、係数は`c`倍、標準誤差は`|c|`倍になる。
    #[test]
    fn estimates_scale_with_y(
        case in fe_iv_case_strategy(),
        weight in weight_strategy(),
        cov_type in fe_iv_cov_strategy(),
        c in prop_oneof![-10.0f64..-0.1, 0.1f64..10.0],
    ) {
        let base = estimate(&case, weight.clone(), cov_type.clone());
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();
        let rescaled = estimate(&case.with_scaled_y(c), weight, cov_type);
        prop_assert!(rescaled.is_some());
        let (params2, se2) = rescaled.unwrap();

        let expected_params: Vec<f64> = params.iter().map(|p| p * c).collect();
        let expected_se: Vec<f64> = se.iter().map(|s| s * c.abs()).collect();
        assert_all_approx_eq(&params2, &expected_params, "params");
        assert_all_approx_eq(&se2, &expected_se, "se");
    }

    /// 古典的な重み`σ̂²Z̃'Z̃`の2段階GMMの係数は、FE-2SLSの係数と一致する。
    #[test]
    fn classical_weight_gives_the_fe_2sls_coefficients(case in fe_iv_case_strategy()) {
        let gmm = estimate(&case, FeWeightType::Classical, FeCovType::Classical);
        prop_assume!(gmm.is_some());
        let (params, _) = gmm.unwrap();
        let two_sls =
            FeTwoSlsEstimator::fit(case.input(), case.effects, FeCovType::Classical, 0.95);
        prop_assert!(two_sls.is_ok());

        assert_all_approx_eq(&params, &scaled(two_sls.unwrap().params(), 1.0), "params");
    }
}
