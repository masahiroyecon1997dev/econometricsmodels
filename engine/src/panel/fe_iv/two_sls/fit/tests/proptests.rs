//! property-basedテスト。ランダムなパネルで、固定効果の吸収・行の順序・`y`の尺度についての不変性と、
//! ダミー変数を明示した2SLSとの一致を確かめる。

use proptest::prelude::*;

use super::{dummies, fit};
use crate::iv::common::{IvEstimate, IvInput};
use crate::iv::two_sls::TwoSlsEstimator;
use crate::linear::ols::CovType;
use crate::panel::fe::FeCovType;
use crate::panel::fe_iv::common::test_support::proptest_case::{
    FeIvCase, assert_all_approx_eq, fe_iv_case_strategy, fe_iv_cov_strategy, scaled,
};
use crate::shared::test_timeout::proptest_config;

/// 係数と標準誤差（`x`、`d`の順）。推定に失敗したら`None`。
fn estimate(case: &FeIvCase, cov_type: FeCovType) -> Option<(Vec<f64>, Vec<f64>)> {
    let est = fit(case.input(), case.effects, cov_type).ok()?;
    Some((scaled(est.params(), 1.0), scaled(est.std_errors(), 1.0)))
}

proptest! {
    #![proptest_config(proptest_config(64))]

    /// `y`に固定効果を足しても、係数と標準誤差は変わらない。
    #[test]
    fn estimates_are_invariant_to_fixed_effects_in_y(
        case in fe_iv_case_strategy(),
        cov_type in fe_iv_cov_strategy(),
    ) {
        let base = estimate(&case, cov_type.clone());
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();
        let shifted = estimate(&case.with_fixed_effects_in_y(), cov_type);
        prop_assert!(shifted.is_some());
        let (params2, se2) = shifted.unwrap();

        assert_all_approx_eq(&params2, &params, "params");
        assert_all_approx_eq(&se2, &se, "se");
    }

    /// 行の並べ替えと個体の番号の付け替えで、結果は変わらない。
    #[test]
    fn estimates_are_invariant_to_row_order_and_entity_relabeling(
        case in fe_iv_case_strategy(),
        cov_type in fe_iv_cov_strategy(),
    ) {
        let base = estimate(&case, cov_type.clone());
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();
        let permuted = estimate(&case.permuted(), cov_type);
        prop_assert!(permuted.is_some());
        let (params2, se2) = permuted.unwrap();

        assert_all_approx_eq(&params2, &params, "params");
        assert_all_approx_eq(&se2, &se, "se");
    }

    /// `y`を`c`倍すると、係数は`c`倍、標準誤差は`|c|`倍になる。
    #[test]
    fn estimates_scale_with_y(
        case in fe_iv_case_strategy(),
        cov_type in fe_iv_cov_strategy(),
        c in prop_oneof![-10.0f64..-0.1, 0.1f64..10.0],
    ) {
        let base = estimate(&case, cov_type.clone());
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();
        let rescaled = estimate(&case.with_scaled_y(c), cov_type);
        prop_assert!(rescaled.is_some());
        let (params2, se2) = rescaled.unwrap();

        let expected_params: Vec<f64> = params.iter().map(|p| p * c).collect();
        let expected_se: Vec<f64> = se.iter().map(|s| s * c.abs()).collect();
        assert_all_approx_eq(&params2, &expected_params, "params");
        assert_all_approx_eq(&se2, &expected_se, "se");
    }

    /// 効果のダミーを外生変数に加えた2SLSと、係数と古典的な標準誤差が一致する。
    #[test]
    fn estimates_match_2sls_with_dummy_variables(case in fe_iv_case_strategy()) {
        let base = estimate(&case, FeCovType::Classical);
        prop_assume!(base.is_some());
        let (params, se) = base.unwrap();

        let mut x_exog = vec![case.x.clone()];
        x_exog.extend(dummies(case.input().index().effect_codes()));
        let x_exog_names = (0..x_exog.len()).map(|j| format!("x{j}")).collect();
        let input = IvInput::from_columns(
            &case.y,
            &x_exog,
            x_exog_names,
            std::slice::from_ref(&case.d),
            vec!["d".to_string()],
            &[case.z1.clone(), case.z2.clone()],
            vec!["z1".to_string(), "z2".to_string()],
            false,
            "y".to_string(),
        )
        .unwrap();
        let lsdv = TwoSlsEstimator::fit(input, CovType::Classical, 0.95);
        prop_assert!(lsdv.is_ok());
        let lsdv = lsdv.unwrap();

        // 係数の順は`x`、ダミー、`d`。
        let slopes = [0, x_exog.len()];
        let lsdv_params: Vec<f64> = slopes.iter().map(|&j| *lsdv.params().get(j, 0)).collect();
        let lsdv_se: Vec<f64> = slopes.iter().map(|&j| *lsdv.std_errors().get(j, 0)).collect();
        assert_all_approx_eq(&params, &lsdv_params, "params");
        assert_all_approx_eq(&se, &lsdv_se, "se");
    }
}
