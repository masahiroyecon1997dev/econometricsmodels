//! `cov_type`間の関係と信頼水準。

use super::{assert_close, baseline_input, fit, options};
use crate::nonlinear::common::{CovType, SolverType};
use crate::nonlinear::multinomial_logit::MultinomialLogitEstimator;
use crate::shared::group_codes::GroupCodes;

/// `hc1`の小標本補正の`k`は総パラメータ数`(J-1)k`。
#[test]
fn hc1_scales_hc0_by_the_total_number_of_parameters() {
    let hc0 = fit(baseline_input(), SolverType::Newton, CovType::Hc0).unwrap();
    let hc1 = fit(baseline_input(), SolverType::Newton, CovType::Hc1).unwrap();
    let factor = (600.0_f64 / 591.0).sqrt();
    let expected: Vec<f64> = hc0.std_errors().iter().map(|s| s * factor).collect();
    assert_close(hc1.std_errors(), &expected, 1e-12, "std_errors");
}

#[test]
fn cluster_with_singleton_groups_equals_hc1() {
    let labels: Vec<String> = (0..600).map(|i| format!("g{i}")).collect();
    let cluster = fit(
        baseline_input(),
        SolverType::Newton,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&labels)),
        },
    )
    .unwrap();
    let hc1 = fit(baseline_input(), SolverType::Newton, CovType::Hc1).unwrap();
    assert_close(cluster.std_errors(), hc1.std_errors(), 1e-12, "std_errors");
}

#[test]
fn confidence_level_changes_only_the_intervals() {
    let base = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let mut narrow_options = options(SolverType::Newton, CovType::Classical);
    narrow_options.confidence_level = 0.5;
    let narrow = MultinomialLogitEstimator::fit(baseline_input(), narrow_options).unwrap();
    assert_eq!(narrow.params(), base.params());
    assert_eq!(narrow.std_errors(), base.std_errors());
    assert_eq!(narrow.p_values(), base.p_values());
    for j in 0..9 {
        assert!(narrow.conf_lower()[j] > base.conf_lower()[j]);
        assert!(narrow.conf_upper()[j] < base.conf_upper()[j]);
    }
}
