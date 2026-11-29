//! `cov_type`別の共分散・統計量の関係。

use super::{baseline_input, fit};
use crate::nonlinear::common::{CovType, MleFitOptions, SolverType};
use crate::nonlinear::ordered_probit::OrderedProbitEstimator;
use crate::shared::group_codes::GroupCodes;

/// `hc1`は`hc0`の`n/(n-k)`倍で、`k`は総パラメータ数（傾き3・閾値3で6）。
#[test]
fn hc1_scales_hc0_by_the_total_number_of_parameters() {
    let hc0 = fit(baseline_input(), SolverType::Newton, CovType::Hc0).unwrap();
    let hc1 = fit(baseline_input(), SolverType::Newton, CovType::Hc1).unwrap();
    let factor = 800.0 / (800.0 - 6.0);
    for a in 0..6 {
        for b in 0..6 {
            let expected = *hc0.cov_params().get(a, b) * factor;
            assert!(
                (*hc1.cov_params().get(a, b) - expected).abs() <= 1e-14 * expected.abs().max(1e-3)
            );
        }
    }
    assert_eq!(hc0.params(), hc1.params());
}

/// 観測ごとに別のクラスターにすると、クラスターの補正`G/(G-1)·(n-1)/(n-k)`は`n/(n-k)`になり、
/// `hc1`と一致する（補正の`k`も総パラメータ数）。
#[test]
fn cluster_with_singleton_groups_equals_hc1() {
    let labels: Vec<String> = (0..800).map(|i| i.to_string()).collect();
    let cluster = fit(
        baseline_input(),
        SolverType::Newton,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&labels)),
        },
    )
    .unwrap();
    let hc1 = fit(baseline_input(), SolverType::Newton, CovType::Hc1).unwrap();
    for (a, b) in cluster.std_errors().iter().zip(hc1.std_errors()) {
        assert!((a - b).abs() <= 1e-12 * b, "{a} vs {b}");
    }
}

/// 信頼水準は信頼区間の幅だけを変え、点推定・標準誤差・p値は変えない（`z_{0.95}/z_{0.975}`の比）。
#[test]
fn confidence_level_changes_only_the_intervals() {
    let at95 = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let at90 = OrderedProbitEstimator::fit(
        baseline_input(),
        MleFitOptions {
            confidence_level: 0.90,
            ..super::options(SolverType::Newton, CovType::Classical)
        },
    )
    .unwrap();
    assert_eq!(at90.params(), at95.params());
    assert_eq!(at90.std_errors(), at95.std_errors());
    assert_eq!(at90.p_values(), at95.p_values());
    let ratio = 1.6448536269514722 / 1.959963984540054;
    for j in 0..6 {
        let half95 = at95.conf_upper()[j] - at95.params()[j];
        let half90 = at90.conf_upper()[j] - at90.params()[j];
        assert!((half90 - ratio * half95).abs() < 1e-12, "{j}");
    }
}
