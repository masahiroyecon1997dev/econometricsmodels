//! `fit`を通すテスト。

mod basic;
mod cluster;
mod fuzzy;
mod proptests;
mod reference;
mod validation;

use crate::causal::rdd::test_support::{Data, Settings, fit};

/// 各要素は順に`conventional`・`robust`の行、または閾値の`left`・`right`。
pub(super) struct Expected {
    pub(super) estimate: [f64; 2],
    pub(super) std_error: [f64; 2],
    pub(super) p_value: [f64; 2],
    pub(super) conf_low: [f64; 2],
    pub(super) conf_high: [f64; 2],
    /// `bandwidth`・`bias_bandwidth`。
    pub(super) bandwidths: [f64; 2],
    pub(super) n_obs: [usize; 2],
    pub(super) n_effective: [usize; 2],
    pub(super) n_unique: [usize; 2],
}

pub(super) fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-8 * expected.abs(),
        "{label}: {actual:e} vs {expected:e}"
    );
}

pub(super) fn check(data: &Data, settings: Settings, expected: &Expected) {
    let result = fit(data, settings).expect("the reference case is estimable");
    for (i, row) in [result.conventional(), result.robust()].iter().enumerate() {
        assert_close(row.estimate, expected.estimate[i], "estimate");
        assert_close(row.std_error, expected.std_error[i], "std_error");
        assert_eq!(row.inference.stat, row.estimate / row.std_error);
        assert_close(row.inference.p_value, expected.p_value[i], "p_value");
        assert_close(row.inference.conf_low, expected.conf_low[i], "conf_low");
        assert_close(row.inference.conf_high, expected.conf_high[i], "conf_high");
    }
    let bandwidths = result.bandwidths();
    assert_close(bandwidths.bandwidth(), expected.bandwidths[0], "bandwidth");
    assert_close(
        bandwidths.bias_bandwidth(),
        expected.bandwidths[1],
        "bias_bandwidth",
    );
    for (actual, expected) in [
        (result.n_obs_by_side(), expected.n_obs),
        (result.n_effective(), expected.n_effective),
        (result.n_unique(), expected.n_unique),
    ] {
        assert_eq!([actual.left, actual.right], expected);
    }
}
