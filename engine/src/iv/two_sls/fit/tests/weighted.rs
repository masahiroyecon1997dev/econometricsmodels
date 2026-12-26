//! 重み付き2SLS（`IvInput::from_columns_weighted`）の`fit`のテスト。
//!
//! 重み付き2SLSは、`y`・`x_exog`（定数項列を含む）・`x_endog`・`instruments`を`sqrt(w)`倍した
//! データへの通常の2SLSと同じ。そのため、(1) 重みが全て1なら重みなしと一致、(2) 重みの定数倍で
//! 不変、(3) 手で`sqrt(w)`倍したデータ（定数項なし・定数項列を`sqrt(w)`として足す）の2SLSと一致、
//! (4) 重み付き`SST`のR²、(5) 定数のyの判定が元の尺度、を確かめる。

use crate::iv::common::{IvError, IvEstimate, IvInput};
use crate::iv::two_sls::TwoSlsEstimator;
use crate::iv::two_sls::test_support::*;
use crate::linear::ols::CovType;
use crate::shared::error::CommonError;

const COV_TYPES: [CovType; 3] = [CovType::Classical, CovType::Hc0, CovType::Hc1];

fn weights() -> Vec<f64> {
    vec![0.5, 2.0, 1.25, 0.75, 3.0, 1.5, 0.4, 2.5]
}

fn weighted_input(weights: &[f64]) -> IvInput {
    let (x1, x_endog, z1, z2, y) = nontrivial_x_exog_columns();
    IvInput::from_columns_weighted(
        &y,
        std::slice::from_ref(&x1),
        vec!["x1".to_string()],
        std::slice::from_ref(&x_endog),
        vec!["endog1".to_string()],
        &[z1, z2],
        vec!["z1".to_string(), "z2".to_string()],
        true,
        "y".to_string(),
        weights,
        "w".to_string(),
    )
    .unwrap()
}

/// 手で`sqrt(w)`倍したデータ（定数項は`sqrt(w)`の列として`x_exog`に足し、`include_intercept=false`）。
fn manually_scaled_input(weights: &[f64]) -> IvInput {
    let (x1, x_endog, z1, z2, y) = nontrivial_x_exog_columns();
    let sw: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
    let scale = |v: &[f64]| -> Vec<f64> { v.iter().zip(&sw).map(|(a, s)| a * s).collect() };
    IvInput::from_columns(
        &scale(&y),
        &[sw.clone(), scale(&x1)],
        vec!["const".to_string(), "x1".to_string()],
        &[scale(&x_endog)],
        vec!["endog1".to_string()],
        &[scale(&z1), scale(&z2)],
        vec!["z1".to_string(), "z2".to_string()],
        false,
        "y".to_string(),
    )
    .unwrap()
}

fn assert_close(actual: f64, expected: f64, rtol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= rtol * expected.abs().max(1e-300),
        "{what}: {actual} vs {expected}"
    );
}

fn assert_mat_close(a: &faer::Mat<f64>, b: &faer::Mat<f64>, rtol: f64, what: &str) {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()), "{what}");
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            assert_close(*a.get(i, j), *b.get(i, j), rtol, what);
        }
    }
}

/// 診断統計量（過剰識別・Wu-Hausman・部分F）を比べる。
fn assert_diagnostics_close(a: &TwoSlsEstimator, b: &TwoSlsEstimator, rtol: f64) {
    assert_close(
        a.overid_statistic().unwrap(),
        b.overid_statistic().unwrap(),
        rtol,
        "overid",
    );
    assert_close(
        a.wu_hausman_statistic().unwrap(),
        b.wu_hausman_statistic().unwrap(),
        rtol,
        "wu_hausman",
    );
    assert_close(
        a.weak_instrument_f_statistics()[0].1,
        b.weak_instrument_f_statistics()[0].1,
        rtol,
        "partial F",
    );
}

#[test]
fn fit_with_unit_weights_equals_the_unweighted_fit() {
    for cov_type in COV_TYPES {
        let plain =
            TwoSlsEstimator::fit(nontrivial_x_exog_input(), cov_type.clone(), 0.95).unwrap();
        let unit = TwoSlsEstimator::fit(weighted_input(&[1.0; 8]), cov_type, 0.95).unwrap();
        assert_mat_close(unit.params(), plain.params(), 1e-13, "params");
        assert_mat_close(unit.std_errors(), plain.std_errors(), 1e-13, "std_errors");
        assert_mat_close(unit.residuals(), plain.residuals(), 1e-13, "residuals");
        assert_close(unit.r_squared(), plain.r_squared(), 1e-13, "r_squared");
        assert_close(
            unit.adj_r_squared(),
            plain.adj_r_squared(),
            1e-13,
            "adj_r_squared",
        );
        assert_close(
            unit.wald_statistic().unwrap(),
            plain.wald_statistic().unwrap(),
            1e-12,
            "wald",
        );
        assert_diagnostics_close(&unit, &plain, 1e-12);
    }
}

#[test]
fn fit_is_invariant_to_a_constant_factor_of_the_weights() {
    let base = weights();
    let scaled: Vec<f64> = base.iter().map(|w| w * 137.0).collect();
    for cov_type in COV_TYPES {
        let a = TwoSlsEstimator::fit(weighted_input(&base), cov_type.clone(), 0.95).unwrap();
        let b = TwoSlsEstimator::fit(weighted_input(&scaled), cov_type, 0.95).unwrap();
        assert_mat_close(a.params(), b.params(), 1e-11, "params");
        assert_mat_close(a.std_errors(), b.std_errors(), 1e-11, "std_errors");
        assert_mat_close(a.residuals(), b.residuals(), 1e-11, "residuals");
        assert_close(a.r_squared(), b.r_squared(), 1e-11, "r_squared");
        assert_close(
            a.wald_statistic().unwrap(),
            b.wald_statistic().unwrap(),
            1e-10,
            "wald",
        );
        assert_diagnostics_close(&a, &b, 1e-10);
    }
}

#[test]
fn fit_equals_the_unweighted_fit_of_the_manually_scaled_data() {
    let w = weights();
    for cov_type in COV_TYPES {
        let weighted = TwoSlsEstimator::fit(weighted_input(&w), cov_type.clone(), 0.95).unwrap();
        let manual = TwoSlsEstimator::fit(manually_scaled_input(&w), cov_type, 0.95).unwrap();
        assert_mat_close(weighted.params(), manual.params(), 1e-12, "params");
        assert_mat_close(
            weighted.std_errors(),
            manual.std_errors(),
            1e-12,
            "std_errors",
        );
        assert_diagnostics_close(&weighted, &manual, 1e-11);
    }
}

#[test]
fn fit_reports_residuals_on_the_original_scale_and_r_squared_with_the_weighted_sst() {
    let w = weights();
    let (x1, x_endog, _z1, _z2, y) = nontrivial_x_exog_columns();
    let est = TwoSlsEstimator::fit(weighted_input(&w), CovType::Classical, 0.95).unwrap();
    let beta = est.params();
    let n = y.len();
    let mut ssr = 0.0;
    for i in 0..n {
        let fitted = beta.get(0, 0) + beta.get(1, 0) * x1[i] + beta.get(2, 0) * x_endog[i];
        let e = y[i] - fitted;
        // 公開する残差は元の尺度（`y - Xβ`）
        assert_close(
            *est.residuals().get(i, 0),
            e,
            1e-11,
            "original scale residual",
        );
        ssr += w[i] * e * e;
    }
    let w_sum: f64 = w.iter().sum();
    let y_bar = w.iter().zip(&y).map(|(wi, yi)| wi * yi).sum::<f64>() / w_sum;
    let sst: f64 = w
        .iter()
        .zip(&y)
        .map(|(wi, yi)| wi * (yi - y_bar).powi(2))
        .sum();
    assert_close(est.r_squared(), 1.0 - ssr / sst, 1e-11, "r_squared");
}

#[test]
fn fit_rejects_an_outcome_that_is_constant_on_the_original_scale() {
    // 元の`y`は定数だが、`sqrt(w)`倍した`y`は一定でない。元の尺度で判定する。
    let (x1, x_endog, z1, z2, _y) = nontrivial_x_exog_columns();
    let y = vec![4.0; 8];
    let input = IvInput::from_columns_weighted(
        &y,
        std::slice::from_ref(&x1),
        vec!["x1".to_string()],
        std::slice::from_ref(&x_endog),
        vec!["endog1".to_string()],
        &[z1, z2],
        vec!["z1".to_string(), "z2".to_string()],
        true,
        "y".to_string(),
        &weights(),
        "w".to_string(),
    )
    .unwrap();
    let err = TwoSlsEstimator::fit(input, CovType::Classical, 0.95).unwrap_err();
    assert!(
        matches!(err, IvError::Common(CommonError::OutcomeConstant { .. })),
        "{err:?}"
    );
}
