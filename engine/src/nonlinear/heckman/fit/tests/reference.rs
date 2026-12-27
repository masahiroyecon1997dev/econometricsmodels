//! 独立な計算・`sampleSelection`の値との照合（参照値の作り方は`test_support`）。

use super::*;
use crate::nonlinear::heckman::HeckmanEstimator;

fn assert_relative(actual: f64, expected: f64, rtol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= rtol * expected.abs(),
        "{what}: {actual} vs {expected} (rel {:e})",
        (actual - expected).abs() / expected.abs()
    );
}

fn check(
    reference: &Reference,
    x: &[&'static str],
    x_select: &[&'static str],
    include_intercept: bool,
) {
    let data = generate(
        reference.seed,
        reference.n,
        reference.true_rho,
        include_intercept,
    );
    let est = HeckmanEstimator::fit(input_with(&data, x, x_select, include_intercept), options())
        .unwrap();
    assert_eq!(est.n_selected(), reference.n_selected);

    let p = reference.params.len();
    assert_eq!(est.params().len(), p);
    for (j, &expected) in reference.params.iter().enumerate() {
        assert_relative(est.params()[j], expected, 1e-8, &format!("params[{j}]"));
    }
    // 共分散は、ほぼ0の非対角があるので、対角の大きさに対する相対誤差で比べる。
    for i in 0..p {
        for j in 0..p {
            let scale = (reference.cov[i * p + i] * reference.cov[j * p + j]).sqrt();
            let actual = *est.cov_params().get(i, j);
            let expected = reference.cov[i * p + j];
            assert!(
                (actual - expected).abs() <= 1e-8 * scale,
                "cov[{i},{j}]: {actual} vs {expected}"
            );
        }
    }
    assert_relative(est.sigma(), reference.sigma, 1e-8, "sigma");
    assert_relative(est.rho(), reference.rho, 1e-8, "rho");
    assert_relative(est.wald_statistic(), reference.wald, 1e-8, "wald");
    assert_relative(
        est.selection_bias_statistic(),
        reference.bias_z,
        1e-8,
        "bias_z",
    );
    // 裾のp値は統計量の誤差が`z²`倍に拡大されるので緩める。
    assert_relative(est.wald_p_value(), reference.wald_p, 1e-6, "wald_p");
    assert_relative(
        est.selection_bias_p_value(),
        reference.bias_p,
        1e-6,
        "bias_p",
    );

    if let Some(other) = &reference.sample_selection {
        for (j, &expected) in other.params.iter().enumerate() {
            assert_relative(est.params()[j], expected, 1e-7, &format!("R params[{j}]"));
        }
        for (j, &expected) in other.std_errors.iter().enumerate() {
            assert_relative(est.std_errors()[j], expected, 1e-7, &format!("R se[{j}]"));
        }
        assert_relative(est.sigma(), other.sigma, 1e-7, "R sigma");
        assert_relative(est.rho(), other.rho, 1e-7, "R rho");
    }
}

const X: [&str; 2] = ["x1", "x2"];
const X_SELECT: [&str; 2] = ["x1", "z1"];

#[test]
fn ordinary_case_matches_the_references() {
    check(&ORDINARY, &X, &X_SELECT, true);
}

#[test]
fn truncated_cases_match_the_independent_computation() {
    check(&TRUNCATED_POSITIVE, &X, &X_SELECT, true);
    check(&TRUNCATED_NEGATIVE, &X, &X_SELECT, true);
}

#[test]
fn model_without_intercepts_matches_the_references() {
    check(&NO_INTERCEPT, &X, &X_SELECT, false);
}

/// 2つの式の列数が違う場合（係数の並べ替えの確認）。
#[test]
fn unequal_numbers_of_regressors_match_the_references() {
    check(&NARROW_SELECTION, &X, &["z1"], true);
    check(&WIDE_SELECTION, &["x1"], &["x1", "x2", "z1"], true);
}
