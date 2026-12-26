//! ソルバー・非収束・分離。

use super::super::super::test_support::simulated_columns;
use super::{assert_close, baseline_input, fit, input_from, options};
use crate::nonlinear::common::{CovType, MleError, SolverType};
use crate::nonlinear::multinomial_logit::MultinomialLogitEstimator;

#[test]
fn quasi_newton_solvers_agree_with_newton() {
    let newton = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    for solver in [SolverType::Bfgs, SolverType::Lbfgs] {
        let mut settings = options(solver, CovType::Classical);
        settings.max_iter = 200;
        let est = MultinomialLogitEstimator::fit(baseline_input(), settings).unwrap();
        assert_close(est.params(), newton.params(), 1e-5, "params");
        assert_close(est.std_errors(), newton.std_errors(), 1e-5, "std_errors");
    }
}

#[test]
fn all_solvers_converge_with_ten_categories() {
    let slopes: Vec<[f64; 3]> = (1..10)
        .map(|c| [0.0, 0.1 * c as f64 - 0.5, 0.3 - 0.05 * c as f64])
        .collect();
    let coefficients: Vec<&[f64]> = slopes.iter().map(|b| b.as_slice()).collect();
    let (y, x) = simulated_columns(3000, &coefficients, &[0.0, 1.0], 0, 11);
    let newton = fit(
        input_from(&y, &x, true, None),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!(newton.categories().len(), 10);
    assert_eq!(newton.params().len(), 27);
    for solver in [SolverType::Bfgs, SolverType::Lbfgs] {
        let mut settings = options(solver, CovType::Classical);
        settings.max_iter = 500;
        let est = MultinomialLogitEstimator::fit(input_from(&y, &x, true, None), settings).unwrap();
        assert!((est.log_likelihood() - newton.log_likelihood()).abs() < 1e-8);
    }
}

/// 雑音の無い3カテゴリ（`x`の区間で決まる）は完全分離。
#[test]
fn complete_separation_is_detected() {
    let x: Vec<f64> = (0..60).map(|i| i as f64 / 10.0).collect();
    let y: Vec<f64> = (0..60).map(|i| (i / 20) as f64).collect();
    assert_eq!(
        fit(
            input_from(&y, std::slice::from_ref(&x), true, None),
            SolverType::Newton,
            CovType::Classical
        )
        .unwrap_err(),
        MleError::SeparationDetected
    );
    let mut settings = options(SolverType::Newton, CovType::Classical);
    settings.raise_on_non_convergence = false;
    settings.max_iter = 100;
    let est = MultinomialLogitEstimator::fit(input_from(&y, &[x], true, None), settings).unwrap();
    assert!(!est.converged());
}

/// ダミーが1の観測が1つのカテゴリだけなら準完全分離。別のカテゴリが1件あれば推定できる。
#[test]
fn quasi_complete_separation_is_detected_and_a_near_miss_is_not() {
    let n = 90;
    let dummy: Vec<f64> = (0..n).map(|i| f64::from(i < 9)).collect();
    let spread: Vec<f64> = (0..n)
        .map(|i| ((i * 37 % 101) as f64) / 50.0 - 1.0)
        .collect();
    let columns = vec![dummy, spread];
    for base in [None, Some(2)] {
        let mut y: Vec<f64> = (0..n)
            .map(|i| if i < 9 { 2.0 } else { (i % 3) as f64 })
            .collect();
        assert_eq!(
            fit(
                input_from(&y, &columns, true, base),
                SolverType::Newton,
                CovType::Classical
            )
            .unwrap_err(),
            MleError::SeparationDetected
        );
        y[0] = 0.0;
        y[1] = 1.0;
        let est = fit(
            input_from(&y, &columns, true, base),
            SolverType::Newton,
            CovType::Classical,
        )
        .unwrap();
        assert!(est.converged());
    }
}

#[test]
fn truncated_runs_raise_or_return_unconverged_results() {
    let mut settings = options(SolverType::Newton, CovType::Hc0);
    settings.max_iter = 1;
    assert!(matches!(
        MultinomialLogitEstimator::fit(baseline_input(), settings.clone()).unwrap_err(),
        MleError::NonConvergence { .. }
    ));
    settings.raise_on_non_convergence = false;
    let est = MultinomialLogitEstimator::fit(baseline_input(), settings).unwrap();
    assert!(!est.converged());
    assert_eq!(est.n_iter(), 1);
}
