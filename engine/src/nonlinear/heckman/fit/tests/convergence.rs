//! 1段目のProbitのソルバー・非収束・分離。

use super::*;
use crate::nonlinear::common::SolverType;
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::HeckmanInput;
use crate::shared::error::ErrorInfo;
use crate::shared::error_catalog::{ErrorCode, Stage};

fn data() -> Data {
    generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true)
}

#[test]
fn all_solvers_give_the_same_estimates() {
    let d = data();
    let newton = HeckmanEstimator::fit(input(&d, true), options()).unwrap();
    for solver in [SolverType::Bfgs, SolverType::Lbfgs] {
        let mut other = options();
        other.solver = solver;
        other.tol = 1e-8;
        let est = HeckmanEstimator::fit(input(&d, true), other).unwrap();
        // 反復回数がNewtonと違うことで、`solver`が1段目に渡っていることを確かめる。
        assert_ne!(est.n_iter(), newton.n_iter(), "{solver:?}");
        for (a, b) in est.params().iter().zip(newton.params()) {
            assert!((a - b).abs() <= 1e-6 * b.abs(), "{solver:?}: {a} vs {b}");
        }
        for (a, b) in est.std_errors().iter().zip(newton.std_errors()) {
            assert!((a - b).abs() <= 1e-6 * b, "{solver:?} se: {a} vs {b}");
        }
    }
}

#[test]
fn non_convergence_of_the_probit_is_an_error_in_the_selection_equation() {
    let d = data();
    let mut short = options();
    short.max_iter = 1;
    let err = HeckmanEstimator::fit(input(&d, true), short).unwrap_err();
    let report = err.report();
    report.validate().unwrap();
    assert_eq!(report.code(), ErrorCode::NotConverged);
    assert_eq!(report.stage(), Some(&Stage::SelectionEquation));
    assert!(err.to_string().starts_with("In the selection equation: "));
}

#[test]
fn non_convergence_can_be_accepted() {
    let d = data();
    let mut short = options();
    short.max_iter = 1;
    short.raise_on_non_convergence = false;
    let est = HeckmanEstimator::fit(input(&d, true), short).unwrap();
    assert!(!est.converged());
    assert_eq!(est.n_iter(), 1);
    assert!(
        est.params()
            .iter()
            .chain(est.std_errors())
            .all(|v| v.is_finite())
    );
}

/// `selected`が`z1`の符号で完全に決まる入力。
fn separated() -> HeckmanInput {
    let d = data();
    let s: Vec<f64> = d.z1.iter().map(|&z| f64::from(u8::from(z > 0.0))).collect();
    let y: Vec<Option<f64>> = s
        .iter()
        .zip(d.x1.iter().zip(&d.x2))
        .map(|(&s, (a, b))| (s == 1.0).then_some(1.0 + 0.7 * a + (3.0 * b).sin()))
        .collect();
    input_from(
        y,
        &[("x1", &d.x1), ("x2", &d.x2)],
        s,
        &[("x1", &d.x1), ("z1", &d.z1)],
        true,
    )
}

#[test]
fn separation_is_an_error_in_the_selection_equation() {
    let err = HeckmanEstimator::fit(separated(), options()).unwrap_err();
    let report = err.report();
    report.validate().unwrap();
    assert_eq!(report.code(), ErrorCode::SeparationDetected);
    assert_eq!(report.stage(), Some(&Stage::SelectionEquation));
}

/// 分離を許容すると`γ`が発散して逆ミルズ比の列がほぼ0になり、2段目の値は意味を持たない。
/// `converged=false`で返すので、それで見分ける。
#[test]
fn accepted_separation_is_returned_as_not_converged() {
    let mut lenient = options();
    lenient.raise_on_non_convergence = false;
    let est = HeckmanEstimator::fit(separated(), lenient).unwrap();
    assert!(!est.converged());
}
