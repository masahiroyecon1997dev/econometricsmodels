use super::{data, fit, options};
use crate::nonlinear::common::{MleError, MleFitOptions, SolverType};
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::test_support::{
    generate, input, input_from, options as two_step_options,
};
use crate::shared::error_catalog::Stage;

#[test]
fn all_solvers_reach_the_same_estimates() {
    let d = data();
    let newton = fit(&d);
    for solver in [SolverType::Bfgs, SolverType::Lbfgs] {
        let mut opts = options();
        opts.solver = solver;
        opts.tol = 1e-8;
        opts.max_iter = 300;
        let est = HeckmanEstimator::fit_mle(input(&d, true), opts).unwrap();
        assert!(est.converged(), "{solver:?}");
        for (i, (a, b)) in est.params().iter().zip(newton.params()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5 * newton.std_errors()[i],
                "{solver:?} params[{i}]: {a} vs {b}"
            );
        }
    }
}

#[test]
fn non_convergence_is_an_error_unless_accepted() {
    let d = data();
    let mut opts = options();
    opts.max_iter = 1;
    let err = HeckmanEstimator::fit_mle(input(&d, true), opts.clone()).unwrap_err();
    assert_eq!(err, MleError::NonConvergence { n_iter: 1 });

    opts.raise_on_non_convergence = false;
    let est = HeckmanEstimator::fit_mle(input(&d, true), opts).unwrap();
    assert!(!est.converged());
    assert_eq!(est.n_iter(), 1);
}

/// `tol`は同時尤度の最適化にだけ効き、初期値のtwo-stepは既定の設定で走る。緩い`tol`で1反復も
/// させなければ、返る点はtwo-stepの推定値になる（初期値のProbitにも緩い`tol`が効くと`γ`が違う）。
#[test]
fn the_tolerance_does_not_apply_to_the_initial_two_step() {
    let mut opts = options();
    opts.tol = 1e30;
    let start = HeckmanEstimator::fit_mle(input(&data(), true), opts).unwrap();
    assert_eq!(start.n_iter(), 0);
    let two_step = HeckmanEstimator::fit(input(&data(), true), two_step_options()).unwrap();
    // two-stepは`[β, γ, β_λ]`、MLEは`[β, γ, ρ, σ]`。Probitの収束条件が違う分だけ緩く比べる。
    for i in 0..6 {
        let (a, b) = (start.params()[i], two_step.params()[i]);
        assert!((a - b).abs() < 1e-5, "params[{i}]: {a} vs {b}");
    }
    assert!((start.rho() - two_step.rho()).abs() < 1e-5);
    assert!((start.sigma() - two_step.sigma()).abs() < 1e-5);
}

/// 選択が`z1`で完全に分離するデータ。
fn separated() -> crate::nonlinear::heckman::HeckmanInput {
    let d = data();
    let s: Vec<f64> = d.z1.iter().map(|&z| f64::from(u8::from(z > 0.0))).collect();
    let y =
        d.x1.iter()
            .zip(&d.x2)
            .zip(&s)
            .map(|((x1, x2), &s)| (s == 1.0).then_some(1.0 + 0.5 * x1 - x2 + (x1 * x2).sin()))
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
fn a_separated_selection_equation_is_an_error() {
    let err = HeckmanEstimator::fit_mle(separated(), options()).unwrap_err();
    assert_eq!(
        err,
        MleError::InStage {
            stage: Stage::SelectionEquation,
            source: Box::new(MleError::SeparationDetected),
        }
    );
}

/// 完全に分離したまま続行しても、係数が発散した点では推定値が作れない。原因は分離と知らせる。
#[test]
fn accepting_a_completely_separated_selection_still_reports_separation() {
    let mut opts = options();
    opts.raise_on_non_convergence = false;
    let err = HeckmanEstimator::fit_mle(separated(), opts).unwrap_err();
    assert_eq!(
        err,
        MleError::InStage {
            stage: Stage::SelectionEquation,
            source: Box::new(MleError::SeparationDetected),
        }
    );
}

/// `ρ = ±1`に向かって尤度が増え続ける標本（`n = 100`・真の`ρ = 0.95`）。
fn boundary_options() -> MleFitOptions {
    let mut opts = options();
    opts.tol = 1e-6;
    opts.max_iter = 35;
    opts
}

#[test]
fn a_correlation_running_to_its_bound_is_an_error() {
    let d = generate(13, 100, 0.95, true);
    let err = HeckmanEstimator::fit_mle(input(&d, true), boundary_options()).unwrap_err();
    assert!(
        matches!(err, MleError::SelectionCorrelationAtBound { rho } if rho > 0.999_999_8),
        "{err:?}"
    );
}

#[test]
fn accepting_a_bound_solution_reports_it_as_not_converged() {
    let d = generate(13, 100, 0.95, true);
    let mut opts = boundary_options();
    opts.raise_on_non_convergence = false;
    let est = HeckmanEstimator::fit_mle(input(&d, true), opts.clone()).unwrap();
    assert!(!est.converged());
    assert!(est.rho().atanh() > 8.0);

    // さらに反復すると共分散が計算できない点まで進む。その場合も原因は境界解と知らせる。
    opts.max_iter = 500;
    let err = HeckmanEstimator::fit_mle(input(&d, true), opts).unwrap_err();
    assert!(
        matches!(err, MleError::SelectionCorrelationAtBound { .. }),
        "{err:?}"
    );
}

/// 反復が足りないだけの内点の解は、境界解にしない。
#[test]
fn a_slowly_converging_interior_solution_is_not_reported_as_a_bound_solution() {
    let d = generate(80, 200, 0.95, true);
    let mut opts = boundary_options();
    opts.max_iter = 5;
    let err = HeckmanEstimator::fit_mle(input(&d, true), opts).unwrap_err();
    assert_eq!(err, MleError::NonConvergence { n_iter: 5 });

    let est = HeckmanEstimator::fit_mle(input(&d, true), options()).unwrap();
    assert!(est.converged());
    assert!(est.rho() > 0.95 && est.rho() < 0.98, "{}", est.rho());
}

/// 生のNewtonステップは35反復で収束しないが、正定値にしたステップのやり直しは同じ極大に着く。
#[test]
fn a_fit_that_the_raw_step_does_not_finish_is_retried_with_positive_definite_steps() {
    let d = generate(80, 200, 0.95, true);
    let retried = HeckmanEstimator::fit_mle(input(&d, true), boundary_options()).unwrap();
    assert!(retried.converged());
    let long = HeckmanEstimator::fit_mle(input(&d, true), options()).unwrap();
    for (i, (a, b)) in retried.params().iter().zip(long.params()).enumerate() {
        assert!(
            (a - b).abs() < 1e-5 * long.std_errors()[i],
            "params[{i}]: {a} vs {b}"
        );
    }
}
