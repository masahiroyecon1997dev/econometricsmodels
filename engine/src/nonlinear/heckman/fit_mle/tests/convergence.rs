use super::super::{Optimum, fit_with_lp_solver, select_run};
use super::{data, fit, options};
use crate::nonlinear::common::{MleError, MleFitOptions, SolverOutput, SolverType};
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::test_support::{
    generate, input, input_from, options as two_step_options,
};
use crate::nonlinear::separation::test_support::FailingSolver;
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
    // 反復していない点は最尤解から遠いので、エラーにせず受け取る。
    opts.raise_on_non_convergence = false;
    let start = HeckmanEstimator::fit_mle(input(&data(), true), opts).unwrap();
    assert_eq!(start.n_iter(), 0);
    assert!(!start.converged());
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

/// `n_iter`で区別できる停止点。
fn stopped_at(n_iter: usize, converged: bool, positive_definite: bool) -> Optimum {
    Optimum {
        output: SolverOutput {
            params: vec![0.0],
            hessian: vec![vec![-1.0]],
            converged,
            n_iter,
            distance_to_maximum: Some(0.0),
        },
        positive_definite,
        at_bound: false,
    }
}

/// 最尤解から遠い停止点は内点の極大とみなさない（`newton`はやり直しの対象にする）。
#[test]
fn a_stop_far_from_the_maximum_is_not_an_interior_maximum() {
    let mut optimum = stopped_at(1, true, true);
    assert!(optimum.is_interior_maximum());
    for distance in [Some(0.5), None] {
        optimum.output.distance_to_maximum = distance;
        assert!(!optimum.is_interior_maximum(), "{distance:?}");
    }
}

fn selected_n_iter(
    first: Result<Optimum, MleError>,
    retry: Result<Optimum, MleError>,
) -> Result<usize, MleError> {
    select_run(first, retry).map(|optimum| optimum.output.n_iter)
}

/// やり直しがエラーで終わったときは、最初の停止点（鞍点でも）を返す。エラーを返すと、
/// `raise_on_non_convergence=false`でも結果が得られなくなる。
#[test]
fn a_failed_retry_keeps_the_result_of_the_first_run() {
    let saddle = || Ok(stopped_at(1, true, false));
    let unfinished = || Ok(stopped_at(1, false, true));
    let failed = || Err(MleError::SingularHessian);
    assert_eq!(selected_n_iter(saddle(), failed()), Ok(1));
    assert_eq!(selected_n_iter(unfinished(), failed()), Ok(1));
    assert_eq!(
        selected_n_iter(Err(MleError::SingularOpgMatrix), failed()),
        Err(MleError::SingularOpgMatrix)
    );
}

#[test]
fn the_retry_is_used_when_it_describes_the_likelihood_better() {
    let saddle = || Ok(stopped_at(1, true, false));
    let unfinished = || Ok(stopped_at(1, false, true));
    let maximum = || Ok(stopped_at(2, true, true));
    let elsewhere = || Ok(stopped_at(2, false, true));
    // 内点の極大に着いたやり直しは、最初の結果によらず使う。
    assert_eq!(selected_n_iter(saddle(), maximum()), Ok(2));
    assert_eq!(selected_n_iter(unfinished(), maximum()), Ok(2));
    assert_eq!(
        selected_n_iter(Err(MleError::SingularHessian), maximum()),
        Ok(2)
    );
    // 極大でないやり直しは、最初が鞍点のときだけ使う。
    assert_eq!(selected_n_iter(saddle(), elsewhere()), Ok(2));
    assert_eq!(selected_n_iter(unfinished(), elsewhere()), Ok(1));
    assert_eq!(
        selected_n_iter(Err(MleError::SingularHessian), elsewhere()),
        Err(MleError::SingularHessian)
    );
}

/// `rho`が境界に達した停止点は、勾配の判定を通っても内点の極大でも鞍点でもない。
#[test]
fn a_stop_at_the_bound_is_neither_a_maximum_nor_a_saddle() {
    let at_bound = |n_iter, positive_definite| {
        let mut optimum = stopped_at(n_iter, true, positive_definite);
        optimum.at_bound = true;
        Ok(optimum)
    };
    let unfinished = || Ok(stopped_at(1, false, true));
    let elsewhere = || Ok(stopped_at(2, false, true));
    // 境界のやり直しは、正定値でも最初の結果より優先しない。
    assert_eq!(selected_n_iter(unfinished(), at_bound(2, true)), Ok(1));
    // 最初が境界なら鞍点扱いせず、極大でないやり直しに置き換えない。
    assert_eq!(selected_n_iter(at_bound(1, false), elsewhere()), Ok(1));
}

/// 分離の判定が完了しないまま続行した推定。
fn fit_without_separation_check(
    input: crate::nonlinear::heckman::HeckmanInput,
    mut opts: MleFitOptions,
) -> Result<HeckmanEstimator, MleError> {
    opts.raise_on_non_convergence = false;
    fit_with_lp_solver(input, opts, &FailingSolver)
}

#[test]
fn an_incomplete_separation_check_only_clears_converged() {
    let d = data();
    let est = fit_without_separation_check(input(&d, true), options()).unwrap();
    assert!(!est.converged());
    assert_eq!(est.params(), fit(&d).params());
}

/// 確認できなかっただけでは分離とみなさないので、`newton`のやり直しは働く。
#[test]
fn an_incomplete_separation_check_does_not_disable_the_retry() {
    let d = generate(80, 200, 0.95, true);
    let est = fit_without_separation_check(input(&d, true), boundary_options()).unwrap();
    let checked = HeckmanEstimator::fit_mle(input(&d, true), boundary_options()).unwrap();
    assert_eq!(est.params(), checked.params());
}

#[test]
fn an_incomplete_separation_check_does_not_hide_a_bound_solution() {
    let d = generate(13, 100, 0.95, true);
    let mut opts = boundary_options();
    opts.max_iter = 500;
    let err = fit_without_separation_check(input(&d, true), opts).unwrap_err();
    assert!(
        matches!(err, MleError::SelectionCorrelationAtBound { .. }),
        "{err:?}"
    );
}

#[test]
fn an_incomplete_separation_check_is_an_error_of_the_selection_equation() {
    let err = fit_with_lp_solver(input(&data(), true), options(), &FailingSolver).unwrap_err();
    assert!(
        matches!(
            &err,
            MleError::InStage { stage: Stage::SelectionEquation, source }
                if matches!(**source, MleError::SeparationCheckFailed { .. })
        ),
        "{err:?}"
    );
}

/// 後の計算が失敗したときは、分離と断定せず、判定が完了しなかったことを知らせる。
#[test]
fn a_failure_after_an_incomplete_separation_check_reports_the_check() {
    let err = fit_without_separation_check(separated(), options()).unwrap_err();
    assert!(
        matches!(
            &err,
            MleError::InStage { stage: Stage::SelectionEquation, source }
                if matches!(**source, MleError::SeparationCheckFailed { .. })
        ),
        "{err:?}"
    );
}
