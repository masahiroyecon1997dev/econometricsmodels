//! `predict`・`predict_new_data`・`pred_table`。

use statrs::distribution::{Continuous, Normal};

use super::*;
use crate::nonlinear::common::{CovType, MarginalEffectsAt, MleError, MleFitOptions, SolverType};
use crate::nonlinear::heckman::{HeckmanEstimatorKind, HeckmanFitted};
use crate::nonlinear::probit::{ProbitEstimator, ProbitInput};
use crate::shared::normal::normal_cdf;

fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{what}: {actual} vs {expected}"
    );
}

#[test]
fn each_target_matches_its_formula() {
    let d = data();
    let est = fit_with(&d, HeckmanCovType::Classical);
    // `[β (const, x1, x2), γ (const, x1, z1), β_λ]`
    let params = est.params();
    let [latent, selected, prob] = TARGETS.map(|target| est.predict(target));
    let normal = Normal::standard();
    for i in 0..d.s.len() {
        let index = params[0] + params[1] * d.x1[i] + params[2] * d.x2[i];
        let eta = params[3] + params[4] * d.x1[i] + params[5] * d.z1[i];
        let lambda = normal.pdf(eta) / normal_cdf(eta);
        assert_close(latent[i].unwrap(), index, "expected_latent");
        assert_close(
            selected[i].unwrap(),
            index + params[6] * lambda,
            "expected_selected",
        );
        assert_close(prob[i].unwrap(), normal_cdf(eta), "prob_selected");
    }
}

/// 選択された行の`expected_selected`は2段目の当てはめ値なので、残差は`[X, λ]`の各列と直交する。
#[test]
fn expected_selected_is_the_second_stage_fit_on_selected_rows() {
    let d = data();
    let est = fit_with(&d, HeckmanCovType::Classical);
    let fitted = est.predict(HeckmanTarget::ExpectedSelected);
    let rows = (0..d.s.len()).filter(|&i| d.s[i] == 1.0);
    let residual = |i: usize| d.y[i].unwrap() - fitted[i].unwrap();
    // `λ = (expected_selected - expected_latent) / β_λ`
    let latent = est.predict(HeckmanTarget::ExpectedLatent);
    let lambda: Vec<f64> = fitted
        .iter()
        .zip(&latent)
        .map(|(s, l)| (s.unwrap() - l.unwrap()) / est.params()[6])
        .collect();
    for column in [vec![1.0; d.s.len()], lambda, d.x1.clone(), d.x2.clone()] {
        let product: f64 = rows.clone().map(|i| column[i] * residual(i)).sum();
        assert!(product.abs() <= 1e-10, "{product}");
    }
}

#[test]
fn predictions_on_the_training_columns_equal_the_training_predictions() {
    for include_intercept in [true, false] {
        let d = generate(2, 200, 0.6, include_intercept);
        let est = HeckmanEstimator::fit(input(&d, include_intercept), options()).unwrap();
        let x = [d.x1.clone(), d.x2.clone()];
        let z = [d.x1.clone(), d.z1.clone()];
        for target in TARGETS {
            let new = est.predict_new_data(target, d.s.len(), &x, &z);
            for (i, (train, new)) in est.predict(target).iter().zip(new).enumerate() {
                assert_close(new, train.unwrap(), &format!("{target:?} row {i}"));
            }
        }
    }
}

#[test]
fn a_target_reads_only_the_columns_it_uses() {
    let d = data();
    let est = fit_with(&d, HeckmanCovType::Classical);
    let x = [d.x1.clone(), d.x2.clone()];
    let z = [d.x1.clone(), d.z1.clone()];
    let n = d.s.len();
    assert_eq!(
        est.predict_new_data(HeckmanTarget::ExpectedLatent, n, &x, &[]),
        est.predict_new_data(HeckmanTarget::ExpectedLatent, n, &x, &z),
    );
    assert_eq!(
        est.predict_new_data(HeckmanTarget::ProbSelected, n, &[], &z),
        est.predict_new_data(HeckmanTarget::ProbSelected, n, &x, &z),
    );
    // アウトカム式が切片だけでも、行数は`n_rows`で決まる。
    let constant = fit_intercept_only_outcome(&d);
    assert_eq!(
        constant.predict_new_data(HeckmanTarget::ExpectedLatent, 3, &[], &[]),
        vec![constant.params()[0]; 3],
    );
}

#[test]
fn a_missing_x_leaves_only_the_targets_that_use_x_missing() {
    let d = data();
    let mut sparse = input(&d, true);
    let row = d.s.iter().position(|&s| s == 0.0).unwrap();
    sparse.x_columns[1][row] = None;
    let est = HeckmanEstimator::fit(sparse, options()).unwrap();
    for target in TARGETS {
        for (i, value) in est.predict(target).iter().enumerate() {
            let missing = i == row && target != HeckmanTarget::ProbSelected;
            assert_eq!(value.is_none(), missing, "{target:?} row {i}");
        }
    }
}

#[test]
fn pred_table_is_the_classification_table_of_the_selection_equation() {
    let d = data();
    let est = fit_with(&d, HeckmanCovType::Classical);
    let probit = ProbitEstimator::fit(
        ProbitInput::from_columns(
            &d.s,
            &[d.x1.clone(), d.z1.clone()],
            vec!["x1".to_string(), "z1".to_string()],
            true,
            "s".to_string(),
        )
        .unwrap(),
        MleFitOptions {
            solver: SolverType::Newton,
            max_iter: 100,
            tol: 1e-10,
            raise_on_non_convergence: true,
            cov_type: CovType::Classical,
            confidence_level: 0.95,
        },
    )
    .unwrap();
    for threshold in [0.3, 0.5, 0.8] {
        let table = est.pred_table(threshold);
        let expected = probit.pred_table(threshold);
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(table.get(i, j), expected.get(i, j), "{threshold}: {i},{j}");
            }
        }
    }
}

/// `from_parts`に渡す部分を`est`から取り出して組み立て直す。`params`の末尾を`drop`個落とせる。
fn rebuilt(est: &HeckmanEstimator, d: &Data, drop: usize) -> Result<HeckmanFitted, MleError> {
    let input = ProbitInput::from_columns(
        &d.s,
        &[d.x1.clone(), d.z1.clone()],
        vec!["x1".to_string(), "z1".to_string()],
        true,
        "s".to_string(),
    )
    .unwrap();
    let fitted = est.fitted();
    let mut params = fitted.params().to_vec();
    params.truncate(params.len() - drop);
    HeckmanFitted::from_parts(
        HeckmanEstimatorKind::TwoStep,
        input,
        fitted.selection().cov_params().clone(),
        fitted.selection().cov_standardized().clone(),
        fitted.x_columns().to_vec(),
        fitted.outcome_param_names().to_vec(),
        params,
        fitted.cov_params().clone(),
        fitted.cov_standardized().clone(),
    )
}

#[test]
fn a_model_rebuilt_from_its_parts_behaves_like_the_original() {
    let d = data();
    let est = fit_with(&d, HeckmanCovType::Hc0);
    let restored = rebuilt(&est, &d, 0).unwrap();
    for target in TARGETS {
        assert_eq!(restored.predict(target), est.predict(target));
        let at = MarginalEffectsAt::Overall;
        let (a, b) = (
            restored.marginal_effects(at, target, 0.95).unwrap(),
            est.marginal_effects(at, target, 0.95).unwrap(),
        );
        assert_eq!(a.effect(), b.effect());
        assert_eq!(a.std_errors(), b.std_errors());
    }
    let (a, b) = (restored.pred_table(0.5), est.pred_table(0.5));
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(a.get(i, j), b.get(i, j));
        }
    }
}

#[test]
fn parts_with_inconsistent_shapes_are_rejected() {
    let d = data();
    let est = fit_with(&d, HeckmanCovType::Classical);
    assert!(rebuilt(&est, &d, 1).is_err());
    let mut short = data();
    short.s.pop();
    short.x1.pop();
    short.z1.pop();
    assert!(rebuilt(&est, &short, 0).is_err());
}
