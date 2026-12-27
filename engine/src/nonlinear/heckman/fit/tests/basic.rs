//! 係数の並び・getter・`ρ`の丸め・選択されない行の扱い。

use super::*;
use crate::nonlinear::common::CovType;
use crate::nonlinear::common::MleFitOptions;
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::probit::{ProbitEstimator, ProbitInput};
use crate::shared::normal::normal_sf;

fn fit_ordinary() -> HeckmanEstimator {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    HeckmanEstimator::fit(input(&data, true), options()).unwrap()
}

#[test]
fn results_are_laid_out_as_outcome_selection_and_mills_coefficient() {
    let est = fit_ordinary();
    assert_eq!(est.outcome_param_names(), ["const", "x1", "x2"]);
    assert_eq!(est.selection_param_names(), ["const", "x1", "z1"]);
    let p = 7;
    assert_eq!(est.params().len(), p);
    for values in [
        est.std_errors(),
        est.test_stats(),
        est.p_values(),
        est.conf_lower(),
        est.conf_upper(),
    ] {
        assert_eq!(values.len(), p);
    }
    assert_eq!((est.cov_params().nrows(), est.cov_params().ncols()), (p, p));
    assert_eq!(est.n_obs(), ORDINARY.n);
    assert_eq!(est.n_selected(), ORDINARY.n_selected);
    assert_eq!(est.df_model(), 2);
    assert!(est.converged());
    assert!(est.n_iter() > 0);
    assert!(!est.rho_truncated());
    assert_eq!(est.selection_bias_statistic(), est.test_stats()[6]);
    assert_eq!(est.selection_bias_p_value(), est.p_values()[6]);
    for j in 0..p {
        let se = est.std_errors()[j];
        assert_eq!(se, est.cov_params().get(j, j).sqrt());
        let z = est.params()[j] / se;
        assert!((est.test_stats()[j] - z).abs() <= 1e-12 * z.abs());
        let p_value = 2.0 * normal_sf(z.abs());
        assert!((est.p_values()[j] - p_value).abs() <= 1e-12 * p_value);
        let half = 1.959_963_984_540_054 * se;
        assert!((est.conf_lower()[j] - (est.params()[j] - half)).abs() < 1e-12);
        assert!((est.conf_upper()[j] - (est.params()[j] + half)).abs() < 1e-12);
        // `γ`のブロックはProbitの共分散そのままなので、対称性は丸め誤差の範囲。
        for i in 0..p {
            let (a, b) = (*est.cov_params().get(i, j), *est.cov_params().get(j, i));
            assert!((a - b).abs() <= 1e-15, "{a} vs {b}");
        }
    }
}

#[test]
fn truncation_keeps_the_coefficients_and_makes_sigma_consistent_with_rho() {
    for reference in [&TRUNCATED_POSITIVE, &TRUNCATED_NEGATIVE] {
        let data = generate(reference.seed, reference.n, reference.true_rho, true);
        let est = HeckmanEstimator::fit(input(&data, true), options()).unwrap();
        let mills_coefficient = est.params()[6];
        assert!(est.rho_truncated());
        assert_eq!(est.rho(), mills_coefficient.signum());
        assert_eq!(est.sigma(), mills_coefficient.abs());
    }
}

#[test]
fn values_of_x_on_unselected_rows_do_not_change_the_estimates() {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    let full = HeckmanEstimator::fit(input(&data, true), options()).unwrap();

    let mut sparse = input(&data, true);
    for column in &mut sparse.x_columns {
        for (value, &s) in column.iter_mut().zip(&data.s) {
            if s == 0.0 {
                *value = None;
            }
        }
    }
    let sparse = HeckmanEstimator::fit(sparse, options()).unwrap();

    assert_eq!(full.params(), sparse.params());
    assert_eq!(full.std_errors(), sparse.std_errors());
    // 予測のために、全行の`x`はそのまま保持する。
    let kept = sparse.fitted().x_columns();
    assert_eq!(kept.len(), 2);
    assert!(
        kept[0]
            .iter()
            .zip(&data.s)
            .all(|(v, &s)| v.is_some() == (s == 1.0))
    );
}

#[test]
fn an_intercept_only_outcome_equation_has_no_wald_test() {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    let est = HeckmanEstimator::fit(
        input_from(
            data.y.clone(),
            &[],
            data.s.clone(),
            &[("x1", &data.x1), ("z1", &data.z1)],
            true,
        ),
        options(),
    )
    .unwrap();
    assert_eq!(est.df_model(), 0);
    assert_eq!(est.outcome_param_names(), ["const"]);
    // `[β (1), γ (3), β_λ]`
    assert_eq!(est.params().len(), 5);
    assert!(
        est.params()
            .iter()
            .chain(est.std_errors())
            .all(|v| v.is_finite())
    );
    assert!(est.wald_statistic().is_nan());
    assert!(est.wald_p_value().is_nan());
    assert!(est.selection_bias_statistic().is_finite());
}

#[test]
fn a_wider_confidence_level_widens_the_intervals_only() {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    let narrow = fit_ordinary();
    let mut wide_options = options();
    wide_options.confidence_level = 0.99;
    let wide = HeckmanEstimator::fit(input(&data, true), wide_options).unwrap();
    assert_eq!(narrow.std_errors(), wide.std_errors());
    for j in 0..7 {
        assert!(wide.conf_lower()[j] < narrow.conf_lower()[j]);
        assert!(wide.conf_upper()[j] > narrow.conf_upper()[j]);
    }
}

/// 選択式の係数と共分散は、単独のProbitと一致する（列数が違うモデルで、並びの位置も確かめる）。
#[test]
fn selection_block_equals_a_standalone_probit() {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    let est = HeckmanEstimator::fit(
        input_with(&data, &["x1"], &["x1", "x2", "z1"], true),
        options(),
    )
    .unwrap();
    let probit = ProbitEstimator::fit(
        ProbitInput::from_columns(
            &data.s,
            &[data.x1.clone(), data.x2.clone(), data.z1.clone()],
            vec!["x1".to_string(), "x2".to_string(), "z1".to_string()],
            true,
            "s".to_string(),
        )
        .unwrap(),
        MleFitOptions {
            solver: options().solver,
            max_iter: options().max_iter,
            tol: options().tol,
            raise_on_non_convergence: true,
            cov_type: CovType::Classical,
            confidence_level: 0.95,
        },
    )
    .unwrap();

    // `[β (2), γ (4), β_λ]`
    assert_eq!(est.params().len(), 7);
    assert_eq!(est.selection_param_names(), probit.input().param_names());
    for a in 0..4 {
        assert_eq!(est.params()[2 + a], probit.params()[a]);
        for b in 0..4 {
            assert_eq!(
                est.cov_params().get(2 + a, 2 + b),
                probit.cov_params().get(a, b)
            );
        }
    }
}

#[test]
fn values_of_y_on_unselected_rows_are_ignored() {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    let base = fit_ordinary();
    let mut filled = data.clone();
    filled.y = data.y.iter().map(|v| v.or(Some(1e6))).collect();
    let filled = HeckmanEstimator::fit(input(&filled, true), options()).unwrap();
    assert_eq!(base.params(), filled.params());
    assert_eq!(base.std_errors(), filled.std_errors());
}

#[test]
fn no_intercept_models_have_no_const_names() {
    let data = generate(
        NO_INTERCEPT.seed,
        NO_INTERCEPT.n,
        NO_INTERCEPT.true_rho,
        false,
    );
    let est = HeckmanEstimator::fit(input(&data, false), options()).unwrap();
    assert_eq!(est.outcome_param_names(), ["x1", "x2"]);
    assert_eq!(est.selection_param_names(), ["x1", "z1"]);
}

/// `x`が空で切片も無いと、アウトカム式は`λ`だけになる（バインディングは空の`x`を受け付けない）。
#[test]
fn an_outcome_equation_with_only_the_mills_ratio_is_estimated() {
    let data = generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true);
    let est = HeckmanEstimator::fit(
        input_from(
            data.y.clone(),
            &[],
            data.s.clone(),
            &[("x1", &data.x1), ("z1", &data.z1)],
            false,
        ),
        options(),
    )
    .unwrap();
    assert!(est.outcome_param_names().is_empty());
    assert_eq!(est.params().len(), 3);
    assert_eq!(est.df_model(), 0);
    assert!(est.wald_statistic().is_nan());
}
