use super::{data, fit, options};
use crate::nonlinear::common::{CovType, MarginalEffectsAt};
use crate::nonlinear::heckman::test_support::{input, input_from};
use crate::nonlinear::heckman::{
    HeckmanEstimator, HeckmanEstimatorKind, HeckmanFitted, HeckmanTarget,
};
use crate::nonlinear::probit::ProbitInput;
use crate::shared::cov_rank::CovRankBound;
use crate::shared::group_codes::GroupCodes;
use crate::shared::normal::{normal_cdf, normal_sf};

const TARGETS: [HeckmanTarget; 3] = [
    HeckmanTarget::ExpectedLatent,
    HeckmanTarget::ExpectedSelected,
    HeckmanTarget::ProbSelected,
];

#[test]
fn likelihood_statistics_count_both_equations_and_the_two_auxiliary_parameters() {
    let d = data();
    let est = fit(&d);
    let llf = est.log_likelihood().unwrap();
    // `const, x1, x2`・`const, x1, z1`・`ρ`・`σ`
    assert_eq!(est.params().len(), 8);
    assert_eq!(est.df_resid(), Some(200 - 8));
    assert_eq!(est.df_model(), 2);
    assert_eq!(est.n_obs(), 200);
    assert_eq!(est.aic(), Some(-2.0 * llf + 16.0));
    assert_eq!(est.bic(), Some(-2.0 * llf + 200.0_f64.ln() * 8.0));
    assert!(!est.rho_truncated());
    assert_eq!(est.params()[6], est.rho());
    assert_eq!(est.params()[7], est.sigma());
}

#[test]
fn selection_bias_test_is_a_wald_test_of_the_inverse_hyperbolic_tangent_of_rho() {
    let est = fit(&data());
    // デルタ法: `se(atanh ρ) = se(ρ)/(1-ρ²)`
    let rho = est.rho();
    let expected = rho.atanh() / (est.std_errors()[6] / (1.0 - rho * rho));
    let statistic = est.selection_bias_statistic();
    assert!((statistic - expected).abs() < 1e-10 * expected.abs());
    let p_value = 2.0 * normal_sf(statistic.abs());
    assert!((est.selection_bias_p_value() - p_value).abs() < 1e-15);
}

#[test]
fn predictions_use_the_product_of_rho_and_sigma_as_the_mills_coefficient() {
    let d = data();
    let est = fit(&d);
    let params = est.params();
    let latent = est.predict(HeckmanTarget::ExpectedLatent);
    let conditional = est.predict(HeckmanTarget::ExpectedSelected);
    let probability = est.predict(HeckmanTarget::ProbSelected);
    for i in [0, 7, 199] {
        let eta = params[3] + params[4] * d.x1[i] + params[5] * d.z1[i];
        let xb = params[0] + params[1] * d.x1[i] + params[2] * d.x2[i];
        let lambda = (-0.5 * eta * eta).exp() / (std::f64::consts::TAU.sqrt() * normal_cdf(eta));
        assert!((latent[i].unwrap() - xb).abs() < 1e-12);
        let expected = xb + est.rho() * est.sigma() * lambda;
        assert!((conditional[i].unwrap() - expected).abs() < 1e-12);
        assert!((probability[i].unwrap() - normal_cdf(eta)).abs() < 1e-12);
    }
}

/// `x = [x1, x2]`・`x_select = [x1, z1]`・切片ありの推定量を、係数を差し替えて作り直す。
fn rebuilt(est: &HeckmanEstimator, params: Vec<f64>) -> HeckmanFitted {
    let d = data();
    let input = ProbitInput::from_columns(
        &d.s,
        &[d.x1, d.z1],
        vec!["x1".to_string(), "z1".to_string()],
        true,
        "s".to_string(),
    )
    .unwrap();
    let fitted = est.fitted();
    HeckmanFitted::from_parts(
        HeckmanEstimatorKind::Mle,
        input,
        fitted.selection().cov_params().clone(),
        fitted.selection().cov_standardized().clone(),
        fitted.x_columns().to_vec(),
        fitted.outcome_param_names().to_vec(),
        params,
        fitted.cov_params().clone(),
        fitted.cov_standardized().clone(),
    )
    .unwrap()
}

/// 限界効果の係数についてのヤコビアンを、数値微分とデルタ法で突き合わせる（`ρ`・`σ`の列を含む）。
#[test]
fn marginal_effect_standard_errors_match_a_numerical_delta_method() {
    const STEP: f64 = 1e-6;
    let est = fit(&data());
    let params = est.params().to_vec();
    let p = params.len();
    for target in TARGETS {
        for at in [MarginalEffectsAt::Overall, MarginalEffectsAt::Mean] {
            let effects = est.marginal_effects(at, target, 0.95).unwrap();
            let jacobian: Vec<Vec<f64>> = (0..p)
                .map(|j| {
                    let shifted = |sign: f64| {
                        let mut q = params.clone();
                        q[j] += sign * STEP;
                        rebuilt(&est, q)
                            .marginal_effects(at, target, 0.95)
                            .unwrap()
                            .effect()
                            .to_vec()
                    };
                    let (up, down) = (shifted(1.0), shifted(-1.0));
                    up.iter()
                        .zip(&down)
                        .map(|(a, b)| (a - b) / (2.0 * STEP))
                        .collect()
                })
                .collect();
            for (row, &se) in effects.std_errors().iter().enumerate() {
                let variance: f64 = (0..p)
                    .flat_map(|a| (0..p).map(move |b| (a, b)))
                    .map(|(a, b)| jacobian[a][row] * *est.cov_params().get(a, b) * jacobian[b][row])
                    .sum();
                assert!(
                    (se - variance.sqrt()).abs() < 1e-7 * se,
                    "{target:?} {at:?} row {row}: {se} vs {}",
                    variance.sqrt()
                );
            }
        }
    }
}

#[test]
fn a_model_rebuilt_from_its_parts_behaves_like_the_original() {
    let est = fit(&data());
    let restored = rebuilt(&est, est.params().to_vec());
    assert_eq!(restored.kind(), HeckmanEstimatorKind::Mle);
    for target in TARGETS {
        assert_eq!(restored.predict(target), est.predict(target));
    }
    let actual = restored.pred_table(0.5);
    assert_eq!(actual, est.pred_table(0.5));
}

/// 列の単位を変えても、対応する係数と標準誤差が単位の分だけ変わり、検定は変わらない。
#[test]
fn changing_the_units_of_the_columns_rescales_only_the_matching_coefficients() {
    let d = data();
    let base = fit(&d);
    let scale = |column: &[f64], c: f64| column.iter().map(|v| v * c).collect::<Vec<_>>();
    let y = d.y.iter().map(|v| v.map(|v| v * 1e4)).collect();
    let (x1, x2, z1) = (scale(&d.x1, 1e-3), scale(&d.x2, 1e5), scale(&d.z1, 1e6));
    let rescaled = HeckmanEstimator::fit_mle(
        input_from(
            y,
            &[("x1", &x1), ("x2", &x2)],
            d.s.clone(),
            &[("x1", &x1), ("z1", &z1)],
            true,
        ),
        options(),
    )
    .unwrap();
    // `[const, x1, x2, const, x1, z1, ρ, σ]`
    let factors = [1e4, 1e7, 0.1, 1.0, 1e3, 1e-6, 1.0, 1e4];
    for (i, factor) in factors.iter().enumerate() {
        let (a, b) = (rescaled.params()[i], base.params()[i] * factor);
        assert!((a - b).abs() < 1e-8 * b.abs(), "params[{i}]: {a} vs {b}");
        let (a, b) = (rescaled.std_errors()[i], base.std_errors()[i] * factor);
        assert!((a - b).abs() < 1e-8 * b, "std_errors[{i}]: {a} vs {b}");
    }
    for (a, b) in [
        (rescaled.wald_statistic(), base.wald_statistic()),
        (
            rescaled.selection_bias_statistic(),
            base.selection_bias_statistic(),
        ),
    ] {
        assert!((a - b).abs() < 1e-8 * b.abs(), "{a} vs {b}");
    }
}

#[test]
fn an_intercept_only_outcome_equation_has_no_wald_test() {
    let d = data();
    let est = HeckmanEstimator::fit_mle(
        input_from(d.y.clone(), &[], d.s.clone(), &[("z1", &d.z1)], true),
        options(),
    )
    .unwrap();
    assert_eq!(est.df_model(), 0);
    assert!(est.wald_statistic().is_nan() && est.wald_p_value().is_nan());
    assert!(
        est.std_errors()
            .iter()
            .all(|se| se.is_finite() && *se > 0.0)
    );
}

#[test]
fn rows_that_are_not_selected_do_not_use_their_outcome_regressors() {
    let d = data();
    let base = fit(&d);
    let mut x2 = d.x2.clone();
    for (value, &s) in x2.iter_mut().zip(&d.s) {
        if s == 0.0 {
            *value += 100.0;
        }
    }
    let mut changed = d.clone();
    changed.x2 = x2;
    let est = HeckmanEstimator::fit_mle(input(&changed, true), options()).unwrap();
    assert_eq!(est.params(), base.params());
}

#[test]
fn hc1_scales_hc0_by_all_rows_and_all_parameters() {
    let d = data();
    let with = |cov_type| {
        let mut opts = options();
        opts.cov_type = cov_type;
        HeckmanEstimator::fit_mle(input(&d, true), opts).unwrap()
    };
    let (hc0, hc1) = (with(CovType::Hc0), with(CovType::Hc1));
    let factor = 200.0 / (200.0 - 8.0);
    for i in 0..8 {
        for j in 0..8 {
            let (actual, expected) = (
                *hc1.cov_params().get(i, j),
                factor * *hc0.cov_params().get(i, j),
            );
            assert!(
                (actual - expected).abs() < 1e-12 * expected.abs(),
                "cov[{i}][{j}]: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn predictions_for_new_data_equal_those_for_the_same_training_rows() {
    let d = data();
    let est = fit(&d);
    let (x, z) = (
        vec![d.x1.clone(), d.x2.clone()],
        vec![d.x1.clone(), d.z1.clone()],
    );
    for target in TARGETS {
        let new = est.predict_new_data(target, 200, &x, &z);
        let training = est.predict(target);
        for (a, b) in new.iter().zip(&training) {
            assert!((a - b.unwrap()).abs() < 1e-12);
        }
    }
}

#[test]
fn cluster_count_and_rank_bound_follow_the_number_of_parameters() {
    let d = data();
    let with_clusters = |g: usize| {
        let labels: Vec<String> = (0..200).map(|i| (i % g).to_string()).collect();
        let mut opts = options();
        opts.cov_type = CovType::Cluster {
            groups: Some(GroupCodes::from_labels(&labels)),
        };
        HeckmanEstimator::fit_mle(input(&d, true), opts).unwrap()
    };

    // パラメータは8個（`[β, γ, ρ, σ]`）。`G = 8`が上限の下回る最大の`G`。
    let few = with_clusters(8);
    assert_eq!(few.n_clusters(), Some(8));
    assert_eq!(
        few.cov_rank_bound(),
        Some(CovRankBound {
            bound: 7,
            n_groups: 8
        })
    );
    let enough = with_clusters(9);
    assert_eq!(enough.n_clusters(), Some(9));
    assert_eq!(enough.cov_rank_bound(), None);
    assert_eq!(fit(&d).n_clusters(), None);
}
