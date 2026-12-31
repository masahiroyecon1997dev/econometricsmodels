//! 限界効果の値・行の並びと、デルタ法の共分散。
//!
//! 値は予測値の数値微分と、共分散は係数についての数値微分で作った`J Σ Jᵀ`と照合する。

use faer::Mat;

use super::*;
use crate::nonlinear::common::{
    CovType, MarginalEffects, MarginalEffectsAt, MleFitOptions, SolverType,
};
use crate::nonlinear::probit::{ProbitEstimator, ProbitInput};
use crate::shared::error::ErrorInfo;
use crate::shared::error_catalog::ErrorCode;

const ATS: [MarginalEffectsAt; 3] = [
    MarginalEffectsAt::Overall,
    MarginalEffectsAt::Mean,
    MarginalEffectsAt::Median,
];
const X: [&str; 2] = ["x1", "x2"];
const Z: [&str; 2] = ["x1", "z1"];

fn column<'a>(d: &'a Data, name: &str) -> &'a [f64] {
    match name {
        "x1" => &d.x1,
        "x2" => &d.x2,
        "z1" => &d.z1,
        _ => panic!("unknown column {name}"),
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0
}

/// 予測値の中心差分。変数`variable`を、それを含む全ての式で同時に動かす。
fn derivative_of_predictions(
    est: &HeckmanEstimator,
    d: &Data,
    at: MarginalEffectsAt,
    target: HeckmanTarget,
    variable: &str,
) -> f64 {
    let h = 1e-5;
    // 評価する行（`overall`は全行、それ以外は代表点の1行）。
    let rows = |name: &str| -> Vec<f64> {
        let values = column(d, name);
        match at {
            MarginalEffectsAt::Overall => values.to_vec(),
            MarginalEffectsAt::Mean => {
                vec![values.iter().sum::<f64>() / values.len() as f64]
            }
            MarginalEffectsAt::Median => vec![median(values)],
        }
    };
    let n_rows = rows("x1").len();
    let shifted = |names: &[&str], step: f64| -> Vec<Vec<f64>> {
        names
            .iter()
            .map(|&name| {
                let delta = if name == variable { step } else { 0.0 };
                rows(name).iter().map(|v| v + delta).collect()
            })
            .collect()
    };
    let predict =
        |step: f64| est.predict_new_data(target, n_rows, &shifted(&X, step), &shifted(&Z, step));
    let sum: f64 = predict(h)
        .iter()
        .zip(predict(-h))
        .map(|(plus, minus)| (plus - minus) / (2.0 * h))
        .sum();
    sum / n_rows as f64
}

/// 切片の有無それぞれのデータと、`hc0`の推定結果。
fn fit_hc0(include_intercept: bool) -> (Data, HeckmanEstimator) {
    let d = generate(1, 200, 0.6, include_intercept);
    let fit_options = HeckmanFitOptions {
        cov_type: HeckmanCovType::Hc0,
        ..options()
    };
    let est = HeckmanEstimator::fit(input(&d, include_intercept), fit_options).unwrap();
    (d, est)
}

#[test]
fn effects_are_the_derivatives_of_the_predictions() {
    for include_intercept in [true, false] {
        let (d, est) = fit_hc0(include_intercept);
        for target in TARGETS {
            for at in ATS {
                let effects = est.marginal_effects(at, target, 0.95).unwrap();
                assert!(!effects.effect().is_empty());
                for (name, &effect) in effects.param_names().iter().zip(effects.effect()) {
                    let numerical = derivative_of_predictions(&est, &d, at, target, name);
                    assert!(
                        (effect - numerical).abs() <= 1e-8,
                        "{include_intercept} {target:?} {at:?} {name}: {effect} vs {numerical}"
                    );
                }
            }
        }
    }
}

/// 係数を`step`だけ動かした状態の限界効果。
fn effects_at_shifted_params(
    include_intercept: bool,
    at: MarginalEffectsAt,
    target: HeckmanTarget,
    index: usize,
    step: f64,
) -> Vec<f64> {
    let mut fitted = fit_hc0(include_intercept).1.into_fitted();
    fitted.params[index] += step;
    fitted
        .marginal_effects(at, target, 0.95)
        .unwrap()
        .effect()
        .to_vec()
}

#[test]
fn covariance_is_the_delta_method_with_the_covariance_of_the_cov_type() {
    let h = 1e-6;
    for (include_intercept, target) in [true, false]
        .into_iter()
        .flat_map(|c| TARGETS.map(|target| (c, target)))
    {
        let (_, est) = fit_hc0(include_intercept);
        let sigma = est.cov_params();
        let p = est.params().len();
        for at in ATS {
            let effects = est.marginal_effects(at, target, 0.95).unwrap();
            let m = effects.effect().len();
            let columns: Vec<Vec<f64>> = (0..p)
                .map(|k| {
                    let plus = effects_at_shifted_params(include_intercept, at, target, k, h);
                    let minus = effects_at_shifted_params(include_intercept, at, target, k, -h);
                    (0..m).map(|r| (plus[r] - minus[r]) / (2.0 * h)).collect()
                })
                .collect();
            let jacobian = Mat::from_fn(m, p, |r, k| columns[k][r]);
            let expected = &jacobian * sigma * jacobian.transpose();
            for r in 0..m {
                let se = effects.std_errors()[r];
                assert_eq!(se, effects.cov().get(r, r).sqrt());
                for s in 0..m {
                    let scale = (*expected.get(r, r) * *expected.get(s, s)).sqrt();
                    let actual = *effects.cov().get(r, s);
                    assert!(
                        (actual - *expected.get(r, s)).abs() <= 1e-6 * scale,
                        "{target:?} {at:?} [{r},{s}]: {actual} vs {}",
                        expected.get(r, s)
                    );
                }
            }
        }
    }
}

#[test]
fn rows_follow_x_then_the_variables_only_in_x_select() {
    let d = data();
    // `x_select`は`z1`を先に並べる（両方にある`x1`の位置は`x`の側で決まる）。
    let x: [(&str, &[f64]); 2] = [("x1", &d.x1), ("x2", &d.x2)];
    let x_select: [(&str, &[f64]); 2] = [("z1", &d.z1), ("x1", &d.x1)];
    let est = HeckmanEstimator::fit(
        input_from(d.y.clone(), &x, d.s.clone(), &x_select, true),
        options(),
    )
    .unwrap();
    let names = |target| {
        est.marginal_effects(MarginalEffectsAt::Overall, target, 0.95)
            .unwrap()
            .param_names()
            .to_vec()
    };
    assert_eq!(names(HeckmanTarget::ExpectedLatent), ["x1", "x2"]);
    assert_eq!(names(HeckmanTarget::ProbSelected), ["z1", "x1"]);
    assert_eq!(names(HeckmanTarget::ExpectedSelected), ["x1", "x2", "z1"]);

    // 並びを変えても、同じ変数の値は変わらない。
    let reference = fit_with(&d, HeckmanCovType::Classical);
    let value = |est: &HeckmanEstimator, name: &str| {
        let effects = est
            .marginal_effects(
                MarginalEffectsAt::Overall,
                HeckmanTarget::ExpectedSelected,
                0.95,
            )
            .unwrap();
        let row = effects
            .param_names()
            .iter()
            .position(|n| n == name)
            .unwrap();
        (effects.effect()[row], effects.std_errors()[row])
    };
    for name in ["x1", "x2", "z1"] {
        let (a, b) = (value(&est, name), value(&reference, name));
        assert!(
            (a.0 - b.0).abs() <= 1e-8 && (a.1 - b.1).abs() <= 1e-8,
            "{name}"
        );
    }
}

fn expected_latent(est: &HeckmanEstimator, at: MarginalEffectsAt) -> MarginalEffects {
    est.marginal_effects(at, HeckmanTarget::ExpectedLatent, 0.95)
        .unwrap()
}

/// `expected_latent`の限界効果は`β`の傾きそのもので、`at`に依らない。
#[test]
fn expected_latent_effects_are_the_outcome_slopes() {
    let est = fit_with(&data(), HeckmanCovType::Classical);
    for at in ATS {
        let effects = expected_latent(&est, at);
        assert_eq!(effects.effect(), &est.params()[1..3]);
        assert_eq!(effects.std_errors(), &est.std_errors()[1..3]);
        assert_eq!(effects.p_values(), &est.p_values()[1..3]);
    }
    let constant = fit_intercept_only_outcome(&data());
    let effects = expected_latent(&constant, MarginalEffectsAt::Overall);
    assert!(effects.effect().is_empty() && effects.param_names().is_empty());
}

/// `prob_selected`の限界効果は選択式のProbitのもの。`classical`も`hc0`も、同じ`cov_type`の単独の
/// Probitと一致する。
#[test]
fn prob_selected_effects_match_a_standalone_probit_with_the_same_cov_type() {
    let d = data();
    for (cov_type, probit_type) in [
        (HeckmanCovType::Classical, CovType::Classical),
        (HeckmanCovType::Hc0, CovType::Hc0),
    ] {
        let est = fit_with(&d, cov_type);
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
                cov_type: probit_type,
                confidence_level: 0.95,
            },
        )
        .unwrap();
        for at in ATS {
            let ours = est
                .marginal_effects(at, HeckmanTarget::ProbSelected, 0.95)
                .unwrap();
            let theirs = probit.marginal_effects(at, 0.95).unwrap();
            for r in 0..2 {
                let (a, b) = (ours.effect()[r], theirs.effect()[r]);
                assert!((a - b).abs() <= 1e-10 * b.abs(), "{a} vs {b}");
                let (a, b) = (ours.std_errors()[r], theirs.std_errors()[r]);
                assert!((a - b).abs() <= 1e-10 * b, "{a} vs {b}");
            }
        }
    }
}

/// どの`target`の限界効果も`x`の値に依らないので、選択されない行の`x`が欠損でも同じ値になる。
#[test]
fn missing_x_on_unselected_rows_does_not_change_the_effects() {
    let d = data();
    let mut sparse = input(&d, true);
    for column in &mut sparse.x_columns {
        for (value, &s) in column.iter_mut().zip(&d.s) {
            if s == 0.0 {
                *value = None;
            }
        }
    }
    let sparse = HeckmanEstimator::fit(sparse, options()).unwrap();
    let full = fit_with(&d, HeckmanCovType::Classical);
    for target in TARGETS {
        for at in ATS {
            let a = sparse.marginal_effects(at, target, 0.95).unwrap();
            let b = full.marginal_effects(at, target, 0.95).unwrap();
            assert_eq!(a.effect(), b.effect(), "{target:?} {at:?}");
            assert_eq!(a.std_errors(), b.std_errors(), "{target:?} {at:?}");
        }
    }
}

#[test]
fn confidence_level_changes_only_the_intervals_and_must_be_in_range() {
    let est = fit_with(&data(), HeckmanCovType::Classical);
    let effects = |level| {
        est.marginal_effects(
            MarginalEffectsAt::Overall,
            HeckmanTarget::ExpectedSelected,
            level,
        )
    };
    let (narrow, wide) = (effects(0.9).unwrap(), effects(0.99).unwrap());
    assert_eq!(narrow.std_errors(), wide.std_errors());
    for r in 0..3 {
        assert!(wide.conf_lower()[r] < narrow.conf_lower()[r]);
        assert!(wide.conf_upper()[r] > narrow.conf_upper()[r]);
    }
    for level in [0.0, 1.0, f64::NAN] {
        let err = effects(level).unwrap_err();
        assert_eq!(err.report().code(), ErrorCode::ConfidenceLevelOutOfRange);
    }
}
