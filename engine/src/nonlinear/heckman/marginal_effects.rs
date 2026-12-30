//! 限界効果の値と、係数（two-stepは`[β, γ, β_λ]`、MLEは`[β, γ, ρ, σ]`）についてのヤコビアン。
//!
//! `β_λ = ρσ`、`η = z'γ`、`λ = φ(η)/Φ(η)`、`δ = λ(λ+η) = -dλ/dη`とする。変数`v`の限界効果は次の通りで、`v`が
//! 含まれない式の項は0。
//!
//! | 対象 | 限界効果 |
//! |---|---|
//! | `ExpectedLatent` | `β_v` |
//! | `ProbSelected` | `w γ_v`（`w = φ(η)`） |
//! | `ExpectedSelected` | `β_v - β_λ w γ_v`（`w = δ(η)`） |
//!
//! `w`は、`at="overall"`なら全行の平均、`"mean"`・`"median"`なら`z`の代表点での値。どの対象も`x`の
//! 値に依らないので、選択されない行の`x`が欠損していても全行で取れる。
//!
//! 選択式の側は、標準化した`z̃`の係数`γ̃`について微分し、`fitted`の`cov_standardized`と組む
//! （`γ_v = γ̃_v / std_v`、`η = z̃'γ̃`）。元の尺度の`γ`の共分散は切片の分散が説明変数の平均の2乗で
//! 大きくなり、デルタ法の2次形式が桁落ちするため。`β`の傾きは元の尺度でも桁落ちしない。

use faer::Mat;
use statrs::distribution::{Continuous, Normal};

use super::fitted::{HeckmanEstimatorKind, HeckmanFitted, HeckmanTarget};
use crate::nonlinear::common::{
    ColumnScale, MarginalEffects, MarginalEffectsAt, MleError, column_means, column_medians,
    inverse_mills_ratio_and_gap, linear_predictor, marginal_effects_from_jacobian,
};

/// [`HeckmanFitted::marginal_effects`]の本体。
pub(super) fn heckman_marginal_effects(
    fitted: &HeckmanFitted,
    at: MarginalEffectsAt,
    target: HeckmanTarget,
    confidence_level: f64,
) -> Result<MarginalEffects, MleError> {
    let gamma = fitted.gamma();
    let beta = fitted.beta();
    let mills_coefficient = fitted.mills_coefficient();
    let k_constant = usize::from(fitted.include_intercept());
    let (k_x, k_z) = (beta.len(), gamma.len());
    let p = fitted.params().len();
    let x_names = fitted.outcome_param_names();
    let z_names = fitted.selection_param_names();
    let normal = Normal::standard();
    let selection_x = fitted.selection().input().x();
    let z_scale = ColumnScale::fit(selection_x, fitted.include_intercept());
    let z = &z_scale.standardize(selection_x);
    let gamma_standardized = &z_scale.standardize_params(gamma);
    // 切片列を除く列は`regressor_stds`の順。
    let z_stds = z_scale.regressor_stds();

    // 行ごとの（変数名, `β`の番号, `γ`の番号）。
    let outcome_variables = (k_constant..k_x).map(|j| (&x_names[j], Some(j), None));
    let selection_variables = (k_constant..k_z).map(|m| (&z_names[m], None, Some(m)));
    let variables: Vec<(&String, Option<usize>, Option<usize>)> = match target {
        HeckmanTarget::ExpectedLatent => outcome_variables.collect(),
        HeckmanTarget::ProbSelected => selection_variables.collect(),
        HeckmanTarget::ExpectedSelected => {
            let mut variables: Vec<_> = outcome_variables.collect();
            for (name, _, m) in selection_variables {
                match variables.iter_mut().find(|(other, ..)| *other == name) {
                    Some(variable) => variable.2 = m,
                    None => variables.push((name, None, m)),
                }
            }
            variables
        }
    };

    // `w`と`∂w/∂γ̃`。
    let (w, w_gradient) = match target {
        HeckmanTarget::ExpectedLatent => (0.0, vec![0.0; k_z]),
        HeckmanTarget::ProbSelected => value_and_gradient(z, gamma_standardized, at, |eta| {
            let phi = normal.pdf(eta);
            (phi, -eta * phi)
        }),
        HeckmanTarget::ExpectedSelected => value_and_gradient(z, gamma_standardized, at, |eta| {
            // `λ`と`λ+η`は、裾で引き算せずに得られる。`dδ/dη = λ - δ(λ + (λ+η))`。
            let (lambda, gap) = inverse_mills_ratio_and_gap(&normal, -eta);
            let delta = lambda * gap;
            (delta, lambda - delta * (lambda + gap))
        }),
    };
    // 選択式の項`w γ_v`に掛かる係数。
    let selection_scale = match target {
        HeckmanTarget::ExpectedSelected => -mills_coefficient,
        HeckmanTarget::ExpectedLatent | HeckmanTarget::ProbSelected => 1.0,
    };

    let mut names = Vec::with_capacity(variables.len());
    let mut effect = Vec::with_capacity(variables.len());
    let mut jacobian = Vec::with_capacity(variables.len());
    for (name, outcome, selection) in variables {
        let mut value = 0.0;
        let mut row = vec![0.0; p];
        if let Some(j) = outcome {
            value += beta[j];
            row[j] = 1.0;
        }
        if let Some(v) = selection {
            value += selection_scale * w * gamma[v];
            let std_v = z_stds[v - k_constant];
            for (m, gradient) in w_gradient.iter().enumerate() {
                let diagonal = if m == v { w / std_v } else { 0.0 };
                row[k_x + m] = selection_scale * (gamma[v] * gradient + diagonal);
            }
            if target == HeckmanTarget::ExpectedSelected {
                // `β_λ`についての微分`-w γ_v`。MLEは`β_λ = ρσ`なので`ρ`・`σ`へ連鎖律で分ける。
                let by_mills = -w * gamma[v];
                match fitted.kind() {
                    HeckmanEstimatorKind::TwoStep => row[p - 1] = by_mills,
                    HeckmanEstimatorKind::Mle => {
                        let (rho, sigma) = (fitted.params()[p - 2], fitted.params()[p - 1]);
                        row[p - 2] = by_mills * sigma;
                        row[p - 1] = by_mills * rho;
                    }
                }
            }
        }
        names.push(name.clone());
        effect.push(value);
        jacobian.push(row);
    }

    marginal_effects_from_jacobian(
        names,
        effect,
        &jacobian,
        fitted.cov_standardized(),
        confidence_level,
    )
}

/// `η = z'γ`の関数`f`（値と導関数を返す）の、評価点`at`での値`w`と`γ`についての勾配。
fn value_and_gradient(
    z: &Mat<f64>,
    gamma: &[f64],
    at: MarginalEffectsAt,
    f: impl Fn(f64) -> (f64, f64),
) -> (f64, Vec<f64>) {
    let at_point = |point: Vec<f64>| {
        let eta: f64 = point.iter().zip(gamma).map(|(v, g)| v * g).sum();
        let (value, derivative) = f(eta);
        (value, point.iter().map(|v| derivative * v).collect())
    };
    match at {
        MarginalEffectsAt::Mean => at_point(column_means(z)),
        MarginalEffectsAt::Median => at_point(column_medians(z)),
        MarginalEffectsAt::Overall => {
            let n = z.nrows();
            let mut value = 0.0;
            let mut gradient = vec![0.0; gamma.len()];
            for i in 0..n {
                let (value_i, derivative) = f(linear_predictor(z, i, gamma));
                value += value_i;
                for (m, g) in gradient.iter_mut().enumerate() {
                    *g += derivative * *z.get(i, m);
                }
            }
            let n = n as f64;
            gradient.iter_mut().for_each(|g| *g /= n);
            (value / n, gradient)
        }
    }
}
