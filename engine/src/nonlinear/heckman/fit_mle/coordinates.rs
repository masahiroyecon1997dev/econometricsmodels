//! 元の尺度のパラメータと、最適化の座標`(b_γ, b_β, atanh ρ, ln σ̃)`の往復。
//!
//! 最適化と共分散は、両方の式の設計行列を標準化して直交座標（`common`の
//! `scaled_orthonormal_design`）に移し、アウトカム式の`y`を2の冪に丸めた標準偏差`c`で割った
//! 座標で行う（`b = (R/s)θ̃`、`σ̃ = σ/c`）。最尤推定値では、観測情報行列・OPG・サンドイッチは
//! パラメータの変換に対して同じ値になるので、元の尺度の共分散は`J V Jᵀ`（`J`はデルタ法の
//! ヤコビアン）で得られる。

use faer::Mat;

use crate::nonlinear::common::{ColumnScale, destandardize_params};
use crate::shared::orthonormal::{covariance_from_factor, solve_upper};

/// 片方の式の座標の取り方。
#[derive(Clone, Copy)]
pub(super) struct EquationCoordinates<'a> {
    /// 設計行列の列の標準化
    pub(super) scale: &'a ColumnScale,
    /// 標準化した設計行列の直交座標の`R/s`
    pub(super) r: &'a Mat<f64>,
}

/// [`to_original_scale`]の結果。
pub(super) struct OriginalScale {
    /// 選択式の係数`γ`
    pub(super) gamma: Vec<f64>,
    /// アウトカム式の係数`β`
    pub(super) beta: Vec<f64>,
    pub(super) rho: f64,
    pub(super) sigma: f64,
    /// `(β, γ, ρ, σ)`の共分散
    pub(super) cov_params: Mat<f64>,
    /// `γ`だけ標準化した座標に残した共分散。限界効果で使う。
    pub(super) cov_selection_standardized: Mat<f64>,
}

/// 標準化空間の係数`θ̃`を座標`b = (R/s)θ̃`に移す。
fn to_coordinates(r: &Mat<f64>, params: &[f64]) -> Vec<f64> {
    let k = r.nrows();
    (0..k)
        .map(|i| (i..k).map(|j| *r.get(i, j) * params[j]).sum())
        .collect()
}

/// 座標`b`を標準化空間の係数`θ̃ = (R/s)⁻¹b`に戻す。
fn solve_block(r: &Mat<f64>, b: &[f64]) -> Vec<f64> {
    let b = Mat::from_fn(b.len(), 1, |i, _| b[i]);
    let solved = solve_upper(r, b.as_ref());
    (0..solved.nrows()).map(|i| *solved.get(i, 0)).collect()
}

/// 元の尺度の`(γ, β, ρ, σ)`を、座標`(b_γ, b_β, atanh ρ, ln σ̃)`に並べる。`y_scale`は`y`を割る`c`。
pub(super) fn to_optimization_coordinates(
    gamma: &[f64],
    beta: &[f64],
    rho: f64,
    sigma: f64,
    selection: EquationCoordinates<'_>,
    outcome: EquationCoordinates<'_>,
    y_scale: f64,
) -> Vec<f64> {
    let beta: Vec<f64> = beta.iter().map(|b| b / y_scale).collect();
    let mut params = to_coordinates(selection.r, &selection.scale.standardize_params(gamma));
    params.extend(to_coordinates(
        outcome.r,
        &outcome.scale.standardize_params(&beta),
    ));
    params.push(rho.atanh());
    params.push((sigma / y_scale).ln());
    params
}

/// 座標の推定値`estimates`と共分散`cov_coordinates`を元の尺度に戻す。`y_scale`は`y`を割った`c`。
pub(super) fn to_original_scale(
    estimates: &[f64],
    cov_coordinates: &Mat<f64>,
    selection: EquationCoordinates<'_>,
    outcome: EquationCoordinates<'_>,
    y_scale: f64,
) -> OriginalScale {
    let (k_z, k_x) = (selection.r.nrows(), outcome.r.nrows());
    let p = k_x + k_z + 2;
    let (alpha, log_sigma) = (estimates[k_z + k_x], estimates[k_z + k_x + 1]);
    let gamma = destandardize_params(
        &solve_block(selection.r, &estimates[..k_z]),
        selection.scale,
    );
    let beta: Vec<f64> = destandardize_params(
        &solve_block(outcome.r, &estimates[k_z..k_z + k_x]),
        outcome.scale,
    )
    .into_iter()
    .map(|b| y_scale * b)
    .collect();
    let rho = alpha.tanh();
    let sigma = y_scale * log_sigma.exp();

    // 座標の共分散 → 標準化空間`(γ̃, β̃, α, ln σ̃)` → 元の尺度`(β, γ, ρ, σ)`。
    let factor = Mat::from_fn(p, p, |i, j| {
        if i < k_z && j < k_z {
            *selection.r.get(i, j)
        } else if (k_z..k_z + k_x).contains(&i) && (k_z..k_z + k_x).contains(&j) {
            *outcome.r.get(i - k_z, j - k_z)
        } else if i >= k_z + k_x && i == j {
            1.0
        } else {
            0.0
        }
    });
    let cov_all_standardized = covariance_from_factor(&factor, cov_coordinates);
    let (z_jacobian, x_jacobian) = (
        selection.scale.param_jacobian(),
        outcome.scale.param_jacobian(),
    );
    // `dρ/dα = 1/cosh²α`（`1 - ρ²`は`ρ`が1に近いと桁落ちする）。
    let rho_derivative = alpha.cosh().powi(2).recip();
    // `z_block`は`γ`の行のヤコビアン（`γ̃`についての微分）。
    let back_transform = |z_block: &Mat<f64>| {
        let jacobian = Mat::from_fn(p, p, |i, j| {
            if i < k_x {
                if (k_z..k_z + k_x).contains(&j) {
                    y_scale * *x_jacobian.get(i, j - k_z)
                } else {
                    0.0
                }
            } else if i < k_x + k_z {
                if j < k_z {
                    *z_block.get(i - k_x, j)
                } else {
                    0.0
                }
            } else if i == j {
                if i == k_x + k_z {
                    rho_derivative
                } else {
                    sigma
                }
            } else {
                0.0
            }
        });
        &jacobian * &cov_all_standardized * jacobian.transpose()
    };
    let cov_params = back_transform(&z_jacobian);
    // `γ`だけ標準化した座標に残したもの。
    let identity = Mat::from_fn(k_z, k_z, |i, j| if i == j { 1.0 } else { 0.0 });
    let cov_selection_standardized = back_transform(&identity);

    OriginalScale {
        gamma,
        beta,
        rho,
        sigma,
        cov_params,
        cov_selection_standardized,
    }
}
