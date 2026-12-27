//! k-classの正規方程式`H β = X'(I − κM_Z)y`を、`X̂ = QR`の直交座標で解く。
//!
//! `H = X̂'X̂ − (κ − 1)V'V = R'H̃R`、`H̃ = I − (κ − 1) R⁻ᵀV'V R⁻¹`。`H`を作らないので、
//! `X̂`の条件数が2乗にならない。`κ = 1`は`H̃ = I`で2SLSと同じ計算になる。

use crate::shared::least_squares::residual_sum_of_squares;
use crate::shared::linear_algebra::forward_substitute;
use crate::shared::orthonormal::OrthonormalDesign;
use faer::prelude::Solve;
use faer::{ColRef, Mat, Side};

/// [`solve_k_class`]の結果。
pub(super) struct KClassSolution {
    /// 係数 (k, 1)
    pub(super) params: Mat<f64>,
    /// 直交座標の係数 `b̃ = Rβ̂` (k, 1)。全体Wald検定が使う。
    pub(super) coordinates: Mat<f64>,
    /// `H̃⁻¹` (k, k)
    pub(super) h_inverse: Mat<f64>,
    /// 構造残差 `e = y − Xβ̂` (n, 1)
    pub(super) residuals: Mat<f64>,
    /// `Σ eᵢ²`
    pub(super) ssr: f64,
}

/// k-classの解。`H̃`が数値的に正定値でなければ`None`。
///
/// `design`は`X̂`のQR（呼び出し側が`new_checked`で作る）、`endog_residuals`は内生変数ごとの第一段階の
/// OLS残差、`x`は`[x_exog, x_endog]`。`V = M_Z X`は外生変数の列が0で内生変数の列が`endog_residuals`
/// なので、n×kの行列は作らずに`V'V`・`V'y`を求める。
pub(super) fn solve_k_class(
    design: &OrthonormalDesign,
    endog_residuals: &[Vec<f64>],
    x: &Mat<f64>,
    y: &Mat<f64>,
    kappa: f64,
) -> Option<KClassSolution> {
    let k = x.ncols();
    let shift = kappa - 1.0;
    // `R'`（下三角）。`R⁻ᵀa`は前進代入。
    let lower = design.r_factor().transpose();
    let k_exog = k - endog_residuals.len();
    let v_column = |j: usize| {
        j.checked_sub(k_exog)
            .map(|endog| ColRef::from_slice(endog_residuals[endog].as_slice()))
    };
    let vtv = Mat::from_fn(k, k, |i, j| match (v_column(i), v_column(j)) {
        (Some(a), Some(b)) => a.transpose() * b,
        _ => 0.0,
    });
    let half = forward_substitute(lower, &vtv);
    let g = forward_substitute(lower, &half.transpose().to_owned());
    let h = Mat::from_fn(k, k, |i, j| {
        let identity = if i == j { 1.0 } else { 0.0 };
        identity - shift * 0.5 * (*g.get(i, j) + *g.get(j, i))
    });

    let eigenvalues = h.self_adjoint_eigenvalues(Side::Lower).ok()?;
    // `f64::max`・`min`はNaNを読み飛ばすので、有限でない固有値は先に弾く。
    if eigenvalues.iter().any(|e| !e.is_finite()) {
        return None;
    }
    let largest = eigenvalues.iter().fold(0.0_f64, |acc, e| acc.max(e.abs()));
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest <= (k as f64) * f64::EPSILON * largest {
        return None;
    }
    let h_inverse = h.llt(Side::Lower).ok()?.solve(Mat::<f64>::identity(k, k));

    let vty = Mat::from_fn(k, 1, |i, _| {
        v_column(i).map_or(0.0, |a| a.transpose() * y.col(0))
    });
    let adjustment = forward_substitute(lower, &vty);
    let coordinates_2sls = design.coordinates(y);
    let rhs = Mat::from_fn(k, 1, |i, _| {
        *coordinates_2sls.get(i, 0) - shift * *adjustment.get(i, 0)
    });
    let coordinates = &h_inverse * &rhs;
    let params = design.coefficients(&coordinates);
    let residuals = y - x * &params;
    let ssr = residual_sum_of_squares(&residuals);
    Some(KClassSolution {
        params,
        coordinates,
        h_inverse,
        residuals,
        ssr,
    })
}
