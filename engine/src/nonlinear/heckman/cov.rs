//! two-step推定量のclassical共分散（Heckman 1979）。
//!
//! `W = [X, λ]`、`Δ = diag(δ_i)`、`Z`は選択された行の選択式の説明変数、`V_γ`はProbitの観測情報行列の
//! 逆行列とすると
//!
//! - `V_b = (W'W)⁻¹ [ W'(σ²I - β_λ²Δ)W + β_λ² (W'ΔZ) V_γ (Z'ΔW) ] (W'W)⁻¹`
//! - `Cov(b, γ̂) = β_λ (W'W)⁻¹ (W'ΔZ) V_γ`
//!
//! （`β_λ² = ρ²σ²`。丸めて`ρ = ±1`にした場合も`σ = |β_λ|`なので同じ式。）計算は`W = QR`の直交座標で
//! 行う: `M̃ = Σᵢ (σ² - β_λ²δ_i) q_i q_i' + β_λ² F V_γ F'`（`F = Q'ΔZ`）として`V_b = R⁻¹M̃R⁻ᵀ`、
//! `Cov(b, γ̂) = β_λ R⁻¹ F V_γ`。`M̃`は全体のWald検定にも使う（`shared::orthonormal`）。

use faer::Mat;

use crate::shared::orthonormal::{OrthonormalDesign, solve_upper};

/// [`classical_covariance`]の結果。`b`の並びは2段目の設計行列の列の順。
pub(super) struct OutcomeCovariance {
    /// 直交座標のミート`M̃`
    pub(super) meat: Mat<f64>,
    /// `V_b`
    pub(super) outcome: Mat<f64>,
    /// `Cov(b, γ̂)`（`b`の数 × `γ`の数）
    pub(super) cross: Mat<f64>,
}

/// `z`（選択された行 × `γ`の数）・`delta`（選択された行）・`selection_cov`（`V_γ`）・
/// `variance`（`σ²`）・`mills_coefficient`（`β_λ`）からclassical共分散を求める。
pub(super) fn classical_covariance(
    design: &OrthonormalDesign,
    z: &Mat<f64>,
    delta: &[f64],
    selection_cov: &Mat<f64>,
    variance: f64,
    mills_coefficient: f64,
) -> OutcomeCovariance {
    let q = design.q();
    let beta_lambda_sq = mills_coefficient * mills_coefficient;

    let weighted_q = Mat::from_fn(q.nrows(), q.ncols(), |i, j| {
        (variance - beta_lambda_sq * delta[i]) * *q.get(i, j)
    });
    let delta_z = Mat::from_fn(z.nrows(), z.ncols(), |i, j| delta[i] * *z.get(i, j));
    let f = q.transpose() * &delta_z;
    let f_v = &f * selection_cov;

    let heteroskedastic = q.transpose() * &weighted_q;
    let first_stage = &f_v * f.transpose();
    let meat = Mat::from_fn(q.ncols(), q.ncols(), |i, j| {
        *heteroskedastic.get(i, j) + beta_lambda_sq * *first_stage.get(i, j)
    });
    let outcome = design.coefficient_covariance(&meat);
    let solved = solve_upper(design.r_factor(), f_v.as_ref());
    let cross = Mat::from_fn(solved.nrows(), solved.ncols(), |i, j| {
        mills_coefficient * *solved.get(i, j)
    });

    OutcomeCovariance {
        meat,
        outcome,
        cross,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::covariance::xtx_inverse;

    /// 直交座標で求めた値が、定義の式を正規方程式の形のまま計算した値と一致する。
    #[test]
    fn classical_covariance_matches_the_textbook_formula() {
        let n = 30;
        let w = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => 0.2 + ((i * 7) % 11) as f64 / 10.0,
            _ => ((i * 5) % 13) as f64 - 6.0,
        });
        let z = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                ((i * 3) % 17) as f64 / 8.0 - 1.0
            }
        });
        let delta: Vec<f64> = (0..n).map(|i| 0.05 + (i % 9) as f64 / 10.0).collect();
        let v_gamma = Mat::from_fn(2, 2, |i, j| [[0.04, 0.01], [0.01, 0.09]][i][j]);
        let (variance, b_lambda) = (1.7, -0.8);

        let design = OrthonormalDesign::new_checked(&w).unwrap();
        let got = classical_covariance(&design, &z, &delta, &v_gamma, variance, b_lambda);

        let inverse = xtx_inverse(&w).unwrap();
        let diagonal = Mat::from_fn(n, n, |i, j| if i == j { delta[i] } else { 0.0 });
        let omega = Mat::from_fn(n, n, |i, j| {
            if i == j {
                variance - b_lambda * b_lambda * delta[i]
            } else {
                0.0
            }
        });
        let wdz = w.transpose() * &diagonal * &z;
        let middle = w.transpose() * &omega * &w;
        let correction = &wdz * &v_gamma * wdz.transpose();
        let bracket = Mat::from_fn(3, 3, |i, j| {
            *middle.get(i, j) + b_lambda * b_lambda * *correction.get(i, j)
        });
        let outcome = &inverse * &bracket * &inverse;
        let cross = &inverse * &wdz * &v_gamma;

        for i in 0..3 {
            for j in 0..3 {
                let scale = (*outcome.get(i, i) * *outcome.get(j, j)).sqrt();
                assert!(
                    (*got.outcome.get(i, j) - *outcome.get(i, j)).abs() <= 1e-10 * scale,
                    "V_b[{i},{j}]"
                );
            }
            for j in 0..2 {
                let expected = b_lambda * *cross.get(i, j);
                assert!(
                    (*got.cross.get(i, j) - expected).abs() <= 1e-10 * expected.abs().max(1e-3),
                    "cross[{i},{j}]: {} vs {expected}",
                    got.cross.get(i, j)
                );
            }
        }
    }
}
