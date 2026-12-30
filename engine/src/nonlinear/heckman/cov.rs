//! two-step推定量の共分散: classical（Heckman 1979）と、サンドイッチ（`hc0`・`hc1`・`cluster`）。
//!
//! `W = [X, λ]`、`Δ = diag(δ_i)`、`Z`は選択された行の選択式の説明変数、`V_γ`はProbitの観測情報行列の
//! 逆行列、`β_λ`は逆ミルズ比の係数とする。計算は`W = QR`の直交座標で行い、ミートの`b`のブロック`M̃`から
//! `V_b = R⁻¹M̃R⁻ᵀ`を作る。`M̃`は全体のWald検定にも使う（`shared::orthonormal`）。
//!
//! `Z`・`V_γ`の座標は呼び出し側が決める（`γ`の座標を取り替えても`V_b`は変わらず、`Cov(b, γ̂)`と`γ̂`の
//! 共分散はその座標で返る）。`fit`は桁落ちを避けるため、`Z`を標準化した座標で渡す。
//!
//! # classical
//!
//! - `V_b = (W'W)⁻¹ [ W'(σ²I - β_λ²Δ)W + β_λ² (W'ΔZ) V_γ (Z'ΔW) ] (W'W)⁻¹`
//! - `Cov(b, γ̂) = β_λ (W'W)⁻¹ (W'ΔZ) V_γ`
//!
//! （`β_λ² = ρ²σ²`。丸めて`ρ = ±1`にした場合も`σ = |β_λ|`なので同じ式。）直交座標では
//! `M̃ = Σᵢ (σ² - β_λ²δ_i) q_i q_i' + β_λ² F V_γ F'`（`F = Q'ΔZ`）、`Cov(b, γ̂) = β_λ R⁻¹ F V_γ`。
//!
//! # サンドイッチ
//!
//! 観測`i`（全行）のモーメントは、Probitのスコア`g1_i = r_i z_i`（`r_i`は一般化残差）と、2段目の
//! 正規方程式`g2_i = s_i w_i(γ)(y_i - w_i(γ)'b)`。ヤコビアンはブロック下三角なので、推定量の影響関数は
//!
//! - `γ`: `V_γ g1_i`
//! - `b`: `(W'W)⁻¹ (g2_i + A21 V_γ g1_i)`、`A21 = Σ ∂g2/∂γ' = β_λ W'ΔZ - e_λ (Σ e_i δ_i z_i)'`
//!
//! （`e_λ`は`λ`の列の単位ベクトル。第2項は残差`e`を含み期待値0だが、定式化の誤りに対して頑健に
//! なるように残す。）直交座標では`b`の側が`s_i q_i e_i + T g1_i`、
//! `T = (β_λ F - c d') V_γ`（`c = R⁻ᵀe_λ`、`d = Z'Δe`）。この2つを横に並べた`n×(k_w+k_z)`の行列の
//! 外積和（クラスターはクラスター内で先に合計する）がミートになる。

use faer::Mat;

use crate::shared::covariance::{cluster_correction, cluster_meat};
use crate::shared::group_codes::GroupCodes;
use crate::shared::orthonormal::{OrthonormalDesign, solve_upper};

/// 両方の式の係数の共分散。`b`の並びは2段目の設計行列の列の順。
pub(super) struct TwoStepCovariance {
    /// `b`の直交座標のミート`M̃`（小標本補正込み）
    pub(super) meat: Mat<f64>,
    /// `V_b`
    pub(super) outcome: Mat<f64>,
    /// `Cov(b, γ̂)`（`b`の数 × `γ`の数）
    pub(super) cross: Mat<f64>,
    /// `γ̂`の共分散。classicalは`V_γ`、サンドイッチは`V_γ (Σ g1 g1') V_γ`に補正を掛けたもの
    pub(super) selection: Mat<f64>,
}

/// サンドイッチのミートの足し方と小標本補正。
#[derive(Debug, Clone, Copy)]
pub(super) enum Sandwich<'a> {
    Hc0,
    Hc1,
    /// 全行のクラスター。2クラスター以上であることは呼び出し側が検査する。
    Cluster(&'a GroupCodes),
}

/// [`sandwich_covariance`]の入力。
pub(super) struct SandwichInput<'a> {
    /// 2段目の設計行列`[X, λ]`（`Q`を持つこと）
    pub(super) design: &'a OrthonormalDesign,
    /// 選択された行の番号（昇順）
    pub(super) rows: &'a [usize],
    /// 選択式の説明変数（全行）
    pub(super) z: &'a Mat<f64>,
    /// Probitの一般化残差`r_i`（全行）
    pub(super) probit_residuals: &'a [f64],
    /// `δ_i`（選択された行）
    pub(super) delta: &'a [f64],
    /// 2段目の残差`e_i`（選択された行 × 1）
    pub(super) residuals: &'a Mat<f64>,
    /// `V_γ`
    pub(super) selection_cov: &'a Mat<f64>,
    /// `β_λ`
    pub(super) mills_coefficient: f64,
    /// 2段目の設計行列での`λ`の列の番号
    pub(super) mills_column: usize,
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
) -> TwoStepCovariance {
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

    TwoStepCovariance {
        meat,
        outcome,
        cross,
        selection: selection_cov.clone(),
    }
}

/// 積み上げたモーメント条件のサンドイッチ分散（式はモジュールdoc）。
pub(super) fn sandwich_covariance(
    input: SandwichInput<'_>,
    variant: Sandwich<'_>,
) -> TwoStepCovariance {
    let SandwichInput {
        design,
        rows,
        z,
        probit_residuals,
        delta,
        residuals,
        selection_cov,
        mills_coefficient,
        mills_column,
    } = input;
    let q = design.q();
    let (n, k_z, k_w) = (z.nrows(), z.ncols(), q.ncols());
    let p = k_w + k_z;

    // `F = Q'ΔZ`と`d = Z'Δe`。
    let delta_z = Mat::from_fn(rows.len(), k_z, |i, j| delta[i] * *z.get(rows[i], j));
    let f = q.transpose() * &delta_z;
    let d = delta_z.transpose() * residuals;
    // `c = R⁻ᵀe_λ`は`R⁻¹`の`λ`の行。
    let r_inverse = solve_upper(design.r_factor(), design.identity().as_ref());
    let jacobian = Mat::from_fn(k_w, k_z, |i, j| {
        mills_coefficient * *f.get(i, j) - *r_inverse.get(mills_column, i) * *d.get(j, 0)
    });
    let t = &jacobian * selection_cov;

    let scores = Mat::from_fn(n, k_z, |i, j| probit_residuals[i] * *z.get(i, j));
    let outcome_part = &scores * t.transpose();
    let selection_part = &scores * selection_cov;
    let mut influence = Mat::from_fn(n, p, |i, j| {
        if j < k_w {
            *outcome_part.get(i, j)
        } else {
            *selection_part.get(i, j - k_w)
        }
    });
    for (position, &row) in rows.iter().enumerate() {
        for j in 0..k_w {
            *influence.get_mut(row, j) += *q.get(position, j) * *residuals.get(position, 0);
        }
    }

    // 小標本補正は、行列全体に1つの係数を掛ける（`n`は全行数、`k`は全パラメータ数）。
    let (sum, factor) = match variant {
        Sandwich::Hc0 => (influence.transpose() * &influence, 1.0),
        Sandwich::Hc1 => (
            influence.transpose() * &influence,
            n as f64 / (n - p) as f64,
        ),
        Sandwich::Cluster(groups) => {
            let (sum, n_groups) = cluster_meat(groups, p, |i, a| *influence.get(i, a));
            (sum, cluster_correction(n_groups, n, p))
        }
    };
    let block = |rows: usize, cols: usize, row_start: usize, col_start: usize| {
        Mat::from_fn(rows, cols, |i, j| {
            factor * *sum.get(row_start + i, col_start + j)
        })
    };
    let meat = block(k_w, k_w, 0, 0);
    let outcome = design.coefficient_covariance(&meat);
    let cross = solve_upper(design.r_factor(), block(k_w, k_z, 0, k_w).as_ref());

    TwoStepCovariance {
        meat,
        outcome,
        cross,
        selection: block(k_z, k_z, k_w, k_w),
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
