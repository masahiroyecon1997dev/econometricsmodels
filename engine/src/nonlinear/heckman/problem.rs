//! `HeckmanProblem`（同時尤度の最尤推定の、負の対数尤度・勾配・Hessian・スコア）。
//!
//! パラメータは`θ = (γ, β, α, s)`で、`α = atanh ρ`・`s = ln σ`（どちらも制約が無い）。
//! `η = z'γ`、`v = (y - x'β)/σ`、`B = cosh(α)·η + sinh(α)·v`（`= (η + ρv)/√(1-ρ²)`）とすると、
//! 観測の対数尤度は
//!
//! - 選択されない行: `ln Φ(-η)`
//! - 選択された行: `-s - ½ln 2π - v²/2 + ln Φ(B)`
//!
//! `ln Φ`と逆ミルズ比`λ = φ(B)/Φ(B)`・`δ = λ(λ+B)`は裾でも有限な形で求め、確率をクランプしない。
//!
//! # 導関数（選択された行。対数尤度のもの）
//!
//! `C = cosh α`、`S = sinh α`、`e = e^{-s}`、`D = ∂B/∂α = S·η + C·v`とする。`∂B/∂γ = C z`、
//! `∂B/∂β = -S e x`、`∂B/∂s = -S v`。
//!
//! | 1階 | |
//! |---|---|
//! | `γ` | `λC z` |
//! | `β` | `e(v - λS) x` |
//! | `α` | `λD` |
//! | `s` | `v² - 1 - λSv` |
//!
//! | 2階 | |
//! |---|---|
//! | `γγ` | `-δC² zz'` |
//! | `γβ` | `δCSe zx'` |
//! | `γα` | `(-δCD + λS) z` |
//! | `γs` | `δCSv z` |
//! | `ββ` | `-e²(1 + δS²) xx'` |
//! | `βα` | `e(δSD - λC) x` |
//! | `βs` | `e(-δS²v + λS - 2v) x` |
//! | `αα` | `-δD² + λB` |
//! | `αs` | `δSvD - λCv` |
//! | `ss` | `-δS²v² + λSv - 2v²` |

use argmin::core::{CostFunction, Error as OptimizerError, Gradient, Hessian};
use faer::Mat;
use statrs::distribution::Normal;

use crate::nonlinear::common::{
    ScoreRows, compensated_sum, inverse_mills_ratio_and_gap, linear_predictor,
};
use crate::shared::normal::ln_normal_cdf;

/// `0.5·ln(2π)`。標準正規分布の対数密度の定数項。
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// 同時尤度の最適化問題。`fit`が標準化した座標の行列を持つ。
#[derive(Debug, Clone)]
pub(super) struct HeckmanProblem {
    /// 選択式の設計行列（全行 × `k_z`）
    z: Mat<f64>,
    /// アウトカム式の設計行列（選択された行 × `k_x`）
    x: Mat<f64>,
    /// 選択された行の`y`
    y: Vec<f64>,
    /// 全行の番号ごとの、`x`・`y`の行の番号。選択されない行は`None`
    outcome_rows: Vec<Option<usize>>,
}

/// 選択されない行の導関数への寄与（`γ`にだけ依る。対数尤度は`ln Φ(-η)`）。
struct Unselected {
    /// `γ`のスコアの係数（`z`に掛ける）
    g_g: f64,
    /// `γγ`のHessianの係数（`zz'`に掛ける）
    h_gg: f64,
}

/// 選択された行の対数尤度への寄与。名前の`g`・`b`・`a`・`s`は`γ`・`β`・`α`・`s`で、値は
/// `z`・`x`に掛ける係数（モジュールdocの表）。
struct Selected {
    g_g: f64,
    g_b: f64,
    g_a: f64,
    g_s: f64,
    h_gg: f64,
    h_gb: f64,
    h_ga: f64,
    h_gs: f64,
    h_bb: f64,
    h_ba: f64,
    h_bs: f64,
    h_aa: f64,
    h_as: f64,
    h_ss: f64,
}

fn unselected(normal: &Normal, eta: f64) -> Unselected {
    // `λ0 = φ(η)/Φ(-η)`と`λ0 - η`。`∂λ0/∂η = λ0(λ0 - η)`。
    let (lambda, gap) = inverse_mills_ratio_and_gap(normal, eta);
    Unselected {
        g_g: -lambda,
        h_gg: -lambda * gap,
    }
}

/// 選択された行の対数尤度`-s - ½ln 2π - v²/2 + ln Φ(B)`。
fn selected_log_likelihood(v: f64, b: f64, s: f64) -> f64 {
    -s - HALF_LN_2PI - 0.5 * v * v + ln_normal_cdf(b)
}

/// `eta = z'γ`、`residual = y - x'β`。
fn selected(normal: &Normal, eta: f64, residual: f64, alpha: f64, s: f64) -> Selected {
    let (c, sinh) = (alpha.cosh(), alpha.sinh());
    let e = (-s).exp();
    let v = residual * e;
    let b = c * eta + sinh * v;
    let d = sinh * eta + c * v;
    // `λ = φ(B)/Φ(B)`と`λ + B`（`a = -B`と置いた右裾のハザード率と超過分）。
    let (lambda, gap) = inverse_mills_ratio_and_gap(normal, -b);
    let delta = lambda * gap;
    Selected {
        g_g: lambda * c,
        g_b: e * (v - lambda * sinh),
        g_a: lambda * d,
        g_s: v * v - 1.0 - lambda * sinh * v,
        h_gg: -delta * c * c,
        h_gb: delta * c * sinh * e,
        h_ga: -delta * c * d + lambda * sinh,
        h_gs: delta * c * sinh * v,
        h_bb: -e * e * (1.0 + delta * sinh * sinh),
        h_ba: e * (delta * sinh * d - lambda * c),
        h_bs: e * (-delta * sinh * sinh * v + lambda * sinh - 2.0 * v),
        h_aa: -delta * d * d + lambda * b,
        h_as: delta * sinh * v * d - lambda * c * v,
        h_ss: -delta * sinh * sinh * v * v + lambda * sinh * v - 2.0 * v * v,
    }
}

impl HeckmanProblem {
    /// `z`（全行）・`x`（選択された行）・`y`（選択された行）と、選択された行の番号`rows`（昇順）から
    /// 組み立てる。
    pub(super) fn new(z: Mat<f64>, x: Mat<f64>, y: Vec<f64>, rows: &[usize]) -> Self {
        debug_assert_eq!(x.nrows(), rows.len());
        debug_assert_eq!(y.len(), rows.len());
        let mut outcome_rows = vec![None; z.nrows()];
        for (outcome, &row) in rows.iter().enumerate() {
            outcome_rows[row] = Some(outcome);
        }
        Self {
            z,
            x,
            y,
            outcome_rows,
        }
    }

    /// パラメータ数`k_z + k_x + 2`。
    pub(super) fn n_params(&self) -> usize {
        self.z.ncols() + self.x.ncols() + 2
    }

    /// 全行の対数尤度の和。line searchとLMラダーが何度も呼ぶので、導関数の係数は作らない。
    pub(super) fn log_likelihood(&self, params: &[f64]) -> f64 {
        let (alpha, s) = (self.alpha(params), self.log_sigma(params));
        let (c, sinh, e) = (alpha.cosh(), alpha.sinh(), (-s).exp());
        compensated_sum((0..self.z.nrows()).map(|i| {
            let eta = linear_predictor(&self.z, i, self.gamma(params));
            match self.outcome_rows[i] {
                None => ln_normal_cdf(-eta),
                Some(o) => {
                    let v = self.residual(o, params) * e;
                    selected_log_likelihood(v, c * eta + sinh * v, s)
                }
            }
        }))
    }

    fn gamma<'a>(&self, params: &'a [f64]) -> &'a [f64] {
        &params[..self.z.ncols()]
    }

    fn alpha(&self, params: &[f64]) -> f64 {
        params[self.z.ncols() + self.x.ncols()]
    }

    fn log_sigma(&self, params: &[f64]) -> f64 {
        params[self.z.ncols() + self.x.ncols() + 1]
    }

    fn residual(&self, outcome: usize, params: &[f64]) -> f64 {
        let k_z = self.z.ncols();
        let beta = &params[k_z..k_z + self.x.ncols()];
        self.y[outcome] - linear_predictor(&self.x, outcome, beta)
    }

    /// 観測`i`のスコア（対数尤度の勾配。`Gradient`とは符号が逆）を`out`（長さ`n_params()`）に書く。
    fn score_row(&self, normal: &Normal, i: usize, params: &[f64], out: &mut [f64]) {
        let (k_z, k_x) = (self.z.ncols(), self.x.ncols());
        let eta = linear_predictor(&self.z, i, self.gamma(params));
        out.fill(0.0);
        let g_g = match self.outcome_rows[i] {
            None => unselected(normal, eta).g_g,
            Some(o) => {
                let row = selected(
                    normal,
                    eta,
                    self.residual(o, params),
                    self.alpha(params),
                    self.log_sigma(params),
                );
                for j in 0..k_x {
                    out[k_z + j] = row.g_b * *self.x.get(o, j);
                }
                out[k_z + k_x] = row.g_a;
                out[k_z + k_x + 1] = row.g_s;
                row.g_g
            }
        };
        for (j, value) in out.iter_mut().take(k_z).enumerate() {
            *value = g_g * *self.z.get(i, j);
        }
    }
}

/// 同時尤度のスコアを、行ブロックごとに供給する（`n×k`の行列を持たない）。
pub(super) struct HeckmanScoreRows<'a> {
    pub(super) problem: &'a HeckmanProblem,
    pub(super) params: &'a [f64],
}

impl ScoreRows for HeckmanScoreRows<'_> {
    fn nrows(&self) -> usize {
        self.problem.z.nrows()
    }

    fn ncols(&self) -> usize {
        self.problem.n_params()
    }

    fn fill_rows(&self, start: usize, out: &mut Mat<f64>) {
        let normal = Normal::standard();
        let mut row = vec![0.0; out.ncols()];
        for r in 0..out.nrows() {
            self.problem
                .score_row(&normal, start + r, self.params, &mut row);
            for (j, value) in row.iter().enumerate() {
                *out.get_mut(r, j) = *value;
            }
        }
    }
}

impl CostFunction for HeckmanProblem {
    type Param = Vec<f64>;
    type Output = f64;

    /// 負の対数尤度。`α`が数百以上で`cosh`が溢れる点などで`NaN`になる場合は`+∞`にする
    /// （NewtonのLMラダーがその候補を棄却できる）。
    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        let cost = -self.log_likelihood(param);
        Ok(if cost.is_nan() { f64::INFINITY } else { cost })
    }
}

impl Gradient for HeckmanProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        let normal = Normal::standard();
        let mut gradient = vec![0.0; self.n_params()];
        let mut row = vec![0.0; self.n_params()];
        for i in 0..self.z.nrows() {
            self.score_row(&normal, i, param, &mut row);
            for (g, s) in gradient.iter_mut().zip(&row) {
                *g -= s;
            }
        }
        Ok(gradient)
    }
}

impl Hessian for HeckmanProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    /// 負の対数尤度のHessian。上三角を足し込んでから下三角へ写す。
    fn hessian(&self, param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        let (k_z, k_x) = (self.z.ncols(), self.x.ncols());
        let k = self.n_params();
        let (a, s) = (k - 2, k - 1);
        let normal = Normal::standard();
        let mut h = vec![vec![0.0; k]; k];
        for i in 0..self.z.nrows() {
            let eta = linear_predictor(&self.z, i, self.gamma(param));
            let (h_gg, row) = match self.outcome_rows[i] {
                None => (unselected(&normal, eta).h_gg, None),
                Some(o) => {
                    let row = selected(
                        &normal,
                        eta,
                        self.residual(o, param),
                        self.alpha(param),
                        self.log_sigma(param),
                    );
                    (row.h_gg, Some((o, row)))
                }
            };
            // `γ`の行: `γγ`の上三角と、`β`・`α`・`s`との積。
            for (p, h_row) in h.iter_mut().enumerate().take(k_z) {
                let zp = *self.z.get(i, p);
                for (q, cell) in h_row.iter_mut().enumerate().take(k_z).skip(p) {
                    *cell -= h_gg * zp * *self.z.get(i, q);
                }
                if let Some((o, row)) = &row {
                    for (q, cell) in h_row[k_z..k_z + k_x].iter_mut().enumerate() {
                        *cell -= row.h_gb * zp * *self.x.get(*o, q);
                    }
                    h_row[a] -= row.h_ga * zp;
                    h_row[s] -= row.h_gs * zp;
                }
            }
            if let Some((o, row)) = &row {
                for (p, h_row) in h.iter_mut().skip(k_z).take(k_x).enumerate() {
                    let xp = *self.x.get(*o, p);
                    for (q, cell) in h_row[k_z..k_z + k_x].iter_mut().enumerate().skip(p) {
                        *cell -= row.h_bb * xp * *self.x.get(*o, q);
                    }
                    h_row[a] -= row.h_ba * xp;
                    h_row[s] -= row.h_bs * xp;
                }
                h[a][a] -= row.h_aa;
                h[a][s] -= row.h_as;
                h[s][s] -= row.h_ss;
            }
        }
        for p in 1..k {
            let (upper, lower) = h.split_at_mut(p);
            for (q, upper_row) in upper.iter().enumerate() {
                lower[0][q] = upper_row[p];
            }
        }
        Ok(h)
    }
}

// 参照にも実装して、問題を複製せずに同じ尤度を2回最適化できるようにする（`fit_mle`のやり直し）。
impl CostFunction for &HeckmanProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        (**self).cost(param)
    }
}

impl Gradient for &HeckmanProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        (**self).gradient(param)
    }
}

impl Hessian for &HeckmanProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        (**self).hessian(param)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::normal::normal_cdf;

    /// 全ての列を使う小さな問題（3行に1行が非選択）。
    fn problem() -> HeckmanProblem {
        let n = 12;
        let z = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                ((i * 7 % 11) as f64 - 5.0) / 4.0
            }
        });
        let rows: Vec<usize> = (0..n).filter(|i| i % 3 != 0).collect();
        let x = Mat::from_fn(rows.len(), 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                ((i * 5 + 2) % 7) as f64 / 3.0 - 1.0
            }
        });
        let y = (0..rows.len())
            .map(|i| ((i * 3 + 1) % 5) as f64 / 2.0 - 0.7)
            .collect();
        HeckmanProblem::new(z, x, y, &rows)
    }

    /// `[γ0, γ1, β0, β1, α, s]`
    const PARAMS: [[f64; 6]; 4] = [
        [0.3, 0.8, 0.5, -0.4, 0.0, 0.0],
        [-0.5, 1.2, 0.1, 0.9, 0.7, -0.4],
        [0.2, -0.3, -0.6, 0.2, -1.5, 0.5],
        // `ρ ≈ 0.995`で、`B`の裾が効く
        [1.5, -2.0, 0.3, 0.4, 3.0, -0.8],
    ];

    #[test]
    fn log_likelihood_matches_the_form_written_in_rho_and_sigma() {
        let problem = problem();
        let normal = Normal::standard();
        for params in &PARAMS[..3] {
            let (rho, sigma) = (params[4].tanh(), params[5].exp());
            let expected: f64 = (0..12)
                .map(|i| {
                    let eta = linear_predictor(&problem.z, i, &params[..2]);
                    match problem.outcome_rows[i] {
                        None => normal_cdf(-eta).ln(),
                        Some(o) => {
                            let u = problem.y[o] - linear_predictor(&problem.x, o, &params[2..4]);
                            let b = (eta + rho * u / sigma) / (1.0 - rho * rho).sqrt();
                            let density = statrs::distribution::Continuous::pdf(&normal, u / sigma);
                            (density / sigma).ln() + normal_cdf(b).ln()
                        }
                    }
                })
                .sum();
            let actual = problem.log_likelihood(params);
            assert!(
                (actual - expected).abs() < 1e-12 * expected.abs(),
                "{actual} vs {expected} at {params:?}"
            );
        }
    }

    #[test]
    fn gradient_and_hessian_match_finite_differences() {
        let problem = problem();
        const STEP: f64 = 1e-6;
        for params in PARAMS {
            let params = params.to_vec();
            let gradient = problem.gradient(&params).unwrap();
            let hessian = problem.hessian(&params).unwrap();
            for j in 0..6 {
                let shifted = |sign: f64| {
                    let mut p = params.clone();
                    p[j] += sign * STEP;
                    p
                };
                let (up, down) = (shifted(1.0), shifted(-1.0));
                let numeric =
                    (problem.cost(&up).unwrap() - problem.cost(&down).unwrap()) / (2.0 * STEP);
                assert!(
                    (gradient[j] - numeric).abs() < 1e-6 * (1.0 + numeric.abs()),
                    "gradient[{j}] {} vs {numeric} at {params:?}",
                    gradient[j]
                );
                let (g_up, g_down) = (
                    problem.gradient(&up).unwrap(),
                    problem.gradient(&down).unwrap(),
                );
                for i in 0..6 {
                    let numeric = (g_up[i] - g_down[i]) / (2.0 * STEP);
                    assert!(
                        (hessian[i][j] - numeric).abs() < 1e-5 * (1.0 + numeric.abs()),
                        "hessian[{i}][{j}] {} vs {numeric} at {params:?}",
                        hessian[i][j]
                    );
                    assert_eq!(hessian[i][j], hessian[j][i]);
                }
            }
        }
    }

    #[test]
    fn score_rows_are_the_per_observation_terms_of_the_gradient() {
        let problem = problem();
        let params = PARAMS[1].to_vec();
        let scores = HeckmanScoreRows {
            problem: &problem,
            params: &params,
        };
        let mut all = Mat::zeros(12, 6);
        scores.fill_rows(0, &mut all);
        let gradient = problem.gradient(&params).unwrap();
        for (j, value) in gradient.iter().enumerate() {
            let sum: f64 = (0..12).map(|i| *all.get(i, j)).sum();
            assert!((sum + value).abs() < 1e-12);
        }
        // 途中の行から始めても同じ行になる。選択されない行は`γ`だけに寄与する。
        let mut block = Mat::zeros(2, 6);
        scores.fill_rows(3, &mut block);
        for j in 0..6 {
            assert_eq!(*block.get(0, j), *all.get(3, j));
            assert_eq!(*block.get(1, j), *all.get(4, j));
        }
        assert!((2..6).all(|j| *all.get(3, j) == 0.0));
    }

    #[test]
    fn cost_is_infinite_rather_than_nan_where_cosh_overflows() {
        let problem = problem();
        let mut params = PARAMS[1].to_vec();
        params[4] = 800.0;
        assert_eq!(problem.cost(&params).unwrap(), f64::INFINITY);
    }
}
