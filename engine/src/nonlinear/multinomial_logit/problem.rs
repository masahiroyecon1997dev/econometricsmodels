//! `MultinomialLogitProblem`（負の対数尤度・勾配・Hessianの`argmin`トレイト実装と、観測ごとの
//! スコア）。

use argmin::core::{CostFunction, Error as OptimizerError, Gradient, Hessian};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};

use super::model::{blocks, log_likelihood, visit_rows};
use crate::nonlinear::common::ScoreRows;
use crate::shared::avx_state::clear_upper_avx_state;

/// 多項ロジットの負の対数尤度。パラメータは方程式（基準以外のカテゴリ）を外側に並べた`m·k`個。
///
/// - 勾配のブロック`j`: `Σᵢ (P_ij - 1[yᵢ=j]) xᵢ`
/// - Hessianのブロック`(a, b)`: `Σᵢ P_ia (1[a=b] - P_ib) xᵢxᵢ'`
#[derive(Debug, Clone)]
pub(super) struct MultinomialLogitProblem {
    x: Mat<f64>,
    /// 観測ごとのカテゴリ（方程式の番号`0..m`。基準カテゴリは`m`）
    outcome: Vec<usize>,
    /// 方程式の数`m = J-1`
    n_equations: usize,
}

impl MultinomialLogitProblem {
    pub(super) fn new(x: Mat<f64>, outcome: Vec<usize>, n_equations: usize) -> Self {
        Self {
            x,
            outcome,
            n_equations,
        }
    }

    /// 観測ごとのカテゴリを取り出す（収束後の対数尤度の評価に使い回す）。
    pub(super) fn into_outcome(self) -> Vec<usize> {
        self.outcome
    }

    fn n_params(&self) -> usize {
        self.n_equations * self.x.ncols()
    }
}

impl CostFunction for MultinomialLogitProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        Ok(-log_likelihood(&self.x, &self.outcome, param))
    }
}

impl Gradient for MultinomialLogitProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        let (k, m) = (self.x.ncols(), self.n_equations);
        let mut gradient = Mat::<f64>::zeros(k, m);
        for (start, n_rows) in blocks(self.x.nrows()) {
            let mut residuals = Mat::<f64>::zeros(n_rows, m);
            visit_rows(&self.x, param, start, n_rows, |row| {
                let observed = self.outcome[row.row];
                for j in 0..m {
                    *residuals.get_mut(row.row - start, j) = if j == observed {
                        -row.complement(j)
                    } else {
                        row.probability(j)
                    };
                }
            });
            matmul(
                gradient.as_mut(),
                Accum::Add,
                self.x.as_ref().subrows(start, n_rows).transpose(),
                residuals.as_ref(),
                1.0,
                Par::Seq,
            );
            // 次のブロックの残差は行ごとのループで作る（`shared::avx_state`）。
            clear_upper_avx_state();
        }
        Ok((0..self.n_params())
            .map(|p| *gradient.get(p % k, p / k))
            .collect())
    }
}

impl Hessian for MultinomialLogitProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        let (k, m) = (self.x.ncols(), self.n_equations);
        let p = self.n_params();
        let mut hessian = Mat::<f64>::zeros(p, p);
        for (start, n_rows) in blocks(self.x.nrows()) {
            let mut probabilities = Mat::<f64>::zeros(n_rows, m);
            let mut complements = Mat::<f64>::zeros(n_rows, m);
            visit_rows(&self.x, param, start, n_rows, |row| {
                for j in 0..m {
                    *probabilities.get_mut(row.row - start, j) = row.probability(j);
                    *complements.get_mut(row.row - start, j) = row.complement(j);
                }
            });
            let x = self.x.as_ref().subrows(start, n_rows);
            let mut weighted = Mat::<f64>::zeros(n_rows, k);
            let mut weights = vec![0.0; n_rows];
            // ブロック`(a, b)`は対称で`(b, a)`と同じなので、`a ≤ b`だけを作る。
            for a in 0..m {
                for b in a..m {
                    for (r, w) in weights.iter_mut().enumerate() {
                        let pa = *probabilities.get(r, a);
                        *w = if a == b {
                            pa * *complements.get(r, a)
                        } else {
                            -pa * *probabilities.get(r, b)
                        };
                    }
                    for c in 0..k {
                        for (r, &w) in weights.iter().enumerate() {
                            *weighted.get_mut(r, c) = w * *x.get(r, c);
                        }
                    }
                    matmul(
                        hessian.as_mut().submatrix_mut(a * k, b * k, k, k),
                        Accum::Add,
                        x.transpose(),
                        weighted.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                    // 次のブロックの重みは要素ごとのループで作る（`shared::avx_state`）。
                    clear_upper_avx_state();
                }
            }
        }
        // 作ったのは上三角のブロックだけ。上三角の要素を写して、厳密に対称にする。
        Ok((0..p)
            .map(|i| (0..p).map(|j| *hessian.get(i.min(j), i.max(j))).collect())
            .collect())
    }
}

/// 観測ごとのスコア（対数尤度の勾配。ブロック`j`は`(1[yᵢ=j] - P_ij) xᵢ`）を、`n×mk`の行列を
/// 作らず行ブロックごとに供給する。
pub(super) struct MultinomialScoreRows<'a> {
    pub(super) problem: &'a MultinomialLogitProblem,
    pub(super) params: &'a [f64],
}

impl ScoreRows for MultinomialScoreRows<'_> {
    fn nrows(&self) -> usize {
        self.problem.x.nrows()
    }

    fn ncols(&self) -> usize {
        self.problem.n_params()
    }

    fn fill_rows(&self, start: usize, out: &mut Mat<f64>) {
        let x = &self.problem.x;
        let (k, m) = (x.ncols(), self.problem.n_equations);
        visit_rows(x, self.params, start, out.nrows(), |row| {
            let observed = self.problem.outcome[row.row];
            for j in 0..m {
                let residual = if j == observed {
                    row.complement(j)
                } else {
                    -row.probability(j)
                };
                for c in 0..k {
                    *out.get_mut(row.row - start, j * k + c) = residual * *x.get(row.row, c);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {

    use super::super::model::BLOCK_ROWS;
    use super::*;

    /// n行・切片+2変数・3カテゴリ（方程式2個）の問題。
    fn problem(n: usize) -> MultinomialLogitProblem {
        let x = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => ((i * 37 % 11) as f64) / 5.0 - 1.0,
            _ => ((i * 13 % 7) as f64) / 3.0 - 1.0,
        });
        let outcome = (0..n).map(|i| i * 29 % 3).collect();
        MultinomialLogitProblem::new(x, outcome, 2)
    }

    const PARAMS: [f64; 6] = [0.3, -0.2, 0.5, -0.4, 0.7, 0.1];

    #[test]
    fn gradient_matches_numerical_differentiation_of_cost() {
        let problem = problem(40);
        let params = PARAMS.to_vec();
        let gradient = problem.gradient(&params).unwrap();
        let h = 1e-6;
        for (j, &analytic) in gradient.iter().enumerate() {
            let mut plus = params.clone();
            plus[j] += h;
            let mut minus = params.clone();
            minus[j] -= h;
            let numeric =
                (problem.cost(&plus).unwrap() - problem.cost(&minus).unwrap()) / (2.0 * h);
            assert!(
                (analytic - numeric).abs() < 1e-6,
                "j={j}: {analytic} {numeric}"
            );
        }
    }

    /// 勾配・Hessianの行列積の後も、AVXの上位を使用中のまま残さない（`shared::avx_state`）。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gradient_and_hessian_do_not_leave_upper_avx_state_in_use() {
        use crate::shared::avx_state::detect::Detector;

        let Some(detector) = Detector::new() else {
            return;
        };
        crate::shared::parallelism::ensure_serial();
        // 行列積がアセンブリのカーネルを通る大きさ。
        let problem = problem(BLOCK_ROWS);
        let params = PARAMS.to_vec();

        problem.gradient(&params).unwrap();
        assert!(!detector.upper_state_in_use(), "gradient");
        problem.hessian(&params).unwrap();
        assert!(!detector.upper_state_in_use(), "hessian");
    }

    #[test]
    fn hessian_matches_numerical_differentiation_of_gradient() {
        let problem = problem(40);
        let params = PARAMS.to_vec();
        let hessian = problem.hessian(&params).unwrap();
        let h = 1e-5;
        for j in 0..params.len() {
            let mut plus = params.clone();
            plus[j] += h;
            let mut minus = params.clone();
            minus[j] -= h;
            let gradient_plus = problem.gradient(&plus).unwrap();
            let gradient_minus = problem.gradient(&minus).unwrap();
            for i in 0..params.len() {
                let numeric = (gradient_plus[i] - gradient_minus[i]) / (2.0 * h);
                assert!(
                    (hessian[i][j] - numeric).abs() < 1e-6,
                    "({i}, {j}): {} {numeric}",
                    hessian[i][j]
                );
                assert_eq!(hessian[i][j].to_bits(), hessian[j][i].to_bits());
            }
        }
    }

    /// スコアの行の和は勾配の符号を反転したもの。行ブロックをまたいでも成り立つ。
    #[test]
    fn score_rows_sum_to_the_negative_gradient() {
        let n = BLOCK_ROWS + 5;
        let problem = problem(n);
        let params = PARAMS.to_vec();
        let gradient = problem.gradient(&params).unwrap();
        let rows = MultinomialScoreRows {
            problem: &problem,
            params: &params,
        };
        assert_eq!((rows.nrows(), rows.ncols()), (n, 6));

        // 行ブロックの境界と揃わない開始行・行数で読む。
        let mut sums = [0.0; 6];
        for start in (0..n).step_by(100) {
            let mut block = Mat::<f64>::zeros(100.min(n - start), 6);
            rows.fill_rows(start, &mut block);
            for r in 0..block.nrows() {
                for (j, sum) in sums.iter_mut().enumerate() {
                    *sum += *block.get(r, j);
                }
            }
        }
        for (sum, g) in sums.iter().zip(&gradient) {
            assert!((sum + g).abs() < 1e-9, "{sum} vs {g}");
        }
    }

    /// 2カテゴリ（方程式1個）は2値ロジットと同じ式になる。
    #[test]
    fn a_single_equation_matches_the_binary_logit_formulas() {
        let x = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { i as f64 - 1.5 });
        // 方程式0がy=1、基準（番号1）がy=0。
        let problem = MultinomialLogitProblem::new(x.clone(), vec![1, 0, 1, 0], 1);
        let params = vec![0.2, -0.6];
        let eta = |i: usize| params[0] + params[1] * *x.get(i, 1);
        let p = |i: usize| 1.0 / (1.0 + (-eta(i)).exp());
        let y = [0.0, 1.0, 0.0, 1.0];

        let cost: f64 = (0..4).map(|i| eta(i).exp().ln_1p() - y[i] * eta(i)).sum();
        assert!((problem.cost(&params).unwrap() - cost).abs() < 1e-14);
        let gradient = problem.gradient(&params).unwrap();
        let hessian = problem.hessian(&params).unwrap();
        for (a, (g, row)) in gradient.iter().zip(&hessian).enumerate() {
            let expected: f64 = (0..4).map(|i| (p(i) - y[i]) * *x.get(i, a)).sum();
            assert!((g - expected).abs() < 1e-14);
            for (b, h) in row.iter().enumerate() {
                let expected: f64 = (0..4)
                    .map(|i| p(i) * (1.0 - p(i)) * *x.get(i, a) * *x.get(i, b))
                    .sum();
                assert!((h - expected).abs() < 1e-14);
            }
        }
    }
}
