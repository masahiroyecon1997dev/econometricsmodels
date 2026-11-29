//! `OrderedProblem<L>`（順序モデルの負の対数尤度・勾配・Hessian。argminの`CostFunction`/`Gradient`/`Hessian`の
//! 実装）と観測ごとのスコア。リンク`L`（[`OrderedLink`]）に依らない骨格で、順序ロジット・順序プロビットが共有する。
//!
//! パラメータは傾き`β`（`k`個）の後に閾値`τ`（`c = K-1`個）を直接並べる（`τ`の増分の対数などに
//! 再パラメータ化しない。尤度が`(β, τ)`について大域的に凹なので、コストのHessianは実行可能領域で
//! 常に半正定値）。閾値が狭義単調増加でない点（実行可能領域の外）では`cost = +∞`を返し、Newtonの
//! LMラダーはその候補を棄却する。`bfgs`/`lbfgs`はline searchのステップ幅の上限で領域の外を
//! 評価しない（`FeasibleRegion::IncreasingFrom`）。勾配・Hessianは領域の中でだけ評価される。

use std::marker::PhantomData;

use super::link::OrderedLink;
use super::model::{
    IntervalTerms, cutpoints_increasing, interval_bounds, interval_terms, ordered_log_likelihood,
};
use crate::nonlinear::common::linear_predictor;
use argmin::core::{CostFunction, Error as OptimizerError, Gradient, Hessian};
use faer::Mat;

/// 順序モデルの負の対数尤度・勾配・Hessian（`run_solver`の符号規約どおり、3つとも`-ℓ`の微分）。
/// `x`は`fit`が標準化した説明変数、`category`は観測ごとのカテゴリ番号（`0..K`）、`L`はリンク。
#[derive(Debug, Clone)]
pub(crate) struct OrderedProblem<L> {
    x: Mat<f64>,
    category: Vec<usize>,
    n_cutpoints: usize,
    /// リンクは型だけで持つ（`fn() -> L`なので`L`の`Send`・`Sync`に依らない）
    link: PhantomData<fn() -> L>,
}

impl<L: OrderedLink> OrderedProblem<L> {
    pub(crate) fn new(x: Mat<f64>, category: Vec<usize>, n_cutpoints: usize) -> Self {
        debug_assert_eq!(x.nrows(), category.len(), "one category per row of x");
        debug_assert!(
            category.iter().all(|&r| r <= n_cutpoints),
            "category numbers must be below the number of categories"
        );
        Self {
            x,
            category,
            n_cutpoints,
            link: PhantomData,
        }
    }

    /// 観測ごとのカテゴリ番号を取り出す（`fit`が収束後に元のスケールの対数尤度を評価し直すのに使い、
    /// 最適化の前に複製しない）。
    pub(crate) fn into_category(self) -> Vec<usize> {
        self.category
    }

    fn n_params(&self) -> usize {
        self.x.ncols() + self.n_cutpoints
    }

    /// 実行可能領域の中の点で、観測ごとの[`IntervalTerms`]とカテゴリ番号を順に渡す。
    fn for_each_term(
        &self,
        params: &[f64],
        mut visit: impl FnMut(usize, usize, IntervalTerms),
    ) -> Result<(), OptimizerError> {
        let (slopes, cutpoints) = params.split_at(self.x.ncols());
        if !cutpoints_increasing(cutpoints) {
            return Err(OptimizerError::msg(
                "ordered model derivatives were requested outside the feasible region (cutpoints not increasing)",
            ));
        }
        for (i, &r) in self.category.iter().enumerate() {
            let (upper, lower) =
                interval_bounds(cutpoints, r, linear_predictor(&self.x, i, slopes));
            visit(i, r, interval_terms::<L>(upper, lower));
        }
        Ok(())
    }

    /// 観測ごとのスコア行列（`n×(k+c)`、対数尤度そのものの符号）。行`i`は
    /// `(-(A+B)·xᵢ, …, A（τ_r の列）, B（τ_{r-1} の列）, …)`。OPG・サンドイッチ・クラスターの共分散に使う。
    pub(crate) fn scores(&self, params: &[f64]) -> Result<Mat<f64>, OptimizerError> {
        let k = self.x.ncols();
        let mut scores = Mat::zeros(self.category.len(), self.n_params());
        self.for_each_term(params, |i, r, t| {
            let slope_factor = -(t.d_upper + t.d_lower);
            for j in 0..k {
                *scores.get_mut(i, j) = slope_factor * *self.x.get(i, j);
            }
            if r < self.n_cutpoints {
                *scores.get_mut(i, k + r) = t.d_upper;
            }
            if r > 0 {
                *scores.get_mut(i, k + r - 1) = t.d_lower;
            }
        })?;
        Ok(scores)
    }
}

impl<L: OrderedLink> CostFunction for OrderedProblem<L> {
    type Param = Vec<f64>;
    type Output = f64;

    /// 負の対数尤度`-Σᵢ ln Pᵢ`（補償和）。閾値が狭義単調増加でない点、または`ln Pᵢ`が丸めで`-∞`に
    /// なる点では`+∞`。
    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        Ok(-ordered_log_likelihood::<L>(&self.x, &self.category, param))
    }
}

impl<L: OrderedLink> Gradient for OrderedProblem<L> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    /// `-ℓ`の勾配（スコアの和の符号反転）。
    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        let k = self.x.ncols();
        let mut grad = vec![0.0; self.n_params()];
        self.for_each_term(param, |i, r, t| {
            let slope_factor = t.d_upper + t.d_lower;
            for (j, g) in grad.iter_mut().take(k).enumerate() {
                *g += slope_factor * *self.x.get(i, j);
            }
            if r < self.n_cutpoints {
                grad[k + r] -= t.d_upper;
            }
            if r > 0 {
                grad[k + r - 1] -= t.d_lower;
            }
        })?;
        Ok(grad)
    }
}

impl<L: OrderedLink> Hessian for OrderedProblem<L> {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    /// `-ℓ`のHessian（`model.rs`のモジュールdocの式を連鎖律で`(β, τ)`へ戻したものの符号反転。`η = x'β`）。
    ///
    /// - `ββ`: `-(∂²ℓ/∂η²)·xxᵀ`
    /// - `β, τ_r`: `-(∂²ℓ/∂η∂a)·x`、`β, τ_{r-1}`: `-(∂²ℓ/∂η∂b)·x`
    /// - `τ_r τ_r`: `-∂²ℓ/∂a²`、`τ_{r-1} τ_{r-1}`: `-∂²ℓ/∂b²`、`τ_r τ_{r-1}`: `-∂²ℓ/∂a∂b`
    ///
    /// `η`を含む重みは`IntervalTerms`の`d2_eta*`（閾値が近いときの打ち消し合いを避けた形）を使う。
    fn hessian(&self, param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        let k = self.x.ncols();
        let c = self.n_cutpoints;
        let mut h = vec![vec![0.0; k + c]; k + c];
        self.for_each_term(param, |i, r, t| {
            let w = -t.d2_eta;
            for (a, row) in h.iter_mut().take(k).enumerate() {
                let xa = *self.x.get(i, a);
                for (b, cell) in row.iter_mut().take(a + 1).enumerate() {
                    *cell += w * xa * *self.x.get(i, b);
                }
            }
            if r < c {
                let up = k + r;
                for (a, cell) in h[up].iter_mut().take(k).enumerate() {
                    *cell -= t.d2_eta_upper * *self.x.get(i, a);
                }
                h[up][up] -= t.d2_upper;
            }
            if r > 0 {
                let lo = k + r - 1;
                for (a, cell) in h[lo].iter_mut().take(k).enumerate() {
                    *cell -= t.d2_eta_lower * *self.x.get(i, a);
                }
                h[lo][lo] -= t.d2_lower;
                if r < c {
                    // 下三角（行 > 列）に置く: 行`k+r`・列`k+r-1`。
                    h[k + r][lo] -= t.d2_cross;
                }
            }
        })?;
        // 下三角に足した値を上三角へ写す。
        for a in 0..k + c {
            for b in 0..a {
                h[b][a] = h[a][b];
            }
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {

    use super::super::link::{LogisticLink, NormalLink};
    use super::super::model::ln_interval_prob;
    use super::*;

    /// n=7・k=2・K=3（カテゴリ0〜2）の小さな問題と、実行可能領域の中の点。
    fn small_problem<L: OrderedLink>() -> (OrderedProblem<L>, Vec<f64>) {
        let x = Mat::from_fn(7, 2, |i, j| {
            [
                [0.3, 1.0],
                [-1.2, 0.0],
                [0.8, 1.0],
                [2.1, 0.0],
                [-0.4, 1.0],
                [1.5, 0.0],
                [-2.0, 1.0],
            ][i][j]
        });
        let category = vec![1, 0, 2, 2, 0, 1, 0];
        (
            OrderedProblem::new(x, category, 2),
            vec![0.7, -0.4, -0.6, 0.9],
        )
    }

    fn check_cost_matches_the_sum_of_log_interval_probabilities<L: OrderedLink>() {
        let (problem, params) = small_problem::<L>();
        let expected: f64 = (0..7)
            .map(|i| {
                let eta = 0.7 * *problem.x.get(i, 0) - 0.4 * *problem.x.get(i, 1);
                let (a, b) = interval_bounds(&params[2..], problem.category[i], eta);
                -ln_interval_prob::<L>(a, b)
            })
            .sum();
        assert!((problem.cost(&params).unwrap() - expected).abs() < 1e-12);
        // 閾値の順序を破る点は`+∞`（Newtonが棄却する）。
        assert_eq!(
            problem.cost(&vec![0.7, -0.4, 0.9, 0.9]).unwrap(),
            f64::INFINITY
        );
    }

    fn check_gradient_matches_numerical_differentiation_of_cost<L: OrderedLink>() {
        let (problem, params) = small_problem::<L>();
        let h = 1e-6;
        let grad = problem.gradient(&params).unwrap();
        for j in 0..params.len() {
            let (mut plus, mut minus) = (params.clone(), params.clone());
            plus[j] += h;
            minus[j] -= h;
            let numeric =
                (problem.cost(&plus).unwrap() - problem.cost(&minus).unwrap()) / (2.0 * h);
            assert!(
                (grad[j] - numeric).abs() < 1e-7,
                "j={j}: {} vs {numeric}",
                grad[j]
            );
        }
    }

    fn check_hessian_matches_numerical_differentiation_of_gradient_and_is_symmetric<
        L: OrderedLink,
    >() {
        let (problem, params) = small_problem::<L>();
        let h = 1e-6;
        let hessian = problem.hessian(&params).unwrap();
        for j in 0..params.len() {
            let (mut plus, mut minus) = (params.clone(), params.clone());
            plus[j] += h;
            minus[j] -= h;
            let (gp, gm) = (
                problem.gradient(&plus).unwrap(),
                problem.gradient(&minus).unwrap(),
            );
            for i in 0..params.len() {
                let numeric = (gp[i] - gm[i]) / (2.0 * h);
                assert!(
                    (hessian[i][j] - numeric).abs() < 1e-6,
                    "({i},{j}): {} vs {numeric}",
                    hessian[i][j]
                );
                assert_eq!(
                    hessian[i][j].to_bits(),
                    hessian[j][i].to_bits(),
                    "({i},{j})"
                );
            }
        }
    }

    fn check_scores_sum_to_the_negative_gradient<L: OrderedLink>() {
        let (problem, params) = small_problem::<L>();
        let scores = problem.scores(&params).unwrap();
        let grad = problem.gradient(&params).unwrap();
        for (j, g) in grad.iter().enumerate() {
            let sum: f64 = (0..scores.nrows()).map(|i| *scores.get(i, j)).sum();
            assert!((sum + g).abs() < 1e-12, "j={j}");
        }
    }

    /// 勾配・Hessian・スコアは実行可能領域の外では評価しない（`Err`）。
    fn check_derivatives_are_rejected_outside_the_feasible_region<L: OrderedLink>() {
        let (problem, _) = small_problem::<L>();
        let outside = vec![0.7, -0.4, 0.9, -0.6];
        assert!(problem.gradient(&outside).is_err());
        assert!(problem.hessian(&outside).is_err());
        assert!(problem.scores(&outside).is_err());
    }

    #[test]
    fn cost_matches_the_sum_of_log_interval_probabilities() {
        check_cost_matches_the_sum_of_log_interval_probabilities::<LogisticLink>();
        check_cost_matches_the_sum_of_log_interval_probabilities::<NormalLink>();
    }

    #[test]
    fn gradient_matches_numerical_differentiation_of_cost() {
        check_gradient_matches_numerical_differentiation_of_cost::<LogisticLink>();
        check_gradient_matches_numerical_differentiation_of_cost::<NormalLink>();
    }

    #[test]
    fn hessian_matches_numerical_differentiation_of_gradient_and_is_symmetric() {
        check_hessian_matches_numerical_differentiation_of_gradient_and_is_symmetric::<LogisticLink>(
        );
        check_hessian_matches_numerical_differentiation_of_gradient_and_is_symmetric::<NormalLink>(
        );
    }

    #[test]
    fn scores_sum_to_the_negative_gradient() {
        check_scores_sum_to_the_negative_gradient::<LogisticLink>();
        check_scores_sum_to_the_negative_gradient::<NormalLink>();
    }

    #[test]
    fn derivatives_are_rejected_outside_the_feasible_region() {
        check_derivatives_are_rejected_outside_the_feasible_region::<LogisticLink>();
        check_derivatives_are_rejected_outside_the_feasible_region::<NormalLink>();
    }
}
