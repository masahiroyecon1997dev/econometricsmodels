//! property-basedテスト。MLEの一次条件（元のスケールのスコアの和が0）と、`x`の列の並べ替えに対する
//! 不変性を、ランダムな小標本で確かめる。

use super::{fit, input_from};
use crate::nonlinear::common::{CovType, MleError, SolverType};
use crate::nonlinear::common::{NormalLink, OrderedProblem};
use crate::shared::normal::StandardNormal;
use crate::shared::test_timeout::proptest_config;
use argmin::core::Gradient;
use proptest::collection;
use proptest::prelude::*;
use statrs::distribution::ContinuousCDF;

const CUTPOINTS: [f64; 3] = [-1.0, 0.0, 1.0];

/// `(x の列, y)`。`y`は潜在変数`x'β + ε`（標準正規）を`CUTPOINTS`で切ったコード`1..4`。
fn case_strategy() -> impl Strategy<Value = (Vec<Vec<f64>>, Vec<f64>)> {
    (1..=3usize, 60..=150usize).prop_flat_map(|(k, n)| {
        (
            collection::vec(collection::vec(-2.0f64..2.0, n), k),
            collection::vec(-1.0f64..1.0, k),
            collection::vec(1e-6f64..(1.0 - 1e-6), n),
        )
            .prop_map(move |(x, beta, u)| {
                let y = (0..n)
                    .map(|i| {
                        let latent: f64 = (0..k).map(|j| beta[j] * x[j][i]).sum::<f64>()
                            + StandardNormal.inverse_cdf(u[i]);
                        1.0 + CUTPOINTS.iter().filter(|&&t| latent > t).count() as f64
                    })
                    .collect();
                (x, y)
            })
    })
}

/// 推定できない（想定どおりのエラーを返す）ランダムなデータを除く。欠番（カテゴリが少ない小標本）・
/// カテゴリ数の不足・分離だけを除き、それ以外のエラー（`Internal`・`LineSearchFailed`等）は失敗にする。
fn is_expected_failure(err: &MleError) -> bool {
    matches!(
        err,
        MleError::OutcomeCategoriesNotConsecutive { .. }
            | MleError::OutcomeCategoryCountOutOfRange { .. }
            | MleError::SeparationDetected
    )
}

proptest! {
    #![proptest_config(proptest_config(48))]

    /// 収束点では、元のスケールの`x`で組んだ問題の勾配（スコアの和）が0に近い（3つのソルバー）。
    #[test]
    fn score_is_near_zero_at_converged_params((x, y) in case_strategy()) {
        for solver in [SolverType::Newton, SolverType::Bfgs, SolverType::Lbfgs] {
            let fitted = fit(input_from(&y, x.clone()), solver, CovType::Classical);
            if let Err(err) = &fitted {
                prop_assert!(is_expected_failure(err), "{solver:?}: {err:?}");
                continue;
            }
            let est = fitted.unwrap();
            let input = est.input();
            let n = input.nobs();
            let lowest = est.categories()[0];
            let category: Vec<usize> = (0..n).map(|i| (*input.y().get(i, 0) as i64 - lowest) as usize).collect();
            let problem = OrderedProblem::<NormalLink>::new(input.x().clone(), category, est.cutpoints().len());
            let grad = problem.gradient(&est.params().to_vec()).unwrap();
            // `newton`は標準化空間の勾配ノルム`< 1e-6`、`bfgs`/`lbfgs`は`< 1e-8·n`で止まる。
            let limit = if solver == SolverType::Newton { 1e-5 } else { 1e-4 };
            for g in grad {
                prop_assert!(g.abs() < limit, "{solver:?}: gradient component {g}");
            }
        }
    }

    /// `x`の列を逆順にすると、傾きと標準誤差が同じ並べ替えになり、閾値は変わらない。
    #[test]
    fn estimates_are_invariant_to_column_order((x, y) in case_strategy()) {
        let forward = fit(input_from(&y, x.clone()), SolverType::Newton, CovType::Hc0);
        if let Err(err) = &forward {
            prop_assert!(is_expected_failure(err), "{err:?}");
            return Ok(());
        }
        let forward = forward.unwrap();
        let reversed_x: Vec<Vec<f64>> = x.iter().rev().cloned().collect();
        let reversed = fit(input_from(&y, reversed_x), SolverType::Newton, CovType::Hc0).unwrap();
        let k = x.len();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-7 * b.abs().max(1.0);
        for j in 0..k {
            prop_assert!(close(reversed.params()[k - 1 - j], forward.params()[j]));
            prop_assert!(close(reversed.std_errors()[k - 1 - j], forward.std_errors()[j]));
        }
        for (a, b) in reversed.cutpoints().iter().zip(forward.cutpoints()) {
            prop_assert!(close(*a, *b));
        }
    }
}
