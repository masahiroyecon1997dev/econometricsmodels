//! property-basedテスト。MLEの一次条件（元のスケールのスコアの和が0）と、基準カテゴリを変えても
//! 当てはめが変わらないことを、ランダムな小標本で確かめる。

use super::super::super::problem::{MultinomialLogitProblem, MultinomialScoreRows};
use super::{fit, input_from};
use crate::nonlinear::common::{CovType, MleError, ScoreRows, SolverType};
use crate::shared::test_timeout::proptest_config;
use faer::Mat;
use proptest::collection;
use proptest::prelude::*;

/// `(x の列, y)`。`y`は多項ロジットの確率で作った`0..3`のコード。
fn case_strategy() -> impl Strategy<Value = (Vec<Vec<f64>>, Vec<f64>)> {
    (1..=3usize, 60..=150usize).prop_flat_map(|(k, n)| {
        (
            collection::vec(collection::vec(-2.0f64..2.0, n), k),
            collection::vec(-1.0f64..1.0, 2 * k),
            collection::vec(0.0f64..1.0, n),
        )
            .prop_map(move |(x, beta, u)| {
                let y = (0..n)
                    .map(|i| {
                        let weight = |c: usize| {
                            let eta: f64 = (0..k).map(|j| beta[c * k + j] * x[j][i]).sum();
                            eta.exp()
                        };
                        let (w1, w2) = (weight(0), weight(1));
                        let target = u[i] * (1.0 + w1 + w2);
                        if target < 1.0 {
                            0.0
                        } else if target < 1.0 + w1 {
                            1.0
                        } else {
                            2.0
                        }
                    })
                    .collect();
                (x, y)
            })
    })
}

/// 推定できない（想定どおりのエラーを返す）ランダムなデータを除く。カテゴリの不足・欠番・分離だけを
/// 除き、それ以外のエラー（`Internal`・`LineSearchFailed`・`SeparationCheckFailed`等）は失敗にする。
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

    /// 収束点では、元のスケールの`x`で組んだ問題のスコアの和が0に近い（3つのソルバー）。
    #[test]
    fn score_is_near_zero_at_converged_params((x, y) in case_strategy()) {
        for solver in [SolverType::Newton, SolverType::Bfgs, SolverType::Lbfgs] {
            let fitted = fit(input_from(&y, &x, true, None), solver, CovType::Classical);
            if let Err(err) = &fitted {
                prop_assert!(is_expected_failure(err), "{solver:?}: {err:?}");
                continue;
            }
            let est = fitted.unwrap();
            let input = est.input();
            let n = input.nobs();
            // 基準はコード0（番号2）。
            let outcome = (0..n)
                .map(|i| (*input.y().get(i, 0) as usize + 2) % 3)
                .collect();
            let problem = MultinomialLogitProblem::new(input.x().clone(), outcome, 2);
            let rows = MultinomialScoreRows { problem: &problem, params: est.params() };
            let mut scores = Mat::<f64>::zeros(n, est.params().len());
            rows.fill_rows(0, &mut scores);
            for j in 0..scores.ncols() {
                let sum: f64 = (0..n).map(|i| *scores.get(i, j)).sum();
                prop_assert!(sum.abs() < 1e-4, "{solver:?} param {j}: {sum}");
            }
        }
    }

    /// 基準カテゴリを変えても、対数尤度は変わらない。
    #[test]
    fn log_likelihood_does_not_depend_on_the_base_category((x, y) in case_strategy()) {
        let results: Vec<_> = (0..3)
            .map(|base| fit(
                input_from(&y, &x, true, Some(base)),
                SolverType::Newton,
                CovType::Classical,
            ))
            .collect();
        if let Err(err) = &results[0] {
            // 基準コード0が`y`に無いときは、他の基準では別のエラーになりうる。
            prop_assert!(
                is_expected_failure(err) || matches!(err, MleError::BaseCategoryNotInOutcome { .. }),
                "{err:?}"
            );
            return Ok(());
        }
        let first = results[0].as_ref().map(|est| est.log_likelihood()).unwrap();
        for result in &results[1..] {
            let llf = result.as_ref().map(|est| est.log_likelihood()).unwrap();
            prop_assert!((llf - first).abs() < 1e-8, "{llf} vs {first}");
        }
    }

    /// 切片ありの収束点では、各カテゴリの予測確率の和が観測数に一致する（切片の一次条件）。
    /// 確率は各観測で和が1で、的中表の合計は観測数。
    #[test]
    fn predicted_probabilities_add_up_to_the_category_counts((x, y) in case_strategy()) {
        let fitted = fit(input_from(&y, &x, true, None), SolverType::Newton, CovType::Classical);
        if let Err(err) = &fitted {
            prop_assert!(is_expected_failure(err), "{err:?}");
            return Ok(());
        }
        let est = fitted.unwrap();
        let probabilities = est.predict();
        for i in 0..y.len() {
            let total: f64 = probabilities.iter().map(|column| column[i]).sum();
            prop_assert!((total - 1.0).abs() < 1e-12);
        }
        for (column, &code) in probabilities.iter().zip(est.categories()) {
            let count = y.iter().filter(|&&v| v == code as f64).count() as f64;
            let total: f64 = column.iter().sum();
            prop_assert!((total - count).abs() < 1e-4, "{code}: {total} vs {count}");
        }
        let table = est.pred_table();
        let total: f64 = (0..table.nrows())
            .flat_map(|a| (0..table.ncols()).map(move |b| (a, b)))
            .map(|(a, b)| *table.get(a, b))
            .sum();
        prop_assert_eq!(total, y.len() as f64);
        prop_assert!(est.log_likelihood() >= est.log_likelihood_null() - 1e-8);
    }
}
