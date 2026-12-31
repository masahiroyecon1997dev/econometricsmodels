//! 基本挙動（getter・名前・適合度・コードのずらし・予測）。

use super::super::super::test_support::three_category_input;
use super::{baseline_input, fit, input_from, options};
use crate::nonlinear::common::{CovType, SolverType};
use crate::nonlinear::common::{NormalLink, OrderedProblem};
use crate::nonlinear::ordered_probit::OrderedProbitEstimator;
use crate::shared::inference::StatDist;
use argmin::core::Gradient;
use statrs::distribution::{ChiSquared, ContinuousCDF};

#[test]
fn fit_pins_faer_global_parallelism_to_seq() {
    // `fit()`冒頭の`ensure_serial()`の回帰ガード（Logitの同名テストと同じ）。
    faer::set_global_parallelism(faer::Par::rayon(0));
    let _ = OrderedProbitEstimator::fit(
        three_category_input(),
        options(SolverType::Newton, CovType::Classical),
    )
    .unwrap();
    assert!(matches!(faer::get_global_parallelism(), faer::Par::Seq));
}

/// 名前・カテゴリ・閾値・自由度・適合度の関係。帰無モデルは閾値だけで、`Σ nⱼ ln(nⱼ/n)`。
#[test]
fn fit_reports_names_degrees_of_freedom_and_goodness_of_fit() {
    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    assert!(est.converged());
    assert_eq!(est.categories(), [1, 2, 3, 4]);
    assert_eq!(est.param_names(), ["x1", "x2", "x3", "1|2", "2|3", "3|4"]);
    assert_eq!(est.cutpoint_names(), ["1|2", "2|3", "3|4"]);
    assert_eq!(est.cutpoints(), &est.params()[3..]);
    assert!(est.cutpoints().windows(2).all(|w| w[0] < w[1]));
    assert_eq!((est.n_obs(), est.df_model(), est.df_resid()), (800, 3, 794));
    assert_eq!(est.lr_df(), Some(3));
    assert_eq!(est.stat_dist(), StatDist::Normal);

    let y = est.input().y();
    let mut counts = [0.0_f64; 4];
    for i in 0..800 {
        counts[*y.get(i, 0) as usize - 1] += 1.0;
    }
    let llnull: f64 = counts.iter().map(|c| c * (c / 800.0).ln()).sum();
    assert!((est.log_likelihood_null() - llnull).abs() < 1e-10);
    let (llf, k) = (est.log_likelihood(), 6.0);
    assert!((est.lr_statistic() - 2.0 * (llf - llnull)).abs() < 1e-10);
    let p = ChiSquared::new(3.0).unwrap().sf(est.lr_statistic());
    assert!((est.lr_p_value() - p).abs() < 1e-15);
    assert!((est.pseudo_r_squared() - (1.0 - llf / llnull)).abs() < 1e-14);
    assert!((est.aic() - (-2.0 * llf + 2.0 * k)).abs() < 1e-10);
    assert!((est.bic() - (-2.0 * llf + 800.0_f64.ln() * k)).abs() < 1e-10);
    for j in 0..6 {
        let se = est.cov_params().get(j, j).sqrt();
        assert_eq!(est.std_errors()[j], se);
        assert!((est.test_stats()[j] - est.params()[j] / se).abs() < 1e-14);
        assert!(est.conf_lower()[j] < est.params()[j] && est.params()[j] < est.conf_upper()[j]);
    }
}

/// `y`のコードをずらしても（0始まり・負のコード）推定値は同じで、名前・カテゴリだけが変わる。
#[test]
fn shifting_the_codes_changes_only_names_and_categories() {
    let base = fit(baseline_input(), SolverType::Newton, CovType::Hc0).unwrap();
    let input = baseline_input();
    let x: Vec<Vec<f64>> = (0..3)
        .map(|j| (0..800).map(|i| *input.x().get(i, j)).collect())
        .collect();
    for (shift, names) in [
        (-1.0, ["0|1", "1|2", "2|3"]),
        (-3.0, ["-2|-1", "-1|0", "0|1"]),
    ] {
        let y: Vec<f64> = (0..800).map(|i| *input.y().get(i, 0) + shift).collect();
        let est = fit(input_from(&y, x.clone()), SolverType::Newton, CovType::Hc0).unwrap();
        assert_eq!(est.cutpoint_names(), names);
        assert_eq!(est.categories()[0], 1 + shift as i64);
        assert_eq!(est.params(), base.params());
        assert_eq!(est.std_errors(), base.std_errors());
        assert_eq!(est.pred_table(), base.pred_table());
    }
}

/// 予測確率は各観測で和が1で、的中表の合計は観測数。
#[test]
fn predictions_sum_to_one_and_the_prediction_table_counts_every_row() {
    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let probabilities = est.predict();
    assert_eq!(probabilities.len(), 4);
    for i in 0..800 {
        let total: f64 = probabilities.iter().map(|column| column[i]).sum();
        assert!((total - 1.0).abs() < 1e-14, "row {i}");
    }
    let table = est.pred_table();
    assert_eq!((table.nrows(), table.ncols()), (4, 4));
    let total: f64 = (0..4)
        .flat_map(|a| (0..4).map(move |b| (a, b)))
        .map(|(a, b)| *table.get(a, b))
        .sum();
    assert_eq!(total, 800.0);
}

/// コードの絶対値が大きい`y`（`1e10`前後）も3カテゴリとして推定する（定数の`y`の判定はカテゴリの
/// 数で行い、相対閾値を使わない）。
#[test]
fn large_codes_are_treated_as_categories() {
    let input = three_category_input();
    let n = input.nobs();
    let y: Vec<f64> = (0..n).map(|i| *input.y().get(i, 0) + 1e10).collect();
    let x = vec![(0..n).map(|i| *input.x().get(i, 0)).collect()];
    let est = fit(input_from(&y, x), SolverType::Newton, CovType::Classical).unwrap();
    let base = fit(
        three_category_input(),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!(
        est.cutpoint_names(),
        ["10000000001|10000000002", "10000000002|10000000003"]
    );
    assert_eq!(est.params(), base.params());
}

/// 初期値は閾値だけのモデルの厳密解: `β = 0`で、閾値の勾配（`τ`の成分）が0になる。累積比率が`½`を
/// 超える閾値（`-Φ⁻¹(1-p)`の分岐）と、`½`以下の閾値の両方を含む（度数5・80・15・…）。
#[test]
fn initial_cutpoints_solve_the_cutpoint_only_model() {
    let counts = [5_usize, 80, 15, 3];
    let n: usize = counts.iter().sum();
    let params = super::super::initial_params(1, &counts, n);
    assert_eq!(params[0], 0.0);
    assert!(params[1..].windows(2).all(|w| w[0] < w[1]));
    assert!(params[1] < 0.0 && params[3] > 0.0, "{params:?}");
    let category: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(r, &c)| std::iter::repeat_n(r, c))
        .collect();
    let x = faer::Mat::from_fn(n, 1, |i, _| (i % 7) as f64 - 3.0);
    let problem = OrderedProblem::<NormalLink>::new(x, category, 3);
    let grad = problem.gradient(&params).unwrap();
    for g in &grad[1..] {
        assert!(g.abs() < 1e-12, "{grad:?}");
    }
}
