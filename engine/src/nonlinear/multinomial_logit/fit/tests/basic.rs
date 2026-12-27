//! 基本挙動・getter・基準カテゴリと切片の扱い。

use super::{assert_close, baseline_columns, baseline_input, fit, input_from};
use crate::nonlinear::common::{CovType, SolverType};
use crate::shared::normal::StandardNormal;
use statrs::distribution::ContinuousCDF;

#[test]
fn getters_are_consistent_with_each_other() {
    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    assert_eq!(est.categories(), [1, 2, 3, 4]);
    assert_eq!(est.base_category(), 1);
    assert_eq!(est.input().param_names(), ["const", "x1", "x2"]);
    assert!(est.converged());
    assert!(est.n_iter() >= 1 && est.n_iter() <= 10);
    assert_eq!(est.params().len(), 9);
    assert_eq!((est.cov_params().nrows(), est.cov_params().ncols()), (9, 9));
    for j in 0..9 {
        let se = est.std_errors()[j];
        assert!((se - est.cov_params().get(j, j).sqrt()).abs() < 1e-15);
        let z = est.params()[j] / se;
        assert!((est.test_stats()[j] - z).abs() < 1e-12);
        let p = 2.0 * StandardNormal.sf(z.abs());
        assert!((est.p_values()[j] - p).abs() < 1e-12);
        let half = 1.959_963_984_540_054 * se;
        assert!((est.conf_lower()[j] - (est.params()[j] - half)).abs() < 1e-10);
        assert!((est.conf_upper()[j] - (est.params()[j] + half)).abs() < 1e-10);
    }
}

#[test]
fn fit_pins_faer_global_parallelism_to_seq() {
    faer::set_global_parallelism(faer::Par::rayon(0));
    fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    assert_eq!(faer::get_global_parallelism(), faer::Par::Seq);
}

/// 基準カテゴリを変えると、係数は新しい基準の係数を引いたものになり、対数尤度は変わらない。
#[test]
fn changing_the_base_category_reparameterizes_the_same_model() {
    let (y, x) = baseline_columns();
    let default = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let changed = fit(
        input_from(&y, &x, true, Some(3)),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!(changed.base_category(), 3);
    assert_eq!(changed.categories(), [1, 2, 3, 4]);
    assert!((changed.log_likelihood() - default.log_likelihood()).abs() < 1e-9);

    // 既定（基準1）の係数はカテゴリ2, 3, 4の順。基準3の係数はカテゴリ1, 2, 4の順。
    let b = default.params();
    let expected: Vec<f64> = (0..3)
        .map(|c| -b[3 + c])
        .chain((0..3).map(|c| b[c] - b[3 + c]))
        .chain((0..3).map(|c| b[6 + c] - b[3 + c]))
        .collect();
    assert_close(changed.params(), &expected, 1e-7, "params");
    // カテゴリ1（基準3）の分散は、カテゴリ3（基準1）の分散と同じ。
    assert_close(
        &changed.std_errors()[..3],
        &default.std_errors()[3..6],
        1e-7,
        "std_errors",
    );
}

/// コードの開始値を変えても、推定値は変わらない。
#[test]
fn the_first_code_can_be_any_integer() {
    let (y, x) = baseline_columns();
    let shifted: Vec<f64> = y.iter().map(|v| v - 3.0).collect();
    let default = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let est = fit(
        input_from(&shifted, &x, true, None),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!(est.categories(), [-2, -1, 0, 1]);
    assert_eq!(est.base_category(), -2);
    assert_eq!(est.params(), default.params());
}

/// 切片だけのモデルの推定値は、基準との度数の比の対数。
#[test]
fn intercept_only_model_matches_the_category_shares() {
    // 度数は 0: 3件、1: 5件、2: 2件。
    let y = [0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 0.0, 2.0, 1.0];
    let est = fit(
        input_from(&y, &[], true, None),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_close(
        est.params(),
        &[(5.0_f64 / 3.0).ln(), (2.0_f64 / 3.0).ln()],
        1e-12,
        "params",
    );
    // Var(ln(n_j/n_0)) = 1/n_j + 1/n_0。
    assert_close(
        est.std_errors(),
        &[
            (1.0_f64 / 5.0 + 1.0 / 3.0).sqrt(),
            (1.0_f64 / 2.0 + 1.0 / 3.0).sqrt(),
        ],
        1e-10,
        "std_errors",
    );
    let llf = 3.0 * 0.3_f64.ln() + 5.0 * 0.5_f64.ln() + 2.0 * 0.2_f64.ln();
    assert!((est.log_likelihood() - llf).abs() < 1e-12);
    // 帰無モデルそのものなので、LR統計量と疑似決定係数は0で、検定の自由度は無い。
    assert!((est.log_likelihood_null() - llf).abs() < 1e-12);
    assert!(est.lr_statistic().abs() < 1e-10);
    assert!(est.pseudo_r_squared().abs() < 1e-12);
    assert!(est.lr_p_value().is_nan());
    assert_eq!((est.df_model(), est.lr_df(), est.df_resid()), (0, None, 8));
    // 予測確率は各カテゴリの比率。
    for (column, share) in est.predict().iter().zip([0.3, 0.5, 0.2]) {
        assert_close(column, &[share; 10], 1e-12, "predict");
    }
}

/// 基準カテゴリを変えても、予測確率と的中表は同じ（列の順はコードの昇順のまま）。
#[test]
fn probabilities_do_not_depend_on_the_base_category() {
    let (y, x) = baseline_columns();
    let default = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    for base in [2, 4] {
        let changed = fit(
            input_from(&y, &x, true, Some(base)),
            SolverType::Newton,
            CovType::Classical,
        )
        .unwrap();
        for (a, b) in changed.predict().iter().zip(default.predict()) {
            assert_close(a, &b, 1e-7, "predict");
        }
        assert_eq!(changed.pred_table(), default.pred_table());
    }
}

/// 切片なしで説明変数が1個なら、傾きの数の式`(J-1)(k-1)`が0になり、LR検定は定義しない。
#[test]
fn a_single_regressor_without_an_intercept_has_no_likelihood_ratio_degrees_of_freedom() {
    let (y, x) = baseline_columns();
    let est = fit(
        input_from(&y, &x[..1], false, None),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!((est.df_model(), est.lr_df()), (0, None));
    assert!(est.lr_p_value().is_nan());
    assert!(est.lr_statistic().is_finite());
}

#[test]
fn a_model_without_an_intercept_has_one_slope_per_category() {
    let (y, x) = baseline_columns();
    let est = fit(
        input_from(&y, &x, false, None),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!(est.params().len(), 6);
    assert_eq!(est.input().param_names(), ["x1", "x2"]);
    assert!(est.converged());
}
