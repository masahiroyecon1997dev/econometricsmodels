//! 入力検証・エラー返却・検証順序。

use faer::Mat;

use super::*;
use crate::nonlinear::common::MleError;
use crate::nonlinear::common::linear_predictor;
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::HeckmanInput;
use crate::shared::error::ErrorInfo;
use crate::shared::error_catalog::{ErrorCode, Stage};
use crate::shared::group_codes::GroupCodes;
use statrs::distribution::{Continuous, Normal};

fn data() -> Data {
    generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true)
}

/// `fit`のエラーの`code`と`stage`。`params`がカタログの定義に合うことも確かめる。
fn fit_error(input: HeckmanInput) -> (ErrorCode, Option<Stage>, MleError) {
    let err = HeckmanEstimator::fit(input, options()).unwrap_err();
    let report = err.report();
    report.validate().unwrap();
    (report.code(), report.stage().cloned(), err)
}

fn columns_of(err: &MleError) -> Vec<String> {
    match err {
        MleError::InStage { source, .. } => columns_of(source),
        MleError::SingularDesignMatrix { columns } => columns.clone(),
        other => panic!("not a collinearity error: {other:?}"),
    }
}

#[test]
fn x_select_without_an_excluded_column_is_rejected() {
    let d = data();
    for x_select in [
        vec![("x1", d.x1.as_slice())],
        vec![("x2", &d.x2), ("x1", &d.x1)],
    ] {
        let (code, stage, _) = fit_error(input_from(
            d.y.clone(),
            &[("x1", &d.x1), ("x2", &d.x2)],
            d.s.clone(),
            &x_select,
            true,
        ));
        assert_eq!(code, ErrorCode::ExclusionRestrictionMissing);
        assert_eq!(stage, None);
    }
}

#[test]
fn selected_other_than_zero_or_one_is_rejected() {
    let d = data();
    let mut bad = input(&d, true);
    bad.selected[3] = 2.0;
    let (code, _, err) = fit_error(bad);
    assert_eq!(code, ErrorCode::OutcomeNotBinary);
    assert_eq!(
        err,
        MleError::InvalidSelectionIndicator {
            column: "s".to_string(),
            row: 3,
            value: 2.0
        }
    );
    assert!(err.to_string().contains("(given as selected)"), "{err}");
}

#[test]
fn constant_selected_is_rejected() {
    let d = data();
    for value in [0.0, 1.0] {
        let mut bad = input(&d, true);
        bad.selected.iter_mut().for_each(|s| *s = value);
        let (code, _, _) = fit_error(bad);
        assert_eq!(code, ErrorCode::SelectionIndicatorConstant);
    }
}

#[test]
fn outcome_equation_needs_more_selected_rows_than_its_columns() {
    // `[const, λ, x1, x2]`の4列。
    let d = data();
    let with_selected = |n_selected: usize| {
        let mut kept = 0;
        let mut input = input(&d, true);
        for s in &mut input.selected {
            if *s == 1.0 {
                kept += 1;
                if kept > n_selected {
                    *s = 0.0;
                }
            }
        }
        input
    };
    let (code, stage, err) = fit_error(with_selected(4));
    assert_eq!(code, ErrorCode::InsufficientObservations);
    assert_eq!(stage, Some(Stage::OutcomeEquation));
    assert_eq!(
        err.to_string(),
        "In the outcome equation: Not enough observations: 4 observation(s) for 4 parameter(s); \
         at least 5 are needed."
    );
    // 5行あれば、この検査は通る。
    let result = HeckmanEstimator::fit(with_selected(5), options());
    assert!(result.is_ok(), "{result:?}");
}

/// 選択式のProbitは全行数が`z`の列数より多いことを要る。アウトカム式の検査を通っても起こる。
#[test]
fn selection_equation_needs_more_rows_than_its_columns() {
    let n = 6;
    let columns: Vec<Vec<f64>> = (0..6)
        .map(|j| (0..n).map(|i| ((i * (j + 2) + j * j) % 7) as f64).collect())
        .collect();
    let names = ["z1", "z2", "z3", "z4", "z5", "z6"];
    let x_select: Vec<(&str, &[f64])> = names
        .iter()
        .zip(&columns)
        .map(|(&name, column)| (name, column.as_slice()))
        .collect();
    let y = (0..n)
        .map(|i| (i < 4).then_some(i as f64 * i as f64))
        .collect();
    let s = (0..n).map(|i| f64::from(u8::from(i < 4))).collect();
    let x1: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let (code, stage, _) = fit_error(input_from(y, &[("x1", &x1)], s, &x_select, true));
    assert_eq!(code, ErrorCode::InsufficientObservations);
    assert_eq!(stage, Some(Stage::SelectionEquation));
}

#[test]
fn nearly_collinear_selection_regressors_are_near_singular() {
    let d = data();
    let nearly: Vec<f64> = d.z1.iter().zip(&d.x2).map(|(z, x)| z + 3e-8 * x).collect();
    let (code, stage, _) = fit_error(input_from(
        d.y.clone(),
        &[("x1", &d.x1), ("x2", &d.x2)],
        d.s.clone(),
        &[("z1", &d.z1), ("near", &nearly)],
        true,
    ));
    assert_eq!(code, ErrorCode::MatrixNearSingular);
    assert_eq!(stage, Some(Stage::SelectionEquation));
}

#[test]
fn constant_outcome_on_selected_rows_is_rejected_only_with_an_intercept() {
    let d = data();
    let constant: Vec<Option<f64>> = d.y.iter().map(|v| v.map(|_| 2.5)).collect();
    let x: [(&str, &[f64]); 2] = [("x1", &d.x1), ("x2", &d.x2)];
    let x_select: [(&str, &[f64]); 2] = [("x1", &d.x1), ("z1", &d.z1)];
    let (code, stage, _) = fit_error(input_from(
        constant.clone(),
        &x,
        d.s.clone(),
        &x_select,
        true,
    ));
    assert_eq!(
        (code, stage),
        (ErrorCode::OutcomeConstant, Some(Stage::OutcomeEquation))
    );
    let without = HeckmanEstimator::fit(
        input_from(constant, &x, d.s.clone(), &x_select, false),
        options(),
    );
    assert!(without.is_ok(), "{without:?}");
}

#[test]
fn collinear_selection_regressors_name_the_selection_equation() {
    let d = data();
    let twice: Vec<f64> = d.z1.iter().map(|v| 2.0 * v).collect();
    let (code, stage, err) = fit_error(input_from(
        d.y.clone(),
        &[("x1", &d.x1), ("x2", &d.x2)],
        d.s.clone(),
        &[("z1", &d.z1), ("z2", &twice)],
        true,
    ));
    assert_eq!(code, ErrorCode::DesignMatrixSingular);
    assert_eq!(stage, Some(Stage::SelectionEquation));
    assert_eq!(columns_of(&err), ["z1", "z2"]);
}

#[test]
fn collinear_outcome_regressors_name_the_outcome_equation() {
    let d = data();
    let twice: Vec<f64> = d.x2.iter().map(|v| 2.0 * v).collect();
    let (code, stage, err) = fit_error(input_from(
        d.y.clone(),
        &[("x2", &d.x2), ("x3", &twice)],
        d.s.clone(),
        &[("x1", &d.x1), ("z1", &d.z1)],
        true,
    ));
    assert_eq!(code, ErrorCode::DesignMatrixSingular);
    assert_eq!(stage, Some(Stage::OutcomeEquation));
    assert_eq!(columns_of(&err), ["x2", "x3"]);

    // 切片なしでも、`λ`を挟んだ列名の対応はずれない。
    let (_, _, err) = fit_error(input_from(
        d.y.clone(),
        &[("x2", &d.x2), ("x3", &twice)],
        d.s.clone(),
        &[("x1", &d.x1), ("z1", &d.z1)],
        false,
    ));
    assert_eq!(columns_of(&err), ["x2", "x3"]);
}

/// 全行の逆ミルズ比（`x_select`が`[x1, z1]`のモデルの`γ̂`から作る）。
fn inverse_mills(d: &Data) -> Vec<f64> {
    let est = HeckmanEstimator::fit(input(d, true), options()).unwrap();
    let selection = est.fitted().selection();
    let z: &Mat<f64> = selection.input().x();
    let normal = Normal::standard();
    (0..z.nrows())
        .map(|i| {
            let eta = linear_predictor(z, i, selection.params());
            normal.pdf(eta) / crate::shared::normal::normal_cdf(eta)
        })
        .collect()
}

#[test]
fn a_regressor_equal_to_the_inverse_mills_ratio_is_reported_as_collinear() {
    let d = data();
    let lambda = inverse_mills(&d);
    let (code, stage, err) = fit_error(input_from(
        d.y.clone(),
        &[("x1", &d.x1), ("copy", &lambda)],
        d.s.clone(),
        &[("x1", &d.x1), ("z1", &d.z1)],
        true,
    ));
    assert_eq!(code, ErrorCode::DesignMatrixSingular);
    assert_eq!(stage, Some(Stage::OutcomeEquation));
    assert!(
        columns_of(&err).contains(&"inverse_mills_ratio".to_string()),
        "{err}"
    );
}

#[test]
fn a_regressor_nearly_equal_to_the_inverse_mills_ratio_is_near_singular() {
    let d = data();
    let nearly: Vec<f64> = inverse_mills(&d)
        .iter()
        .zip(&d.x2)
        .map(|(l, x)| l + 1e-9 * x)
        .collect();
    let (code, stage, _) = fit_error(input_from(
        d.y.clone(),
        &[("x1", &d.x1), ("near", &nearly)],
        d.s.clone(),
        &[("x1", &d.x1), ("z1", &d.z1)],
        true,
    ));
    assert_eq!(code, ErrorCode::MatrixNearSingular);
    assert_eq!(stage, Some(Stage::OutcomeEquation));
}

#[test]
fn an_exact_outcome_equation_is_a_perfect_fit() {
    let d = data();
    let exact: Vec<Option<f64>> =
        d.y.iter()
            .zip(&d.x1)
            .map(|(v, x)| v.map(|_| 1.0 + 0.7 * x))
            .collect();
    let (code, stage, _) = fit_error(input_from(
        exact,
        &[("x1", &d.x1), ("x2", &d.x2)],
        d.s.clone(),
        &[("x1", &d.x1), ("z1", &d.z1)],
        true,
    ));
    assert_eq!(code, ErrorCode::PerfectFit);
    assert_eq!(stage, Some(Stage::OutcomeEquation));
}

#[test]
fn a_missing_value_on_a_selected_row_is_an_internal_error() {
    let d = data();
    let row = d.s.iter().position(|&s| s == 1.0).unwrap();
    let mut without_y = input(&d, true);
    without_y.y[row] = None;
    let mut without_x = input(&d, true);
    without_x.x_columns[1][row] = None;
    for bad in [without_y, without_x] {
        let (code, _, _) = fit_error(bad);
        assert_eq!(code, ErrorCode::InternalError);
    }
}

/// 設定値 → 除外制約 → `selected`の値 → 観測数の順に報告する。
#[test]
fn checks_are_reported_in_a_fixed_order() {
    let d = data();
    let no_exclusion = || {
        let mut input = input_from(
            d.y.clone(),
            &[("x1", &d.x1)],
            d.s.clone(),
            &[("x1", &d.x1)],
            true,
        );
        input.selected[0] = 2.0;
        input
    };
    let mut bad_options = options();
    bad_options.confidence_level = 1.0;
    let err = HeckmanEstimator::fit(no_exclusion(), bad_options).unwrap_err();
    assert_eq!(err.report().code(), ErrorCode::ConfidenceLevelOutOfRange);

    let (code, _, _) = fit_error(no_exclusion());
    assert_eq!(code, ErrorCode::ExclusionRestrictionMissing);
}

#[test]
fn out_of_range_options_are_not_wrapped_in_a_stage() {
    let d = data();
    for (max_iter, tol, expected) in [
        (0, 1e-6, ErrorCode::MaxIterOutOfRange),
        (10, -1.0, ErrorCode::ToleranceNotPositiveFinite),
    ] {
        let mut bad = options();
        bad.max_iter = max_iter;
        bad.tol = tol;
        let err = HeckmanEstimator::fit(input(&d, true), bad).unwrap_err();
        assert_eq!(err.report().code(), expected);
        assert_eq!(err.report().stage(), None);
    }
}

/// `cov_type=Cluster`で`g`クラスター（行番号を`g`で割った余り。長さは`rows`）を指定した`fit`のエラー。
fn cluster_error(rows: usize, g: usize) -> (ErrorCode, Option<Stage>) {
    let labels: Vec<String> = (0..rows).map(|i| (i % g).to_string()).collect();
    let mut fit_options = options();
    fit_options.cov_type = HeckmanCovType::Cluster {
        groups: Some(GroupCodes::from_labels(&labels)),
    };
    let report = HeckmanEstimator::fit(input(&data(), true), fit_options)
        .unwrap_err()
        .report();
    report.validate().unwrap();
    (report.code(), report.stage().cloned())
}

#[test]
fn cluster_requires_groups_matching_the_rows() {
    let mut fit_options = options();
    fit_options.cov_type = HeckmanCovType::Cluster { groups: None };
    let err = HeckmanEstimator::fit(input(&data(), true), fit_options).unwrap_err();
    assert_eq!(err.report().code(), ErrorCode::ClusterRequired);

    assert_eq!(
        cluster_error(ORDINARY.n - 1, 15),
        (ErrorCode::InternalError, None)
    );
}

/// クラスター数は、2以上かつアウトカム式の傾きの数（2）より多いことを要る。選択式の傾きの数は
/// 条件に含めない。
#[test]
fn cluster_count_must_exceed_the_outcome_slopes() {
    assert_eq!(
        cluster_error(ORDINARY.n, 1),
        (ErrorCode::ClusterCountTooSmall, None)
    );
    assert_eq!(
        cluster_error(ORDINARY.n, 2),
        (ErrorCode::ClusterCountNotAboveSlopes, None)
    );
    let labels: Vec<String> = (0..ORDINARY.n).map(|i| (i % 3).to_string()).collect();
    let mut fit_options = options();
    fit_options.cov_type = HeckmanCovType::Cluster {
        groups: Some(GroupCodes::from_labels(&labels)),
    };
    // 選択式の傾きは3個だが、3クラスターで通る。
    let d = data();
    let result = HeckmanEstimator::fit(
        input_with(&d, &["x1", "x2"], &["x1", "x2", "z1"], true),
        fit_options,
    );
    assert!(result.is_ok(), "{result:?}");
}

/// `hc1`・`cluster`は、全行数が全パラメータ数より多いことを要る。`classical`・`hc0`は要らない。
#[test]
fn small_sample_factors_need_more_rows_than_all_parameters() {
    // 8行・うち6行を選択。`[X, λ]`は4列、`Z`は5列で、全9パラメータ。
    let n = 8;
    let column = |step: usize| -> Vec<f64> {
        (0..n)
            .map(|i| ((i * step + step * step) % 11) as f64)
            .collect()
    };
    let columns: Vec<Vec<f64>> = [2, 3, 5, 7].iter().map(|&step| column(step)).collect();
    let y = (0..n)
        .map(|i| (i < 6).then_some((i * i) as f64 + 1.0))
        .collect::<Vec<_>>();
    let s: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i < 6))).collect();
    let build = || {
        input_from(
            y.clone(),
            &[("x1", &columns[0]), ("x2", &columns[1])],
            s.clone(),
            &[
                ("x1", &columns[0]),
                ("x2", &columns[1]),
                ("z1", &columns[2]),
                ("z2", &columns[3]),
            ],
            true,
        )
    };
    let labels: Vec<String> = (0..n).map(|i| (i % 4).to_string()).collect();
    for cov_type in [
        HeckmanCovType::Hc1,
        HeckmanCovType::Cluster {
            groups: Some(GroupCodes::from_labels(&labels)),
        },
    ] {
        let mut fit_options = options();
        fit_options.cov_type = cov_type;
        let err = HeckmanEstimator::fit(build(), fit_options).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Not enough observations: 8 observation(s) for 9 parameter(s); at least 10 are needed."
        );
    }
    for cov_type in [HeckmanCovType::Classical, HeckmanCovType::Hc0] {
        let mut fit_options = options();
        fit_options.cov_type = cov_type;
        // この観測数の検査では弾かない（他の理由で失敗するのはよい）。
        if let Err(err) = HeckmanEstimator::fit(build(), fit_options) {
            assert_ne!(
                err.report().code(),
                ErrorCode::InsufficientObservations,
                "{err}"
            );
        }
    }
}
