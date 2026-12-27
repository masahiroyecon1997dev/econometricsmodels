//! 入力検査の順とエラー。

use super::{fit, input_from, options};
use crate::nonlinear::common::{CovType, MleError, SolverType};
use crate::nonlinear::multinomial_logit::{MultinomialLogitEstimator, MultinomialLogitInput};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

fn err(input: MultinomialLogitInput, cov_type: CovType) -> MleError {
    fit(input, SolverType::Newton, cov_type).unwrap_err()
}

/// 0, 1, 2を繰り返す`y`。
fn outcome(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i % 3) as f64).collect()
}

/// `y`と線形独立な列。
fn spread(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 37 % 101) as f64) / 50.0 - 1.0)
        .collect()
}

fn clusters(labels: &[&str]) -> CovType {
    let labels: Vec<String> = labels.iter().map(|s| s.to_string()).collect();
    CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&labels)),
    }
}

#[test]
fn settings_are_reported_before_the_outcome() {
    let bad_y = || input_from(&[0.5, 1.0], &[], true, None);
    let mut settings = options(SolverType::Newton, CovType::Classical);
    settings.confidence_level = 1.5;
    settings.max_iter = 0;
    assert!(matches!(
        MultinomialLogitEstimator::fit(bad_y(), settings).unwrap_err(),
        MleError::Common(CommonError::InvalidConfidenceLevel { .. })
    ));
    let mut settings = options(SolverType::Newton, CovType::Classical);
    settings.tol = -1.0;
    assert!(matches!(
        MultinomialLogitEstimator::fit(bad_y(), settings).unwrap_err(),
        MleError::InvalidTol { .. }
    ));
}

#[test]
fn outcome_shape_errors_are_reported_before_the_sample_size() {
    // どれも`n <= k`を同時に満たすが、`y`の形を先に報告する。
    let columns = vec![vec![1.0, 2.0, 4.0], vec![0.0, 1.0, 0.0]];
    let check = |y: &[f64], base| err(input_from(y, &columns, true, base), CovType::Classical);
    assert!(matches!(
        check(&[0.0, 1.5, 2.0], None),
        MleError::OutcomeNotInteger { .. }
    ));
    assert!(matches!(
        check(&[0.0, 1.0, 1.0], None),
        MleError::OutcomeCategoryCountOutOfRange {
            n_categories: 2,
            ..
        }
    ));
    assert!(matches!(
        check(&[0.0, 1.0, 3.0], None),
        MleError::OutcomeCategoriesNotConsecutive { missing: 2, .. }
    ));
    assert!(matches!(
        check(&[0.0, 1.0, 2.0], Some(5)),
        MleError::BaseCategoryNotInOutcome {
            base_category: 5,
            ..
        }
    ));
    assert!(matches!(
        check(&[0.0, 1.0, 2.0], None),
        MleError::Common(CommonError::InsufficientObservations { n: 3, k: 3 })
    ));
}

#[test]
fn regressors_observations_and_clusters_are_checked_after_the_outcome() {
    // 係数が無い。
    let none = input_from(&outcome(6), &[], false, None);
    assert!(matches!(
        err(none, CovType::Classical),
        MleError::Common(CommonError::NoRegressors { .. })
    ));
    // 空の`y`。
    let empty = input_from(&[], &[], true, None);
    assert!(matches!(
        err(empty, CovType::Classical),
        MleError::Common(CommonError::InsufficientObservations { n: 0, k: 1 })
    ));
    // `k = 2`・`(J-1)k = 4`。`n = 4`は`hc1`・`opg`・`cluster`だけが拒否する。
    let y = [0.0, 1.0, 2.0, 0.0];
    let columns = vec![vec![1.0, 2.0, 4.0, 8.0]];
    for cov_type in [CovType::Hc1, CovType::Opg, clusters(&["a", "b", "c", "d"])] {
        assert!(matches!(
            err(input_from(&y, &columns, true, None), cov_type),
            MleError::Common(CommonError::InsufficientObservations { n: 4, k: 4 })
        ));
    }
    // クラスターは傾きの数`(J-1)(k-1) = 2`より多く要る。
    let input = || input_from(&outcome(9), &[spread(9)], true, None);
    assert!(matches!(
        err(input(), CovType::Cluster { groups: None }),
        MleError::Common(CommonError::MissingClusterColumn { .. })
    ));
    let two = ["a", "a", "a", "a", "b", "b", "b", "b", "b"];
    assert!(matches!(
        err(input(), clusters(&two)),
        MleError::Common(CommonError::InsufficientClustersForInference { .. })
    ));
}

#[test]
fn a_constant_outcome_and_a_singular_design_are_reported_in_order() {
    // 定数の`y`は切片の有無に関わらず弾き、ランク落ちより先に報告する。
    let constant = [3.0; 6];
    for intercept in [true, false] {
        let duplicated = vec![spread(6), spread(6)];
        assert!(matches!(
            err(
                input_from(&constant, &duplicated, intercept, None),
                CovType::Classical
            ),
            MleError::Common(CommonError::OutcomeConstant { .. })
        ));
    }
    // 同じ列が2本。
    let duplicated = vec![spread(30), spread(30)];
    assert_eq!(
        err(
            input_from(&outcome(30), &duplicated, true, None),
            CovType::Classical
        ),
        MleError::SingularDesignMatrix {
            columns: vec!["x1".to_string(), "x2".to_string()]
        }
    );
    // 切片ありの定数列。
    let constant_column = vec![vec![2.0; 30]];
    assert_eq!(
        err(
            input_from(&outcome(30), &constant_column, true, None),
            CovType::Classical
        ),
        MleError::SingularDesignMatrix {
            columns: vec!["const".to_string(), "x1".to_string()]
        }
    );
}
