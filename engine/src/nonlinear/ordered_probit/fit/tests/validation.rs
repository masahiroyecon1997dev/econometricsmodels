//! 入力検証とエラーの順序（設定値 → `y`の形 → 観測数・クラスター数 → 定数の`y` → 定数列 → 特異行列）。

use super::{fit, input_from, options};
use crate::nonlinear::common::{CovType, MleError, MleFitOptions, SolverType};
use crate::nonlinear::ordered_probit::{OrderedProbitEstimator, OrderedProbitInput};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

fn err(input: OrderedProbitInput) -> MleError {
    fit(input, SolverType::Newton, CovType::Classical).unwrap_err()
}

fn spread(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect()
}

fn names(values: &[&str]) -> Vec<String> {
    values.iter().map(|v| v.to_string()).collect()
}

#[test]
fn settings_are_reported_before_the_outcome() {
    let bad_y = || input_from(&[1.0, 2.5, 3.0, 1.0], vec![spread(4)]);
    let with = |options: MleFitOptions| OrderedProbitEstimator::fit(bad_y(), options).unwrap_err();
    let base = options(SolverType::Newton, CovType::Classical);
    assert_eq!(
        with(MleFitOptions {
            confidence_level: 1.5,
            ..base.clone()
        }),
        CommonError::InvalidConfidenceLevel {
            confidence_level: 1.5
        }
        .into()
    );
    assert_eq!(
        with(MleFitOptions {
            max_iter: 0,
            ..base.clone()
        }),
        MleError::InvalidMaxIter { max_iter: 0 }
    );
    assert_eq!(
        with(MleFitOptions { tol: 0.0, ..base }),
        MleError::InvalidTol { tol: 0.0 }
    );
}

#[test]
fn outcome_shape_errors_are_reported_in_order() {
    // 整数でない値（最初の行）。カテゴリ数・欠番より先。
    assert_eq!(
        err(input_from(&[1.0, 4.0, 2.5, 7.5], vec![spread(4)])),
        MleError::OutcomeNotInteger {
            column: "y".to_string(),
            row: 2,
            value: 2.5
        }
    );
    // 2カテゴリ（`{1, 3}`は欠番より先にカテゴリ数）・31カテゴリ。
    let count = |n_categories| MleError::OutcomeCategoryCountOutOfRange {
        column: "y".to_string(),
        n_categories,
        min_categories: 3,
        max_categories: 30,
    };
    assert_eq!(
        err(input_from(&[1.0, 3.0, 1.0, 3.0], vec![spread(4)])),
        count(2)
    );
    let many: Vec<f64> = (0..62).map(|i| (i % 31) as f64).collect();
    assert_eq!(err(input_from(&many, vec![spread(62)])), count(31));
    // 欠番。
    assert_eq!(
        err(input_from(&[1.0, 2.0, 4.0, 1.0, 2.0, 4.0], vec![spread(6)])),
        MleError::OutcomeCategoriesNotConsecutive {
            column: "y".to_string(),
            missing: 3,
            lowest: 1,
            highest: 4
        }
    );
    // 閾値の名前と`x`の列名の衝突（観測数の検査より先）。
    let input = OrderedProbitInput::from_columns(
        &[1.0, 2.0, 3.0],
        &[spread(3), spread(3)],
        names(&["a", "2|3"]),
        "y".to_string(),
    )
    .unwrap();
    assert_eq!(
        err(input),
        MleError::CutpointNameCollision {
            column: "2|3".to_string()
        }
    );
}

#[test]
fn regressors_observations_and_clusters_are_checked_after_the_outcome() {
    let y = [1.0, 2.0, 3.0];
    assert_eq!(
        err(input_from(&y, vec![])),
        CommonError::NoRegressors { n: 3 }.into()
    );
    // n=3 ≤ k + K - 1 = 3は、小標本補正が要る`hc1`だけが観測数不足として弾く。
    assert_eq!(
        fit(
            input_from(&y, vec![spread(3)]),
            SolverType::Newton,
            CovType::Hc1
        )
        .unwrap_err(),
        CommonError::InsufficientObservations { n: 3, k: 3 }.into()
    );
    // クラスター数2 ≤ 傾きの数2。定数の`y`より先に報告する。
    let labels: Vec<String> = (0..10).map(|i| (i % 2).to_string()).collect();
    let cluster = CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&labels)),
    };
    for y in [
        vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0],
        vec![2.0; 10],
    ] {
        assert_eq!(
            fit(
                input_from(
                    &y,
                    vec![spread(10), spread(10).iter().map(|v| v * v).collect()]
                ),
                SolverType::Newton,
                cluster.clone()
            )
            .unwrap_err(),
            CommonError::InsufficientClustersForInference { g: 2, q: 2 }.into()
        );
    }
}

/// 定数の`y` → 定数列（該当列を全て）→ 特異行列（暗黙の切片を除いて報告）の順。
#[test]
fn constant_outcome_constant_columns_and_singular_design_are_reported_in_order() {
    let y = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 2.0, 1.0];
    let d1 = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let d2: Vec<f64> = d1.iter().map(|v| 1.0 - v).collect();
    let constant = vec![5.0; 8];
    let tiny: Vec<f64> = (0..8)
        .map(|i| 0.3 + if i == 0 { 1e-17 } else { 0.0 })
        .collect();

    assert_eq!(
        err(input_from(&[3.0; 8], vec![spread(8), constant.clone()])),
        CommonError::OutcomeConstant {
            column: "y".to_string()
        }
        .into()
    );
    assert_eq!(
        err(input_from(
            &y,
            vec![spread(8), constant.clone(), tiny, d1.clone(), d2.clone()]
        )),
        MleError::RegressorConstantWithCutpoints {
            columns: names(&["x2", "x3"])
        }
    );
    assert_eq!(
        err(input_from(&y, vec![spread(8), d1, d2])),
        MleError::SingularDesignMatrix {
            columns: names(&["x2", "x3"])
        }
    );
}

#[test]
fn observations_at_or_below_the_parameter_count_are_not_rejected_by_count_alone() {
    // n=3=k+K-1。`x`と`y`の順序が単調でなければ分離せず、有限のMLEが存在する。
    let fitted = fit(
        input_from(&[1.0, 3.0, 2.0], vec![vec![1.0, 2.0, 3.0]]),
        SolverType::Newton,
        CovType::Classical,
    )
    .unwrap();
    assert_eq!(fitted.df_resid(), 0);
    // 単調（分離する）なら、観測数ではなく分離として報告する。
    assert_eq!(
        err(input_from(&[1.0, 2.0, 3.0], vec![vec![1.0, 2.0, 3.0]])),
        MleError::SeparationDetected
    );
    // n=3 <= k=3（`[1 | x]`が3×4で必ずランク落ち）は、設計の問題ではなく観測数不足として報告する。
    assert_eq!(
        err(input_from(
            &[1.0, 3.0, 2.0],
            vec![
                vec![1.0, 2.0, 3.0],
                vec![0.5, -1.0, 2.0],
                vec![2.0, 0.0, 1.0]
            ]
        )),
        CommonError::InsufficientObservations { n: 3, k: 3 }.into()
    );
    // n=3 < k+K-1=4（傾き2個）で`df_resid`が負になりうる入力は、有限のMLEが無く分離として報告する。
    assert_eq!(
        err(input_from(
            &[1.0, 3.0, 2.0],
            vec![vec![1.0, 2.0, 3.0], vec![0.5, -1.0, 2.0]]
        )),
        MleError::SeparationDetected
    );
}
