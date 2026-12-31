//! 入力検証・エラー返却・クラスター数の境界のテスト。

use super::assert_slices_close;
use crate::iv::common::IvError;
use crate::iv::common::IvEstimate;
use crate::iv::common::IvInput;
use crate::iv::two_sls::TwoSlsEstimator;
use crate::iv::two_sls::cov::covariance_stage;
use crate::iv::two_sls::test_support::*;
use crate::linear::common::row_time_order;
use crate::linear::ols::CovType;
use crate::linear::ols::OlsEstimator;
use crate::linear::ols::OlsInput;
use crate::shared::error::ClusterSetting;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;
use faer::Mat;

#[test]
fn fit_returns_invalid_hac_bandwidth_error_when_out_of_range() {
    let result = TwoSlsEstimator::fit(
        x_endog_empty_input(),
        CovType::Hac {
            kernel: HacKernel::Bartlett,
            bandwidth: Some(-1.0),
            time_order: row_time_order(5),
        },
        0.95,
    );
    assert_eq!(
        result.unwrap_err(),
        IvError::Common(CommonError::InvalidHacBandwidth {
            bandwidth: -1.0,
            n: 5
        })
    );
}

#[test]
fn fit_returns_missing_cluster_column_error_when_groups_not_provided() {
    let result = TwoSlsEstimator::fit(
        x_endog_empty_input(),
        CovType::Cluster { groups: None },
        0.95,
    );
    assert_eq!(
        result.unwrap_err(),
        IvError::Common(CommonError::MissingClusterColumn {
            setting: ClusterSetting::CovType,
        })
    );
}

#[test]
fn fit_returns_insufficient_clusters_error_when_only_one_group() {
    let groups = vec!["a".to_string(); 5];
    let result = TwoSlsEstimator::fit(
        x_endog_empty_input(),
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&groups)),
        },
        0.95,
    );
    assert_eq!(
        result.unwrap_err(),
        IvError::Common(CommonError::InsufficientClusters {
            setting: ClusterSetting::CovType,
            g: 1
        })
    );
}

/// `cov_type=Cluster`でクラスター数`g`が傾き係数の数`q`以下だと、クラスター寄与
/// スコアの総和がゼロ（正規方程式`X'e = 0`）で`rank(Ŝ) ≤ g - 1`のため全体Wald/F
/// 検定の`q×q`部分行列が構造的に特異になる。`g`・`q`は入力だけから判定できるため
/// `fit()`冒頭のバリデーションが`CommonError::InsufficientClustersForInference`で
/// 弾く（OLSと同型）。`cluster_test_input_and_groups`の設計行列は
/// `[const, x1, endog1]`（`k=3`・`k_constant=1`・`q=2`）なので、`g=2`（`g == q`）と
/// 組み合わせる。
#[test]
fn fit_returns_validation_error_when_cluster_count_at_most_slopes() {
    let (input, _) = cluster_test_input_and_groups();
    let groups = vec![
        "a".to_string(),
        "a".to_string(),
        "a".to_string(),
        "a".to_string(),
        "b".to_string(),
        "b".to_string(),
        "b".to_string(),
        "b".to_string(),
    ];
    let result = TwoSlsEstimator::fit(
        input,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&groups)),
        },
        0.95,
    );
    assert_eq!(
        result.unwrap_err(),
        IvError::Common(CommonError::InsufficientClustersForInference { g: 2, q: 2 })
    );
}

/// 構造方程式は`G > q_struct`だが第一段階では`G == q_first`（`nontrivial_x_exog_input`は
/// `[const, x1, endog1]`で`q_struct=2`、第一段階は`x1`・`z1`・`z2`で`q_first=3`、`g=3`）の
/// とき、第一段階の全体F検定が定義できなくても`fit()`全体は成功する。第一段階の
/// `f_statistic()`は`None`、構造方程式の結果（Wald検定を含む）は計算され、弱操作変数診断は
/// `cov_type`に依存しないため古典的な`cov_type`と同じ値になる。
#[test]
fn fit_succeeds_when_cluster_count_is_between_structural_and_first_stage_slopes() {
    let n = nontrivial_x_exog_input().nobs();
    let groups: Vec<String> = (0..n).map(|i| format!("g{}", i % 3)).collect();
    let cluster_cov = || CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&groups)),
    };
    let estimator = TwoSlsEstimator::fit(nontrivial_x_exog_input(), cluster_cov(), 0.95).unwrap();

    let first_stages = first_stage_estimators(&nontrivial_x_exog_input(), &cluster_cov(), 0.95);
    let (_, first_stage) = &first_stages[0];
    assert_eq!(first_stage.f_statistic(), None);
    assert_eq!(first_stage.f_df(), None);
    assert!(estimator.wald_statistic().unwrap().is_finite());

    let classical =
        TwoSlsEstimator::fit(nontrivial_x_exog_input(), CovType::Classical, 0.95).unwrap();
    // クラスター数は`cov_type=Cluster`のときだけ出る（推論の自由度は`G-1`）。
    assert_eq!(estimator.n_clusters(), Some(3));
    assert_eq!(classical.n_clusters(), None);
    assert_eq!(
        estimator.weak_instrument_f_statistics(),
        classical.weak_instrument_f_statistics()
    );
}

/// `G=2`クラスター・`x_exog=[]`・丁度識別（`instruments`1本）の境界。第一段階が焼き込み済みの定数項列まで
/// 「傾き係数」に数えると、全体Wald F検定の`q`が2になって`rank(Ŝ)≤G-1=1`の構造的特異性で失敗する
/// （`without_baked_in_intercept`、`common/input.rs`。`docs/spec/iv-spec.md`3.7節）。
#[test]
fn fit_succeeds_with_cluster_g2_boundary_when_x_exog_is_empty() {
    let y = vec![5.0, 3.0, 8.0, 6.0, 11.0, 10.0, 15.0, 13.0];
    let x_endog = vec![2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0];
    let z1 = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
    let groups = vec![
        "a".to_string(),
        "a".to_string(),
        "a".to_string(),
        "a".to_string(),
        "b".to_string(),
        "b".to_string(),
        "b".to_string(),
        "b".to_string(),
    ];
    let input = IvInput::from_columns(
        &y,
        &[],
        vec![],
        std::slice::from_ref(&x_endog),
        vec!["endog1".to_string()],
        std::slice::from_ref(&z1),
        vec!["z1".to_string()],
        true,
        "y".to_string(),
    )
    .unwrap();
    let cov_type = CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&groups)),
    };
    let first_stages = first_stage_estimators(&input, &cov_type, 0.95);
    let _estimator = TwoSlsEstimator::fit(input, cov_type, 0.95).unwrap();

    // 第一段階（`endog1 ~ const + z1`）が、素の`OlsEstimator::fit`（同じG=2クラスター、
    // `has_intercept=true`）と一致すること（第一段階が定数項を切片として扱うこと）を確認する。
    let (_, first_stage_estimator) = &first_stages[0];
    let ols_input = OlsInput::from_columns(
        &x_endog,
        &[z1],
        vec!["z1".to_string()],
        true,
        "endog1".to_string(),
    )
    .unwrap();
    let expected = OlsEstimator::fit(
        ols_input,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&groups)),
        },
        0.95,
    )
    .unwrap();

    assert_slices_close(
        &(0..2)
            .map(|j| *first_stage_estimator.params().get(j, 0))
            .collect::<Vec<_>>(),
        &(0..2)
            .map(|j| *expected.params().get(j, 0))
            .collect::<Vec<_>>(),
    );
    assert_slices_close(
        &(0..2)
            .map(|j| *first_stage_estimator.std_errors().get(j, 0))
            .collect::<Vec<_>>(),
        &(0..2)
            .map(|j| *expected.std_errors().get(j, 0))
            .collect::<Vec<_>>(),
    );

    // 定数項を傾き係数として扱うと、`first_stage()`の`r_squared`・`wald_statistic`も非中心化TSS・
    // 過大な`q`で静かに誤る。素の`OlsEstimator::fit`との一致で確かめる。
    assert!((first_stage_estimator.r_squared() - expected.r_squared()).abs() < 1e-10);
    assert!(
        (first_stage_estimator.f_statistic().unwrap() - expected.f_statistic().unwrap()).abs()
            < 1e-8
    );
}

/// 第二段階の設計行列`X̂`にレバレッジが1の行（1行だけ非ゼロの列）があると、構造式の共分散
/// （HC2・HC3）は`UnitLeverage`で止まる。`fit`越しだと第一段階が先に同じ理由で止まるので、
/// 構造式の呼び出し箇所を直接固定する。
#[test]
fn covariance_stage_rejects_hc2_and_hc3_when_the_second_stage_has_a_unit_leverage_row() {
    let x_hat = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { f64::from(i == 2) });
    let residuals = Mat::from_fn(6, 1, |i, _| [0.3, -0.2, 0.0, -0.4, 0.25, 0.05][i]);
    let xtx_inv = crate::shared::covariance::xtx_inverse(&x_hat).unwrap();
    for cov_type in [CovType::Hc2, CovType::Hc3] {
        let result = covariance_stage(&cov_type, &x_hat, &residuals, &xtx_inv, 0.4, 4);
        assert_eq!(
            result.err(),
            Some(IvError::Common(CommonError::UnitLeverage {
                n_affected: 1,
                first_row: 2
            }))
        );
    }
    for cov_type in [CovType::Classical, CovType::Hc0, CovType::Hc1] {
        assert!(covariance_stage(&cov_type, &x_hat, &residuals, &xtx_inv, 0.4, 4).is_ok());
    }
}
