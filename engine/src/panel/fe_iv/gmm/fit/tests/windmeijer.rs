//! Windmeijer補正（`FeGmmEstimator::fit_with_windmeijer`）。補正の代数は`shared::gmm_windmeijer`のテストが
//! 有限差分で見るので、ここは固定効果つきの配線（within変換後の行列で呼ぶ・小標本補正・適用できる組み合わせ）を
//! 確かめる。外部の参照実装（`plm::pgmm`）との照合はpytest側。

use faer::Mat;

use super::{
    all_rows, entity_cluster_weight, entity_labels, fit_with, input_spec, model, two_step,
    unbalanced_rows,
};
use crate::iv::common::{IvEstimate, IvInput};
use crate::iv::gmm::{GmmEstimator, GmmType, WeightType};
use crate::linear::ols::CovType;
use crate::panel::common::{PanelError, cluster_on_entity};
use crate::panel::fe::{FeCovType, FeEffects};
use crate::panel::fe_iv::common::FeIvInput;
use crate::panel::fe_iv::gmm::{FeGmmEstimator, FeGmmType, FeWeightType};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

fn corrected(
    input: FeIvInput,
    effects: FeEffects,
    weight: FeWeightType,
    cov_type: FeCovType,
) -> FeGmmEstimator {
    let cov_type = cluster_on_entity(cov_type, &input.index().effect_codes()[0]);
    FeGmmEstimator::fit_with_windmeijer(input, effects, two_step(weight), true, cov_type, 0.95)
        .unwrap()
}

/// 補正が定義される重みと`cov_type`の組（クラスターの`groups`は`cluster_on_entity`が埋める）。
fn applicable() -> [(FeWeightType, FeCovType); 2] {
    [
        (FeWeightType::Robust, FeCovType::Hc1),
        (entity_cluster_weight(), FeCovType::Cluster { groups: None }),
    ]
}

fn assert_close(actual: &Mat<f64>, expected: &Mat<f64>, rtol: f64, context: &str) {
    assert_eq!(actual.nrows(), expected.nrows(), "{context}");
    for i in 0..expected.nrows() {
        for j in 0..expected.ncols() {
            let (a, e) = (*actual.get(i, j), *expected.get(i, j));
            assert!(
                (a - e).abs() <= rtol * e.abs().max(1e-8),
                "{context} ({i},{j}): {a} vs {e}"
            );
        }
    }
}

/// 丸識別では`D = 0`で、補正済みの分散が補正なしと一致する（小標本補正が同じであることのガード）。
#[test]
fn equals_the_uncorrected_covariance_when_just_identified() {
    within_timeout(NUMERIC_TEST_LIMIT, "windmeijer_just_identified", || {
        for (weight, cov_type) in applicable() {
            let (input, effects) = model("just_identified");
            let plain =
                fit_with(input, effects, two_step(weight.clone()), cov_type.clone()).unwrap();
            let (input, effects) = model("just_identified");
            let fit = corrected(input, effects, weight.clone(), cov_type);
            assert!(fit.windmeijer() && !plain.windmeijer());
            assert_close(
                fit.cov_params(),
                plain.cov_params(),
                1e-9,
                &format!("{weight:?}"),
            );
        }
    });
}

/// 過剰識別では標準誤差だけが変わり、点推定・Hansen J・診断は補正なしと同じ。
#[test]
fn changes_only_the_inference_when_overidentified() {
    within_timeout(NUMERIC_TEST_LIMIT, "windmeijer_inference_only", || {
        for (weight, cov_type) in applicable() {
            let (input, effects) = model("one_way");
            let plain =
                fit_with(input, effects, two_step(weight.clone()), cov_type.clone()).unwrap();
            let (input, effects) = model("one_way");
            let fit = corrected(input, effects, weight.clone(), cov_type);
            let context = format!("{weight:?}");
            assert_close(fit.params(), plain.params(), 1e-12, &context);
            assert_close(fit.residuals(), plain.residuals(), 1e-12, &context);
            assert_eq!(fit.hansen_j_statistic(), plain.hansen_j_statistic());
            assert_eq!(fit.r_squared_within(), plain.r_squared_within());
            assert_eq!(fit.n_clusters(), plain.n_clusters());
            assert_eq!(fit.df_resid(), plain.df_resid());
            assert_ne!(fit.wald_statistic(), plain.wald_statistic());
            for j in 0..fit.params().nrows() {
                let (a, b) = (*fit.std_errors().get(j, 0), *plain.std_errors().get(j, 0));
                assert!(
                    a.is_finite() && (a - b).abs() > 1e-8 * b,
                    "{context}: {a} {b}"
                );
                let variance = *fit.cov_params().get(j, j);
                assert!((a * a - variance).abs() <= 1e-12 * variance, "{context}");
            }
        }
    });
}

/// 個体ごとに平均を引いた列。
fn demean(column: &[f64], codes: &GroupCodes) -> Vec<f64> {
    let mut sums = vec![0.0; codes.n_groups()];
    let mut counts = vec![0.0; codes.n_groups()];
    for (&g, v) in codes.codes().iter().zip(column) {
        sums[g] += v;
        counts[g] += 1.0;
    }
    codes
        .codes()
        .iter()
        .zip(column)
        .map(|(&g, v)| v - sums[g] / counts[g])
        .collect()
}

/// 平均を引いた列の、定数項なしの`iv::gmm`の補正済みの分散に、小標本補正の違いを直したものと一致する
/// （ロバストは`(n−k)/(n−k−N)`、個体クラスターはFEの`K = k + 1`に対して`(n−k)/(n−K)`）。
#[test]
fn equals_iv_gmm_on_the_demeaned_data_up_to_the_small_sample_factor() {
    within_timeout(NUMERIC_TEST_LIMIT, "windmeijer_iv_reduction", || {
        for rows in [all_rows(), unbalanced_rows()] {
            for (k_exog, k_endog, k_inst) in [(1, 1, 2), (0, 2, 3)] {
                let labels: Vec<String> = {
                    let all = entity_labels();
                    rows.iter().map(|&r| all[r].clone()).collect()
                };
                let codes = GroupCodes::from_labels_without_keys(&labels);
                for robust in [true, false] {
                    let make = || input_spec(&rows, &[entity_labels()], k_exog, k_endog, k_inst);
                    let input = make();
                    let tilde = |columns: &[Vec<f64>]| -> Vec<Vec<f64>> {
                        columns.iter().map(|c| demean(c, &codes)).collect()
                    };
                    let iv_input = IvInput::from_columns(
                        &demean(input.y(), &codes),
                        &tilde(input.x_exog()),
                        input.x_exog_names().to_vec(),
                        &tilde(input.x_endog()),
                        input.x_endog_names().to_vec(),
                        &tilde(input.instruments()),
                        input.instrument_names().to_vec(),
                        false,
                        "y".to_string(),
                    )
                    .unwrap();
                    let (n, k) = (rows.len(), k_exog + k_endog);
                    let n_groups = codes.n_groups();
                    let (iv_weight, iv_cov, fe_weight, fe_cov, factor) = if robust {
                        (
                            WeightType::Robust,
                            CovType::Hc1,
                            FeWeightType::Robust,
                            FeCovType::Hc1,
                            (n - k) as f64 / (n - k - n_groups) as f64,
                        )
                    } else {
                        (
                            WeightType::Cluster {
                                groups: Some(codes.clone()),
                            },
                            CovType::Cluster {
                                groups: Some(codes.clone()),
                            },
                            FeWeightType::Cluster {
                                groups: codes.clone(),
                            },
                            FeCovType::Cluster {
                                groups: Some(codes.clone()),
                            },
                            (n - k) as f64 / (n - k - 1) as f64,
                        )
                    };
                    let iv = GmmEstimator::fit_with_windmeijer(
                        iv_input,
                        GmmType::TwoStep { weight: iv_weight },
                        true,
                        iv_cov,
                        0.95,
                    )
                    .unwrap();
                    let fe = corrected(make(), FeEffects::OneWay, fe_weight, fe_cov);
                    let context = format!("n={n} k=({k_exog},{k_endog},{k_inst}) robust={robust}");
                    assert_close(fe.params(), iv.params(), 1e-9, &context);
                    let expected = Mat::from_fn(k, k, |a, b| factor * *iv.cov_params().get(a, b));
                    assert_close(fe.cov_params(), &expected, 1e-9, &context);
                }
            }
        }
    });
}

/// 適用できない組み合わせは、Rust APIの誤用として`INTERNAL_ERROR`。
#[test]
fn rejects_combinations_the_correction_is_not_defined_for() {
    let other_groups = || {
        let labels: Vec<String> = (0..39).map(|r| format!("g{}", r % 5)).collect();
        GroupCodes::from_labels_without_keys(&labels)
    };
    let classical = FeWeightType::Classical;
    let cases: Vec<(FeGmmType, FeCovType)> = vec![
        (FeGmmType::OneStep, FeCovType::Hc1),
        (
            FeGmmType::Iterated {
                weight: FeWeightType::Robust,
                max_iter: 100,
                tol: 1e-6,
            },
            FeCovType::Hc1,
        ),
        (
            FeGmmType::Cue {
                weight: FeWeightType::Robust,
                max_iter: 100,
                tol: 1e-6,
            },
            FeCovType::Hc1,
        ),
        (two_step(classical), FeCovType::Hc1),
        (two_step(FeWeightType::Robust), FeCovType::Classical),
        (two_step(FeWeightType::Robust), FeCovType::Hc2),
        (two_step(FeWeightType::Robust), FeCovType::Hc3),
        (
            two_step(FeWeightType::Robust),
            FeCovType::Cluster { groups: None },
        ),
        (two_step(entity_cluster_weight()), FeCovType::Hc1),
        (
            two_step(entity_cluster_weight()),
            FeCovType::Cluster {
                groups: Some(other_groups()),
            },
        ),
    ];
    for (gmm_type, cov_type) in cases {
        let (input, effects) = model("one_way");
        let cov_type = cluster_on_entity(cov_type, &input.index().effect_codes()[0]);
        let context = format!("{gmm_type:?} {cov_type:?}");
        let err =
            FeGmmEstimator::fit_with_windmeijer(input, effects, gmm_type, true, cov_type, 0.95)
                .err();
        assert!(
            matches!(err, Some(PanelError::Common(CommonError::Internal { .. }))),
            "{context}: {err:?}"
        );
    }
}
