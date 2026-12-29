//! `fit_from_within`（変換済みの列から推定する後半）のテスト。

use super::{three_period_input, three_period_time};
use crate::linear::common::LeastSquaresError;
use crate::panel::common::PanelError;
use crate::panel::fe::FeEstimator;
use crate::panel::fe::input::{FeAbsorption, FeCovType, FeEffects, FeInput};
use crate::panel::fe::within::{WithinOutput, within_transform_columns};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

/// `input`の`y`・`x`を、`levels`の次元で変換した結果。
fn transform(input: &FeInput, levels: &[&GroupCodes]) -> WithinOutput {
    let mut columns: Vec<&[f64]> = vec![input.y()];
    columns.extend(input.x().iter().map(Vec::as_slice));
    let out = within_transform_columns(levels, &columns, &FeAbsorption::default(), false).unwrap();
    let mut cols = out.columns.into_iter();
    WithinOutput {
        y: cols.next().unwrap(),
        x: cols.collect(),
        absorbed: None,
        noise: out.noise,
        dummy_leverage: Default::default(),
    }
}

#[test]
fn fitting_from_the_transformed_columns_equals_fit() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fitting_from_the_transformed_columns_equals_fit",
        || {
            let time = three_period_time();
            for (effects, with_time) in [(FeEffects::OneWay, false), (FeEffects::TwoWay, true)] {
                let make = || three_period_input(2, with_time.then_some(time.as_slice()));
                let reference = FeEstimator::fit(make(), effects, FeCovType::Hc1, 0.95).unwrap();

                let input = make();
                let mut levels = vec![input.entity_codes()];
                levels.extend(input.time_codes());
                let within = transform(&input, &levels);
                let estimator = FeEstimator::fit_from_within(
                    make(),
                    effects,
                    FeCovType::Hc1,
                    0.95,
                    within,
                    true,
                )
                .unwrap();

                assert_eq!(estimator.params(), reference.params());
                assert_eq!(estimator.std_errors(), reference.std_errors());
                assert_eq!(estimator.df_resid(), reference.df_resid());
                assert_eq!(estimator.f_statistic(), reference.f_statistic());
                assert_eq!(estimator.r_squared_within(), reference.r_squared_within());
            }
        },
    );
}

/// 3時点（12行）を、クラスター変数にする`cov_type`。
fn time_clusters() -> FeCovType {
    FeCovType::Cluster {
        groups: Some(GroupCodes::from_labels(&three_period_time())),
    }
}

#[test]
fn without_the_f_test_the_cluster_count_may_be_at_most_the_number_of_slopes() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "without_the_f_test_the_cluster_count_may_be_at_most_the_number_of_slopes",
        || {
            // 3時点でクラスタリングし（G=3）、傾きは3個。F検定をするなら`G <= q`で拒否される。
            let input = three_period_input(3, None);
            let err = FeEstimator::fit(
                three_period_input(3, None),
                FeEffects::OneWay,
                time_clusters(),
                0.95,
            )
            .map(|_| ())
            .unwrap_err();
            assert!(matches!(
                err,
                PanelError::Common(CommonError::InsufficientClustersForInference { .. })
            ));

            let within = transform(&input, &[input.entity_codes()]);
            let estimator = FeEstimator::fit_from_within(
                three_period_input(3, None),
                FeEffects::OneWay,
                time_clusters(),
                0.95,
                within,
                false,
            )
            .unwrap();
            assert_eq!(estimator.f_statistic(), None);
            assert_eq!(estimator.df_inference(), 2);
            assert_eq!(estimator.n_clusters(), Some(3));
            for i in 0..3 {
                let se = *estimator.std_errors().get(i, 0);
                assert!(se.is_finite() && se > 0.0, "se {se}");
            }
        },
    );
}

/// 前半（`fit_core_from_within`）の係数・残差・自由度・直交座標は、`fit_from_within`の推定量と
/// 同じ値。後半（`into_estimator`）を通した推定量は`fit_from_within`と同じ（推論表・R²を含む）。
#[test]
fn the_core_agrees_with_the_estimator_and_finishing_it_equals_fit_from_within() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "the_core_agrees_with_the_estimator_and_finishing_it_equals_fit_from_within",
        || {
            let time = three_period_time();
            for (effects, with_time) in [(FeEffects::OneWay, false), (FeEffects::TwoWay, true)] {
                let make = || three_period_input(2, with_time.then_some(time.as_slice()));
                let within_of = || {
                    let input = make();
                    let mut levels = vec![input.entity_codes()];
                    levels.extend(input.time_codes());
                    transform(&input, &levels)
                };
                let reference = FeEstimator::fit_from_within(
                    make(),
                    effects,
                    FeCovType::Hc1,
                    0.95,
                    within_of(),
                    true,
                )
                .unwrap();

                let core = FeEstimator::fit_core_from_within(
                    make(),
                    effects,
                    FeCovType::Hc1,
                    0.95,
                    within_of(),
                    true,
                )
                .unwrap();
                assert_eq!(core.params(), reference.params());
                assert_eq!(core.residuals(), reference.residuals());
                assert_eq!(core.df_inference(), reference.df_inference());
                // `b̃ = Q'ỹ`なので`‖b̃‖² + ‖残差‖² = ‖ỹ‖²`（射影の直交分解）。`M̃`は対称な`k×k`。
                let wald = core.wald_coordinates().unwrap();
                let k = reference.params().nrows();
                assert_eq!(
                    (
                        wald.coordinates.nrows(),
                        wald.meat.nrows(),
                        wald.meat.ncols()
                    ),
                    (k, k, k)
                );
                let squared =
                    |m: &faer::Mat<f64>| (0..m.nrows()).map(|i| m.get(i, 0).powi(2)).sum::<f64>();
                let sst: f64 = within_of().y.iter().map(|v| v * v).sum();
                let explained_plus_residual =
                    squared(&wald.coordinates) + squared(core.residuals());
                assert!((explained_plus_residual - sst).abs() <= 1e-10 * sst);
                for i in 0..k {
                    for j in 0..k {
                        assert!((wald.meat.get(i, j) - wald.meat.get(j, i)).abs() <= 1e-12);
                    }
                }

                let finished = core.into_estimator().unwrap();
                assert_eq!(finished.params(), reference.params());
                assert_eq!(finished.std_errors(), reference.std_errors());
                assert_eq!(finished.conf_lower(), reference.conf_lower());
                assert_eq!(finished.r_squared_between(), reference.r_squared_between());
                assert_eq!(finished.r_squared_overall(), reference.r_squared_overall());
                assert_eq!(finished.aic(), reference.aic());
                assert_eq!(finished.f_statistic(), reference.f_statistic());
            }
        },
    );
}

/// 前半は、`confidence_level`の範囲を後半に回さず検査する（範囲外は推定の前に弾く）。
#[test]
fn the_core_rejects_an_out_of_range_confidence_level() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "the_core_rejects_an_out_of_range_confidence_level",
        || {
            let input = three_period_input(2, None);
            let within = transform(&input, &[input.entity_codes()]);
            let err = FeEstimator::fit_core_from_within(
                three_period_input(2, None),
                FeEffects::OneWay,
                FeCovType::Classical,
                1.5,
                within,
                true,
            )
            .map(|_| ())
            .unwrap_err();
            assert!(matches!(
                err,
                PanelError::WithinRegressionFailed {
                    source: LeastSquaresError::Common(CommonError::InvalidConfidenceLevel { .. })
                }
            ));
        },
    );
}

/// Wu-Hausmanの補助回帰と同じ呼び方（F検定なし）でも、前半は直交座標を返す。`cov_type`が
/// クラスターなら`df_inference`は`G - 1`で、クラスター数が傾きの数以下でも標準誤差の材料は作る。
#[test]
fn the_core_without_the_f_test_keeps_the_coordinates_and_the_cluster_degrees_of_freedom() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "the_core_without_the_f_test_keeps_the_coordinates_and_the_cluster_degrees_of_freedom",
        || {
            let input = three_period_input(3, None);
            let within = transform(&input, &[input.entity_codes()]);
            let core = FeEstimator::fit_core_from_within(
                three_period_input(3, None),
                FeEffects::OneWay,
                time_clusters(),
                0.95,
                within,
                false,
            )
            .unwrap();
            assert_eq!(core.df_inference(), 2);
            let wald = core.wald_coordinates().unwrap();
            assert_eq!((wald.coordinates.nrows(), wald.meat.nrows()), (3, 3));
        },
    );
}
