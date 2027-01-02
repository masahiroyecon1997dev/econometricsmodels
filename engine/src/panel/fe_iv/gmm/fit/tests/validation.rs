//! 入力検証・エラー返却・検証順序・クラスター数の境界。

use super::{
    all_rows, entity_cluster_weight, entity_labels, fit, fit_with, input_spec, input_with,
    one_way_input, time_labels, two_step,
};
use crate::panel::common::{ColumnRole, PanelError};
use crate::panel::fe::{FeAbsorption, FeCovType, FeEffects};
use crate::panel::fe_iv::common::{FeIvInput, RoleColumns};
use crate::panel::fe_iv::gmm::FeGmmEstimator;
use crate::panel::fe_iv::gmm::{FeGmmType, FeWeightType};
use crate::shared::error::{CommonError, ErrorInfo};
use crate::shared::error_catalog::{ErrorCode, Stage};
use crate::shared::group_codes::GroupCodes;

fn error_of(result: Result<FeGmmEstimator, PanelError>) -> PanelError {
    result.map(|_| ()).unwrap_err()
}

fn groups_of(count: usize) -> FeWeightType {
    let labels: Vec<String> = (0..40).map(|r| format!("g{}", r % count)).collect();
    FeWeightType::Cluster {
        groups: GroupCodes::from_labels_without_keys(&labels),
    }
}

// ── `gmm_type`の範囲 ───────────────────────────────────────────────

#[test]
fn invalid_max_iter_is_rejected_before_anything_else() {
    for invalid in [0_i64, 1, 2, 10_001, -1, i64::MIN] {
        let err = error_of(fit(
            one_way_input(),
            FeEffects::OneWay,
            FeGmmType::Iterated {
                weight: FeWeightType::Classical,
                max_iter: invalid,
                tol: 1e-6,
            },
        ));
        assert_eq!(
            err,
            PanelError::Common(CommonError::InvalidGmmMaxIter { max_iter: invalid })
        );
    }
}

/// 設定値は、データを見る検査（singleton）より先に、`confidence_level` → `max_iter` → `tol` →
/// `gmm_max_iter` → `gmm_tol`の順で報告される。
#[test]
fn settings_are_reported_in_order_before_the_data_checks() {
    // 個体0の行を1つだけ残す（singleton）。
    let rows: Vec<usize> = std::iter::once(0).chain(4..40).collect();
    let iterated = |max_iter: i64, tol: f64| FeGmmType::Iterated {
        weight: FeWeightType::Classical,
        max_iter,
        tol,
    };
    let fit_with = |gmm_type: FeGmmType, confidence_level: f64, absorption: FeAbsorption| {
        error_of(FeGmmEstimator::fit_with_absorption(
            input_with(&rows, &[entity_labels()]),
            FeEffects::OneWay,
            gmm_type,
            true,
            FeCovType::Classical,
            confidence_level,
            &absorption,
        ))
    };
    let valid = FeAbsorption::default();
    let bad_absorption = FeAbsorption {
        tol: -1.0,
        max_iter: 0,
    };

    assert!(matches!(
        fit_with(iterated(10, 1e-6), 0.95, valid),
        PanelError::SingletonGroup { .. }
    ));
    // すべて不正なら、`confidence_level`、`max_iter`、`gmm_max_iter`の順。
    assert!(matches!(
        fit_with(iterated(1, -1.0), 1.5, bad_absorption),
        PanelError::WithinRegressionFailed { .. }
    ));
    assert_eq!(
        fit_with(iterated(1, -1.0), 0.95, bad_absorption),
        PanelError::InvalidMaxIter { max_iter: 0 }
    );
    assert_eq!(
        fit_with(iterated(1, -1.0), 0.95, valid),
        PanelError::Common(CommonError::InvalidGmmMaxIter { max_iter: 1 })
    );
    assert!(matches!(
        fit_with(iterated(10, -1.0), 0.95, valid),
        PanelError::Common(CommonError::InvalidGmmTol { .. })
    ));
}

/// 吸収する次元の解決（2-wayで`time`が無い）は、設定値の検査より先に評価される
/// （`FeTwoSlsEstimator`と同じ順序）。
#[test]
fn two_way_without_a_second_dimension_is_reported_before_the_settings() {
    let err = error_of(FeGmmEstimator::fit(
        one_way_input(),
        FeEffects::TwoWay,
        FeGmmType::OneStep,
        true,
        FeCovType::Classical,
        1.5,
    ));
    assert_eq!(err, PanelError::TwoWayRequiresTime);
}

#[test]
fn invalid_tol_is_rejected() {
    for invalid in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        let err = error_of(fit(
            one_way_input(),
            FeEffects::OneWay,
            FeGmmType::Iterated {
                weight: FeWeightType::Classical,
                max_iter: 10,
                tol: invalid,
            },
        ));
        assert!(
            matches!(err, PanelError::Common(CommonError::InvalidGmmTol { .. })),
            "{err:?}"
        );
    }
}

/// `max_iter`の範囲の端（3と10,000）は受理する。
#[test]
fn max_iter_boundaries_are_accepted() {
    for max_iter in [3_i64, 10_000] {
        let result = fit(
            one_way_input(),
            FeEffects::OneWay,
            FeGmmType::Iterated {
                weight: FeWeightType::Classical,
                max_iter,
                tol: 1e-8,
            },
        );
        assert!(result.is_ok(), "max_iter={max_iter}");
    }
}

#[test]
fn non_convergence_raises_by_default() {
    let err = error_of(fit(
        input_spec(&all_rows(), &[entity_labels()], 1, 1, 2),
        FeEffects::OneWay,
        FeGmmType::Iterated {
            weight: FeWeightType::Robust,
            max_iter: 3,
            tol: 1e-300,
        },
    ));
    assert_eq!(
        err,
        PanelError::Common(CommonError::GmmNonConvergence { n_iter: 3 })
    );
    assert_eq!(err.report().code(), ErrorCode::NotConverged);
}

// ── 重み ──────────────────────────────────────────────────────────

/// `OneStep`は重みを持たないので、クラスター数の検証も受けない。
#[test]
fn one_step_does_not_validate_a_weight() {
    assert!(fit(one_way_input(), FeEffects::OneWay, FeGmmType::OneStep).is_ok());
}

/// 過剰識別（`l = 3 > k = 2`）は`G < l`で拒否、`G == l`は受理する。
#[test]
fn over_identified_cluster_count_boundary() {
    let make = || input_spec(&all_rows(), &[entity_labels()], 1, 1, 2);
    let err = error_of(fit(make(), FeEffects::OneWay, two_step(groups_of(2))));
    assert_eq!(
        err,
        PanelError::Common(CommonError::InsufficientClustersForWeightMatrix {
            g: 2,
            l: 3,
            min_clusters: 3
        })
    );
    assert_eq!(
        err.report().code(),
        ErrorCode::GmmWeightClusterCountTooSmall
    );
    assert!(fit(make(), FeEffects::OneWay, two_step(groups_of(3))).is_ok());
}

/// 反復・CUEは過剰識別で`G == l`も拒否し、`G = l + 1`は受理する。
#[test]
fn iterated_and_cue_need_one_more_cluster_than_instruments() {
    let make = || input_spec(&all_rows(), &[entity_labels()], 1, 1, 2);
    let iterated = |count| FeGmmType::Iterated {
        weight: groups_of(count),
        max_iter: 100,
        tol: 1e-6,
    };
    let cue = |count| FeGmmType::Cue {
        weight: groups_of(count),
        max_iter: 100,
        tol: 1e-6,
    };
    for gmm_type in [iterated, cue] {
        let err = error_of(fit(make(), FeEffects::OneWay, gmm_type(3)));
        assert_eq!(
            err,
            PanelError::Common(CommonError::InsufficientClustersForWeightMatrix {
                g: 3,
                l: 3,
                min_clusters: 4
            })
        );
        let fitted = fit(make(), FeEffects::OneWay, gmm_type(4));
        assert!(fitted.is_ok(), "{:?}", fitted.map(|_| ()));
    }
}

/// 丁度識別（`l = k = 2`）は`G <= l`で拒否（`Z'ê = 0`で階数が`G − 1`以下）。`G = l + 1`は受理する。
#[test]
fn just_identified_cluster_count_boundary() {
    let make = || input_spec(&all_rows(), &[entity_labels()], 1, 1, 1);
    let err = error_of(fit(make(), FeEffects::OneWay, two_step(groups_of(2))));
    assert_eq!(
        err,
        PanelError::Common(CommonError::InsufficientClustersForWeightMatrix {
            g: 2,
            l: 2,
            min_clusters: 3
        })
    );
    assert!(fit(make(), FeEffects::OneWay, two_step(groups_of(3))).is_ok());
}

/// クラスターの列の長さが観測数と違う。
#[test]
fn cluster_weight_with_wrong_length_is_rejected() {
    let labels: Vec<String> = (0..39).map(|r| format!("g{}", r % 5)).collect();
    let err = error_of(fit(
        one_way_input(),
        FeEffects::OneWay,
        two_step(FeWeightType::Cluster {
            groups: GroupCodes::from_labels_without_keys(&labels),
        }),
    ));
    assert_eq!(
        err,
        PanelError::Common(CommonError::ClusterDimensionMismatch {
            groups_rows: 39,
            n: 40
        })
    );
}

// ── 完全適合 ──────────────────────────────────────────────────────

/// 構造式を完全に説明する`y`は、段階なしの`PERFECT_FIT`（GMMに第二段階は無い）。
#[test]
fn perfect_fit_is_reported_without_a_stage() {
    let base = one_way_input();
    // 外生変数・内生変数の線形結合そのものを被説明変数にする。
    let y: Vec<f64> = (0..40)
        .map(|r| 1.5 * base.x_exog()[0][r] - 0.7 * base.x_endog()[0][r])
        .collect();
    let input = FeIvInput::from_group_codes(
        &y,
        "y".to_string(),
        RoleColumns {
            names: base.x_exog_names().to_vec(),
            columns: base.x_exog(),
        },
        RoleColumns {
            names: base.x_endog_names().to_vec(),
            columns: base.x_endog(),
        },
        RoleColumns {
            names: base.instrument_names().to_vec(),
            columns: base.instruments(),
        },
        vec![GroupCodes::from_labels(&entity_labels())],
    )
    .unwrap();
    for gmm_type in [FeGmmType::OneStep, two_step(FeWeightType::Classical)] {
        let err = error_of(fit(input.clone(), FeEffects::OneWay, gmm_type));
        assert_eq!(err, PanelError::Common(CommonError::PerfectFit));
        let report = err.report();
        assert_eq!(report.code(), ErrorCode::PerfectFit);
        assert_eq!(report.stage(), None);
    }
}

// ── 全体Wald検定 ──────────────────────────────────────────────────

/// 傾きの共分散が特異で全体Wald χ²検定が定義できないときは、F検定ではなくWald検定の段階で返す
/// （GMMの検定はχ²）。個体0だけを2時点にし、外生変数`d`をその個体の1行目だけ非ゼロにすると、`d`が
/// 個体内で動くのはこの2行だけで、2行は完全にあてはまり残差に基づく共分散で`d`の方向の分散が0になる。
#[test]
fn a_singular_slope_covariance_fails_in_the_wald_test_stage() {
    let rows: Vec<usize> = all_rows()
        .into_iter()
        .filter(|r| ![2, 3].contains(r))
        .collect();
    let base = input_spec(&rows, &[entity_labels()], 1, 1, 2);
    let d: Vec<f64> = (0..rows.len())
        .map(|r| if r == 0 { 1.0 } else { 0.0 })
        .collect();
    let labels: Vec<String> = rows.iter().map(|&r| entity_labels()[r].clone()).collect();
    let input = FeIvInput::from_group_codes(
        base.y(),
        "y".to_string(),
        RoleColumns {
            names: vec!["x1".to_string(), "d".to_string()],
            columns: &[base.x_exog()[0].clone(), d],
        },
        RoleColumns {
            names: base.x_endog_names().to_vec(),
            columns: base.x_endog(),
        },
        RoleColumns {
            names: base.instrument_names().to_vec(),
            columns: base.instruments(),
        },
        vec![GroupCodes::from_labels(&labels)],
    )
    .unwrap();
    for gmm_type in [FeGmmType::OneStep, two_step(FeWeightType::Classical)] {
        for cov_type in [FeCovType::Hc1, FeCovType::Cluster { groups: None }] {
            let err = error_of(fit_with(
                input.clone(),
                FeEffects::OneWay,
                gmm_type.clone(),
                cov_type,
            ));
            assert!(matches!(err, PanelError::WaldTestFailed { .. }), "{err:?}");
            let report = err.report();
            // 原因の行（個体0の2行）を名指しする。FE-2SLSのF検定と同じ`code`。
            assert_eq!(report.code(), ErrorCode::UnitLeverageSlopeCovariance);
            assert_eq!(report.stage(), Some(&Stage::OverallWaldTest));
            assert!(
                report
                    .message()
                    .starts_with("In the overall Wald test of the slope coefficients: ")
            );
            let PanelError::WaldTestFailed { source } = &err else {
                unreachable!()
            };
            assert_eq!(
                source,
                &CommonError::UnitLeverageSlopeCovariance {
                    n_affected: 2,
                    first_row: 0
                }
            );
        }
    }
}

/// 名指しは残差が直交する列のレバレッジで行い、操作変数`Z̃`のレバレッジは使わない。個体0と個体1を
/// 2時点にし、個体0の中でだけ動く列を除外操作変数、個体1の中でだけ動く列を外生変数にする（過剰識別）。
/// 4行とも`Z̃`のレバレッジは1だが、操作変数だけが動く個体0の2行は残差が0でないので、名指しするのは
/// 個体1の2行（並べた入力の2・3行目）だけ。
#[test]
fn rows_fitted_only_by_an_excluded_instrument_are_not_named() {
    let rows: Vec<usize> = all_rows()
        .into_iter()
        .filter(|r| ![2, 3, 6, 7].contains(r))
        .collect();
    let base = input_spec(&rows, &[entity_labels()], 1, 1, 2);
    let only_in_row = |row: usize| -> Vec<f64> {
        (0..rows.len())
            .map(|r| if r == row { 1.0 } else { 0.0 })
            .collect()
    };
    let labels: Vec<String> = rows.iter().map(|&r| entity_labels()[r].clone()).collect();
    let mut instruments = base.instruments().to_vec();
    instruments.push(only_in_row(0));
    let input = FeIvInput::from_group_codes(
        base.y(),
        "y".to_string(),
        RoleColumns {
            names: vec!["x1".to_string(), "d".to_string()],
            columns: &[base.x_exog()[0].clone(), only_in_row(2)],
        },
        RoleColumns {
            names: base.x_endog_names().to_vec(),
            columns: base.x_endog(),
        },
        RoleColumns {
            names: vec!["z1".to_string(), "z2".to_string(), "d_z".to_string()],
            columns: &instruments,
        },
        vec![GroupCodes::from_labels(&labels)],
    )
    .unwrap();
    for gmm_type in [FeGmmType::OneStep, two_step(FeWeightType::Classical)] {
        let err = error_of(fit_with(
            input.clone(),
            FeEffects::OneWay,
            gmm_type,
            FeCovType::Hc1,
        ));
        let PanelError::WaldTestFailed { source } = &err else {
            panic!("{err:?}")
        };
        assert_eq!(
            source,
            &CommonError::UnitLeverageSlopeCovariance {
                n_affected: 2,
                first_row: 2
            }
        );
    }
}

// ── 識別・索引・変換（FE-2SLSと同じ前段） ─────────────────────────────────

#[test]
fn fewer_instruments_than_endogenous_variables_is_rejected() {
    let err = error_of(fit(
        input_spec(&all_rows(), &[entity_labels()], 1, 2, 1),
        FeEffects::OneWay,
        two_step(FeWeightType::Robust),
    ));
    assert_eq!(
        err,
        PanelError::InsufficientInstruments {
            n_instruments: 1,
            n_endog: 2
        }
    );
}

#[test]
fn two_way_without_a_time_dimension_is_rejected() {
    let err = error_of(fit(
        one_way_input(),
        FeEffects::TwoWay,
        two_step(FeWeightType::Robust),
    ));
    assert_eq!(err, PanelError::TwoWayRequiresTime);
}

#[test]
fn singleton_groups_are_rejected() {
    // 個体0の行を1つだけ残す。
    let rows: Vec<usize> = std::iter::once(0).chain(4..40).collect();
    let err = error_of(fit(
        input_with(&rows, &[entity_labels()]),
        FeEffects::OneWay,
        two_step(FeWeightType::Robust),
    ));
    assert!(matches!(err, PanelError::SingletonGroup { .. }), "{err:?}");
}

#[test]
fn time_invariant_regressor_is_reported_with_its_role() {
    let base = one_way_input();
    // 個体ごとに一定の外生変数（固定効果を除くと分散が残らない）。
    let constant_within: Vec<f64> = (0..40).map(|r| (r / 4) as f64 + 0.5).collect();
    let input = FeIvInput::from_group_codes(
        base.y(),
        "y".to_string(),
        RoleColumns {
            names: vec!["w".to_string()],
            columns: &[constant_within],
        },
        RoleColumns {
            names: vec!["x2".to_string()],
            columns: base.x_endog(),
        },
        RoleColumns {
            names: vec!["z1".to_string(), "z2".to_string()],
            columns: base.instruments(),
        },
        vec![GroupCodes::from_labels(&entity_labels())],
    )
    .unwrap();
    let err = error_of(fit(
        input,
        FeEffects::OneWay,
        two_step(FeWeightType::Robust),
    ));
    assert!(
        matches!(
            err,
            PanelError::ZeroVarianceAfterDemeaning {
                role: ColumnRole::XExog,
                ..
            }
        ),
        "{err:?}"
    );
}

/// 自由度の不足は段階のないエラー（GMMの点推定が先に必要とする検査なので、第一段階の`stage`を付けない）。
#[test]
fn insufficient_degrees_of_freedom_has_no_stage() {
    // 4個体×2時点、2-wayで`neffects = 4 + 2 − 1 = 5`、`l = 1 + 2 = 3`、`n = 8 <= l + neffects`。
    let rows: Vec<usize> = (0..4).flat_map(|e| [e * 4, e * 4 + 1]).collect();
    let err = error_of(fit(
        input_with(&rows, &[entity_labels(), time_labels()]),
        FeEffects::TwoWay,
        two_step(FeWeightType::Classical),
    ));
    assert!(
        matches!(err, PanelError::InsufficientDegreesOfFreedom { .. }),
        "{err:?}"
    );
    assert_eq!(err.report().stage(), None);
}

#[test]
fn absorption_options_are_validated() {
    let result = FeGmmEstimator::fit_with_absorption(
        one_way_input(),
        FeEffects::OneWay,
        two_step(FeWeightType::Robust),
        true,
        FeCovType::Classical,
        0.95,
        &FeAbsorption {
            tol: -1.0,
            ..FeAbsorption::default()
        },
    );
    assert!(
        matches!(result, Err(PanelError::InvalidTol { .. })),
        "{result:?}"
    );
}

/// 検証の順序: `gmm_type`の範囲は、識別の検査より先。
#[test]
fn gmm_type_is_validated_before_the_identification_check() {
    let err = error_of(fit(
        input_spec(&all_rows(), &[entity_labels()], 1, 2, 1),
        FeEffects::OneWay,
        FeGmmType::Iterated {
            weight: FeWeightType::Classical,
            max_iter: 1,
            tol: 1e-6,
        },
    ));
    assert!(matches!(
        err,
        PanelError::Common(CommonError::InvalidGmmMaxIter { .. })
    ));
}

/// `entity_cluster_weight`は10個体・過剰識別`l = 3`で受理される（`G = 10 >= 3`）。
#[test]
fn entity_cluster_weight_is_accepted() {
    assert!(
        fit(
            input_spec(&all_rows(), &[entity_labels()], 1, 1, 2),
            FeEffects::OneWay,
            two_step(entity_cluster_weight()),
        )
        .is_ok()
    );
}

// ── 第一段階（点推定の前に回す）──────────────────────

/// 第一段階は点推定の前に回すので、点推定の後のエラー（反復GMMの非収束）が返るときも、内生変数の数だけ
/// 回し終えている。
#[test]
fn the_first_stage_is_run_before_an_error_of_the_point_estimate() {
    let mut calls = 0;
    let err = FeGmmEstimator::fit_with_first_stages(
        input_spec(&all_rows(), &[entity_labels()], 1, 1, 2),
        FeEffects::OneWay,
        FeGmmType::Iterated {
            weight: FeWeightType::Robust,
            max_iter: 3,
            tol: 1e-300,
        },
        true,
        FeCovType::Classical,
        0.95,
        &FeAbsorption::default(),
        false,
        |_, _| calls += 1,
    )
    .map(|_| ())
    .unwrap_err();
    assert_eq!(
        err,
        PanelError::Common(CommonError::GmmNonConvergence { n_iter: 3 })
    );
    assert_eq!(
        calls, 1,
        "the first stage must run before the GMM point estimate"
    );
}

/// 内生変数を操作変数が完全に説明すると、GMMの点推定は定義できるが、第一段階が完全適合になる。
/// 第一段階は2SLSと同じ共有の経路（IVのGMMも第一段階を回す）なので、`fit`は`stage=FIRST_STAGE`つきで
/// 失敗する。
#[test]
fn a_first_stage_that_fits_perfectly_fails_the_fit_with_the_first_stage_stage() {
    let base = one_way_input();
    // 内生変数が1つ目の操作変数と全く同じ（第一段階の残差が0）。
    let endog = base.instruments()[0].clone();
    let input = FeIvInput::from_group_codes(
        base.y(),
        "y".to_string(),
        RoleColumns {
            names: base.x_exog_names().to_vec(),
            columns: base.x_exog(),
        },
        RoleColumns {
            names: vec!["w".to_string()],
            columns: &[endog],
        },
        RoleColumns {
            names: base.instrument_names().to_vec(),
            columns: base.instruments(),
        },
        vec![GroupCodes::from_labels(&entity_labels())],
    )
    .unwrap();
    let err = error_of(fit(
        input,
        FeEffects::OneWay,
        two_step(FeWeightType::Classical),
    ));
    let report = err.report();
    assert_eq!(report.code(), ErrorCode::PerfectFit);
    assert_eq!(
        report.stage(),
        Some(&crate::shared::error_catalog::Stage::FirstStage {
            endog_name: "w".to_string()
        })
    );
}

// ── 共線な列（第一段階・構造式の列名つきで、GMMの重みより先に報告する）──────────

/// `one_way_input`の列に、指定した役割の列（`XExog`・`XEndog`・`Instruments`）を複製して足した入力と、複製元の列名・
/// 複製した列名を返す。
fn input_with_extra_column(role: ColumnRole) -> (FeIvInput, String, String) {
    let base = one_way_input();
    let (mut exog, mut endog, mut instruments) = (
        base.x_exog().to_vec(),
        base.x_endog().to_vec(),
        base.instruments().to_vec(),
    );
    let (mut exog_names, mut endog_names, mut instrument_names) = (
        base.x_exog_names().to_vec(),
        base.x_endog_names().to_vec(),
        base.instrument_names().to_vec(),
    );
    let (original, copy) = match role {
        ColumnRole::XExog => {
            exog.push(exog[0].clone());
            exog_names.push("x_copy".to_string());
            (exog_names[0].clone(), "x_copy".to_string())
        }
        ColumnRole::XEndog => {
            endog.push(endog[0].clone());
            endog_names.push("w_copy".to_string());
            (endog_names[0].clone(), "w_copy".to_string())
        }
        ColumnRole::Instruments => {
            instruments.push(instruments[0].clone());
            instrument_names.push("z_copy".to_string());
            (instrument_names[0].clone(), "z_copy".to_string())
        }
        ColumnRole::X => unreachable!("FEIV has no `x` role"),
    };
    let input = FeIvInput::from_group_codes(
        base.y(),
        "y".to_string(),
        RoleColumns {
            names: exog_names,
            columns: &exog,
        },
        RoleColumns {
            names: endog_names,
            columns: &endog,
        },
        RoleColumns {
            names: instrument_names,
            columns: &instruments,
        },
        vec![GroupCodes::from_labels(&entity_labels())],
    )
    .unwrap();
    (input, original, copy)
}

/// エラーの`columns`の値。
fn reported_columns(report: &crate::shared::error_catalog::ErrorReport) -> Vec<String> {
    use crate::shared::error_catalog::ParamValue;
    report
        .all_params()
        .into_iter()
        .find_map(|(name, value)| match (name.as_str(), value) {
            ("columns", ParamValue::StrList(columns)) => Some(columns),
            _ => None,
        })
        .expect("the error carries `columns`")
}

/// 共線な外生変数・操作変数は、GMMの重みの特異行列（`MATRIX_NEAR_SINGULAR`）でなく、FE-2SLSと同じ
/// `DESIGN_MATRIX_SINGULAR`（`stage=FIRST_STAGE`、`endog_name`、複製元と複製の`columns`）で返る。
#[test]
fn collinear_exogenous_and_instrument_columns_fail_in_the_first_stage() {
    for role in [ColumnRole::XExog, ColumnRole::Instruments] {
        let (input, original, copy) = input_with_extra_column(role);
        let endog_name = input.x_endog_names()[0].clone();
        let err = error_of(fit(
            input,
            FeEffects::OneWay,
            two_step(FeWeightType::Classical),
        ));
        let report = err.report();
        assert_eq!(report.code(), ErrorCode::DesignMatrixSingular);
        assert_eq!(report.stage(), Some(&Stage::FirstStage { endog_name }));
        let mut columns = reported_columns(&report);
        columns.sort();
        let mut expected = vec![original, copy];
        expected.sort();
        assert_eq!(columns, expected);
    }
}

/// 共線な内生変数は、FE-2SLSの第二段階と同じ`stage=SECOND_STAGE`で返る（`GMM_BREAD`ではない）。
#[test]
fn collinear_endogenous_columns_fail_in_the_second_stage() {
    let (input, original, copy) = input_with_extra_column(ColumnRole::XEndog);
    let err = error_of(fit(
        input,
        FeEffects::OneWay,
        two_step(FeWeightType::Classical),
    ));
    let report = err.report();
    assert_eq!(report.code(), ErrorCode::DesignMatrixSingular);
    assert_eq!(report.stage(), Some(&Stage::SecondStage));
    let mut columns = reported_columns(&report);
    columns.sort();
    let mut expected = vec![original, copy];
    expected.sort();
    assert_eq!(columns, expected);
}

/// 第一段階の共線は、GMMの重みの特異（`GMM_WEIGHT`）と重なっても先に報告される。
#[test]
fn a_first_stage_collinearity_is_reported_before_the_weight_matrix() {
    // 操作変数の複製は`Z̃`も特異にする（重みの`Z'Z`）。第一段階が先に回るので`DESIGN_MATRIX_SINGULAR`。
    let (input, _, _) = input_with_extra_column(ColumnRole::Instruments);
    let err = error_of(fit(
        input,
        FeEffects::OneWay,
        two_step(FeWeightType::Robust),
    ));
    assert_eq!(err.report().code(), ErrorCode::DesignMatrixSingular);
}

/// 組合せが欠ける2-wayで、水準数の少ない方の効果が3001水準（HC2・HC3の密な行列の上限3000を超える）の
/// 入力。時点は個体の番号の置換なので、singletonは無い。
fn oversized_two_way_input() -> FeIvInput {
    const LEVELS: usize = 3001;
    let (mut entities, mut times) = (Vec::new(), Vec::new());
    for step in [1, 7, 13] {
        for i in 0..LEVELS {
            entities.push(format!("e{i}"));
            times.push(format!("t{}", (i * step) % LEVELS));
        }
    }
    let n = entities.len();
    let column = |rate: f64| -> Vec<f64> { (0..n).map(|r| (r as f64 * rate).sin()).collect() };
    let (x_exog, x_endog, instruments) = (vec![column(0.7)], vec![column(1.3)], vec![column(2.9)]);
    FeIvInput::from_group_codes(
        &column(0.4),
        "y".to_string(),
        RoleColumns {
            names: vec!["x".to_string()],
            columns: &x_exog,
        },
        RoleColumns {
            names: vec!["d".to_string()],
            columns: &x_endog,
        },
        RoleColumns {
            names: vec!["z".to_string()],
            columns: &instruments,
        },
        vec![
            GroupCodes::from_labels(&entities),
            GroupCodes::from_labels(&times),
        ],
    )
    .unwrap()
}

/// HC2・HC3の次元の上限は、重い射影より先に調べる（FE・FE-2SLSと同じ）。射影を1回で打ち切っても、
/// 収束の失敗ではなく次元の上限が報告される。
#[test]
fn the_leverage_dimension_is_checked_before_the_projection() {
    let absorption = FeAbsorption {
        max_iter: 1,
        ..FeAbsorption::default()
    };
    for cov_type in [FeCovType::Hc2, FeCovType::Hc3] {
        let err = error_of(FeGmmEstimator::fit_with_absorption(
            oversized_two_way_input(),
            FeEffects::TwoWay,
            two_step(FeWeightType::Classical),
            true,
            cov_type,
            0.95,
            &absorption,
        ));
        assert_eq!(
            err,
            PanelError::LeverageDimensionTooLarge {
                n_levels: 3001,
                max_levels: 3000
            }
        );
    }
}
