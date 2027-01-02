//! 入力・指定の検査とエラー。

use crate::causal::common::CausalError;
use crate::causal::rdd::test_support::{Data, Settings, data, donut_data, fit};
use crate::causal::rdd::{CovType, Kernel, PolynomialOrder};
use crate::shared::error::CommonError;

/// 左右それぞれの`running`の値。閾値は0。
fn sides(left: &[f64], right: &[f64]) -> Data {
    let running: Vec<f64> = left.iter().chain(right).copied().collect();
    let y = running
        .iter()
        .enumerate()
        .map(|(i, x)| x + ((i * 7 % 5) as f64) * 0.3)
        .collect();
    Data { y, running }
}

fn settings() -> Settings {
    Settings {
        cutoff: 0.0,
        bandwidth: 10.0,
        bias_bandwidth: 10.0,
        ..Settings::default()
    }
}

const ENOUGH: [f64; 4] = [1.0, 2.0, 3.0, 4.0];

#[test]
fn a_confidence_level_outside_the_unit_interval_is_rejected() {
    for confidence_level in [0.0, 1.0, f64::NAN] {
        let result = fit(
            &data(),
            Settings {
                confidence_level,
                ..Settings::default()
            },
        );
        assert!(matches!(
            result,
            Err(CausalError::Common(
                CommonError::InvalidConfidenceLevel { .. }
            ))
        ));
    }
}

/// `h`の窓は係数2つより1つ多い3観測、`b`の窓は4観測が要る。
#[test]
fn a_window_needs_one_observation_more_than_the_coefficients() {
    let left = [-1.0, -2.0, -3.0, -4.0];
    fit(&sides(&left, &ENOUGH), settings()).unwrap();

    let result = fit(
        &sides(&left, &ENOUGH),
        Settings {
            bandwidth: 2.5,
            ..settings()
        },
    );
    assert!(matches!(
        result,
        Err(CausalError::WindowObservationsInsufficient {
            side: "left",
            option: "bandwidth",
            n_obs: 2,
            min_obs: 3,
        })
    ));

    let result = fit(&sides(&left, &ENOUGH[..3]), settings());
    assert!(matches!(
        result,
        Err(CausalError::WindowObservationsInsufficient {
            side: "right",
            option: "bias_bandwidth",
            n_obs: 3,
            min_obs: 4,
        })
    ));
}

#[test]
fn a_window_needs_as_many_distinct_values_as_coefficients() {
    let result = fit(&sides(&[-1.0, -1.0, -1.0, -1.0], &ENOUGH), settings());
    assert!(matches!(
        result,
        Err(CausalError::WindowDistinctValuesInsufficient {
            side: "left",
            option: "bandwidth",
            n_unique: 1,
            min_unique: 2,
        })
    ));

    let result = fit(&sides(&[-1.0, -1.0, -2.0, -2.0], &ENOUGH), settings());
    assert!(matches!(
        result,
        Err(CausalError::WindowDistinctValuesInsufficient {
            option: "bias_bandwidth",
            n_unique: 2,
            min_unique: 3,
            ..
        })
    ));
}

#[test]
fn an_outcome_without_noise_around_the_fit_is_a_perfect_fit() {
    let step = {
        let mut data = data();
        data.y = data
            .running
            .iter()
            .map(|&x| if x >= 0.1 { 1.0 } else { 0.0 })
            .collect();
        data
    };
    let linear = {
        let mut data = data();
        data.y = data.running.iter().map(|&x| 0.3 + 0.7 * x).collect();
        data
    };
    // 定数は全ての分散で、直線は回帰の残差を使う分散で、標準誤差が定義できない。
    for cov_type in [
        CovType::Nn,
        CovType::Hc0,
        CovType::Hc1,
        CovType::Hc2,
        CovType::Hc3,
    ] {
        let settings = Settings {
            cov_type: cov_type.clone(),
            ..Settings::default()
        };
        assert!(
            matches!(
                fit(&step, settings.clone()),
                Err(CausalError::Common(CommonError::PerfectFit))
            ),
            "{cov_type:?}"
        );
        if cov_type != CovType::Nn {
            assert!(
                matches!(
                    fit(&linear, settings),
                    Err(CausalError::Common(CommonError::PerfectFit))
                ),
                "{cov_type:?}"
            );
        }
    }
    // `nn`の残差は隣との差なので、傾きがあれば0にならない。
    assert!(fit(&linear, Settings::default()).is_ok());
}

#[test]
fn hc2_and_hc3_reject_an_observation_with_leverage_one() {
    // 左の`b`の窓は値が3つで、1つしかない値の観測は局所2次が必ず通る。
    let left = [-1.0, -1.0, -2.0, -2.0, -3.0];
    let data = sides(&left, &ENOUGH);
    for cov_type in [CovType::Hc2, CovType::Hc3] {
        let result = fit(
            &data,
            Settings {
                cov_type,
                ..settings()
            },
        );
        assert!(matches!(
            result,
            Err(CausalError::Common(CommonError::UnitLeverage {
                n_affected: 1,
                first_row: 4,
            }))
        ));
    }
    fit(
        &data,
        Settings {
            cov_type: CovType::Hc0,
            ..settings()
        },
    )
    .unwrap();
}

/// 右の`h`の窓は値が2つで、閾値の値では`y`が一定。切片はその平均で、ばらつくもう1つの値の重みは
/// 丸め誤差になるので、残差が0でなくても通常の行の標準誤差は0（`b`の窓のロバスト行は0でない）。
#[test]
fn a_standard_error_that_is_zero_up_to_rounding_is_a_perfect_fit() {
    let data = Data {
        running: vec![
            -0.4, -0.3, -0.2, -0.1, -0.35, 0.0, 0.0, 0.0, 0.7, 0.7, 1.5, 2.0, 2.5,
        ],
        y: vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 1.7, 0.2, 2.9, 0.4,
        ],
    };
    let result = fit(
        &data,
        Settings {
            cutoff: 0.0,
            bandwidth: 1.0,
            bias_bandwidth: 10.0,
            cov_type: CovType::Hc0,
            ..Settings::default()
        },
    );
    assert!(
        matches!(result, Err(CausalError::Common(CommonError::PerfectFit))),
        "{result:?}"
    );
}

/// 2つの値が丸めでしか違わないと、異なる値の数は足りても当てはめられない。
#[test]
fn values_that_differ_only_by_rounding_cannot_be_fitted() {
    let (a, b) = (-0.3, -(0.1 + 0.2));
    assert!(a != b);
    let result = fit(
        &sides(&[a, b, a, b, -2.0], &ENOUGH),
        Settings {
            bandwidth: 0.5,
            ..settings()
        },
    );
    // 右の窓は`h = 0.5`に観測が無いので、左が先に失敗する。
    assert!(
        matches!(
            result,
            Err(CausalError::WindowValuesNearlyTied {
                side: "left",
                option: "bandwidth",
            })
        ),
        "{result:?}"
    );
}

/// 観測が係数の数+1、異なる値が係数の数ちょうどなら推定できる。
#[test]
fn the_smallest_windows_are_accepted() {
    let data = sides(&[-1.0, -1.0, -2.0, -3.0], &[1.0, 2.0, 2.0, 3.0]);
    for cov_type in [CovType::Nn, CovType::Hc0, CovType::Hc1] {
        let settings = Settings {
            cov_type,
            // `h`の窓は左右とも3観測・2つの値、`b`の窓は4観測・3つの値。
            bandwidth: 2.5,
            ..settings()
        };
        fit(&data, settings).unwrap();
    }
}

#[test]
fn a_window_without_observations_is_rejected() {
    let result = fit(
        &sides(&[-5.0, -6.0, -7.0, -8.0], &ENOUGH),
        Settings {
            bandwidth: 2.0,
            ..settings()
        },
    );
    assert!(matches!(
        result,
        Err(CausalError::WindowObservationsInsufficient {
            side: "left",
            option: "bandwidth",
            n_obs: 0,
            ..
        })
    ));
}

#[test]
fn a_local_quadratic_needs_larger_windows() {
    let quadratic = Settings {
        order: PolynomialOrder::Quadratic,
        ..settings()
    };
    let five = [-1.0, -2.0, -3.0, -4.0, -5.0];
    let result = fit(&sides(&five[..3], &five_positive()), quadratic.clone());
    assert!(matches!(
        result,
        Err(CausalError::WindowObservationsInsufficient {
            option: "bandwidth",
            n_obs: 3,
            min_obs: 4,
            ..
        })
    ));
    let result = fit(&sides(&five[..4], &five_positive()), quadratic.clone());
    assert!(matches!(
        result,
        Err(CausalError::WindowObservationsInsufficient {
            option: "bias_bandwidth",
            n_obs: 4,
            min_obs: 5,
            ..
        })
    ));
    let result = fit(
        &sides(&[-1.0, -1.0, -2.0, -3.0, -3.0], &five_positive()),
        quadratic,
    );
    assert!(matches!(
        result,
        Err(CausalError::WindowDistinctValuesInsufficient {
            option: "bias_bandwidth",
            n_unique: 3,
            min_unique: 4,
            ..
        })
    ));
}

fn five_positive() -> [f64; 5] {
    [1.0, 2.0, 3.0, 4.0, 5.0]
}

/// `y`が`running`の2次式なら、局所2次のロバスト行の残差だけが0になる。
#[test]
fn a_perfect_fit_of_the_robust_row_alone_is_rejected() {
    let mut data = data();
    data.y = data.running.iter().map(|&x| x * x).collect();
    let settings = Settings {
        cov_type: CovType::Hc0,
        ..Settings::default()
    };
    assert!(matches!(
        fit(&data, settings),
        Err(CausalError::Common(CommonError::PerfectFit))
    ));
    fit(&data, Settings::default()).unwrap();
}

/// 通常の当てはめ（`h`の窓）だけでてこ比が1になる観測を、左右の両方で数える。
#[test]
fn leverage_one_in_the_main_fit_is_reported_over_both_sides() {
    // `h = 1`の窓は、左は値-1の3観測と値-0.5の1観測、右は値1の3観測と値0.5の1観測。1つしかない
    // 値の観測は直線が必ず通る。`b`の窓には値がもう1つ以上あるので、局所2次では通らない。
    let data = sides(
        &[-1.0, -1.0, -1.0, -0.5, -2.0, -2.5, -3.0],
        &[1.0, 1.0, 1.0, 0.5, 2.0, 2.5, 3.0],
    );
    let settings = Settings {
        cov_type: CovType::Hc2,
        kernel: Kernel::Uniform,
        bandwidth: 1.0,
        ..settings()
    };
    assert!(matches!(
        fit(&data, settings),
        Err(CausalError::Common(CommonError::UnitLeverage {
            n_affected: 2,
            first_row: 3,
        }))
    ));
}

fn automatic(cov_type: CovType) -> Settings {
    Settings {
        automatic: true,
        cov_type,
        ..settings()
    }
}

/// 自動選択の最初の段は、局所線形なら片側に6観測（4次の当てはめの係数の数+1）が要る。
#[test]
fn the_selection_fails_when_a_side_cannot_carry_the_preliminary_fits() {
    let enough = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let few = [-1.0, -2.0, -3.0, -4.0, -5.0];
    let result = fit(&sides(&few, &enough), automatic(CovType::Nn));
    assert!(
        matches!(
            result,
            Err(CausalError::BandwidthSelectionFailed { side: "left", .. })
        ),
        "{result:?}"
    );
}

#[test]
fn the_selection_fails_when_the_running_variable_has_too_few_values() {
    let running = [-2.0, -1.0, -2.0, -1.0, -2.0, -1.0, -2.0, -1.0];
    let result = fit(
        &sides(&running, &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]),
        automatic(CovType::Hc0),
    );
    assert!(
        matches!(
            result,
            Err(CausalError::BandwidthSelectionFailed {
                side: "left",
                n_unique: 2,
                ..
            })
        ),
        "{result:?}"
    );
}

/// 閾値の近くに観測が無いと、選ばれた幅の窓が空になることがある。利用者は幅を指定していないので、
/// 手動指定の窓のエラーではなく選択の失敗になる。
#[test]
fn a_selected_bandwidth_narrower_than_a_gap_is_a_selection_failure() {
    let result = fit(
        &donut_data(),
        Settings {
            automatic: true,
            ..Settings::default()
        },
    );
    assert!(
        matches!(
            result,
            Err(CausalError::BandwidthSelectionFailed { n_obs: 0, .. })
        ),
        "{result:?}"
    );
}

#[test]
fn the_selection_reports_an_outcome_without_noise_as_a_perfect_fit() {
    let mut data = data();
    data.y = data
        .running
        .iter()
        .map(|&x| if x >= 0.1 { 1.0 } else { 0.0 })
        .collect();
    for cov_type in [CovType::Nn, CovType::Hc0, CovType::Hc3] {
        let result = fit(
            &data,
            Settings {
                automatic: true,
                cov_type: cov_type.clone(),
                ..Settings::default()
            },
        );
        assert!(
            matches!(result, Err(CausalError::Common(CommonError::PerfectFit))),
            "{cov_type:?} {result:?}"
        );
    }
}

/// 片側の`running`が全部閾値ちょうどだと、当てはめる傾きがない。
#[test]
fn the_selection_fails_when_a_side_sits_at_the_cutoff() {
    let running: Vec<f64> = (1..=10).map(|i| -f64::from(i)).chain([0.0; 8]).collect();
    let data = Data {
        y: (0..18).map(|i| f64::from(i % 5)).collect(),
        running,
    };
    let result = fit(&data, automatic(CovType::Nn));
    assert!(
        matches!(
            result,
            Err(CausalError::BandwidthSelectionFailed {
                side: "right",
                n_unique: 1,
                ..
            })
        ),
        "{result:?}"
    );
}

#[test]
fn the_selection_reports_a_constant_outcome_as_a_perfect_fit() {
    let mut data = data();
    data.y = vec![2.5; data.y.len()];
    let result = fit(&data, automatic(CovType::Hc0));
    assert!(
        matches!(result, Err(CausalError::Common(CommonError::PerfectFit))),
        "{result:?}"
    );
}

/// 途中の当てはめでてこ比が1の観測は、入力の行番号で報告する。左は値が4つで、1行しかない値の
/// 観測を最初の段の3次の当てはめが必ず通る。
#[test]
fn the_selection_reports_leverage_one_with_the_input_row() {
    let left = [-1.0, -1.0, -1.0, -2.0, -0.5, -2.0, -2.0, -3.0, -3.0, -3.0];
    let right: Vec<f64> = (1..=9).map(|i| f64::from(i) * 0.25).collect();
    let result = fit(&sides(&left, &right), automatic(CovType::Hc2));
    assert!(
        matches!(
            result,
            Err(CausalError::Common(CommonError::UnitLeverage {
                n_affected: 1,
                first_row: 4,
            }))
        ),
        "{result:?}"
    );
}
