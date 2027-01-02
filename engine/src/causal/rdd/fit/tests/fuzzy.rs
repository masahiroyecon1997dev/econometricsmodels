//! fuzzy（実際の処置の列がある推定）。
//!
//! 参照値はR `rdrobust` 4.1.4の`fuzzy`。行は`coef`・`tau_T`の1行目と3行目。データは`reference.rs`の
//! 冒頭の`i`・`x`・`noise`・`tied`・`clustered`に、次を足したもの。
//!
//! ```r
//! u <- (i * 0.5698402909980532) %% 1
//! base <- 0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + 0.6 * noise * (1 + abs(x))
//! tr <- as.numeric(u < ifelse(x >= 0.1, 0.8 - 0.1 * x, 0.2 + 0.1 * x))
//! y <- base + tr
//! rare <- as.numeric(u < ifelse(x >= 0.1, 0.6, 0.05))  # 閾値の下の処置がまれ
//! onesided <- as.numeric(x >= 0.1 & u < 0.7)     # 閾値の下は誰も処置されない
//! full_above <- as.numeric(x >= 0.1 | u < 0.3)   # 閾値の上は全員が処置される
//! rdrobust(y, x, c = cutoff, fuzzy = tr, h = h, b = b, p = p, kernel = kernel, vce = vce)
//! ```
//!
//! `AUTO_`で始まる参照値は`h`と`b`を渡さずに得た。`CLUSTER`は`vce = "cr1", cluster = i %% 29`。

use super::{Expected, assert_close};
use crate::causal::common::CausalError;
use crate::causal::rdd::test_support::{
    Data, Settings, clustered_data, data, fit, fit_with, fuzzy_data, partial_compliance, tied_data,
};
use crate::causal::rdd::{
    CovType, Kernel, PolynomialOrder, RddEstimator, RddFirstStageRow, TreatedSide,
};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

/// 各要素は順に`conventional`・`robust`の行。
struct FirstStageExpected {
    estimate: [f64; 2],
    std_error: [f64; 2],
    p_value: [f64; 2],
    conf_low: [f64; 2],
    conf_high: [f64; 2],
}

struct FuzzyExpected {
    main: Expected,
    first_stage: FirstStageExpected,
}

fn first_stage_rows(result: &RddEstimator) -> [RddFirstStageRow; 2] {
    let first_stage = result.first_stage().expect("the design is fuzzy");
    [first_stage.conventional, first_stage.robust]
}

fn check_fuzzy(data: &Data, treated: &[f64], settings: Settings, expected: &FuzzyExpected) {
    let result = fit_with(data, Some(treated), settings).expect("the reference case is estimable");
    let reference = &expected.main;
    for (i, row) in [result.conventional(), result.robust()].iter().enumerate() {
        assert_close(row.estimate, reference.estimate[i], "estimate");
        assert_close(row.std_error, reference.std_error[i], "std_error");
        assert_eq!(row.inference.stat, row.estimate / row.std_error);
        assert_close(row.inference.p_value, reference.p_value[i], "p_value");
        assert_close(row.inference.conf_low, reference.conf_low[i], "conf_low");
        assert_close(row.inference.conf_high, reference.conf_high[i], "conf_high");
    }
    let bandwidths = result.bandwidths();
    assert_close(bandwidths.bandwidth(), reference.bandwidths[0], "bandwidth");
    assert_close(
        bandwidths.bias_bandwidth(),
        reference.bandwidths[1],
        "bias_bandwidth",
    );
    for (actual, expected) in [
        (result.n_obs_by_side(), reference.n_obs),
        (result.n_effective(), reference.n_effective),
        (result.n_unique(), reference.n_unique),
    ] {
        assert_eq!([actual.left, actual.right], expected);
    }
    let reference = &expected.first_stage;
    for (i, row) in first_stage_rows(&result).iter().enumerate() {
        let inference = row.inference.expect("the first stage is testable");
        assert_close(row.estimate, reference.estimate[i], "first stage estimate");
        assert_close(
            row.std_error,
            reference.std_error[i],
            "first stage std_error",
        );
        assert_eq!(inference.stat, row.estimate / row.std_error);
        assert_close(
            inference.p_value,
            reference.p_value[i],
            "first stage p_value",
        );
        assert_close(
            inference.conf_low,
            reference.conf_low[i],
            "first stage conf_low",
        );
        assert_close(
            inference.conf_high,
            reference.conf_high[i],
            "first stage conf_high",
        );
    }
}

fn clusters() -> CovType {
    let labels: Vec<String> = (0..160).map(|i| (i % 29).to_string()).collect();
    CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&labels)),
    }
}

fn given(cov_type: CovType) -> Settings {
    Settings {
        cov_type,
        ..Settings::default()
    }
}

fn automatic(cov_type: CovType) -> Settings {
    Settings {
        automatic: true,
        cov_type,
        ..Settings::default()
    }
}

#[test]
fn estimates_and_variances_match_rdrobust() {
    let (data, treated) = partial_compliance();
    let wide_h = Settings {
        bandwidth: 0.6,
        bias_bandwidth: 0.4,
        ..Settings::default()
    };
    let quadratic = Settings {
        order: PolynomialOrder::Quadratic,
        bandwidth: 0.6,
        bias_bandwidth: 0.8,
        ..Settings::default()
    };
    let kernel = |kernel| Settings {
        kernel,
        ..Settings::default()
    };
    let below = Settings {
        treated_side: TreatedSide::Below,
        ..Settings::default()
    };
    for (settings, expected) in [
        (given(CovType::Nn), &NN),
        (given(CovType::Hc0), &HC0),
        (given(CovType::Hc1), &HC1),
        (given(CovType::Hc2), &HC2),
        (given(CovType::Hc3), &HC3),
        (given(clusters()), &CLUSTER),
        (wide_h, &WIDE_H),
        (quadratic, &QUADRATIC),
        (kernel(Kernel::Epanechnikov), &EPANECHNIKOV),
        (kernel(Kernel::Uniform), &UNIFORM),
        (below, &BELOW),
    ] {
        check_fuzzy(&data, &treated, settings, expected);
    }
}

#[test]
fn the_selected_bandwidths_match_rdrobust() {
    let (data, treated) = partial_compliance();
    let quadratic = Settings {
        order: PolynomialOrder::Quadratic,
        ..automatic(CovType::Nn)
    };
    let kernel = |kernel| Settings {
        kernel,
        ..automatic(CovType::Nn)
    };
    let below = Settings {
        treated_side: TreatedSide::Below,
        ..automatic(CovType::Nn)
    };
    for (settings, expected) in [
        (automatic(CovType::Nn), &AUTO_NN),
        (automatic(CovType::Hc0), &AUTO_HC0),
        (automatic(CovType::Hc1), &AUTO_HC1),
        (automatic(CovType::Hc2), &AUTO_HC2),
        (automatic(CovType::Hc3), &AUTO_HC3),
        (automatic(clusters()), &AUTO_CLUSTER),
        (quadratic, &AUTO_QUADRATIC),
        (kernel(Kernel::Epanechnikov), &AUTO_EPANECHNIKOV),
        (kernel(Kernel::Uniform), &AUTO_UNIFORM),
        (below, &AUTO_BELOW),
    ] {
        check_fuzzy(&data, &treated, settings, expected);
    }
}

#[test]
fn the_selected_bandwidths_match_rdrobust_for_combined_settings() {
    let (data, treated) = partial_compliance();
    let quadratic = |cov_type| Settings {
        order: PolynomialOrder::Quadratic,
        ..automatic(cov_type)
    };
    let below = Settings {
        treated_side: TreatedSide::Below,
        ..automatic(CovType::Hc1)
    };
    let epanechnikov = Settings {
        kernel: Kernel::Epanechnikov,
        ..automatic(CovType::Hc0)
    };
    let uniform = Settings {
        kernel: Kernel::Uniform,
        ..automatic(CovType::Hc3)
    };
    for (settings, expected) in [
        (quadratic(CovType::Hc2), &AUTO_QUADRATIC_HC2),
        (quadratic(clusters()), &AUTO_QUADRATIC_CLUSTER),
        (below, &AUTO_BELOW_HC1),
        (epanechnikov, &AUTO_EPANECHNIKOV_HC0),
        (uniform, &AUTO_UNIFORM_HC3),
    ] {
        check_fuzzy(&data, &treated, settings, expected);
    }
    let tied = Data {
        y: data.y.clone(),
        running: tied_data().running,
    };
    check_fuzzy(&tied, &treated, automatic(CovType::Hc0), &AUTO_TIED_HC0);
}

/// 閾値の下で処置される観測が数件しかないデータ（処置の水準が0に近く、線形化の重みが大きい）。
#[test]
fn the_selected_bandwidths_match_rdrobust_with_rare_take_up() {
    let (data, treated) = fuzzy_data(|x, u| u < if x >= 0.1 { 0.6 } else { 0.05 });
    check_fuzzy(&data, &treated, automatic(CovType::Nn), &AUTO_RARE);
}

#[test]
fn the_selected_bandwidths_match_rdrobust_with_tied_values() {
    let (data, treated) = partial_compliance();
    for (running, expected) in [
        (tied_data().running, &AUTO_TIED),
        (clustered_data().running, &AUTO_MASS_POINTS),
    ] {
        let data = Data {
            y: data.y.clone(),
            running,
        };
        check_fuzzy(&data, &treated, automatic(CovType::Nn), expected);
    }
}

/// `nu = 0`の線形化は片側の水準を使うので、選ぶ`h`は`y`の原点に依る（`rdrobust`と同じ）。
#[test]
fn the_selected_bandwidth_depends_on_the_level_of_the_outcome_as_in_rdrobust() {
    let (mut data, treated) = partial_compliance();
    for y in &mut data.y {
        *y += 100.0;
    }
    check_fuzzy(&data, &treated, automatic(CovType::Nn), &AUTO_SHIFTED);
    let (shifted, original) = (&AUTO_SHIFTED.main.bandwidths, &AUTO_NN.main.bandwidths);
    assert!((shifted[0] / original[0] - 1.0).abs() > 1e-3);
    assert_close(shifted[1], original[1], "bias_bandwidth");
}

/// 処置の0と1を入れ替えると線形化する水準が変わるので、`h`だけが変わる（`rdrobust`と同じ）。
#[test]
fn relabelling_the_treatment_changes_only_the_selected_h_as_in_rdrobust() {
    let (data, treated) = partial_compliance();
    let relabelled: Vec<f64> = treated.iter().map(|t| 1.0 - t).collect();
    check_fuzzy(&data, &relabelled, automatic(CovType::Nn), &AUTO_RELABELLED);
    let (other, original) = (&AUTO_RELABELLED.main.bandwidths, &AUTO_NN.main.bandwidths);
    assert!((other[0] / original[0] - 1.0).abs() > 1e-3);
    assert_close(other[1], original[1], "bias_bandwidth");
}

/// 片側の全観測で処置が一定なら、帯域幅はsharpとして選ぶ。
#[test]
fn a_side_with_full_compliance_uses_the_sharp_bandwidths() {
    let one_sided: fn(f64, f64) -> bool = |x, u| x >= 0.1 && u < 0.7;
    let full_above: fn(f64, f64) -> bool = |x, u| x >= 0.1 || u < 0.3;
    for (takes, expected) in [(one_sided, &AUTO_ONE_SIDED), (full_above, &AUTO_FULL_ABOVE)] {
        let (data, treated) = fuzzy_data(takes);
        check_fuzzy(&data, &treated, automatic(CovType::Nn), expected);
        let sharp = fit(&data, automatic(CovType::Nn)).unwrap();
        let fuzzy = fit_with(&data, Some(&treated), automatic(CovType::Nn)).unwrap();
        assert_eq!(fuzzy.bandwidths(), sharp.bandwidths());
    }
}

/// 閾値のどちら側かで処置が決まると、主な結果はsharpと同じで、第1段階は検定できない。
#[test]
fn full_compliance_on_both_sides_gives_the_sharp_result_without_a_first_stage_test() {
    let (data, treated) = fuzzy_data(|x, _| x >= 0.1);
    let below = fuzzy_data(|x, _| x <= 0.1);
    for automatic in [false, true] {
        for cov_type in [CovType::Nn, CovType::Hc0, CovType::Hc3, clusters()] {
            for (data, treated, treated_side) in [
                (&data, &treated, TreatedSide::Above),
                (&below.0, &below.1, TreatedSide::Below),
            ] {
                let settings = Settings {
                    automatic,
                    treated_side,
                    cov_type: cov_type.clone(),
                    ..Settings::default()
                };
                let sharp = fit(data, settings.clone()).unwrap();
                let fuzzy = fit_with(data, Some(treated), settings).unwrap();
                assert_eq!(fuzzy.bandwidths(), sharp.bandwidths());
                for (fuzzy, sharp) in [
                    (fuzzy.conventional(), sharp.conventional()),
                    (fuzzy.robust(), sharp.robust()),
                ] {
                    assert_close(fuzzy.estimate, sharp.estimate, "estimate");
                    assert_close(fuzzy.std_error, sharp.std_error, "std_error");
                }
                for row in first_stage_rows(&fuzzy) {
                    assert_eq!(row.estimate, 1.0);
                    assert_eq!(row.std_error, 0.0);
                    assert!(row.inference.is_none());
                }
            }
        }
    }
}

/// `h`の窓の中だけで処置が決まる場合は、通常の行だけが検定できない。
#[test]
fn a_first_stage_row_without_variation_in_its_window_has_no_test() {
    let (data, mut treated) = fuzzy_data(|x, _| x >= 0.1);
    // 閾値0.1の下側で、`h = 0.4`の外、`b = 0.6`の中の1行を処置ありにする。
    let row = (0..data.running.len())
        .find(|&i| (-0.45..-0.35).contains(&data.running[i]))
        .expect("the data has a row just outside h");
    treated[row] = 1.0;
    let result = fit_with(&data, Some(&treated), given(CovType::Hc0)).unwrap();
    let sharp = fit(&data, given(CovType::Hc0)).unwrap();
    assert_close(
        result.conventional().std_error,
        sharp.conventional().std_error,
        "std_error",
    );
    let [conventional, robust] = first_stage_rows(&result);
    assert_eq!((conventional.estimate, conventional.std_error), (1.0, 0.0));
    assert!(conventional.inference.is_none());
    assert!(robust.std_error > 0.0 && robust.inference.is_some());
}

/// fuzzyの各量は、sharpの当てはめ3つ（`y`・処置・比の周りで線形化した値）で書ける。分散の種類・
/// 次数・カーネル・向き・2つの幅の大小の全ての組で調べる。
#[test]
fn the_fuzzy_result_is_made_of_sharp_fits() {
    let (data, treated) = partial_compliance();
    let cov_types = [
        CovType::Nn,
        CovType::Hc0,
        CovType::Hc1,
        CovType::Hc2,
        CovType::Hc3,
        clusters(),
    ];
    let kernels = [Kernel::Triangular, Kernel::Epanechnikov, Kernel::Uniform];
    let widths = [
        (PolynomialOrder::Linear, 0.4, 0.6),
        (PolynomialOrder::Linear, 0.6, 0.4),
        (PolynomialOrder::Quadratic, 0.6, 0.8),
        (PolynomialOrder::Quadratic, 0.8, 0.6),
    ];
    for cov_type in &cov_types {
        for kernel in kernels {
            for (order, bandwidth, bias_bandwidth) in widths {
                for treated_side in [TreatedSide::Above, TreatedSide::Below] {
                    let settings = Settings {
                        cov_type: cov_type.clone(),
                        kernel,
                        order,
                        bandwidth,
                        bias_bandwidth,
                        treated_side,
                        ..Settings::default()
                    };
                    check_made_of_sharp_fits(&data, &treated, settings);
                }
            }
        }
    }
}

fn check_made_of_sharp_fits(data: &Data, treated: &[f64], settings: Settings) {
    let treatment = Data {
        y: treated.to_vec(),
        running: data.running.clone(),
    };
    let fuzzy = fit_with(data, Some(treated), settings.clone()).unwrap();
    let outcome = fit(data, settings.clone()).unwrap();
    let take_up = fit(&treatment, settings.clone()).unwrap();
    let [conventional, robust] = first_stage_rows(&fuzzy);
    for (first_stage, sharp) in [
        (conventional, take_up.conventional()),
        (robust, take_up.robust()),
    ] {
        assert_eq!(first_stage.estimate, sharp.estimate);
        assert_eq!(first_stage.std_error, sharp.std_error);
    }
    let ratio = fuzzy.conventional().estimate;
    assert_close(
        ratio,
        outcome.conventional().estimate / take_up.conventional().estimate,
        "ratio",
    );
    let linearized = Data {
        y: data
            .y
            .iter()
            .zip(treated)
            .map(|(y, t)| (y - ratio * t) / conventional.estimate)
            .collect(),
        running: data.running.clone(),
    };
    let linearized = fit(&linearized, settings).unwrap();
    assert_close(
        fuzzy.conventional().std_error,
        linearized.conventional().std_error,
        "std_error",
    );
    assert_close(
        fuzzy.robust().std_error,
        linearized.robust().std_error,
        "robust std_error",
    );
    assert_close(
        fuzzy.robust().estimate,
        ratio + linearized.robust().estimate,
        "robust estimate",
    );
}

/// `y`の水準と単位を変えても、帯域幅を指定したfuzzyは単位だけが変わる（水準の大きい`y`の桁落ちの
/// 回帰ガード）。
#[test]
fn a_large_level_of_the_outcome_does_not_lose_precision() {
    let (data, treated) = partial_compliance();
    let moved = Data {
        y: data.y.iter().map(|y| 1e9 + 4.0 * y).collect(),
        running: data.running.clone(),
    };
    for cov_type in [CovType::Nn, CovType::Hc0, CovType::Hc3, clusters()] {
        let a = fit_with(&data, Some(&treated), given(cov_type.clone())).unwrap();
        let b = fit_with(&moved, Some(&treated), given(cov_type.clone())).unwrap();
        for (a, b) in [
            (a.conventional(), b.conventional()),
            (a.robust(), b.robust()),
        ] {
            assert!(
                (b.estimate / (4.0 * a.estimate) - 1.0).abs() < 1e-6,
                "{cov_type:?}"
            );
            assert!(
                (b.std_error / (4.0 * a.std_error) - 1.0).abs() < 1e-6,
                "{cov_type:?}"
            );
        }
    }
}

/// `b`の窓だけにある観測の値が桁違いでも、`conventional`の行は変わらない（線形化した値の丸め誤差の
/// 尺度を`h`の窓から取る）。
#[test]
fn an_observation_only_in_the_bias_window_leaves_the_conventional_fuzzy_row_unchanged() {
    let (base, treated) = partial_compliance();
    let far = (0..base.running.len())
        .filter(|&i| {
            let d = 0.1 - base.running[i];
            d > 0.4 && d < 0.59
        })
        .max_by(|&a, &b| base.running[b].total_cmp(&base.running[a]))
        .unwrap();
    for value in [1e12, 1e15, 9.99e20] {
        let mut moved = Data {
            y: base.y.clone(),
            running: base.running.clone(),
        };
        moved.y[far] = value;
        for cov_type in [CovType::Hc0, CovType::Hc1, CovType::Hc2, CovType::Hc3] {
            let original = fit_with(&base, Some(&treated), given(cov_type.clone())).unwrap();
            let result = fit_with(&moved, Some(&treated), given(cov_type.clone())).unwrap();
            assert_eq!(
                result.conventional(),
                original.conventional(),
                "{cov_type:?} {value:e}"
            );
        }
    }
}

/// 処置の0と1を入れ替えると、効果と第1段階の符号が反転し、標準誤差は変わらない。
#[test]
fn relabelling_the_treatment_flips_the_signs() {
    let (data, treated) = partial_compliance();
    let relabelled: Vec<f64> = treated.iter().map(|t| 1.0 - t).collect();
    let original = fit_with(&data, Some(&treated), given(CovType::Nn)).unwrap();
    let other = fit_with(&data, Some(&relabelled), given(CovType::Nn)).unwrap();
    for (a, b) in [
        (original.conventional(), other.conventional()),
        (original.robust(), other.robust()),
    ] {
        assert_close(b.estimate, -a.estimate, "estimate");
        assert_close(b.std_error, a.std_error, "std_error");
    }
    for (a, b) in first_stage_rows(&original)
        .iter()
        .zip(first_stage_rows(&other))
    {
        assert_close(b.estimate, -a.estimate, "first stage estimate");
        assert_close(b.std_error, a.std_error, "first stage std_error");
    }
}

#[test]
fn a_treatment_without_a_jump_is_rejected() {
    // 全員が同じ処置。帯域幅の自動選択はsharpとして通り、第1段階で分かる。
    let (data, _) = partial_compliance();
    for value in [0.0, 1.0] {
        let treated = vec![value; data.y.len()];
        for settings in [given(CovType::Nn), automatic(CovType::Nn)] {
            assert!(matches!(
                fit_with(&data, Some(&treated), settings),
                Err(CausalError::FirstStageJumpZero { column }) if column == "enrolled"
            ));
        }
    }
    // 処置が閾値の左右で対称なら、処置にばらつきがあっても段差は丸め誤差の範囲で0。
    let half: Vec<f64> = (1..=40).map(|i| f64::from(i) / 41.0).collect();
    let running: Vec<f64> = half.iter().map(|x| -x).chain(half.clone()).collect();
    let pattern = (0..40).map(|i| f64::from(u8::from(i % 3 == 0)));
    let treated: Vec<f64> = pattern.clone().chain(pattern).collect();
    let y: Vec<f64> = (0..80).map(|i| f64::from(i * 7 % 13)).collect();
    let settings = Settings {
        cutoff: 0.0,
        ..given(CovType::Hc0)
    };
    assert!(matches!(
        fit_with(&Data { y, running }, Some(&treated), settings),
        Err(CausalError::FirstStageJumpZero { .. })
    ));
}

/// 観測が多いと段差の丸め誤差が大きくなるが、数学的に0の段差はエラーになる。
#[test]
fn a_jump_that_is_zero_is_rejected_with_many_observations() {
    // 左右で処置の並びが同じ。
    for per_value in [300_usize, 3000] {
        let mut running = Vec::new();
        let mut treated = Vec::new();
        for side in [-1.0, 1.0] {
            for value in 1..=5 {
                for k in 0..per_value {
                    running.push(side * f64::from(value) / 10.0);
                    treated.push(f64::from(u8::from(k % 3 == 0)));
                }
            }
        }
        let y = (0..running.len()).map(|i| (i * 7 % 13) as f64).collect();
        let settings = Settings {
            cutoff: 0.0,
            bandwidth: 0.45,
            ..given(CovType::Hc0)
        };
        let result = fit_with(&Data { y, running }, Some(&treated), settings);
        assert!(
            matches!(result, Err(CausalError::FirstStageJumpZero { .. })),
            "{per_value}: {result:?}"
        );
    }
}

/// 片側の全体では処置にばらつきがあっても、閾値の近くで一定なら、比を線形化できず自動選択は
/// 失敗する。帯域幅を指定すれば推定できる。
#[test]
fn the_selection_fails_when_the_treatment_is_constant_near_the_cutoff() {
    let (data, _) = partial_compliance();
    for (flat_side, value) in [
        ("left", false),
        ("left", true),
        ("right", false),
        ("right", true),
    ] {
        let treated: Vec<f64> = (0..)
            .zip(&data.running)
            .map(|(i, &x): (i32, &f64)| {
                let takes = if (x >= 0.1) == (flat_side == "right") {
                    // 閾値から遠い数行だけが、近くと違う処置。
                    let far = (x - 0.1).abs() > 0.85 && i % 2 == 0;
                    far != value
                } else {
                    i % 3 != 0
                };
                f64::from(u8::from(takes))
            })
            .collect();
        let result = fit_with(&data, Some(&treated), automatic(CovType::Nn));
        assert!(
            matches!(
                result,
                Err(CausalError::BandwidthSelectionTreatmentVariationInsufficient {
                    ref column,
                    side,
                }) if column == "enrolled" && side == flat_side
            ),
            "{flat_side} {value}: {result:?}"
        );
        let wide = Settings {
            bandwidth: 1.2,
            bias_bandwidth: 1.2,
            ..given(CovType::Nn)
        };
        assert!(fit_with(&data, Some(&treated), wide).is_ok());
    }
}

/// `y`が処置と`running`の一次式だけで決まると、線形化した値は丸め誤差しか残らない。
#[test]
fn an_outcome_determined_by_the_treatment_is_a_perfect_fit() {
    let (data, treated) = partial_compliance();
    for slope in [0.0, 0.3] {
        let y: Vec<f64> = treated
            .iter()
            .zip(&data.running)
            .map(|(t, x)| 0.7 + 0.1 * t + slope * x)
            .collect();
        let data = Data {
            y,
            running: data.running.clone(),
        };
        for cov_type in [CovType::Nn, CovType::Hc0, clusters()] {
            // `nn`の残差は傾きがあると0にならない。
            if cov_type == CovType::Nn && slope != 0.0 {
                continue;
            }
            for settings in [given(cov_type.clone()), automatic(cov_type.clone())] {
                assert!(matches!(
                    fit_with(&data, Some(&treated), settings),
                    Err(CausalError::Common(CommonError::PerfectFit))
                ));
            }
        }
    }
}

#[test]
fn a_fuzzy_design_reports_the_cluster_counts_and_the_confidence_level() {
    let (data, treated) = partial_compliance();
    let settings = Settings {
        confidence_level: 0.9,
        ..given(clusters())
    };
    let result = fit_with(&data, Some(&treated), settings.clone()).unwrap();
    assert_eq!(result.n_clusters(), Some(29));
    let sharp = fit(&data, settings).unwrap();
    assert_eq!(result.n_effective_clusters(), sharp.n_effective_clusters());
    // 正規分布の90%の区間の半幅。
    let z = 1.644_853_626_951_472_2;
    let [conventional, _] = first_stage_rows(&result);
    for (estimate, std_error, inference) in [
        (
            result.conventional().estimate,
            result.conventional().std_error,
            result.conventional().inference,
        ),
        (
            conventional.estimate,
            conventional.std_error,
            conventional.inference.expect("the first stage is testable"),
        ),
    ] {
        assert_close(inference.conf_high, estimate + z * std_error, "conf_high");
        assert_close(inference.conf_low, estimate - z * std_error, "conf_low");
    }
}

/// 第1段階が弱いと、比の丸め誤差が増幅されて線形化した値に残る。
#[test]
fn an_outcome_determined_by_a_weak_treatment_is_a_perfect_fit() {
    let n = 20_000;
    let running: Vec<f64> = (0..n)
        .map(|i| 2.0 * (f64::from(i) * 0.618_033_988_749_894_9).fract() - 1.0)
        .collect();
    let treated: Vec<f64> = (0..n)
        .map(|i| {
            f64::from(u8::from(
                (f64::from(i) * 0.569_840_290_998_053_2).fract() < 0.5,
            ))
        })
        .collect();
    let y = treated.iter().map(|t| 0.7 + 0.1 * t).collect();
    let result = fit_with(&Data { y, running }, Some(&treated), given(CovType::Hc0));
    assert!(
        matches!(result, Err(CausalError::Common(CommonError::PerfectFit))),
        "{result:?}"
    );
}

#[test]
fn a_sharp_design_has_no_first_stage() {
    let result = fit(&data(), given(CovType::Nn)).unwrap();
    assert!(result.first_stage().is_none());
}

const NN: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.147969906219617, 1.0667524474173793],
        std_error: [0.2803006069272256, 0.3409237664739807],
        p_value: [4.212662034482884e-05, 0.0017539883775474481],
        conf_low: [0.5985908117975365, 0.3985541436546334],
        conf_high: [1.6973490006416974, 1.7349507511801252],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.44833993281596723, 0.4116039960176473],
        std_error: [0.3059905045497972, 0.36113599148566006],
        p_value: [0.14286400146094166, 0.2543913356503485],
        conf_low: [-0.15139043571287475, -0.29620954081540984],
        conf_high: [1.0480703013448092, 1.1194175328507043],
    },
};

const HC0: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.147969906219617, 1.0667524474173793],
        std_error: [0.23640557923458158, 0.28239173190970646],
        p_value: [1.1982056761068975e-06, 0.00015837069999915704],
        conf_low: [0.6846234851755071, 0.5132748233424644],
        conf_high: [1.6113163272637268, 1.6202300714922941],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.44833993281596723, 0.4116039960176473],
        std_error: [0.24399904847820308, 0.2893517911611104],
        p_value: [0.06614114507040733, 0.15488007566639916],
        conf_low: [-0.02988941446335336, -0.15551509352028414],
        conf_high: [0.9265692800952878, 0.9787230855555787],
    },
};

const HC1: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.147969906219617, 1.0667524474173793],
        std_error: [0.24417977905185584, 0.29175743373098917],
        p_value: [2.584714403882744e-06, 0.00025588275936256006],
        conf_low: [0.6693863335250316, 0.49491838508280916],
        conf_high: [1.6265534789142022, 1.6385865097519494],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.44833993281596723, 0.4116039960176473],
        std_error: [0.2520648102400103, 0.298973154903401],
        p_value: [0.07529399960186212, 0.16859710085940577],
        conf_low: [-0.04569801702437587, -0.1743726199373331],
        conf_high: [0.9423778826563103, 0.9975806119726277],
    },
};

const HC2: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.147969906219617, 1.0667524474173793],
        std_error: [0.2527136724718885, 0.30574830969030653],
        p_value: [5.5572159562545e-06, 0.00048485134902553277],
        conf_low: [0.6526602097738643, 0.4674967720903799],
        conf_high: [1.6432796026653695, 1.6660081227443788],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.44833993281596723, 0.4116039960176473],
        std_error: [0.25988787640229866, 0.3123671001678201],
        p_value: [0.08450435180133223, 0.18760638015811307],
        conf_low: [-0.06103094495113498, -0.20062427026649543],
        conf_high: [0.9577108105830694, 1.0238322623017901],
    },
};

const HC3: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.147969906219617, 1.0667524474173793],
        std_error: [0.27050035892606455, 0.3319736649808394],
        p_value: [2.196920510983767e-05, 0.0013118960393986594],
        conf_low: [0.6177989449193728, 0.4160960202391685],
        conf_high: [1.678140867519861, 1.71740887459559],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.44833993281596723, 0.4116039960176473],
        std_error: [0.2771273683935095, 0.33800620969845685],
        p_value: [0.10570315783930996, 0.22332243804015822],
        conf_low: [-0.09481972836567493, -0.2508760015422211],
        conf_high: [0.9914995939976095, 1.0740839935775157],
    },
};

const CLUSTER: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.147969906219617, 1.0667524474173793],
        std_error: [0.2561293857475872, 0.3056537181220231],
        p_value: [7.3949451058659164e-06, 0.00048289655162388835],
        conf_low: [0.6459655347719795, 0.46768216815745656],
        conf_high: [1.6499742776672544, 1.665822726677302],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.44833993281596723, 0.4116039960176473],
        std_error: [0.22913398253639766, 0.27340613457851287],
        p_value: [0.050386102984741776, 0.13220397705080492],
        conf_low: [-0.0007544205896017897, -0.1242621809085489],
        conf_high: [0.8974342862215363, 0.9474701729438435],
    },
};

const WIDE_H: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.2306243398830485, 0.9889134407343801],
        std_error: [0.21194278461971064, 0.559042041614139],
        p_value: [6.3830806136503355e-09, 0.0769034068558409],
        conf_low: [0.8152241152452862, -0.10678882667307399],
        conf_high: [1.646024564520811, 2.0846157081418344],
        bandwidths: [0.6, 0.4],
        n_obs: [88, 72],
        n_effective: [47, 48],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.5228489326342026, 0.22279573727456958],
        std_error: [0.24439582144533595, 0.5662244387809419],
        p_value: [0.03240709071508275, 0.693967933641711],
        conf_low: [0.04384192462926251, -0.8869837699024808],
        conf_high: [1.0018559406391427, 1.3325752444516201],
    },
};

const QUADRATIC: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0554792113205733, 1.0422338880537783],
        std_error: [0.3219983116753412, 0.37045397847015943],
        p_value: [0.0010458135046087827, 0.004902118000954661],
        conf_low: [0.4243741173542015, 0.31615743232268934],
        conf_high: [1.6865843052869451, 1.7683103437848673],
        bandwidths: [0.6, 0.8],
        n_obs: [88, 72],
        n_effective: [47, 48],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.4379139349539305, 0.41213906612467177],
        std_error: [0.35709809321051605, 0.39530007192679417],
        p_value: [0.22008101542345865, 0.2971345139096799],
        conf_low: [-0.26198546668660805, -0.3626348379379375],
        conf_high: [1.1378133365944691, 1.1869129701872811],
    },
};

const EPANECHNIKOV: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.170513493276018, 1.0879579841939766],
        std_error: [0.2644892876051451, 0.32805943791847136],
        p_value: [9.619194027398857e-06, 0.0009120345426165699],
        conf_low: [0.6521240152732775, 0.4449733010853191],
        conf_high: [1.6889029712787584, 1.7309426673026342],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.46870756059843877, 0.4393387477304683],
        std_error: [0.2990737490407073, 0.35972372165304733],
        p_value: [0.11706859028452601, 0.22196386113487362],
        conf_low: [-0.11746621624271802, -0.26570679109421547],
        conf_high: [1.0548813374395956, 1.1443842865551521],
    },
};

const UNIFORM: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.1496449034284537, 1.0624839079574306],
        std_error: [0.20510442251262542, 0.26717887312216576],
        p_value: [2.0805213821096972e-08, 6.988517507446724e-05],
        conf_low: [0.7476476222338218, 0.5388229392079892],
        conf_high: [1.5516421846230857, 1.586144876706872],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.5584362392197084, 0.6157184549945357],
        std_error: [0.27806603733811613, 0.3503738579630259],
        p_value: [0.044612866960218656, 0.07886353986000197],
        conf_low: [0.013436820713231046, -0.07100168773734727],
        conf_high: [1.1034356577261857, 1.3024385977264186],
    },
};

const BELOW: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.14796990621962, 1.0667524474173864],
        std_error: [0.28030060692722564, 0.34092376647398126],
        p_value: [4.212662034482705e-05, 0.0017539883775473557],
        conf_low: [0.5985908117975395, 0.39855414365463937],
        conf_high: [1.6973490006417005, 1.7349507511801334],
        bandwidths: [0.4, 0.6],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [-0.44833993281596796, -0.41160399601764736],
        std_error: [0.30599050454979704, 0.3611359914856596],
        p_value: [0.1428640014609408, 0.2543913356503477],
        conf_low: [-1.0480703013448096, -1.1194175328507037],
        conf_high: [0.1513904357128737, 0.2962095408154089],
    },
};

const AUTO_NN: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0843223463598484, 1.0035189076488857],
        std_error: [0.3824486525109385, 0.4589721197281212],
        p_value: [0.004579553330989901, 0.028782807803275072],
        conf_low: [0.33473676150253495, 0.10395008307376274],
        conf_high: [1.8339079312171618, 1.9030877322240087],
        bandwidths: [0.2942694440988964, 0.45102375974830444],
        n_obs: [88, 72],
        n_effective: [23, 24],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3625270029374589, 0.2832174653106554],
        std_error: [0.3459249805849261, 0.4005003116468661],
        p_value: [0.2946417723883401, 0.47946757286593766],
        conf_low: [-0.3154735003617136, -0.5017487213142695],
        conf_high: [1.0405275062366313, 1.0681836519355803],
    },
};

const AUTO_HC0: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.070114018609683, 0.99448883907662],
        std_error: [0.3258366380785647, 0.3755944387145152],
        p_value: [0.0010227083359466197, 0.008102389428399203],
        conf_low: [0.4314859431320839, 0.25833726640263377],
        conf_high: [1.708742094087282, 1.7306404117506062],
        bandwidths: [0.27193047605681714, 0.4361618549717729],
        n_obs: [88, 72],
        n_effective: [21, 22],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.36261957977661535, 0.2946307662090064],
        std_error: [0.2889292904209548, 0.33598382816587324],
        p_value: [0.2094620245100611, 0.3805303709039743],
        conf_low: [-0.20367142352716955, -0.3638854363839992],
        conf_high: [0.9289105830804003, 0.953146968802012],
    },
};

const AUTO_HC1: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0703853179731377, 0.9945967458050025],
        std_error: [0.34103127845429426, 0.3923974411130667],
        p_value: [0.0016971531181962465, 0.011255434479366905],
        conf_low: [0.40197629460107065, 0.22551189359771528],
        conf_high: [1.738794341345205, 1.7636815980122895],
        bandwidths: [0.27395650842716723, 0.44040260128986614],
        n_obs: [88, 72],
        n_effective: [22, 23],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3619456904125482, 0.29290393625133837],
        std_error: [0.3018433541518558, 0.35017935204934225],
        p_value: [0.2304822059875257, 0.4029075477395102],
        conf_low: [-0.22965641269785764, -0.39343498189494464],
        conf_high: [0.953547793522954, 0.9792428543976214],
    },
};

const AUTO_HC2: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0700178890401297, 0.996021803434698],
        std_error: [0.35877148451997004, 0.4169085615883102],
        p_value: [0.0028595167747740807, 0.01689129698050446],
        conf_low: [0.3668387007010191, 0.17889603787521124],
        conf_high: [1.7731970773792405, 1.813147568994185],
        bandwidths: [0.2730323996133992, 0.4437044766279572],
        n_obs: [88, 72],
        n_effective: [21, 22],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3622188614600133, 0.29434387328828143],
        std_error: [0.3172718360456745, 0.37356920169387486],
        p_value: [0.25359236287003184, 0.4307415790143596],
        conf_low: [-0.2596225104984055, -0.4378383077650925],
        conf_high: [0.9840602334184321, 1.0265260543416554],
    },
};

const AUTO_HC3: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0707651215196483, 0.999497656171551],
        std_error: [0.3959719025780592, 0.4644487270938373],
        p_value: [0.006848056520064326, 0.03139667682545716],
        conf_low: [0.2946744535768495, 0.08919487840215767],
        conf_high: [1.846855789462447, 1.9098004339409442],
        bandwidths: [0.2743747988911469, 0.4518002896766416],
        n_obs: [88, 72],
        n_effective: [22, 23],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3617484104242453, 0.2951600146007739],
        std_error: [0.3486925690295731, 0.4151651966966082],
        p_value: [0.29952978716793593, 0.4771177310121933],
        conf_low: [-0.32167646655046445, -0.5185488185590653],
        conf_high: [1.045173287398955, 1.108868847760613],
    },
};

const AUTO_CLUSTER: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.019333073102471, 0.9562513783931095],
        std_error: [0.32153197459584876, 0.3484010050693689],
        p_value: [0.0015231381571909292, 0.006056881094625924],
        conf_low: [0.38914198301656, 0.27339795627958985],
        conf_high: [1.649524163188382, 1.639104800506629],
        bandwidths: [0.24049604988656711, 0.42294573428870086],
        n_obs: [88, 72],
        n_effective: [18, 20],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.38276792046732844, 0.33300624972290016],
        std_error: [0.33275760779960534, 0.3971152305456532],
        p_value: [0.25002423559011533, 0.40171442441188143],
        conf_low: [-0.2694250064016025, -0.44532529985890024],
        conf_high: [1.0349608473362593, 1.1113377993047004],
    },
};

const AUTO_QUADRATIC: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [0.9707061076021509, 0.8826996102825045],
        std_error: [0.5128232930423559, 0.5855948070424954],
        p_value: [0.05837560560554553, 0.1317195336992309],
        conf_low: [-0.03440907719409647, -0.26504512105446876],
        conf_high: [1.9758212923983982, 2.0304443416194777],
        bandwidths: [0.41952948783550476, 0.5592631380005672],
        n_obs: [88, 72],
        n_effective: [32, 34],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.31155956895653214, 0.2692688119850821],
        std_error: [0.40609811490897, 0.45170414248589613],
        p_value: [0.4429610097036439, 0.551096633844172],
        conf_low: [-0.4843781104546573, -0.6160550389548229],
        conf_high: [1.1074972483677215, 1.1545926629249872],
    },
};

const AUTO_EPANECHNIKOV: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.1286694116134632, 1.047264440348427],
        std_error: [0.3940268409757497, 0.47474020761632474],
        p_value: [0.004177366854628624, 0.02738583709113476],
        conf_low: [0.35639099435890276, 0.11679073140736285],
        conf_high: [1.9009478288680237, 1.9777381492894912],
        bandwidths: [0.3012516331640396, 0.47614568668740237],
        n_obs: [88, 72],
        n_effective: [24, 25],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.349752591493967, 0.2533057548233365],
        std_error: [0.33794196036842616, 0.3917742188314817],
        p_value: [0.3006928709358216, 0.5179163964043179],
        conf_low: [-0.31260147969301044, -0.5145576041576814],
        conf_high: [1.0121066626809445, 1.0211691138043544],
    },
};

const AUTO_UNIFORM: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.250857935435387, 1.2773710223043486],
        std_error: [0.5208227346568385, 0.6206571080684514],
        p_value: [0.016319259154140748, 0.03958105641944366],
        conf_low: [0.23006413317832286, 0.060905443741399834],
        conf_high: [2.2716517376924514, 2.493836600867297],
        bandwidths: [0.2388344679994641, 0.4104340398963302],
        n_obs: [88, 72],
        n_effective: [18, 20],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3253048844552174, 0.23344663207545202],
        std_error: [0.353498964695171, 0.40736131234291106],
        p_value: [0.35744588185438425, 0.5665971578938509],
        conf_low: [-0.3675403549195137, -0.5649668688116253],
        conf_high: [1.0181501238299484, 1.0318601329625294],
    },
};

const AUTO_BELOW: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0843223463597735, 1.0035189076487672],
        std_error: [0.38244865251104976, 0.4589721197282378],
        p_value: [0.004579553331004532, 0.028782807803334573],
        conf_low: [0.3347367615022421, 0.10395008307341558],
        conf_high: [1.833907931217305, 1.9030877322241189],
        bandwidths: [0.29426944409875516, 0.4510237597481446],
        n_obs: [88, 72],
        n_effective: [23, 24],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [-0.3625270029374104, -0.2832174653106141],
        std_error: [0.3459249805849872, 0.4005003116469263],
        p_value: [0.29464177238849004, 0.4794675728660677],
        conf_low: [-1.0405275062367025, -1.068183651935657],
        conf_high: [0.31547350036188176, 0.5017487213144288],
    },
};

const AUTO_TIED: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.1294474291426206, 1.0712935476680419],
        std_error: [0.5343124769468057, 0.6380443160351461],
        p_value: [0.03452952006439294, 0.09314680811981672],
        conf_low: [0.08221421783649374, -0.17925033230133636],
        conf_high: [2.1766806404487475, 2.32183742763742],
        bandwidths: [0.2896057157963925, 0.5118056626894986],
        n_obs: [88, 72],
        n_effective: [19, 24],
        n_unique: [22, 18],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3035596019567032, 0.2126605325400278],
        std_error: [0.36024385592509384, 0.4224668348791713],
        p_value: [0.3994240372292434, 0.614698499354493],
        conf_low: [-0.4025053813083167, -0.6153592484857777],
        conf_high: [1.0096245852217232, 1.0406803135658333],
    },
};

const AUTO_MASS_POINTS: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [2.3070495437613214, 1.5285583397067413],
        std_error: [1.7954580854290663, 2.027537914729542],
        p_value: [0.19881449124256126, 0.4509100093313414],
        conf_low: [-1.2119836394308874, -2.4453429504526034],
        conf_high: [5.82608272695353, 5.502459629866086],
        bandwidths: [0.3920602986035385, 0.6181483364394961],
        n_obs: [83, 77],
        n_effective: [71, 70],
        n_unique: [22, 16],
    },
    first_stage: FirstStageExpected {
        estimate: [-0.07687973104814932, -0.12486807384720944],
        std_error: [0.10032834894728587, 0.11388392141920833],
        p_value: [0.4435089818081593, 0.2728817079022586],
        conf_low: [-0.2735196816131966, -0.34807645824704736],
        conf_high: [0.119760219516898, 0.09834031055262848],
    },
};

const AUTO_SHIFTED: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0823272186680282, 1.002906656279754],
        std_error: [0.38575181690597765, 0.4608557887104101],
        p_value: [0.005019798432156807, 0.029541559542727067],
        conf_low: [0.326267550561423, 0.09964590834054954],
        conf_high: [1.8383868867746334, 1.9061674042189583],
        bandwidths: [0.2904252305197389, 0.4510237597327615],
        n_obs: [88, 72],
        n_effective: [23, 24],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.36112655278201355, 0.28398854360595005],
        std_error: [0.34771503512153606, 0.40116370642515975],
        p_value: [0.2990045650855995, 0.4789999972296652],
        conf_low: [-0.32038239293927695, -0.5022778728919624],
        conf_high: [1.0426354985033042, 1.0702549601038625],
    },
};

const AUTO_ONE_SIDED: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0839192967711946, 1.0216702224798364],
        std_error: [0.15413757145520968, 0.1915740469737819],
        p_value: [2.0336766715461295e-12, 9.658711686379099e-08],
        conf_low: [0.7818152080545147, 0.6461919900386395],
        conf_high: [1.3860233854878745, 1.3971484549210333],
        bandwidths: [0.389943648501045, 0.5543091379304891],
        n_obs: [88, 72],
        n_effective: [30, 32],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.7768559154519201, 0.791442197029675],
        std_error: [0.19768998280295305, 0.23236143576923662],
        p_value: [8.506337816609594e-05, 0.0006590228521155981],
        conf_low: [0.3893906690537896, 0.33602215152595427],
        conf_high: [1.1643211618500506, 1.2468622425333957],
    },
};

const AUTO_FULL_ABOVE: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.094143157388254, 1.0383660075833063],
        std_error: [0.17943233442949877, 0.2122711608135389],
        p_value: [1.0753566719570605e-09, 9.997072546966325e-07],
        conf_low: [0.7424622442444901, 0.6223221774322601],
        conf_high: [1.445824070532018, 1.4544098377343526],
        bandwidths: [0.3734026980345817, 0.5880356137462044],
        n_obs: [88, 72],
        n_effective: [29, 31],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.6709171507122568, 0.6635740457909951],
        std_error: [0.24699748405656366, 0.2915753097413164],
        p_value: [0.0066017775878688305, 0.02285655429735897],
        conf_low: [0.18681097768938587, 0.09209693991690426],
        conf_high: [1.1550233237351277, 1.235051151665086],
    },
};

const AUTO_QUADRATIC_HC2: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [0.9515561591603648, 0.8680459238538777],
        std_error: [0.43754118780961765, 0.4870225202078223],
        p_value: [0.029646549173199716, 0.07469172703747713],
        conf_low: [0.09399118930063866, -0.08650067541338446],
        conf_high: [1.809121129020091, 1.82259252312114],
        bandwidths: [0.4060013511827353, 0.5468840735453663],
        n_obs: [88, 72],
        n_effective: [31, 33],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.31720020073773025, 0.2871054746570425],
        std_error: [0.38382921380337415, 0.44412269750366734],
        p_value: [0.40857170019776523, 0.517984532475438],
        conf_low: [-0.4350912345312071, -0.5833590171669223],
        conf_high: [1.0694916360066675, 1.1575699664810073],
    },
};

const AUTO_QUADRATIC_CLUSTER: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [0.9268133953200318, 0.8505918198093234],
        std_error: [0.36299081716385695, 0.3765729041890639],
        p_value: [0.01067168766131587, 0.02389765573976366],
        conf_low: [0.2153644669601087, 0.11252249004510584],
        conf_high: [1.638262323679955, 1.588661149573541],
        bandwidths: [0.391974964141708, 0.5456059603198792],
        n_obs: [88, 72],
        n_effective: [30, 32],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.32390696759831306, 0.297557511348554],
        std_error: [0.4040259184677891, 0.46923844158346495],
        p_value: [0.42272739116202357, 0.5259969058736005],
        conf_low: [-0.46796928141926974, -0.6221329343167391],
        conf_high: [1.1157832166158959, 1.2172479570138472],
    },
};

const AUTO_TIED_HC0: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.120812344939643, 1.0640334374832623],
        std_error: [0.4773762574068868, 0.5708587060095658],
        p_value: [0.018881646001057864, 0.06233331407549328],
        conf_low: [0.18517207334762287, -0.05482906655662534],
        conf_high: [2.0564526165316632, 2.18289594152315],
        bandwidths: [0.2797395004955796, 0.5058389143423107],
        n_obs: [88, 72],
        n_effective: [19, 24],
        n_unique: [22, 18],
    },
    first_stage: FirstStageExpected {
        estimate: [0.306228990334249, 0.213538727257501],
        std_error: [0.3292412249571784, 0.3884820481368464],
        p_value: [0.3523165951844732, 0.5825425587316977],
        conf_low: [-0.33907195280767055, -0.5478720957310733],
        conf_high: [0.9515299334761685, 0.9749495502460753],
    },
};

const AUTO_BELOW_HC1: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.070385317973028, 0.9945967458048951],
        std_error: [0.3410312784542876, 0.3923974411130292],
        p_value: [0.0016971531181977563, 0.011255434479367922],
        conf_low: [0.40197629460097395, 0.2255118935976813],
        conf_high: [1.7387943413450822, 1.7636815980121088],
        bandwidths: [0.2739565084270456, 0.4404026012896979],
        n_obs: [88, 72],
        n_effective: [22, 23],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [-0.36194569041260577, -0.2929039362514598],
        std_error: [0.30184335415192876, 0.3501793520494162],
        p_value: [0.2304822059875641, 0.4029075477394147],
        conf_low: [-0.9535477935231547, -0.9792428543978877],
        conf_high: [0.22965641269794307, 0.3934349818949682],
    },
};

const AUTO_EPANECHNIKOV_HC0: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.1233415378689815, 1.0644960879090477],
        std_error: [0.3609664603598037, 0.42024878317810604],
        p_value: [0.0018580023840752613, 0.011308640802088156],
        conf_low: [0.41586027593686137, 0.24082360833317795],
        conf_high: [1.8308227998011017, 1.8881685674849176],
        bandwidths: [0.271566124775064, 0.456360754021965],
        n_obs: [88, 72],
        n_effective: [21, 22],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.33766395737605737, 0.25580191447078393],
        std_error: [0.28371766744054455, 0.3280127789508638],
        p_value: [0.23399107635234856, 0.4354771101057466],
        conf_low: [-0.2184124525851222, -0.3870913187418069],
        conf_high: [0.8937403673372369, 0.8986951476833748],
    },
};

const AUTO_UNIFORM_HC3: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.0722126617266667, 0.9843798689075025],
        std_error: [0.4111037427831117, 0.4682986090960518],
        p_value: [0.00910379475209913, 0.03555024698438619],
        conf_low: [0.2664641319621499, 0.06653146106903984],
        conf_high: [1.8779611914911836, 1.9022282767459653],
        bandwidths: [0.22669207043738032, 0.4277019589522041],
        n_obs: [88, 72],
        n_effective: [17, 19],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.3425935287134168, 0.247181788896343],
        std_error: [0.34182183870533245, 0.39386101872690105],
        p_value: [0.31621920476536236, 0.5302749700258623],
        conf_low: [-0.32736496427829415, -0.5247716227226387],
        conf_high: [1.0125520217051278, 1.0191352005153247],
    },
};

const AUTO_RELABELLED: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [-1.1027845694604272, -1.016517578322135],
        std_error: [0.35864335933241526, 0.443147288296333],
        p_value: [0.002105886883477346, 0.02179857543724549],
        conf_low: [-1.805712637046418, -1.8850703032295355],
        conf_high: [-0.39985650187443644, -0.1479648534147343],
        bandwidths: [0.3177571987211437, 0.45102375974821723],
        n_obs: [88, 72],
        n_effective: [25, 27],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [-0.37756665036249537, -0.28460392512869503],
        std_error: [0.3355016531305895, 0.39718912525160927],
        p_value: [0.26042829498950315, 0.47365482419466576],
        conf_low: [-1.0351378072521005, -1.0630803056728175],
        conf_high: [0.28000450652710973, 0.49387245541542746],
    },
};

const AUTO_RARE: FuzzyExpected = FuzzyExpected {
    main: Expected {
        estimate: [1.2727395468768066, 1.0341682991723882],
        std_error: [0.15824135277417006, 0.28612834294434697],
        p_value: [8.7645672116621355e-16, 0.00030110076787306624],
        conf_low: [0.9625921945745359, 0.4733670520453429],
        conf_high: [1.5828868991790772, 1.5949695462994335],
        bandwidths: [0.7999891148420115, 0.6574646889573506],
        n_obs: [88, 72],
        n_effective: [64, 65],
        n_unique: [88, 72],
    },
    first_stage: FirstStageExpected {
        estimate: [0.6121686752467872, 0.70178848815095],
        std_error: [0.16790098738884063, 0.2502184379333483],
        p_value: [0.0002663436385542199, 0.005036290978126236],
        conf_low: [0.2830887869959458, 0.21136936153371655],
        conf_high: [0.9412485634976286, 1.1922076147681833],
    },
};
