//! 基本の挙動と不変条件。

use crate::causal::rdd::test_support::{Data, Settings, data, fit};
use crate::causal::rdd::{CovType, Kernel, PolynomialOrder, TreatedSide};

const COV_TYPES: [CovType; 5] = [
    CovType::Nn,
    CovType::Hc0,
    CovType::Hc1,
    CovType::Hc2,
    CovType::Hc3,
];

#[test]
fn the_result_keeps_the_settings() {
    let settings = Settings {
        kernel: Kernel::Uniform,
        confidence_level: 0.9,
        ..Settings::default()
    };
    let result = fit(&data(), settings).unwrap();
    assert_eq!(result.n_obs(), 160);
    assert_eq!(result.dep_var_name(), "y");
    assert_eq!(result.cutoff(), 0.1);
    assert_eq!(result.treated_side(), TreatedSide::Above);
    assert_eq!(result.bandwidths().bandwidth(), 0.4);
    assert_eq!(result.bandwidths().bias_bandwidth(), 0.6);
    assert_eq!(result.polynomial_order(), PolynomialOrder::Linear);
    assert_eq!(result.kernel(), Kernel::Uniform);
    assert_eq!(result.cov_type(), &CovType::Nn);
    assert_eq!(result.confidence_level(), 0.9);

    let row = result.robust();
    let half_width = row.estimate - row.inference.conf_low;
    assert!((half_width / row.std_error - 1.644_853_626_951_472_2).abs() < 1e-12);
}

/// 局所線形で`h = b`なら、バイアス補正した推定値は局所2次の通常の推定値と一致する。
#[test]
fn equal_bandwidths_make_the_correction_a_local_quadratic_fit() {
    let equal = Settings {
        bias_bandwidth: 0.4,
        ..Settings::default()
    };
    let linear = fit(&data(), equal.clone()).unwrap();
    let quadratic = fit(
        &data(),
        Settings {
            order: PolynomialOrder::Quadratic,
            ..equal
        },
    )
    .unwrap();
    assert!((linear.robust().estimate - quadratic.conventional().estimate).abs() < 1e-10);
}

/// `y`の水準と単位を変えても、跳びと標準誤差は単位だけが変わる（水準の大きい`y`の桁落ちの
/// 回帰ガード）。
#[test]
fn shifting_and_rescaling_the_outcome_does_not_change_the_inference() {
    let base = data();
    let moved = Data {
        y: base.y.iter().map(|y| 1e9 + 4.0 * y).collect(),
        running: base.running.clone(),
    };
    for cov_type in COV_TYPES {
        let settings = Settings {
            cov_type: cov_type.clone(),
            ..Settings::default()
        };
        let (a, b) = (
            fit(&base, settings.clone()).unwrap(),
            fit(&moved, settings).unwrap(),
        );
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

/// `running`と閾値をまとめて反転し、処置される側も入れ替えると、同じ推定になる。
#[test]
fn mirroring_the_design_keeps_the_effect() {
    let base = data();
    let mirrored = Data {
        y: base.y.clone(),
        running: base.running.iter().map(|x| -x).collect(),
    };
    let above = fit(&base, Settings::default()).unwrap();
    let below = fit(
        &mirrored,
        Settings {
            cutoff: -0.1,
            treated_side: TreatedSide::Below,
            ..Settings::default()
        },
    )
    .unwrap();
    assert!((above.robust().estimate - below.robust().estimate).abs() < 1e-12);
    assert!((above.robust().std_error - below.robust().std_error).abs() < 1e-12);
    assert_eq!(above.n_effective().left, below.n_effective().right);
}

/// 片側の`y`が一定でも、もう片側にばらつきがあれば標準誤差は定義できる。
#[test]
fn a_constant_outcome_on_one_side_is_estimated() {
    let mut data = data();
    for (y, x) in data.y.iter_mut().zip(&data.running) {
        if *x < 0.1 {
            *y = 2.0;
        }
    }
    for cov_type in COV_TYPES {
        let settings = Settings {
            cov_type,
            ..Settings::default()
        };
        assert!(fit(&data, settings).unwrap().robust().std_error > 0.0);
    }
}

/// `conventional`の行は`h`の窓の観測だけで決まる（`nn`は隣が`b`の窓にもあるので除く）。`b`の窓だけに
/// ある観測の値が桁違いでも、推定値も標準誤差も変わらない。
#[test]
fn an_observation_only_in_the_bias_window_leaves_the_conventional_row_unchanged() {
    let base = data();
    // 左の`b`の窓（距離0.6まで）にあって`h`の窓（0.4まで）に無い、閾値から最も遠い観測。
    let far = (0..base.running.len())
        .filter(|&i| {
            let d = 0.1 - base.running[i];
            d > 0.4 && d < 0.59
        })
        .max_by(|&a, &b| base.running[b].total_cmp(&base.running[a]))
        .unwrap();
    for value in [1e12, 1e15, 9.99e20] {
        let mut moved = data();
        moved.y[far] = value;
        for cov_type in [CovType::Hc0, CovType::Hc1, CovType::Hc2, CovType::Hc3] {
            let settings = Settings {
                cov_type: cov_type.clone(),
                ..Settings::default()
            };
            let original = fit(&base, settings.clone()).unwrap();
            let result = fit(&moved, settings).unwrap();
            assert_eq!(
                result.conventional(),
                original.conventional(),
                "{cov_type:?} {value:e}"
            );
        }
    }
}
