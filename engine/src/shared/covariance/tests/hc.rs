//! HC（不均一分散頑健）の行スケール・meat・共分散のテスト。

use super::{matrix, single_regressor_case};
use crate::shared::covariance::{
    HcScale, HcVariant, UNIT_LEVERAGE_TOLERANCE, hc_cov_params, hc_meat, hc_scales, xtx_inverse,
};
use crate::shared::error::CommonError;
use faer::Mat;

#[test]
fn hc_cov_params_matches_the_sandwich_with_variant_specific_weights() {
    let (x, residuals, xtx_inv) = single_regressor_case();
    let (n, k) = (3.0_f64, 1.0_f64);
    let inv = *xtx_inv.get(0, 0);

    // Ψ̂ = Σ_i w_i e_i² x_i²。w_i は HC0: 1、HC1: n/(n-k)、HC2: 1/(1-h)、HC3: 1/(1-h)²。
    let psi = |weight: &dyn Fn(f64) -> f64| -> f64 {
        (0..3)
            .map(|i| {
                let (xi, ei) = (*x.get(i, 0), *residuals.get(i, 0));
                let h = xi * xi * inv;
                weight(h) * ei * ei * xi * xi
            })
            .sum()
    };
    let cases: [(HcVariant, f64); 4] = [
        (HcVariant::Hc0, psi(&|_| 1.0)),
        (HcVariant::Hc1, psi(&|_| n / (n - k))),
        (HcVariant::Hc2, psi(&|h| 1.0 / (1.0 - h))),
        (HcVariant::Hc3, psi(&|h| 1.0 / ((1.0 - h) * (1.0 - h)))),
    ];
    for (variant, psi_hat) in cases {
        let cov = hc_cov_params(&x, &residuals, &xtx_inv, variant).unwrap();
        let expected = inv * psi_hat * inv;
        assert!(
            (*cov.get(0, 0) - expected).abs() < 1e-12 * expected.abs(),
            "{variant:?}: {} vs {expected}",
            *cov.get(0, 0)
        );
    }
}

#[test]
fn hc_scales_rejects_rows_with_unit_leverage_and_reports_the_count_and_first_row() {
    let resid = |_: usize| 1.0;
    // ちょうど1・丸めで1のすぐ下・丸めで1を超えた行・NaN・無限大は、いずれも定義できない。
    let h = [
        0.2,
        1.0,
        1.0 - 2.2e-16,
        1.0 + 1e-15,
        f64::NAN,
        f64::INFINITY,
        0.5,
    ];
    for scale in [HcScale::Hc2 { leverage: &h }, HcScale::Hc3 { leverage: &h }] {
        assert_eq!(
            hc_scales(7, resid, scale).unwrap_err(),
            CommonError::UnitLeverage {
                n_affected: 5,
                first_row: 1
            }
        );
    }
}

#[test]
fn hc_scales_treats_one_minus_h_at_the_tolerance_as_undefined_and_just_above_as_defined() {
    let resid = |_: usize| 1.0;
    // `<=`の境界。`1 - h`が閾値ちょうどになる`h`（`h = 1 - tol`の丸め）は、計算した`1 - h`が閾値以下か
    // 直上かが丸めで決まるので、確実に下側・上側になる値で挟む。
    let at_or_below = [1.0 - UNIT_LEVERAGE_TOLERANCE * 0.5];
    let above = [1.0 - UNIT_LEVERAGE_TOLERANCE * 1.5];
    for make in [
        |h| HcScale::Hc2 { leverage: h },
        |h| HcScale::Hc3 { leverage: h },
    ] {
        assert_eq!(
            hc_scales(1, resid, make(&at_or_below)).unwrap_err(),
            CommonError::UnitLeverage {
                n_affected: 1,
                first_row: 0
            }
        );
        assert!(hc_scales(1, resid, make(&above)).is_ok());
    }
    // 負のレバレッジ（丸めノイズ）は`1 - h > 1`なので通る。
    assert!(
        hc_scales(
            1,
            resid,
            HcScale::Hc2 {
                leverage: &[-1e-12]
            }
        )
        .is_ok()
    );
}

#[test]
fn hc_scales_rejects_negative_infinity_like_every_other_non_finite_leverage() {
    let resid = |_: usize| 1.0;
    let h = [f64::NEG_INFINITY, f64::INFINITY, f64::NAN];
    assert_eq!(
        hc_scales(3, resid, HcScale::Hc3 { leverage: &h }).unwrap_err(),
        CommonError::UnitLeverage {
            n_affected: 3,
            first_row: 0
        }
    );
}

#[test]
fn hc_scales_accepts_leverage_just_beyond_the_tolerance_and_ignores_it_for_hc0_and_hc1() {
    let resid = |_: usize| 1.0;
    // `1 - h`が閾値の2倍なら定義できる（本当に1に近い行は`ε̂_i`も小さく、HC3は定義される）。
    let near = [0.5, 1.0 - 2.0 * UNIT_LEVERAGE_TOLERANCE];
    assert!(hc_scales(2, resid, HcScale::Hc2 { leverage: &near }).is_ok());
    let hc3 = hc_scales(2, resid, HcScale::Hc3 { leverage: &near }).unwrap();
    assert!((hc3[1] - 1.0 / (2.0 * UNIT_LEVERAGE_TOLERANCE)).abs() < 1e-3 * hc3[1]);
    // HC0・HC1はレバレッジを使わないので、レバレッジが1の行があっても失敗しない。
    assert!(hc_scales(2, resid, HcScale::Hc0).is_ok());
    assert!(hc_scales(2, resid, HcScale::Hc1 { factor: 1.5 }).is_ok());
}

#[test]
fn hc_cov_params_rejects_hc2_and_hc3_for_a_regressor_that_is_nonzero_in_one_row() {
    // 1行だけが1のダミー列は、その行のレバレッジがちょうど1（丸めでは1のすぐ下）になる。
    let n = 8;
    let x = Mat::from_fn(n, 2, |i, j| match j {
        0 => 1.0,
        _ => f64::from(i == 3),
    });
    let residuals = Mat::from_fn(n, 1, |i, _| [0.3, -0.2, 0.5, 0.0, -0.4, 0.1, 0.2, -0.5][i]);
    let xtx_inv = xtx_inverse(&x).unwrap();
    for variant in [HcVariant::Hc2, HcVariant::Hc3] {
        assert_eq!(
            hc_cov_params(&x, &residuals, &xtx_inv, variant).unwrap_err(),
            CommonError::UnitLeverage {
                n_affected: 1,
                first_row: 3
            },
            "{variant:?}"
        );
    }
    for variant in [HcVariant::Hc0, HcVariant::Hc1] {
        assert!(hc_cov_params(&x, &residuals, &xtx_inv, variant).is_ok());
    }
}

#[test]
fn hc_scales_applies_the_factor_and_the_leverage_to_each_residual() {
    let resid = |i: usize| [2.0, -1.0, 0.5][i];
    let h = [0.0, 0.75, 0.5];
    assert_eq!(
        hc_scales(3, resid, HcScale::Hc0).unwrap(),
        vec![2.0, -1.0, 0.5]
    );
    assert_eq!(
        hc_scales(3, resid, HcScale::Hc1 { factor: 1.5 }).unwrap(),
        vec![3.0, -1.5, 0.75]
    );
    let hc2 = hc_scales(3, resid, HcScale::Hc2 { leverage: &h }).unwrap();
    let hc3 = hc_scales(3, resid, HcScale::Hc3 { leverage: &h }).unwrap();
    for i in 0..3 {
        let e = resid(i);
        assert!((hc2[i] - e / (1.0 - h[i]).sqrt()).abs() < 1e-15);
        assert!((hc3[i] - e / (1.0 - h[i])).abs() < 1e-15);
    }
}

#[test]
fn hc_meat_is_the_sum_of_squared_scales_times_row_outer_products() {
    // 設計行列の代わりに2列の`Z`を渡す場合（GMMのモーメント条件の分散共分散行列）と同じ形。
    let z = matrix(&[&[1.0, 2.0], &[0.5, -1.0], &[-2.0, 3.0]]);
    let scales = [2.0, -1.0, 0.5];
    let meat = hc_meat(&z, &scales);
    for a in 0..2 {
        for b in 0..2 {
            let expected: f64 = (0..3)
                .map(|i| scales[i] * scales[i] * *z.get(i, a) * *z.get(i, b))
                .sum();
            assert!((*meat.get(a, b) - expected).abs() < 1e-12);
        }
    }
}

#[test]
#[should_panic(expected = "one value per row")]
fn hc_meat_rejects_row_scales_of_the_wrong_length_in_debug_builds() {
    let z = matrix(&[&[1.0], &[2.0], &[3.0]]);
    hc_meat(&z, &[1.0, 1.0]);
}
