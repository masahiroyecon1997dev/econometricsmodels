//! HAC（時間順・ラグの解決・カーネル和・共分散）のテスト。

use super::{assert_matrix_close, single_regressor_case};
use crate::shared::covariance::{
    ALL_LAGS_TILE_ROWS, HcVariant, ResolvedHac, default_hac_lags, hac_cov_params, hc_cov_params,
    kernel_meat, resolve_hac_bandwidth, symmetric_toeplitz_product, time_ordering,
};
use crate::shared::error::CommonError;
use crate::shared::kernel::HacKernel;
use faer::Mat;

/// QSの全ラグ和（重みのタイルでまとめて足す）が、定義式の二重和
/// `Σ_t Σ_s w_{|t-s|} x_t x_s'`と一致する。`n`はタイルが1枚で済む長さと、行数の境界の前後・
/// 末尾のタイルが端数になる長さ。
#[test]
fn quadratic_spectral_meat_matches_the_double_sum_across_tile_boundaries() {
    let b = ALL_LAGS_TILE_ROWS;
    // `k`は2のほか、列が1本・0本の退化も通す。
    for (n, k) in [1, 2, 5, b - 1, b, b + 1, 2 * b, 2 * b + 1, 3 * b + 7]
        .map(|n| (n, 2))
        .into_iter()
        .chain([(b + 1, 1), (b + 1, 0)])
    {
        let x = Mat::from_fn(n, k, |i, a| ((i * i + 3 * i + 7 * a) as f64 * 0.37).sin());
        // 時系列順は行順と違う置換（逆順だと二重和が変わらず、順序の使い忘れを検出できない）。
        let order: Vec<usize> = (0..n).map(|t| (t * 1009) % n).collect();
        let scale: f64 = (0..n)
            .flat_map(|i| (0..k).map(move |a| (i, a)))
            .map(|(i, a)| x.get(i, a).powi(2))
            .sum();
        let longest = (n - 1) as f64;
        for bandwidth in [0.0, 0.5_f64.min(longest), 4.0_f64.min(longest), longest] {
            let weight = |lag: usize| match lag {
                0 => 1.0,
                _ if bandwidth == 0.0 => 0.0,
                _ => HacKernel::QuadraticSpectral.weight(lag, bandwidth),
            };
            let expected = Mat::from_fn(k, k, |i, j| {
                (0..n)
                    .flat_map(|t| (0..n).map(move |s| (t, s)))
                    .map(|(t, s)| weight(t.abs_diff(s)) * x.get(order[t], i) * x.get(order[s], j))
                    .sum()
            });
            let meat = kernel_meat(
                n,
                k,
                HacKernel::QuadraticSpectral,
                bandwidth,
                &order,
                |i, a| *x.get(i, a),
            );
            for i in 0..k {
                for j in 0..k {
                    let (got, want): (f64, f64) = (*meat.get(i, j), *expected.get(i, j));
                    assert!(
                        (got - want).abs() <= 1e-12 * scale,
                        "n={n} bandwidth={bandwidth} [{i},{j}]: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn time_ordering_sorts_ascending_and_keeps_nan_last_without_panicking() {
    assert_eq!(time_ordering(&[3.0, 1.0, 2.0], 3), vec![1, 2, 0]);
    // NaNは`engine_pybind`で弾かれるが、`engine`単体でもパニックしない（最後に並ぶ）。
    assert_eq!(time_ordering(&[2.0, f64::NAN, 1.0], 3), vec![2, 0, 1]);
}

#[test]
fn default_hac_lags_follows_the_floor_4_m_over_100_to_2_9_rule() {
    // floor(4*(m/100)^(2/9)): m=100 → 4、m=5 → 2.06 → 2、m=1000 → 6.67 → 6、m=1 → 1.44 → 1。
    assert_eq!(default_hac_lags(100), 4);
    assert_eq!(default_hac_lags(5), 2);
    assert_eq!(default_hac_lags(1000), 6);
    assert_eq!(default_hac_lags(1), 1);
}

#[test]
fn resolve_hac_bandwidth_accepts_values_in_zero_to_n_minus_one() {
    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        for bandwidth in [0.0, 4.0] {
            assert_eq!(
                resolve_hac_bandwidth(kernel, Some(bandwidth), 5),
                Ok(bandwidth)
            );
        }
        // `-0.0`は符号を残さない。
        let zero = resolve_hac_bandwidth(kernel, Some(-0.0), 5).unwrap();
        assert!(zero.is_sign_positive(), "{kernel:?}");
    }
    assert_eq!(
        resolve_hac_bandwidth(HacKernel::QuadraticSpectral, Some(2.5), 5),
        Ok(2.5)
    );
}

#[test]
fn resolve_hac_bandwidth_uses_the_default_rule_when_none_whatever_the_kernel() {
    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        assert_eq!(resolve_hac_bandwidth(kernel, None, 100), Ok(4.0));
    }
}

#[test]
fn resolve_hac_bandwidth_rejects_values_outside_the_range() {
    for bandwidth in [-1.0, 5.0, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            resolve_hac_bandwidth(HacKernel::Bartlett, Some(bandwidth), 5),
            Err(CommonError::InvalidHacBandwidth { bandwidth, n: 5 })
        );
    }
    assert!(matches!(
        resolve_hac_bandwidth(HacKernel::Parzen, Some(f64::NAN), 5),
        Err(CommonError::InvalidHacBandwidth { .. })
    ));
}

#[test]
fn resolve_hac_bandwidth_rejects_a_fraction_except_for_quadratic_spectral() {
    for kernel in [HacKernel::Bartlett, HacKernel::Parzen] {
        // 範囲外でも、非整数であることを先に報告する。
        for bandwidth in [2.5, 7.5] {
            assert_eq!(
                resolve_hac_bandwidth(kernel, Some(bandwidth), 5),
                Err(CommonError::HacBandwidthNotInteger { bandwidth })
            );
        }
    }
}

/// `T x`（`T[t,s] = w(|t−s|)`、対角は0）を定義どおりに足した値と照合する。タイルの境界と端数を通る行数を含む。
#[test]
fn symmetric_toeplitz_product_matches_the_direct_sum() {
    let weight = |lag: usize| HacKernel::QuadraticSpectral.weight(lag, 7.5);
    for n in [
        1,
        2,
        ALL_LAGS_TILE_ROWS - 1,
        ALL_LAGS_TILE_ROWS,
        ALL_LAGS_TILE_ROWS + 1,
        2 * ALL_LAGS_TILE_ROWS + 37,
    ] {
        let x = Mat::from_fn(n, 3, |i, j| ((i * 31 + j * 17) % 23) as f64 / 7.0 - 1.5);
        let product = symmetric_toeplitz_product(&x, weight);
        for t in 0..n {
            for j in 0..3 {
                let expected: f64 = (0..n)
                    .filter(|&s| s != t)
                    .map(|s| weight(t.abs_diff(s)) * x.get(s, j))
                    .sum();
                assert!(
                    (product.get(t, j) - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                    "n={n} ({t},{j}): {} vs {expected}",
                    product.get(t, j)
                );
            }
        }
    }
}

#[test]
fn hac_with_zero_bandwidth_equals_the_hc0_covariance() {
    let (x, residuals, xtx_inv) = single_regressor_case();
    let order = time_ordering(&[0.0, 1.0, 2.0], 3);

    let settings = ResolvedHac {
        kernel: HacKernel::Bartlett,
        bandwidth: 0.0,
        order,
    };
    let hac = hac_cov_params(&x, &residuals, &xtx_inv, &settings);
    let hc0 = hc_cov_params(&x, &residuals, &xtx_inv, HcVariant::Hc0).unwrap();

    assert_matrix_close(&hac, &hc0, 1e-14);
}

#[test]
fn bartlett_meat_adds_weighted_autocovariances() {
    // 1変数・スコア s = [1, 2, 3]（時系列順）、lags=1: Ŝ₀ = 14、Ŝ₁ = s₂s₁ + s₃s₂ = 2 + 6 = 8、
    // w₁ = 1 - 1/2 = 0.5 → Ŝ = 14 + 0.5 × (8 + 8) = 22。
    let s = [1.0, 2.0, 3.0];
    let meat = kernel_meat(3, 1, HacKernel::Bartlett, 1.0, &[0, 1, 2], |i, _| s[i]);
    assert!((*meat.get(0, 0) - 22.0).abs() < 1e-12);

    // 並べ替え順を逆にしても、自己共分散は対称なため同じ値になる。
    let reversed = kernel_meat(3, 1, HacKernel::Bartlett, 1.0, &[2, 1, 0], |i, _| s[i]);
    assert!((*reversed.get(0, 0) - 22.0).abs() < 1e-12);
}
