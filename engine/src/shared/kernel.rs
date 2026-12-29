//! HAC型の共分散（長期分散）のカーネル。ラグ`l`の自己共分散に掛ける重みと、使うラグの範囲を持つ。
//! meatの計算は`shared::covariance::kernel_meat`。

use std::f64::consts::PI;

/// HAC型の共分散のカーネル。`bandwidth`（`L`）の意味はカーネルで違う（`weight`）。`L`は非負の実数だが、
/// 非整数を受けるのはQSだけ（[`HacKernel::accepts_bandwidth`]）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HacKernel {
    /// Bartlett（Newey-West）。`w_l = 1 - l/(L+1)`（`l <= L`）。
    Bartlett,
    /// Parzen。`z = l/(L+1)`として、`z <= 0.5`で`1 - 6z² + 6z³`、それより大きいと`2(1-z)³`
    /// （`l <= L`）。
    Parzen,
    /// Quadratic spectral。`z = 6πl/(5L)`として`w_l = 3/z² (sin z / z - cos z)`。打ち切りが無く、
    /// `L`は最大ラグではなく尺度。`L = 0`はラグ0だけ（`L → 0`の極限）。
    QuadraticSpectral,
}

impl HacKernel {
    /// このカーネルがバンド幅`bandwidth`の値を受けるか。Bartlett・Parzenは重みを持つ最大のラグなので
    /// 整数値だけ、QSは重みの尺度なので非整数も受ける。有限でない値は真を返し、呼び出し側の範囲の
    /// 検査に任せる（「整数でない」ではなく範囲外として報告する）。
    pub fn accepts_bandwidth(self, bandwidth: f64) -> bool {
        match self {
            Self::Bartlett | Self::Parzen => !bandwidth.is_finite() || bandwidth.fract() == 0.0,
            Self::QuadraticSpectral => true,
        }
    }

    /// 重みを持つ最大のラグ。`m`は系列の長さ（`m >= 1`）で、Bartlett・Parzenは`bandwidth`（整数値）、
    /// QSは`bandwidth > 0`なら系列の全ラグ`m - 1`。
    pub(crate) fn max_lag(self, bandwidth: f64, m: usize) -> usize {
        match self {
            Self::Bartlett | Self::Parzen => bandwidth as usize,
            Self::QuadraticSpectral if bandwidth == 0.0 => 0,
            Self::QuadraticSpectral => m - 1,
        }
    }

    /// QSのバンド幅が大きすぎて、共分散が`dimensions`個の次元を支えられないとき、受け入れられる
    /// バンド幅の上限（これ未満）を返す。`m`は系列の長さ（HACは観測数、Driscoll-Kraayは時点数）、
    /// `dimensions`は検定する傾き係数やモーメント条件の数。
    ///
    /// QSのスペクトル窓は`|ω| ≤ 6π/(5L)`の外で0なので、重みの行列（`m×m`）の実効的なランクは約
    /// `1.2 m / L`になり、これが`dimensions`以下だと共分散はほぼ特異になる（理由は
    /// `docs/spec/ols-spec.md`「標準誤差」のHAC）。Bartlett・Parzenの重みの行列はフルランクで、
    /// `dimensions = 0`は支える次元が無いので、どちらも常に`None`。
    pub(crate) fn rank_deficient_bandwidth_limit(
        self,
        bandwidth: f64,
        m: usize,
        dimensions: usize,
    ) -> Option<f64> {
        if self != Self::QuadraticSpectral || dimensions == 0 {
            return None;
        }
        // `dimensions >= 1.2 m / L`は`L >= 6m / (5·dimensions)`。エラーに載せる上限そのものと比べ、
        // 「上限ちょうどは弾き、それ未満は通す」が丸め誤差に左右されないようにする（割り切れる
        // 上限は除算が厳密なので、整数のバンド幅の境界もずれない）。
        let limit = (6 * m) as f64 / (5 * dimensions) as f64;
        (bandwidth >= limit).then_some(limit)
    }

    /// ラグ`lag`（`1 <= lag <= max_lag`）の重み。
    pub(crate) fn weight(self, lag: usize, bandwidth: f64) -> f64 {
        match self {
            Self::Bartlett => 1.0 - (lag as f64) / (bandwidth + 1.0),
            Self::Parzen => {
                let z = (lag as f64) / (bandwidth + 1.0);
                if z <= 0.5 {
                    1.0 - 6.0 * z.powi(2) + 6.0 * z.powi(3)
                } else {
                    2.0 * (1.0 - z).powi(3)
                }
            }
            Self::QuadraticSpectral => {
                debug_assert!(lag >= 1 && bandwidth > 0.0);
                let z = 6.0 * PI * ((lag as f64) / bandwidth) / 5.0;
                // `L`が非正規化数の域だと`z`が`inf`になり`sin z`がNaNになる。`z → ∞`の極限は0。
                if !z.is_finite() {
                    return 0.0;
                }
                3.0 / z.powi(2) * (z.sin() / z - z.cos())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-13 * expected.abs().max(1.0),
            "got {actual}, expected {expected}"
        );
    }

    #[test]
    fn bartlett_weights_decline_linearly_to_zero_past_the_bandwidth() {
        for (lag, expected) in [(1, 0.75), (2, 0.5), (3, 0.25)] {
            assert_close(HacKernel::Bartlett.weight(lag, 3.0), expected);
        }
    }

    #[test]
    fn parzen_weights_switch_polynomial_at_one_half() {
        // L = 3: z = 1/4, 1/2, 3/4。z = 1/2は両方の式が1/4になる境界。
        for (lag, expected) in [(1, 0.718_75), (2, 0.25), (3, 0.031_25)] {
            assert_close(HacKernel::Parzen.weight(lag, 3.0), expected);
        }
    }

    /// 期待値は`z = 6πl/(5L)`の定義式を`mpmath`なしで確かめられるテイラー展開
    /// `1 - z²/10 + z⁴/280 - z⁶/15120`（小さい`z`で十分な精度）と、`z = 6π/5`の閉じた値。
    #[test]
    fn quadratic_spectral_weights_match_the_series_expansion_and_may_be_negative() {
        let z: f64 = 6.0 * PI / (5.0 * 100.0);
        let series = 1.0 - z.powi(2) / 10.0 + z.powi(4) / 280.0 - z.powi(6) / 15_120.0;
        assert!((HacKernel::QuadraticSpectral.weight(1, 100.0) - series).abs() < 1e-11);

        let z: f64 = 6.0 * PI / 5.0;
        let expected = 3.0 / (z * z) * (z.sin() / z - z.cos());
        assert_close(HacKernel::QuadraticSpectral.weight(4, 4.0), expected);

        // l/L = 2（打ち切りが無いので使う）では負の重みになる。
        assert!(HacKernel::QuadraticSpectral.weight(4, 2.0) < 0.0);
    }

    #[test]
    fn only_the_quadratic_spectral_kernel_uses_all_lags() {
        assert_eq!(HacKernel::Bartlett.max_lag(3.0, 10), 3);
        assert_eq!(HacKernel::Parzen.max_lag(3.0, 10), 3);
        assert_eq!(HacKernel::QuadraticSpectral.max_lag(3.0, 10), 9);
        assert_eq!(HacKernel::QuadraticSpectral.max_lag(0.5, 10), 9);
        assert_eq!(HacKernel::QuadraticSpectral.max_lag(0.0, 10), 0);
    }

    #[test]
    fn only_the_quadratic_spectral_kernel_accepts_a_fractional_bandwidth() {
        for kernel in [HacKernel::Bartlett, HacKernel::Parzen] {
            assert!(kernel.accepts_bandwidth(0.0));
            assert!(kernel.accepts_bandwidth(2.0));
            assert!(kernel.accepts_bandwidth(-1.0));
            assert!(!kernel.accepts_bandwidth(2.5));
            assert!(!kernel.accepts_bandwidth(-1.5));
            // 有限でない値は範囲の検査に任せる。
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(kernel.accepts_bandwidth(value), "{kernel:?} {value}");
            }
        }
        assert!(HacKernel::QuadraticSpectral.accepts_bandwidth(2.5));
    }

    /// 非整数の`L`は`j/L`にそのまま使う。期待値は`z = 6π·1/(5·2.5)`の定義式。
    #[test]
    fn quadratic_spectral_weights_use_a_fractional_bandwidth_as_is() {
        let z: f64 = 6.0 * PI / (5.0 * 2.5);
        let expected = 3.0 / (z * z) * (z.sin() / z - z.cos());
        assert_close(HacKernel::QuadraticSpectral.weight(1, 2.5), expected);
    }

    /// 境界は`dimensions >= 1.2 m / L`。`m = 50`・`dimensions = 6`なら`L = 10`がちょうど境界
    /// （`1.2·50/10 = 6`）で弾き、その直下は通す。上限は`L`の値そのもの。
    #[test]
    fn the_qs_rank_limit_rejects_from_the_boundary_on() {
        let qs = HacKernel::QuadraticSpectral;
        assert_eq!(qs.rank_deficient_bandwidth_limit(10.0, 50, 6), Some(10.0));
        assert_eq!(
            qs.rank_deficient_bandwidth_limit(10.0_f64.next_down(), 50, 6),
            None
        );
        assert_eq!(qs.rank_deficient_bandwidth_limit(49.0, 50, 6), Some(10.0));
        // 上限が割り切れない場合も、返した上限ちょうどは弾き、直下は通す。
        for (m, q) in [(200, 21), (5, 11), (7, 3), (1_000, 7)] {
            let limit = qs.rank_deficient_bandwidth_limit(1e9, m, q).unwrap();
            assert_close(limit, 6.0 * m as f64 / (5.0 * q as f64));
            assert_eq!(qs.rank_deficient_bandwidth_limit(limit, m, q), Some(limit));
            assert_eq!(
                qs.rank_deficient_bandwidth_limit(limit.next_down(), m, q),
                None
            );
        }
    }

    #[test]
    fn the_qs_rank_limit_never_applies_without_dimensions_lags_or_the_qs_kernel() {
        for kernel in [HacKernel::Bartlett, HacKernel::Parzen] {
            assert_eq!(kernel.rank_deficient_bandwidth_limit(49.0, 50, 40), None);
        }
        let qs = HacKernel::QuadraticSpectral;
        assert_eq!(qs.rank_deficient_bandwidth_limit(49.0, 50, 0), None);
        // `L = 0`はラグ0だけで、重みの行列は単位行列。
        assert_eq!(qs.rank_deficient_bandwidth_limit(0.0, 50, 40), None);
    }

    #[test]
    fn quadratic_spectral_weights_vanish_for_a_tiny_bandwidth_without_nan() {
        for bandwidth in [1e-200, 1e-308, f64::MIN_POSITIVE, 5e-324] {
            let weight = HacKernel::QuadraticSpectral.weight(1, bandwidth);
            assert_eq!(weight, 0.0, "bandwidth={bandwidth}");
        }
    }
}
