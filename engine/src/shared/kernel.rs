//! HAC型の共分散（長期分散）のカーネル。ラグ`l`の自己共分散に掛ける重みと、使うラグの範囲を持つ。
//! meatの計算は`shared::covariance::kernel_meat`。

use std::f64::consts::PI;

/// HAC型の共分散のカーネル。`bandwidth`（`L`）の意味はカーネルで違う（`weight`）。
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
    /// 重みを持つ最大のラグ。`m`は系列の長さ（`m >= 1`）で、Bartlett・Parzenは`bandwidth`、
    /// QSは`bandwidth > 0`なら系列の全ラグ`m - 1`。
    pub(crate) fn max_lag(self, bandwidth: usize, m: usize) -> usize {
        match self {
            Self::Bartlett | Self::Parzen => bandwidth,
            Self::QuadraticSpectral if bandwidth == 0 => 0,
            Self::QuadraticSpectral => m - 1,
        }
    }

    /// ラグ`lag`（`1 <= lag <= max_lag`）の重み。
    pub(crate) fn weight(self, lag: usize, bandwidth: usize) -> f64 {
        match self {
            Self::Bartlett => 1.0 - (lag as f64) / ((bandwidth + 1) as f64),
            Self::Parzen => {
                let z = (lag as f64) / ((bandwidth + 1) as f64);
                if z <= 0.5 {
                    1.0 - 6.0 * z.powi(2) + 6.0 * z.powi(3)
                } else {
                    2.0 * (1.0 - z).powi(3)
                }
            }
            Self::QuadraticSpectral => {
                debug_assert!(lag >= 1 && bandwidth >= 1);
                let z = 6.0 * PI * ((lag as f64) / (bandwidth as f64)) / 5.0;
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
            assert_close(HacKernel::Bartlett.weight(lag, 3), expected);
        }
    }

    #[test]
    fn parzen_weights_switch_polynomial_at_one_half() {
        // L = 3: z = 1/4, 1/2, 3/4。z = 1/2は両方の式が1/4になる境界。
        for (lag, expected) in [(1, 0.718_75), (2, 0.25), (3, 0.031_25)] {
            assert_close(HacKernel::Parzen.weight(lag, 3), expected);
        }
    }

    /// 期待値は`z = 6πl/(5L)`の定義式を`mpmath`なしで確かめられるテイラー展開
    /// `1 - z²/10 + z⁴/280 - z⁶/15120`（小さい`z`で十分な精度）と、`z = 6π/5`の閉じた値。
    #[test]
    fn quadratic_spectral_weights_match_the_series_expansion_and_may_be_negative() {
        let z: f64 = 6.0 * PI / (5.0 * 100.0);
        let series = 1.0 - z.powi(2) / 10.0 + z.powi(4) / 280.0 - z.powi(6) / 15_120.0;
        assert!((HacKernel::QuadraticSpectral.weight(1, 100) - series).abs() < 1e-11);

        let z: f64 = 6.0 * PI / 5.0;
        let expected = 3.0 / (z * z) * (z.sin() / z - z.cos());
        assert_close(HacKernel::QuadraticSpectral.weight(4, 4), expected);

        // l/L = 2（打ち切りが無いので使う）では負の重みになる。
        assert!(HacKernel::QuadraticSpectral.weight(4, 2) < 0.0);
    }

    #[test]
    fn only_the_quadratic_spectral_kernel_uses_all_lags() {
        assert_eq!(HacKernel::Bartlett.max_lag(3, 10), 3);
        assert_eq!(HacKernel::Parzen.max_lag(3, 10), 3);
        assert_eq!(HacKernel::QuadraticSpectral.max_lag(3, 10), 9);
        assert_eq!(HacKernel::QuadraticSpectral.max_lag(0, 10), 0);
    }
}
