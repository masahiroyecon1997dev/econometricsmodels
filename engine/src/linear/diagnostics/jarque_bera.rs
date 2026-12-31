//! Jarque-Bera検定（残差の正規性の検定）。補助回帰は使わず、残差の歪度と尖度だけから求める。

use super::aux_regression::{is_constant, max_abs};
use crate::linear::common::{DiagnosticTest, LeastSquaresError};

/// Jarque-Bera検定の結果。
///
/// `kurtosis`は超過尖度ではなく、正規分布で3になる尖度（statsmodelsの`jarque_bera`・
/// `scipy.stats.kurtosis(fisher=False)`と同じ）。
#[derive(Debug, Clone, PartialEq)]
pub struct JarqueBeraTest {
    pub statistic: f64,
    pub p_value: f64,
    /// 帰無分布`χ²(df)`の自由度（常に2）。
    pub df: usize,
    pub skewness: f64,
    pub kurtosis: f64,
}

/// 帰無分布`χ²(2)`の自由度。
const JARQUE_BERA_DF: usize = 2;

/// Jarque-Bera検定: `JB = n/6 · (S² + (K - 3)² / 4)`。`n`は観測数、`S`は歪度、`K`は尖度で、
/// 帰無仮説（正規分布）の下で漸近的に`χ²(2)`に従う。
///
/// 残差を平均で中心化してからモーメントを取る（`S = m3 / m2^1.5`、`K = m4 / m2²`、`mj`は
/// 中心化した`j`次モーメントの標本平均）。切片なしのモデルの残差は平均が0とは限らないが、
/// statsmodelsの`jarque_bera`・R `tseries::jarque.bera.test`も中心化する。回帰係数の数による
/// 自由度の補正はしない（`n`は観測数のまま、自由度は2）。`S`・`K`は尺度に依らないので、
/// 平均は`max|u|`で、モーメントは最大偏差で割ってから求め、残差が極端に大きい・小さいときの桁あふれを避ける。
///
/// p値は`χ²(2)`の上側確率`exp(-JB/2)`（自由度2の閉形式。`1 - cdf`のように裾で潰れない）。
///
/// # Errors
/// 残差が空、非有限の値を含む、または（数値的に）定数で分散が0: `DiagnosticStatisticUndefined`
pub fn jarque_bera_test(residuals: &[f64]) -> Result<JarqueBeraTest, LeastSquaresError> {
    let undefined = || LeastSquaresError::DiagnosticStatisticUndefined {
        test: DiagnosticTest::JarqueBera,
    };
    let n = residuals.len();
    if n == 0 || residuals.iter().any(|u| !u.is_finite()) {
        return Err(undefined());
    }
    let scale = max_abs(residuals);
    if is_constant(residuals, scale) {
        return Err(undefined());
    }

    let n_f = n as f64;
    // 平均も最大値で割った値から求め、約1e308の残差でも和が桁あふれしないようにする。
    let mean = residuals.iter().map(|u| u / scale).sum::<f64>() / n_f * scale;
    // 最大偏差で割る。`residuals`が定数でないので`max_dev > 0`。
    let max_dev = residuals
        .iter()
        .fold(0.0_f64, |acc, u| acc.max((u - mean).abs()));
    if !(max_dev.is_finite() && max_dev > 0.0) {
        return Err(undefined());
    }
    let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
    for u in residuals {
        let w = (u - mean) / max_dev;
        let w2 = w * w;
        m2 += w2;
        m3 += w2 * w;
        m4 += w2 * w2;
    }
    let (m2, m3, m4) = (m2 / n_f, m3 / n_f, m4 / n_f);
    if !(m2.is_finite() && m2 > 0.0) {
        return Err(undefined());
    }

    let skewness = m3 / m2.powf(1.5);
    let kurtosis = m4 / (m2 * m2);
    let statistic = n_f / 6.0 * (skewness * skewness + (kurtosis - 3.0).powi(2) / 4.0);
    if !statistic.is_finite() {
        return Err(undefined());
    }
    Ok(JarqueBeraTest {
        statistic,
        p_value: (-statistic / 2.0).exp(),
        df: JARQUE_BERA_DF,
        skewness,
        kurtosis,
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    #[test]
    fn jarque_bera_matches_statsmodels() {
        // statsmodelsの`jarque_bera`。ケースA・Cは15観測の残差（Cは定数なしのモデルで、
        // 平均が0でなく、中心化の有無で値が変わる）。
        let a = jarque_bera_test(&RESID_A).unwrap();
        assert_close(a.statistic, 0.3362739424207503, "jb_a");
        assert_close(a.p_value, 0.8452380534762538, "p_a");
        assert_close(a.skewness, -0.2478041455537609, "skew_a");
        assert_close(a.kurtosis, 2.4592498454381335, "kurt_a");
        assert_eq!(a.df, 2);

        let c = jarque_bera_test(&RESID_C).unwrap();
        assert_close(c.statistic, 1.8378509580976807, "jb_c");
        assert_close(c.p_value, 0.3989474882901214, "p_c");
        assert_close(c.skewness, -0.8448286734675748, "skew_c");
        assert_close(c.kurtosis, 2.707391758652699, "kurt_c");

        let short = jarque_bera_test(&RESID_A[..5]).unwrap();
        assert_close(short.statistic, 0.7220998320684161, "jb_short");
        assert_close(short.p_value, 0.6969442089076288, "p_short");
    }

    #[test]
    fn jarque_bera_is_invariant_to_scale_sign_and_location_of_the_residuals() {
        let base = jarque_bera_test(&RESID_A).unwrap();

        // 尺度（桁あふれ・アンダーフローを起こす大きさを含む）と平行移動。
        for factor in [1e-150, 1e-3, 1e6, 1e150, 1e300] {
            let scaled: Vec<f64> = RESID_A.iter().map(|u| u * factor).collect();
            let got = jarque_bera_test(&scaled).unwrap();
            assert_close(got.statistic, base.statistic, "scale_jb");
            assert_close(got.skewness, base.skewness, "scale_skew");
            assert_close(got.kurtosis, base.kurtosis, "scale_kurt");
        }
        let shifted: Vec<f64> = RESID_A.iter().map(|u| u + 5.0).collect();
        assert_close(
            jarque_bera_test(&shifted).unwrap().statistic,
            base.statistic,
            "shift",
        );

        // 符号を反転すると歪度の符号だけが変わる。
        let flipped: Vec<f64> = RESID_A.iter().map(|u| -u).collect();
        let neg = jarque_bera_test(&flipped).unwrap();
        assert_close(neg.statistic, base.statistic, "flip_jb");
        assert_close(neg.skewness, -base.skewness, "flip_skew");
    }

    #[test]
    fn jarque_bera_handles_a_large_mean_with_a_small_spread() {
        // 平均が1e6、ばらつきが1e-3の残差（切片なしのモデルで起こりうる）。定数とは判定されず、
        // 中心化したモーメントは平行移動・尺度変更を除いた標本と同じ。`1e6`の丸め（約1e-10）が
        // ばらつき（1e-3）に対して約1e-7の相対誤差になるので、許容誤差は緩める。
        let base = jarque_bera_test(&RESID_A).unwrap();
        let sample: Vec<f64> = RESID_A.iter().map(|u| 1e6 + 1e-3 * u).collect();
        let got = jarque_bera_test(&sample).unwrap();
        assert!((got.statistic - base.statistic).abs() <= 1e-5 * base.statistic);
        assert!((got.kurtosis - base.kurtosis).abs() <= 1e-5 * base.kurtosis);
    }

    #[test]
    fn jarque_bera_is_zero_for_a_sample_with_zero_skewness_and_kurtosis_three() {
        // 値`±1`を確率`1/6`ずつ、0を確率`2/3`で取る標本は、歪度0・尖度3（`m2 = 1/3`、
        // `m4 = 1/3`）なので`JB = 0`、p値は1。
        let sample = [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let result = jarque_bera_test(&sample).unwrap();
        assert_close(result.kurtosis, 3.0, "kurt");
        assert!(result.statistic.abs() < 1e-12);
        assert_close(result.p_value, 1.0, "p");
        assert!(result.skewness.abs() < 1e-12);
    }

    #[test]
    fn jarque_bera_p_value_does_not_collapse_in_the_tail() {
        // 強く非正規な標本（1つだけ大きな外れ値）。`1 - cdf`ならp値が0に潰れる大きさでも、
        // 閉形式の上側確率は正のまま。
        let mut sample = vec![0.0; 400];
        sample[0] = 100.0;
        sample[1] = -0.5;
        let result = jarque_bera_test(&sample).unwrap();
        assert!(result.statistic > 1e4);
        assert_close(result.p_value, (-result.statistic / 2.0).exp(), "p");
    }

    #[test]
    fn jarque_bera_fails_for_empty_constant_and_non_finite_residuals() {
        let undefined = LeastSquaresError::DiagnosticStatisticUndefined {
            test: DiagnosticTest::JarqueBera,
        };
        assert_eq!(jarque_bera_test(&[]).unwrap_err(), undefined);
        assert_eq!(jarque_bera_test(&[0.0; 15]).unwrap_err(), undefined);
        assert_eq!(jarque_bera_test(&[2.5; 15]).unwrap_err(), undefined);
        assert_eq!(jarque_bera_test(&[1.0]).unwrap_err(), undefined);

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut resid = RESID_A;
            resid[3] = bad;
            assert_eq!(jarque_bera_test(&resid).unwrap_err(), undefined);
        }
    }

    #[test]
    fn jarque_bera_is_defined_for_two_distinct_residuals() {
        // `n = 2`でも分散は正なので定義できる（`S = 0`、`K = 1`）。
        let result = jarque_bera_test(&[-1.0, 1.0]).unwrap();
        assert_close(result.skewness + 1.0, 1.0, "skew");
        assert_close(result.kurtosis, 1.0, "kurt");
        assert_close(result.statistic, 2.0 / 6.0 * (4.0 / 4.0), "jb");
    }
}
