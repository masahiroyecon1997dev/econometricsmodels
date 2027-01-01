//! 標準正規分布の密度`φ`・累積分布関数`Φ`・生存関数`1-Φ`・`Φ-1/2`・`ln Φ`・`ln φ`
//! （`erf`・`erfc`は`libm`）と、それを使う分布型[`StandardNormal`]。
//!
//! `statrs`の`Normal::cdf`・`sf`は`erfc`の近似の精度が低く、相対誤差が最大約`1e-10`
//! （`z=-0.75`付近）ある。`libm::erfc`は約`1e-14`（130桁の参照値との比較。`Φ`は`[-8.2, 8.2]`、
//! 生存関数は`[0, 10]`）で、`statrs`より10〜25%速い。引数`z/√2`の丸めが`erfc`で`z²`倍に増幅されるので、
//! 相対誤差は約`z²·1e-16`（`|z|≲10`で`1e-14`程度。`|z|≳37.5`は`erfc`が非正規化数・0になる）。
//! Probit・Tobit・Heckmanの尤度・予測・限界効果、順序プロビットの尤度（`ln Φ`・`ln φ`）、
//! z検定のp値（Logit・Probit・Tobit・GMM）、Durbin-Watson検定の正規近似はここを通す。
//! 臨界値（`inverse_cdf`）は`statrs`の値が`2e-16`以内なのでそのまま使う。

use std::f64::consts::SQRT_2;

use statrs::consts::SQRT_2PI;
use statrs::distribution::{ContinuousCDF, Normal};
use statrs::statistics::{Max, Min};

/// 標準正規分布の密度`φ(x)`。`±∞`で0、`NaN`は`NaN`。
pub(crate) fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / SQRT_2PI
}

/// `Φ(x)-1/2=erf(x/√2)/2`（奇関数）。`Φ(x)-1/2`の引き算と違い、`x`が0に近くても相対精度を保つ。
/// `a<0<b`の`Φ(b)-Φ(a)`を正の項の和にするために使う。`x`が`NaN`なら`NaN`。
pub(crate) fn normal_cdf_minus_half(x: f64) -> f64 {
    0.5 * libm::erf(x / SQRT_2)
}

/// 標準正規分布の累積分布関数`Φ(z)`。`z`が`NaN`なら`NaN`。
pub(crate) fn normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / SQRT_2)
}

/// 標準正規分布の生存関数`1-Φ(z)=Φ(-z)`。`1 - Φ(z)`と違い、`z`が大きい裾でも桁落ちしない
/// （`z=10`で`7.6e-24`）。`z`が`NaN`なら`NaN`。
pub(crate) fn normal_sf(z: f64) -> f64 {
    0.5 * libm::erfc(z / SQRT_2)
}

/// `ln Φ(x)`の漸近展開に切り替える境界。これより大きい`x`は`erfc`の値の対数を取る
/// （`Φ(-20) ≈ 2.8e-89`は正規化数で、`erfc`の相対誤差`z²·1e-16`は`ln Φ`の絶対誤差`4e-14`、
/// 相対誤差`2e-16`にしかならない）。
const LN_CDF_ASYMPTOTIC_BELOW: f64 = -20.0;

/// 漸近展開の補正項`Σ (-1)ⁿ(2n-1)!!/x²ⁿ`の項数。`x = -20`で次の項は約`1e-21`（相対）。
const LN_CDF_ASYMPTOTIC_TERMS: u32 = 12;

/// `½ ln(2π)`
const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;

/// 標準正規分布の累積分布関数の対数`ln Φ(x)`。[`normal_cdf`]の対数と違い、深い左裾（`erfc`が非正規化数・
/// 0になる`x ≲ -37.5`）でも有限で桁を落とさず、右裾（`Φ ≈ 1`）でも`ln(1 - Φ(-x))`の小さい値を保つ。
///
/// - `x > 0`: `ln1p(-½·erfc(x/√2))`（`Φ(-x)`を経由して`1 - Φ(-x)`の対数を取る）
/// - `-20 < x ≤ 0`: `ln(½·erfc(-x/√2))`
/// - `x ≤ -20`: 漸近展開`-x²/2 - ln(-x) - ½ln2π + ln1p(Σ_{n=1}^{12} (-1)ⁿ(2n-1)!!/x²ⁿ)`
///
/// `ln Φ(+∞) = 0`、`ln Φ(-∞) = -∞`、`NaN`は`NaN`。
pub(crate) fn ln_normal_cdf(x: f64) -> f64 {
    if x > 0.0 {
        (-0.5 * libm::erfc(x / SQRT_2)).ln_1p()
    } else if x > LN_CDF_ASYMPTOTIC_BELOW {
        (0.5 * libm::erfc(-x / SQRT_2)).ln()
    } else if x == f64::NEG_INFINITY {
        // 順序モデルの最下位カテゴリの下端（`b = -∞`）で毎回通るので、展開のループを省く。
        f64::NEG_INFINITY
    } else {
        // `NaN`もここに来て、`NaN`を返す。
        ln_normal_cdf_asymptotic(-x)
    }
}

/// `ln Φ(-t)`の漸近展開`-t²/2 - ln t - ½ln2π + ln1p(Σ_{n=1}^{12} (-1)ⁿ(2n-1)!!/t²ⁿ)`（`t ≥ 20`で使う）。
fn ln_normal_cdf_asymptotic(t: f64) -> f64 {
    let inv_t2 = 1.0 / (t * t);
    let mut term = 1.0;
    let mut correction = 0.0;
    for n in 1..=LN_CDF_ASYMPTOTIC_TERMS {
        term *= -f64::from(2 * n - 1) * inv_t2;
        correction += term;
    }
    -0.5 * t * t - t.ln() - HALF_LN_TWO_PI + correction.ln_1p()
}

/// 標準正規分布の密度の対数`ln φ(x) = -x²/2 - ½ln2π`。`±∞`で`-∞`、`NaN`は`NaN`。
pub(crate) fn ln_normal_pdf(x: f64) -> f64 {
    -0.5 * x * x - HALF_LN_TWO_PI
}

/// 標準正規分布。`cdf`・`sf`を[`normal_cdf`]・[`normal_sf`]で評価する、z検定のp値と臨界値用の分布型
/// （[`crate::shared::inference`]の関数が`ContinuousCDF`を要求するため）。`statrs`の`Normal`と違い
/// 構築が失敗しない。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StandardNormal;

impl Min<f64> for StandardNormal {
    fn min(&self) -> f64 {
        f64::NEG_INFINITY
    }
}

impl Max<f64> for StandardNormal {
    fn max(&self) -> f64 {
        f64::INFINITY
    }
}

impl ContinuousCDF<f64, f64> for StandardNormal {
    fn cdf(&self, x: f64) -> f64 {
        normal_cdf(x)
    }

    fn sf(&self, x: f64) -> f64 {
        normal_sf(x)
    }

    /// 分位点は`statrs`の値をそのまま使う（`0.90`・`0.95`・`0.975`・`0.995`で相対誤差`2e-16`以内）。
    fn inverse_cdf(&self, p: f64) -> f64 {
        Normal::standard().inverse_cdf(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 90桁の10進演算で求めた`φ(x)`の参照値。
    const PDF_REFERENCE: [(f64, f64); 8] = [
        (0.0, 0.3989422804014327),
        (0.5, 0.35206532676429947),
        (1.0, 0.24197072451914334),
        (2.5, 0.017528300493568537),
        (3.0, 0.0044318484119380075),
        (8.0, 5.052271083536892e-15),
        (20.0, 5.520948362159764e-88),
        (37.0, 2.1200065515246056e-298),
    ];

    /// 130桁の10進演算（`Φ(z)=1/2+φ(z)Σ z^{2n+1}/(2n+1)!!`）で求めた参照値。
    const CDF_REFERENCE: [(f64, f64); 9] = [
        (-8.0, 6.220960574271784e-16),
        (-5.0, 2.866515718791939e-7),
        (-3.0, 0.0013498980316300946),
        (-0.75, 0.2266273523768682),
        (-0.5, 0.3085375387259869),
        (1.0, 0.8413447460685429),
        (2.0, 0.9772498680518208),
        (3.5, 0.9997673709209645),
        (8.0, 0.9999999999999993),
    ];

    /// `Φ`は参照値と相対`1e-14`以内で一致する（`statrs`の`Normal::cdf`は`z=-0.75`付近で`1e-10`）。
    #[test]
    fn normal_cdf_matches_high_precision_reference_values() {
        for (z, expected) in CDF_REFERENCE {
            let got = normal_cdf(z);
            assert!(
                ((got - expected) / expected).abs() < 1e-14,
                "z={z}: got {got:e}, expected {expected:e}"
            );
        }
    }

    /// `statrs`の`Normal::cdf`が最もずれる`z=-1`付近（相対`8.6e-11`）で、`Φ`が機械精度で一致する。
    #[test]
    fn normal_cdf_is_accurate_at_minus_one() {
        let expected = 0.15865525393145707; // Φ(-1)
        let err = ((normal_cdf(-1.0) - expected) / expected).abs();
        assert!(err < 1e-15, "relative error {err:e}");
    }

    /// `φ`は90桁の10進演算の参照値と一致する（`x²`が丸めなく表せる点。`x = 37`の`φ≈2e-298`まで
    /// 相対精度を保つ）。
    #[test]
    fn normal_pdf_matches_high_precision_reference_values() {
        for (x, expected) in PDF_REFERENCE {
            for signed in [x, -x] {
                let got = normal_pdf(signed);
                assert!(
                    ((got - expected) / expected).abs() < 5e-16,
                    "x={signed}: {got:e} vs {expected:e}"
                );
            }
        }
        assert_eq!(normal_pdf(f64::INFINITY), 0.0);
        assert_eq!(normal_pdf(f64::NEG_INFINITY), 0.0);
        assert_eq!(normal_pdf(1e200), 0.0);
        assert!(normal_pdf(f64::NAN).is_nan());
    }

    /// `Φ(x)-1/2`は`scipy.special`の`0.5·erf(x/√2)`と一致する。0の近くでも相対精度を保ち、奇関数。
    #[test]
    fn normal_cdf_minus_half_matches_scipy_to_machine_precision() {
        for (x, expected) in [
            (0.5, 0.191_462_461_274_013_06),
            (1.0, 0.341_344_746_068_542_9),
            (2.0, 0.477_249_868_051_820_8),
            (2.99, 0.498_605_112_764_507_75),
            (3.0, 0.498_650_101_968_369_9),
            (5.0, 0.499_999_713_348_428_13),
        ] {
            let got: f64 = normal_cdf_minus_half(x);
            assert!(
                ((got - expected) / expected).abs() < 1e-14,
                "x={x}: {got:e}"
            );
            assert_eq!(normal_cdf_minus_half(-x), -got, "x={x}");
        }
        // `x`が小さいと`Φ(x)-1/2≈x·φ(0)`（`cdf - 0.5`の引き算では桁を失う）。
        let tiny = 1e-12;
        let expected = tiny * normal_pdf(0.0);
        assert!(((normal_cdf_minus_half(tiny) - expected) / expected).abs() < 1e-15);
        assert_eq!(normal_cdf_minus_half(40.0), 0.5);
        assert_eq!(normal_cdf_minus_half(f64::INFINITY), 0.5);
        assert!(normal_cdf_minus_half(f64::NAN).is_nan());
    }

    /// 生存関数`Φ(-a)`は`scipy.special.ndtr(-a)`と一致する（裾の`Φ(-8)≈6.2e-16`も相対精度）。
    #[test]
    fn normal_sf_matches_scipy_to_machine_precision() {
        for (a, expected) in [
            (-2.0, 0.977_249_868_051_820_8),
            (0.0, 0.5),
            (1.0, 0.158_655_253_931_457_07),
            (2.0, 0.022_750_131_948_179_195),
            (2.99, 0.001_394_887_235_492_246_8),
            (3.0, 0.001_349_898_031_630_093_3),
            (4.0, 3.167_124_183_311_986e-5),
            (8.0, 6.220_960_574_271_74e-16),
        ] {
            let got: f64 = normal_sf(a);
            assert!(
                ((got - expected) / expected).abs() < 1e-13,
                "a={a}: {got:e}"
            );
        }
    }

    /// 生存関数は`Φ(-z)`と一致し、裾で`1 - Φ(z)`のように0に潰れない。
    #[test]
    fn normal_sf_mirrors_cdf_and_keeps_far_tail() {
        for (z, _) in CDF_REFERENCE {
            // `sf(z) = Φ(-z)`と、`Φ(z) + sf(z) = 1`。
            let mirrored = normal_cdf(-z);
            assert!(
                ((normal_sf(z) - mirrored) / mirrored).abs() < 1e-14,
                "z={z}"
            );
            assert!((normal_cdf(z) + normal_sf(z) - 1.0).abs() < 1e-15, "z={z}");
        }
        let sf10 = normal_sf(10.0);
        assert!(((sf10 - 7.619853024160525e-24) / 7.619853024160525e-24).abs() < 1e-13);
        assert_eq!(
            1.0 - normal_cdf(10.0),
            0.0,
            "premise: 1 - cdf loses the tail"
        );
    }

    #[test]
    fn normal_cdf_and_sf_handle_special_values() {
        assert_eq!(normal_cdf(0.0), 0.5);
        assert_eq!(normal_sf(0.0), 0.5);
        assert_eq!(normal_cdf(f64::INFINITY), 1.0);
        assert_eq!(normal_cdf(f64::NEG_INFINITY), 0.0);
        assert_eq!(normal_sf(f64::INFINITY), 0.0);
        assert_eq!(normal_sf(f64::NEG_INFINITY), 1.0);
        assert!(normal_cdf(f64::NAN).is_nan());
        assert!(normal_sf(f64::NAN).is_nan());
    }

    /// 130桁の10進演算で求めた`ln Φ(x)`の参照値（`x ≥ -6`は上の級数、それより左は Mills 比の連分数
    /// `Φ(-t) = φ(t)/(t + 1/(t + 2/(t + …)))`。両者は`x = -6, -8, -10`で相対`1e-108`以内で一致）。
    const LN_CDF_REFERENCE: [(f64, f64); 19] = [
        (10.0, -7.619853024160525e-24),
        (5.0, -2.866516129637636e-07),
        (3.0, -0.0013508099647481938),
        (1.0, -0.17275377902344988),
        (0.0, -std::f64::consts::LN_2),
        (-0.75, -1.4844482299196562),
        (-1.0, -1.8410216450092636),
        (-3.0, -6.607726221510349),
        (-5.0, -15.064998393988725),
        (-10.0, -53.23128515051247),
        (-19.99, -203.71670771720844),
        (-20.0, -203.91715537109727),
        (-20.01, -204.1177027786599),
        (-30.0, -454.3212439563432),
        (-38.0, -726.5572160188201),
        (-40.0, -804.6084420137538),
        (-100.0, -5005.524208694205),
        (-1000.0, -500007.82669481216),
        (-100000.0, -5000000012.431864),
    ];

    /// `ln Φ`は参照値と相対`1e-14`以内（右裾の`x = 10`は`2e-14`）で一致する。`normal_cdf(x).ln()`が`-∞`になる深い裾（`x ≲ -38.5`）と、
    /// `Φ ≈ 1`の右裾（`x = 10`で`-7.6e-24`。`normal_cdf(10).ln()`は0）を含む。
    #[test]
    fn ln_normal_cdf_matches_high_precision_reference_values() {
        for (x, expected) in LN_CDF_REFERENCE {
            let got = ln_normal_cdf(x);
            // 右裾は`ln Φ(x) ≈ -Φ(-x)`で、`erfc`の相対誤差`x²·1e-16`（`x = 10`で`1e-14`）がそのまま出る。
            let rtol = if x >= 10.0 { 2e-14 } else { 1e-14 };
            assert!(
                ((got - expected) / expected).abs() < rtol,
                "x={x}: got {got:e}, expected {expected:e}, rel {:e}",
                ((got - expected) / expected).abs()
            );
        }
        assert_eq!(normal_cdf(-40.0).ln(), f64::NEG_INFINITY, "premise");
        assert_eq!(normal_cdf(10.0).ln(), 0.0, "premise");
    }

    /// 継ぎ目（`x = -20`）の両側の式が、継ぎ目で丸めの範囲で一致する（漸近展開を`-20`より右へ、`erfc`の式を
    /// `-20`より左へ延長して比べる）。
    #[test]
    fn ln_normal_cdf_is_continuous_at_the_asymptotic_seam() {
        let via_erfc = |x: f64| (0.5 * libm::erfc(-x / SQRT_2)).ln();
        for x in [-20.5, -20.0, -19.5] {
            let asymptotic = ln_normal_cdf_asymptotic(-x);
            assert!(
                ((asymptotic - via_erfc(x)) / asymptotic).abs() < 1e-15,
                "x={x}: {asymptotic} vs {}",
                via_erfc(x)
            );
        }
        // 継ぎ目をまたいで単調増加。
        let below = ln_normal_cdf(-20.0);
        let above = ln_normal_cdf(-20.0 + 1e-12);
        assert!(below < above, "{below} vs {above}");
    }

    #[test]
    fn ln_normal_cdf_handles_special_values() {
        assert_eq!(ln_normal_cdf(f64::INFINITY), 0.0);
        assert_eq!(ln_normal_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(ln_normal_cdf(f64::NAN).is_nan());
        assert_eq!(ln_normal_cdf(-1e300), f64::NEG_INFINITY);
        // 中間の値では`normal_cdf`の対数と一致する。
        for x in [-8.0, -2.5, -0.1, 0.4, 2.0, 6.0] {
            assert!(
                (ln_normal_cdf(x) - normal_cdf(x).ln()).abs() < 1e-14,
                "x={x}"
            );
        }
    }

    /// `ln φ`は`statrs`の密度（`3e-16`で正確）の対数と一致し、`φ`が0にアンダーフローする裾でも有限。
    #[test]
    fn ln_normal_pdf_matches_the_log_of_the_density() {
        use statrs::distribution::Continuous;
        let density = Normal::standard();
        for x in [-30.0, -5.0, -1.0, 0.0, 0.3, 4.0] {
            let expected = density.pdf(x).ln();
            assert!(
                (ln_normal_pdf(x) - expected).abs() < 1e-14 * expected.abs().max(1.0),
                "x={x}"
            );
        }
        assert!((ln_normal_pdf(-100.0) - (-5000.0 - HALF_LN_TWO_PI)).abs() < 1e-12);
        assert_eq!(ln_normal_pdf(f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_normal_pdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(ln_normal_pdf(f64::NAN).is_nan());
    }

    #[test]
    fn standard_normal_delegates_to_the_accurate_functions() {
        let dist = StandardNormal;
        assert_eq!(dist.cdf(-0.75), normal_cdf(-0.75));
        assert_eq!(dist.sf(0.75), normal_sf(0.75));
        assert_eq!(dist.min(), f64::NEG_INFINITY);
        assert_eq!(dist.max(), f64::INFINITY);
        // 分位点は`statrs`と同じで、`cdf`で往復できる。
        let z = dist.inverse_cdf(0.975);
        assert!(((z - 1.959963984540054) / 1.959963984540054).abs() < 1e-15);
        assert!((dist.cdf(z) - 0.975).abs() < 1e-15);
    }

    /// `inference`の関数に`StandardNormal`を通した結果。遠い裾のp値が0に潰れず（`1 - cdf`だと0）、
    /// 臨界値は`scipy.stats.norm.ppf`の値と一致する（`confidence_level`は0.8・0.95・0.99・0.999）。
    #[test]
    fn standard_normal_works_with_the_inference_functions() {
        use crate::shared::inference::{compute_inference_stat, critical_value};

        let dist = StandardNormal;
        let crit = critical_value(&dist, 0.95);
        let stat = compute_inference_stat(&dist, 10.0, 1.0, crit);
        let expected_p = 2.0 * 7.619853024160525e-24;
        assert!(((stat.p_value - expected_p) / expected_p).abs() < 1e-13);
        assert_eq!(stat.stat, 10.0);

        for (level, expected) in [
            (0.8, 1.2815515655446004),
            (0.95, 1.959963984540054),
            (0.99, 2.5758293035489004),
            (0.999, 3.2905267314919255),
        ] {
            let got = critical_value(&dist, level);
            assert!(
                ((got - expected) / expected).abs() < 1e-14,
                "level={level}: {got} vs {expected}"
            );
        }
    }
}
