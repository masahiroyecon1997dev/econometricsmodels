//! 正規分布の裾を安定して計算する部品（逆ミルズ比とその超過分、`Φ(x)-1/2`、生存関数）。
//! Tobit（切断正規の量）とHeckman（選択式の逆ミルズ比）が使う。
//!
//! 尤度用のクランプ（`clamped_pdf_cdf`、`|z|<=8.13`）は通さない。逆ミルズ比そのものが説明変数や
//! 予測値に入る計算では、裾の値が要るため。

use statrs::distribution::{Continuous, Normal};

/// 逆ミルズ比・生存関数を連分数展開で評価する`a`の下限。連分数は`a>=3`で60段あれば相対誤差
/// `3e-17`以下に収束する。`a`がこれ未満では`normal_survival`（テイラー級数）で`Φ(-a)`を
/// 作って`φ(a)/Φ(-a)`を直接計算する。`a≈38`では`φ`・`Φ(-a)`がアンダーフローするため、
/// 裾は連分数でなければ評価できない。
pub(crate) const MILLS_CONTINUED_FRACTION_THRESHOLD: f64 = 3.0;

/// 連分数展開の段数（`a>=MILLS_CONTINUED_FRACTION_THRESHOLD`で倍精度に十分収束する）。
pub(crate) const MILLS_CONTINUED_FRACTION_DEPTH: u32 = 60;

/// `Φ(x)-1/2`（`x>=0`）を絶対誤差`≈5e-16`以下で計算する。`W=Φ(zb)-Φ(za)`で割る量は
/// `Φ`の誤差が`100`倍程度に増幅されて限界効果の標準誤差に現れる（`statrs`の`Normal::cdf`
/// （絶対誤差約`1.4e-11`）では`k=20`で相対`1e-8`ずれた。今の`Φ`は`libm::erfc`）ため、
/// `W`の裾の相対精度を保てるこの級数・連分数を使う。
/// `x<MILLS_CONTINUED_FRACTION_THRESHOLD`では`normal_cdf_minus_half_series`、それ以上では
/// `1/2-φ(x)/λ(x)`（`λ`は連分数、`Φ(x)`が1に近いので絶対誤差で足りる）。
pub(crate) fn normal_cdf_minus_half(normal: &Normal, x: f64) -> f64 {
    debug_assert!(x >= 0.0 || x.is_nan(), "requires x >= 0");
    if x >= MILLS_CONTINUED_FRACTION_THRESHOLD {
        let (lambda, _) = inverse_mills_ratio_continued_fraction(x, MILLS_CONTINUED_FRACTION_DEPTH);
        return 0.5 - normal.pdf(x) / lambda;
    }
    normal_cdf_minus_half_series(normal, x)
}

/// `Φ(x)-1/2=φ(x)·Σₙ x^{2n+1}/(2n+1)!!`（`x>=0`、全項が正で桁落ちなし）。`x<3`なら最大33項で
/// 収束する（打ち切り条件は項が和の`1e-17`以下）。上限500は収束しない入力（NaN等）での
/// 無限ループ防止。`x`が大きいほど項数が増えるため`x<MILLS_CONTINUED_FRACTION_THRESHOLD`で使う。
fn normal_cdf_minus_half_series(normal: &Normal, x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..=500u32 {
        term *= x2 / (2.0 * f64::from(n) + 1.0);
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    normal.pdf(x) * sum
}

/// 標準正規分布の生存関数`Φ(-a)`。`a<0`は`1/2+(Φ(-a)-1/2)`、`0<=a<3`は`1/2-(Φ(a)-1/2)`
/// （`Φ(-3)≈1.3e-3`で桁落ちは約3桁、`a→3`で相対誤差が最大`4e-13`）、`a>=3`は
/// `φ(a)/λ(a)`（連分数、相対`5e-16`以下）。`a>=3`は`a≈38`で`φ(a)/λ`が非正規化数になり
/// `a≳38.6`で0になるので、それより遠い裾は`inverse_mills_ratio_and_gap`（`φ`を作らない）を
/// 使う。本番経路（`inverse_mills_ratio_and_gap`）が呼ぶのは`a<3`のみ。
fn normal_survival(normal: &Normal, a: f64) -> f64 {
    if a < 0.0 {
        0.5 + normal_cdf_minus_half(normal, -a)
    } else if a < MILLS_CONTINUED_FRACTION_THRESHOLD {
        0.5 - normal_cdf_minus_half(normal, a)
    } else {
        let (lambda, _) = inverse_mills_ratio_continued_fraction(a, MILLS_CONTINUED_FRACTION_DEPTH);
        normal.pdf(a) / lambda
    }
}

/// 逆ミルズ比`λ(a)=φ(a)/Φ(-a)`（標準正規分布の右裾のハザード率）と、その`a`からの
/// 超過分`λ(a)-a`を返す。`a`が大きいと`λ≈a`で、引き算`λ-a`は桁落ちするため
/// （真値は`≈1/a`）、超過分は引き算せず直接計算して一緒に返す。
///
/// `a`が小さい（負を含む）ときは`normal_survival`の`Φ(-a)`を使い（`1-Φ(a)`は裾で0に潰れる
/// ため使わない）、`a>=MILLS_CONTINUED_FRACTION_THRESHOLD`では連分数展開
/// `λ(a)=a+1/(a+2/(a+3/(a+…)))`に切り替える（`φ`と`Φ(-a)`が`a≈38`でアンダーフローする
/// 領域でも有効）。
pub(crate) fn inverse_mills_ratio_and_gap(normal: &Normal, a: f64) -> (f64, f64) {
    if a < MILLS_CONTINUED_FRACTION_THRESHOLD {
        let lambda = normal.pdf(a) / normal_survival(normal, a);
        (lambda, lambda - a)
    } else {
        inverse_mills_ratio_continued_fraction(a, MILLS_CONTINUED_FRACTION_DEPTH)
    }
}

/// `inverse_mills_ratio_and_gap`の連分数展開（`depth>=2`段で打ち切り、内側から評価する）。
/// `a>0`が前提。`λ(a)-a=1/(a+2/(a+3/(a+…)))`は第2項以降の連分数の逆数として
/// 引き算なしに得られる。
pub(crate) fn inverse_mills_ratio_continued_fraction(a: f64, depth: u32) -> (f64, f64) {
    let mut t = a;
    for k in (2..=depth).rev() {
        t = a + f64::from(k) / t;
    }
    let gap = 1.0 / t;
    (a + gap, gap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_relative_eq(actual: f64, expected: f64, rtol: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= rtol * expected.abs(),
            "{what}: {actual} vs {expected}"
        );
    }

    /// 逆ミルズ比`λ(a)=φ(a)/Φ(-a)`とその超過分`λ(a)-a`の参照値。`a<=1`は
    /// `scipy.special.erfcx`（`λ=√(2/π)/erfcx(a/√2)`）、`a>=3`は連分数を60桁の10進演算で
    /// 20000段評価した値（超過分`λ-a`も同じ演算で直接作った値）。`a∈[2.5,3)`の参照は
    /// 70桁の10進演算のテイラー級数（`scipy`の`erfcx`と一致を確認済み）。直接計算
    /// （`a<MILLS_CONTINUED_FRACTION_THRESHOLD=3`、テイラー級数の`Φ`）と連分数の両方の領域、
    /// および切り替え点の前後（`2.9999`・`3.0`）を含む。
    #[test]
    fn inverse_mills_ratio_and_gap_match_high_precision_reference_on_both_branches() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        // (a, lambda, gap)。`a<3`のgapは`λ-a`の引き算で、`λ/gap≈12`倍に誤差が増幅される
        let cases = [
            (-5.0, 1.486_719_940_904_908_6e-6, None),
            (0.0, 0.797_884_560_802_865_4, None),
            (1.0, 1.525_135_276_160_981_3, None),
            (2.5, 2.822_744_797_663_907, Some(0.322_744_797_663_907_2)),
            (2.9, 3.190_315_139_542_982, Some(0.290_315_139_542_982)),
            (2.99, 3.273_805_823_492_689, Some(0.283_805_823_492_688_8)),
            (2.9999, 3.283_005_711_006_472, Some(0.283_105_711_006_471_4)),
            (3.0, 3.283_098_654_930_436, Some(0.283_098_654_930_436_5)),
            (5.0, 5.186_503_967_125_842, Some(0.186_503_967_125_842_1)),
            (10.0, 10.098_093_233_962_512, Some(0.098_093_233_962_511_96)),
            (29.9, 29.933_370_411_296_167, None),
            (38.0, 38.026_279_466_575_87, Some(0.026_279_466_575_868_99)),
            (
                100.0,
                100.009_998_000_999_26,
                Some(0.009_998_000_999_260_705),
            ),
            (1000.0, 1_000.000_999_998, Some(0.000_999_998_000_01)),
        ];
        for (a, lambda, gap) in cases {
            let (actual, actual_gap) = inverse_mills_ratio_and_gap(&normal, a);
            // 級数側（`a<3`）は`a→3`で`Φ(-a)=1/2-(Φ(a)-1/2)`の桁落ちが増え、`λ`は最大`4e-13`、
            // `gap`は最大`4e-12`（実測）。連分数側（`a>=3`）は`5e-16`以下
            let (lambda_rtol, gap_rtol) = if a < MILLS_CONTINUED_FRACTION_THRESHOLD {
                (1e-12, 1e-11)
            } else {
                (1e-14, 1e-13)
            };
            assert_relative_eq(actual, lambda, lambda_rtol, &format!("lambda({a})"));
            if let Some(gap) = gap {
                assert_relative_eq(actual_gap, gap, gap_rtol, &format!("gap({a})"));
            }
        }
    }

    /// 切り替え点`MILLS_CONTINUED_FRACTION_THRESHOLD`の前後で`λ`・`Φ(x)-1/2`・`Φ(-a)`が
    /// 連続（飛びがない）。直接計算側（テイラー級数）と連分数側が同じ値を返すことの確認。
    #[test]
    fn mills_ratio_and_normal_cdf_are_continuous_across_the_series_to_continued_fraction_switch() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let t = MILLS_CONTINUED_FRACTION_THRESHOLD;
        // 切り替え点の直前の浮動小数点数（傾きによる変化を除き、飛びだけを見る）
        let below = f64::from_bits(t.to_bits() - 1);
        let (lambda_below, _) = inverse_mills_ratio_and_gap(&normal, below);
        let (lambda_at, _) = inverse_mills_ratio_and_gap(&normal, t);
        // 飛びの実測は`λ`で`1.3e-13`、`Φ(-a)`で`3.6e-13`（級数側の桁落ち）。許容は`1e-12`
        assert!(
            (lambda_at - lambda_below).abs() < 1e-12,
            "lambda: below={lambda_below}, at={lambda_at}"
        );
        assert_relative_eq(
            normal_survival(&normal, below),
            normal_survival(&normal, t),
            1e-12,
            "survival around switch",
        );
        assert_relative_eq(
            normal_cdf_minus_half(&normal, below),
            normal_cdf_minus_half(&normal, t),
            1e-12,
            "cdf-1/2 around switch",
        );
    }

    /// `normal_cdf_minus_half`・`normal_survival`の精度（`statrs`の`Normal::cdf`は絶対誤差が
    /// 約`1.4e-11`で、これらはそれより正確）。参照は`scipy.special`（`0.5·erf(x/√2)`・`ndtr(-a)`）。
    /// `Φ(-8)≈6.2e-16`のような裾でも相対`1e-13`、`1/2`近傍も絶対`1e-16`級で一致する。
    #[test]
    fn normal_cdf_minus_half_and_survival_match_scipy_to_machine_precision() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        for (x, expected) in [
            (0.5, 0.191_462_461_274_013_06),
            (1.0, 0.341_344_746_068_542_9),
            (2.0, 0.477_249_868_051_820_8),
            (2.99, 0.498_605_112_764_507_75),
            (3.0, 0.498_650_101_968_369_9),
            (5.0, 0.499_999_713_348_428_13),
        ] {
            assert_relative_eq(
                normal_cdf_minus_half(&normal, x),
                expected,
                1e-14,
                &format!("Phi({x})-1/2"),
            );
        }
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
            assert_relative_eq(
                normal_survival(&normal, a),
                expected,
                1e-13,
                &format!("Phi(-{a})"),
            );
        }
    }

    /// 連分数展開は、切り替え点より上（`a=3`・`3.5`・`4`）でも、テイラー級数
    /// （`normal_cdf_minus_half_series`、切り替え点より上へ外挿して`Φ(-a)=1/2-(Φ(a)-1/2)`を作る）
    /// 由来の`φ(a)/Φ(-a)`と一致する。段数`MILLS_CONTINUED_FRACTION_DEPTH`が切り替え点でも
    /// 収束していることの確認で、段数を落とす（20等）と失敗する。級数側は`a`が大きいほど
    /// `Φ(-a)=1/2-(Φ(a)-1/2)`の桁落ち（相対`ε/Φ(-a)`）で精度が落ちるため、許容は`a`に応じて
    /// `Φ(-3)=1.3e-3`で`5e-13`、`Φ(-3.5)=2.3e-4`で`2e-12`、`Φ(-4)=3.2e-5`で`1e-11`（実測`4e-12`）。
    #[test]
    fn inverse_mills_ratio_continued_fraction_agrees_with_series_based_survival_near_the_switch() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        for (a, rtol) in [(3.0, 5e-13), (3.5, 2e-12), (4.0, 1e-11)] {
            let series_survival = 0.5 - normal_cdf_minus_half_series(&normal, a);
            let series_lambda = normal.pdf(a) / series_survival;
            let (cf, _) = inverse_mills_ratio_continued_fraction(a, MILLS_CONTINUED_FRACTION_DEPTH);
            assert_relative_eq(cf, series_lambda, rtol, &format!("cf vs series at a={a}"));
        }
    }

    /// 補助関数は`NaN`・`±inf`・`±40`でもpanicや無限ループなしに有限時間で戻り、値は
    /// `Φ(-a)`の定義（`a=-inf`で1、`a=+inf`で0、`NaN`は`NaN`）に従う。
    #[test]
    fn normal_cdf_helpers_handle_non_finite_and_far_tail_inputs_without_panicking() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        assert!(normal_survival(&normal, f64::NAN).is_nan());
        assert!(normal_cdf_minus_half(&normal, f64::NAN).is_nan());
        assert_eq!(normal_survival(&normal, f64::INFINITY), 0.0);
        assert_eq!(normal_survival(&normal, f64::NEG_INFINITY), 1.0);
        assert_eq!(normal_survival(&normal, -40.0), 1.0);
        assert!(normal_survival(&normal, 40.0) >= 0.0);
        assert_eq!(normal_cdf_minus_half(&normal, 40.0), 0.5);
        // 遠い裾の逆ミルズ比は有限（`φ`を作らない連分数）
        for a in [-1e8, -40.0, 40.0, 1e8] {
            let (lambda, gap) = inverse_mills_ratio_and_gap(&normal, a);
            assert!(lambda.is_finite() && gap.is_finite(), "a={a}");
        }
    }
}
