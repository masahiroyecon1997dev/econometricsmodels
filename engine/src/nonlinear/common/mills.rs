//! 逆ミルズ比とその超過分を裾まで安定に計算する。Tobit（切断正規の量）とHeckman（選択式の逆ミルズ比）が
//! 使う。`φ`・`Φ(-a)`は`shared::normal`。
//!
//! 尤度用のクランプ（`clamped_pdf_cdf`、`|z|<=8.13`）は通さない。逆ミルズ比そのものが説明変数や
//! 予測値に入る計算では、裾の値が要るため。

use crate::shared::normal::{normal_pdf, normal_sf};

/// 逆ミルズ比を連分数展開で評価する`a`の下限。連分数は`a>=3`で60段あれば相対誤差`3e-17`以下に
/// 収束する。`a`がこれ未満では`φ(a)/Φ(-a)`を直接計算する。超過分`λ(a)-a`の引き算の桁落ちは
/// この範囲なら約1桁（`λ/gap≈12`）で、`a≈38`では`φ`・`Φ(-a)`がアンダーフローするため、
/// 裾は連分数でなければ評価できない。
pub(crate) const MILLS_CONTINUED_FRACTION_THRESHOLD: f64 = 3.0;

/// 連分数展開の段数（`a>=MILLS_CONTINUED_FRACTION_THRESHOLD`で倍精度に十分収束する）。
pub(crate) const MILLS_CONTINUED_FRACTION_DEPTH: u32 = 60;

/// 逆ミルズ比`λ(a)=φ(a)/Φ(-a)`（標準正規分布の右裾のハザード率）と、その`a`からの
/// 超過分`λ(a)-a`を返す。`a`が大きいと`λ≈a`で、引き算`λ-a`は桁落ちするため
/// （真値は`≈1/a`）、超過分は引き算せず直接計算して一緒に返す。
///
/// `a`が小さい（負を含む）ときは`normal_sf`の`Φ(-a)`を使い（`1-Φ(a)`は裾で0に潰れる
/// ため使わない）、`a>=MILLS_CONTINUED_FRACTION_THRESHOLD`では連分数展開
/// `λ(a)=a+1/(a+2/(a+3/(a+…)))`に切り替える（`φ`と`Φ(-a)`が`a≈38`でアンダーフローする
/// 領域でも有効）。
pub(crate) fn inverse_mills_ratio_and_gap(a: f64) -> (f64, f64) {
    if a < MILLS_CONTINUED_FRACTION_THRESHOLD {
        let lambda = normal_pdf(a) / normal_sf(a);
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
    /// （`a<MILLS_CONTINUED_FRACTION_THRESHOLD=3`、`erfc`の`Φ(-a)`）と連分数の両方の領域、
    /// および切り替え点の前後（`2.9999`・`3.0`）を含む。
    #[test]
    fn inverse_mills_ratio_and_gap_match_high_precision_reference_on_both_branches() {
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
            let (actual, actual_gap) = inverse_mills_ratio_and_gap(a);
            // 直接計算側（`a<3`）の実測の最大は`λ`が`2e-15`、`gap`が`3e-14`。連分数側は`5e-16`以下
            assert_relative_eq(actual, lambda, 1e-14, &format!("lambda({a})"));
            if let Some(gap) = gap {
                assert_relative_eq(actual_gap, gap, 1e-13, &format!("gap({a})"));
            }
        }
    }

    /// 切り替え点`MILLS_CONTINUED_FRACTION_THRESHOLD`の前後で`λ`が連続（飛びがない）。
    /// 直接計算側と連分数側が同じ値を返すことの確認。
    #[test]
    fn mills_ratio_is_continuous_across_the_direct_to_continued_fraction_switch() {
        let t = MILLS_CONTINUED_FRACTION_THRESHOLD;
        // 切り替え点の直前の浮動小数点数（傾きによる変化を除き、飛びだけを見る）
        let below = f64::from_bits(t.to_bits() - 1);
        let (lambda_below, _) = inverse_mills_ratio_and_gap(below);
        let (lambda_at, _) = inverse_mills_ratio_and_gap(t);
        assert_relative_eq(lambda_at, lambda_below, 1e-14, "lambda around switch");
    }

    /// 連分数展開は、切り替え点（`a=3`）とその上（`3.5`・`4`）で、直接計算`φ(a)/Φ(-a)`と一致する。
    /// 段数`MILLS_CONTINUED_FRACTION_DEPTH`が切り替え点でも収束していることの確認で、段数を
    /// 落とす（20等）と失敗する。
    #[test]
    fn inverse_mills_ratio_continued_fraction_agrees_with_the_direct_ratio_near_the_switch() {
        for a in [3.0, 3.5, 4.0] {
            let direct = normal_pdf(a) / normal_sf(a);
            let (cf, _) = inverse_mills_ratio_continued_fraction(a, MILLS_CONTINUED_FRACTION_DEPTH);
            assert_relative_eq(cf, direct, 1e-14, &format!("cf vs direct at a={a}"));
        }
    }

    /// 非有限・遠い裾の引数でもpanicせず、`a=-inf`で`λ=0`、`NaN`は`NaN`。遠い裾は有限
    /// （`φ`を作らない連分数）。
    #[test]
    fn inverse_mills_ratio_handles_non_finite_and_far_tail_inputs() {
        assert_eq!(inverse_mills_ratio_and_gap(f64::NEG_INFINITY).0, 0.0);
        assert!(inverse_mills_ratio_and_gap(f64::NAN).0.is_nan());
        for a in [-1e8, -40.0, 40.0, 1e8] {
            let (lambda, gap) = inverse_mills_ratio_and_gap(a);
            assert!(lambda.is_finite() && gap.is_finite(), "a={a}");
        }
    }
}
