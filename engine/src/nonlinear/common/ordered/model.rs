//! 順序モデルの数式の骨格（リンク非依存）: 区間の確率の対数とスコアの比（対数空間）、対数尤度、
//! カテゴリ別確率。リンクは[`OrderedLink`]の`ln F`・`ln f`・`f'/f`を通してだけ使う。
//!
//! ## 記法
//!
//! 観測`i`のカテゴリ番号を`r`（`0..K`、`y - 最小のコード`）、線形予測子を`η = x'β`、閾値を
//! `τ₀<…<τ_{K-2}`（`c = K-1`個）とする。区間の上端`a = τ_r - η`（`r = K-1`では`+∞`）、下端
//! `b = τ_{r-1} - η`（`r = 0`では`-∞`）、確率`P = F(a) - F(b)`。対数尤度への寄与`ℓ = ln P`の
//! `a`・`b`による微分は、`A = f(a)/P`・`B = -f(b)/P`・`g = f'/f`とおいて
//!
//! - `∂ℓ/∂a = A`、`∂ℓ/∂b = B`
//! - `∂²ℓ/∂a² = A·g(a) - A²`、`∂²ℓ/∂b² = B·g(b) - B²`、`∂²ℓ/∂a∂b = -A·B`
//!
//! で、パラメータへは`∂a/∂β = ∂b/∂β = -x`・`∂a/∂τ_r = ∂b/∂τ_{r-1} = 1`の連鎖律で戻す。
//!
//! ## 数値の安定化（対数空間）
//!
//! `F(a) - F(b)`は、`a`・`b`が同じ側の裾にあると近い2つの値の引き算で桁を失い、深い裾では0に
//! アンダーフローする。そこで (1) `a + b > 0`なら対称性`F(-x) = 1 - F(x)`で`P = F(-b) - F(-a)`に
//! 反転して、引き算を常に`F ≤ ½`の側で行い、(2) `ln P = ln F(u) + ln(1 - exp(ln F(v) - ln F(u)))`
//! （`(u, v)`は反転後の上端・下端）を対数のまま評価する。スコアの比は`P`を経由せず
//! `A = exp(ln f(a) - ln P)`で作る（`P`が0にアンダーフローしても`0/0`にならない）。端のカテゴリは
//! `ln F(+∞) = 0`・`ln F(-∞) = -∞`として同じ式で扱い、`A·g(a)`（`B·g(b)`）は端で0とする（正規分布の
//! `g(±∞) = ∓∞`で`0·∞`にしないため）。片側だけをクランプする方法（Probitの`U_CLAMP`）は、
//! `a`・`b`の両方が同じ値にクランプされると`P = 0`になるので使わない。

use super::link::OrderedLink;
use crate::nonlinear::common::{compensated_sum, linear_predictor};
use faer::Mat;

/// `ln(1 - e^x)`（`x ≤ 0`）。`x > -ln 2`では`ln(-expm1(x))`、それ以外は`ln1p(-e^x)`で、
/// どちらの側でも桁を失わない。`x = 0`で`-∞`、`x = -∞`で`0`。
fn ln_one_minus_exp(x: f64) -> f64 {
    if x > -std::f64::consts::LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

/// 区間`(b, a]`の確率`P = F(a) - F(b)`の対数（モジュールdocの反転＋対数空間の式）。
/// `a > b`を前提にする（`a = b`なら`-∞`）。`a = +∞`・`b = -∞`の端も同じ式で扱う。
///
/// 反転後の上端の`ln F(u)`が`-∞`なら、`0 ≤ F(v) ≤ F(u) = 0`なので`-∞`を返す（式のままだと
/// `-∞ - (-∞) = NaN`）。`ln F(u)`が`-∞`になるのは、`η`が`±∞`に溢れて`u = -∞`のときと、正規で`u`が
/// 有限でも`u ≲ -2e154`のとき。主に`predict`の新しいデータで通る（理屈の上では
/// [`ordered_log_likelihood`]の試行点も通り、その点の対数尤度は`-∞`になる）。
pub(super) fn ln_interval_prob<L: OrderedLink>(upper: f64, lower: f64) -> f64 {
    let (u, v) = if upper + lower > 0.0 {
        (-lower, -upper)
    } else {
        (upper, lower)
    };
    let ln_fu = L::ln_cdf(u);
    if ln_fu == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    ln_fu + ln_one_minus_exp(L::ln_cdf(v) - ln_fu)
}

/// 観測1件の対数尤度への寄与と、その`a`・`b`による1階・2階微分（モジュールdocの記法）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct IntervalTerms {
    /// `ln P`
    pub(super) ln_p: f64,
    /// `∂ℓ/∂a = A = f(a)/P`（`a = +∞`で0）
    pub(super) d_upper: f64,
    /// `∂ℓ/∂b = B = -f(b)/P`（`b = -∞`で0）
    pub(super) d_lower: f64,
    /// `∂²ℓ/∂a² = A·g(a) - A²`
    pub(super) d2_upper: f64,
    /// `∂²ℓ/∂b² = B·g(b) - B²`
    pub(super) d2_lower: f64,
    /// `∂²ℓ/∂a∂b = -A·B`
    pub(super) d2_cross: f64,
    /// 線形予測子`η`による2階微分`∂²ℓ/∂η² = A·g(a) + B·g(b) - (A+B)²`（`= ∂²ℓ/∂a² + 2∂²ℓ/∂a∂b + ∂²ℓ/∂b²`）
    pub(super) d2_eta: f64,
    /// `∂²ℓ/∂η∂a = -A·(g(a) - (A+B))`（`= -(∂²ℓ/∂a² + ∂²ℓ/∂a∂b)`）
    pub(super) d2_eta_upper: f64,
    /// `∂²ℓ/∂η∂b = -B·(g(b) - (A+B))`（`= -(∂²ℓ/∂a∂b + ∂²ℓ/∂b²)`）
    pub(super) d2_eta_lower: f64,
}

/// [`IntervalTerms`]を計算する。スコアの比は`exp(ln f - ln P)`で作る（モジュールdoc）。
/// `ln P`が非有限のとき（呼び出し側が`cost=+∞`として扱う点）は、微分の値は意味を持たない。
///
/// **`η`による2階微分は`A+B`をまとめて作る**: 区間の幅`δ = a - b`が小さいと`A ≈ -B ≈ 1/δ`で、
/// `∂²ℓ/∂a² + 2∂²ℓ/∂a∂b + ∂²ℓ/∂b²`をそのまま足すと`1/δ²`の項の打ち消し合いで絶対誤差が`ε/δ²`になる。
/// `(A+B)²`の形なら`A+B`（`O(1)`）を先に作るので、誤差は`ε/δ`に収まる（観測の少ないカテゴリで閾値が近い
/// ときに効く）。
///
/// **深い裾の2階微分の精度**: 正規では`A ≈ |a|`・`g(a) = -a`で、`A·g(a) - A²`が打ち消し合う（真の値は約`-1`）。
/// `A`の相対誤差は約`ε·a²/2`なので、2階微分の誤差は約`ε·a⁴/2`で増え（`|a| = 100`で`6e-8`、`10³`で`1e-5`）、
/// `|a| ≳ 3·10⁴`では凹性が数値的に破れうる。標準化した空間でそこまで離れた点は分離データでも現れず
/// （停止点の`|θ|`は数十）、NewtonのLMラダーも保険になるので補正はしない。
pub(super) fn interval_terms<L: OrderedLink>(upper: f64, lower: f64) -> IntervalTerms {
    let ln_p = ln_interval_prob::<L>(upper, lower);
    let d_upper = (L::ln_pdf(upper) - ln_p).exp();
    let d_lower = -(L::ln_pdf(lower) - ln_p).exp();
    // 端（`±∞`）ではスコアの比が0なので、`g`の値は使われない。`g(±∞)`が無限大のリンク（正規）で
    // `0·∞ = NaN`にならないよう0を入れる（有限の端点では`g`そのもの）。
    let slope = |x: f64| {
        if x.is_finite() {
            L::pdf_log_slope(x)
        } else {
            0.0
        }
    };
    let (slope_upper, slope_lower) = (slope(upper), slope(lower));
    let d_sum = d_upper + d_lower;
    IntervalTerms {
        ln_p,
        d_upper,
        d_lower,
        d2_upper: d_upper * slope_upper - d_upper * d_upper,
        d2_lower: d_lower * slope_lower - d_lower * d_lower,
        d2_cross: -d_upper * d_lower,
        d2_eta: d_upper * slope_upper + d_lower * slope_lower - d_sum * d_sum,
        d2_eta_upper: -d_upper * (slope_upper - d_sum),
        d2_eta_lower: -d_lower * (slope_lower - d_sum),
    }
}

/// カテゴリ番号`r`の観測の区間の上端`a = τ_r - η`と下端`b = τ_{r-1} - η`（端は`±∞`）。
#[inline]
pub(super) fn interval_bounds(cutpoints: &[f64], r: usize, eta: f64) -> (f64, f64) {
    let upper = cutpoints.get(r).map_or(f64::INFINITY, |t| t - eta);
    let lower = r
        .checked_sub(1)
        .and_then(|j| cutpoints.get(j))
        .map_or(f64::NEG_INFINITY, |t| t - eta);
    (upper, lower)
}

/// 閾値が狭義単調増加か（実行可能領域。`NaN`を含めば偽）。
pub(crate) fn cutpoints_increasing(cutpoints: &[f64]) -> bool {
    cutpoints.windows(2).all(|w| w[0] < w[1])
}

/// 対数尤度`Σᵢ ln Pᵢ`（補償和）。`params`は傾き`k`個の後に閾値。閾値が狭義単調増加でなければ`-∞`。
/// `x`は標準化空間・元のスケールのどちらでもよい（`params`と同じ空間のもの）。
pub(crate) fn ordered_log_likelihood<L: OrderedLink>(
    x: &Mat<f64>,
    category: &[usize],
    params: &[f64],
) -> f64 {
    let (slopes, cutpoints) = params.split_at(x.ncols());
    if !cutpoints_increasing(cutpoints) {
        return f64::NEG_INFINITY;
    }
    compensated_sum(category.iter().enumerate().map(|(i, &r)| {
        let (upper, lower) = interval_bounds(cutpoints, r, linear_predictor(x, i, slopes));
        ln_interval_prob::<L>(upper, lower)
    }))
}

/// 線形予測子`η`の観測の、全カテゴリの確率（`K = cutpoints.len() + 1`個、和は1）。
/// 各確率は対数空間の式から`exp(ln P)`で求める（裾で桁を失わない）。
pub(crate) fn category_probabilities<L: OrderedLink>(eta: f64, cutpoints: &[f64]) -> Vec<f64> {
    (0..=cutpoints.len())
        .map(|r| {
            let (upper, lower) = interval_bounds(cutpoints, r, eta);
            ln_interval_prob::<L>(upper, lower).exp()
        })
        .collect()
}

#[cfg(test)]
mod tests {

    use super::super::link::{LogisticLink, NormalLink};
    use super::*;
    use crate::shared::normal::normal_cdf;

    fn logistic(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// 区間の確率は、素朴な差`F(a)-F(b)`が正確な範囲でそれと一致し、端のカテゴリ（`±∞`）でも
    /// 正しい。反転（`a + b > 0`）の有無で値が対称になる。`cdf`は素朴な式の`F`。
    fn check_interval_prob_against_the_difference_of_cdfs<L: OrderedLink>(cdf: fn(f64) -> f64) {
        for (a, b) in [
            (1.0, -1.0),
            (0.3, -2.0),
            (2.5, 1.0),
            (-1.0, -4.0),
            (0.0, -0.1),
        ] {
            let expected = (cdf(a) - cdf(b)).ln();
            assert!(
                (ln_interval_prob::<L>(a, b) - expected).abs() < 1e-13,
                "({a},{b})"
            );
            assert!(
                (ln_interval_prob::<L>(-b, -a) - ln_interval_prob::<L>(a, b)).abs() < 1e-14,
                "symmetry ({a},{b})"
            );
        }
        assert!((ln_interval_prob::<L>(f64::INFINITY, 0.4) - (1.0 - cdf(0.4)).ln()).abs() < 1e-14);
        assert!((ln_interval_prob::<L>(0.4, f64::NEG_INFINITY) - cdf(0.4).ln()).abs() < 1e-14);
        assert_eq!(ln_interval_prob::<L>(1.0, 1.0), f64::NEG_INFINITY);
    }

    #[test]
    fn ln_interval_prob_matches_the_difference_of_cdfs_and_handles_the_ends() {
        check_interval_prob_against_the_difference_of_cdfs::<LogisticLink>(logistic);
        check_interval_prob_against_the_difference_of_cdfs::<NormalLink>(normal_cdf);
    }

    /// 深い裾（正の側の`a=40, b=39`。素朴な差は`1 - 1 = 0`）でも、反転と対数空間で正しい値を返す。
    /// 参照値は`F(-39) - F(-40) = e^{-39}(1-e^{-1})`に、`F(-x) = e^{-x}/(1+e^{-x})`の補正を入れた閉形式。
    #[test]
    fn logistic_ln_interval_prob_is_accurate_in_the_far_tail() {
        let exact = |x: f64| -x - (-x).exp().ln_1p(); // ln F(-x) for large x
        let expected = exact(39.0) + (-((exact(40.0) - exact(39.0)).exp())).ln_1p();
        let got = ln_interval_prob::<LogisticLink>(40.0, 39.0);
        assert!(
            (got - expected).abs() < 1e-12 * expected.abs(),
            "{got} vs {expected}"
        );
        assert!(got.is_finite());
        // さらに深い裾（`P ≈ e^{-700}`）でも有限。
        assert!(ln_interval_prob::<LogisticLink>(701.0, 700.0).is_finite());
    }

    /// 正規の区間の確率の対数を、130桁の10進演算の参照値（`ln(Φ(a) - Φ(b))`）と照合する。
    /// `Φ`が0にアンダーフローする深い裾（`a = -38`・`-100`）と、反転する正の側（`(39, 38)`は`(-38, -39)`の鏡像）、
    /// 狭い区間（深い裾・`ln Φ`の漸近展開との継ぎ目をまたぐもの）を含む。
    #[test]
    fn normal_ln_interval_prob_matches_high_precision_reference_values() {
        for (a, b, expected) in [
            (-38.0, -39.0, -726.5572160188201),
            (39.0, 38.0, -726.5572160188201),
            (-100.0, -100.5, -5005.524208694205),
            (1.0, -1.0, -0.38171514630212605),
            (2.5, 1.0, -1.88094754262984),
            (-3.0, -3.001, -12.328193603728506),
            // 深い裾の狭い区間（`Φ(b)/Φ(a)`が1に近く、区間の差の部分を試す）と、その鏡像。継ぎ目の`-20`をまたぐ区間。
            (-40.0, -40.01, -805.7174659453682),
            (40.01, 40.0, -805.7174659453682),
            (-30.0, -30.5, -454.3212442218851),
            (-20.0, -20.001, -207.83667731140957),
        ] {
            let got = ln_interval_prob::<NormalLink>(a, b);
            assert!(
                ((got - expected) / expected).abs() < 1e-12,
                "({a},{b}): {got} vs {expected}"
            );
        }
        assert!(ln_interval_prob::<NormalLink>(-1000.0, -1001.0).is_finite());
    }

    /// `interval_terms`の微分を、`ln_interval_prob`の中心差分と照合する（端のカテゴリを含む）。
    fn check_interval_terms_against_finite_differences<L: OrderedLink>() {
        let h = 1e-5;
        for (a, b) in [
            (1.0, -1.0),
            (0.2, -0.3),
            (5.0, 3.0),
            (-2.0, -6.0),
            (f64::INFINITY, 0.5),
            (0.5, f64::NEG_INFINITY),
        ] {
            let t = interval_terms::<L>(a, b);
            let f = ln_interval_prob::<L>;
            if a.is_finite() {
                let da = (f(a + h, b) - f(a - h, b)) / (2.0 * h);
                assert!((t.d_upper - da).abs() < 1e-8, "d_upper ({a},{b})");
                let daa = (f(a + h, b) - 2.0 * f(a, b) + f(a - h, b)) / (h * h);
                assert!((t.d2_upper - daa).abs() < 1e-4, "d2_upper ({a},{b})");
            } else {
                assert_eq!((t.d_upper, t.d2_upper), (0.0, 0.0));
            }
            if b.is_finite() {
                let db = (f(a, b + h) - f(a, b - h)) / (2.0 * h);
                assert!((t.d_lower - db).abs() < 1e-8, "d_lower ({a},{b})");
                let dbb = (f(a, b + h) - 2.0 * f(a, b) + f(a, b - h)) / (h * h);
                assert!((t.d2_lower - dbb).abs() < 1e-4, "d2_lower ({a},{b})");
            } else {
                assert_eq!((t.d_lower, t.d2_lower), (0.0, 0.0));
            }
            if a.is_finite() && b.is_finite() {
                let dab = (f(a + h, b + h) - f(a + h, b - h) - f(a - h, b + h) + f(a - h, b - h))
                    / (4.0 * h * h);
                assert!((t.d2_cross - dab).abs() < 1e-4, "d2_cross ({a},{b})");
            } else {
                assert_eq!(t.d2_cross, 0.0);
            }
            // 端のカテゴリでも`η`の2階微分は有限（正規の`g(±∞) = ∓∞`で`0·∞`にならない）。
            assert!(
                t.d2_eta.is_finite() && t.d2_eta_upper.is_finite() && t.d2_eta_lower.is_finite(),
                "({a},{b}) {t:?}"
            );
        }
    }

    #[test]
    fn interval_terms_match_finite_differences() {
        check_interval_terms_against_finite_differences::<LogisticLink>();
        check_interval_terms_against_finite_differences::<NormalLink>();
    }

    /// 正規の深い裾（`ln Φ`の漸近展開の側と、`-20`の継ぎ目をまたぐ区間）でも、スコアの比は
    /// `ln_interval_prob`の中心差分と相対`1e-6`で一致し、`η`の2階微分は2階差分と一致する。
    #[test]
    fn normal_interval_terms_match_finite_differences_on_the_asymptotic_side() {
        let h = 1e-5;
        let f = ln_interval_prob::<NormalLink>;
        for (a, b) in [
            (-19.99999, -21.0),
            (-30.0, -31.0),
            (-40.0, -40.5),
            (31.0, 30.0),
        ] {
            let t = interval_terms::<NormalLink>(a, b);
            let da = (f(a + h, b) - f(a - h, b)) / (2.0 * h);
            let db = (f(a, b + h) - f(a, b - h)) / (2.0 * h);
            assert!(
                (t.d_upper - da).abs() < 1e-6 * da.abs().max(1.0),
                "d_upper ({a},{b})"
            );
            assert!(
                (t.d_lower - db).abs() < 1e-6 * db.abs().max(1.0),
                "d_lower ({a},{b})"
            );
            // `η`の2階微分（`a`・`b`を同じだけ動かす方向）。
            let h2 = 1e-4;
            let deta = (f(a - h2, b - h2) - 2.0 * f(a, b) + f(a + h2, b + h2)) / (h2 * h2);
            assert!(
                (t.d2_eta - deta).abs() < 1e-3 * deta.abs().max(1.0),
                "d2_eta ({a},{b}): {} vs {deta}",
                t.d2_eta
            );
        }
    }

    /// 深い裾でもスコアの比は有限（`P`経由だと`0/0`）で、観測ごとの2×2のHessianは半正定値を
    /// 保つ（`-ℓ`のHessianが負にならない。尤度の凹性）。
    fn check_interval_terms_in_the_far_tail<L: OrderedLink>(cases: &[(f64, f64)]) {
        for &(a, b) in cases {
            let t = interval_terms::<L>(a, b);
            assert!(
                t.d_upper.is_finite() && t.d_lower.is_finite() && t.d2_eta.is_finite(),
                "({a},{b}) {t:?}"
            );
            let (haa, hbb, hab) = (-t.d2_upper, -t.d2_lower, -t.d2_cross);
            assert!(haa >= -1e-12 * haa.abs().max(1.0), "({a},{b}) {t:?}");
            assert!(
                haa * hbb - hab * hab >= -1e-9 * (haa * hbb).abs().max(1.0),
                "({a},{b}) {t:?}"
            );
            assert!(
                -t.d2_eta >= -1e-12 * t.d2_eta.abs().max(1.0),
                "({a},{b}) {t:?}"
            );
        }
    }

    #[test]
    fn interval_terms_stay_finite_and_concave_in_the_far_tail() {
        check_interval_terms_in_the_far_tail::<LogisticLink>(&[
            (-200.0, -201.0),
            (301.0, 300.0),
            (60.0, -60.0),
            (-700.0, -900.0),
        ]);
        // 正規は`Φ`が約`-37.5`で0にアンダーフローする。`z ≈ 100`は悪い初期値で現れる。
        check_interval_terms_in_the_far_tail::<NormalLink>(&[
            (-40.0, -41.0),
            (101.0, 100.0),
            (60.0, -60.0),
            (-150.0, -300.0),
            (f64::INFINITY, 120.0),
            (-120.0, f64::NEG_INFINITY),
        ]);
    }

    /// 線形予測子が極端に大きい（正規の`ln Φ`が`-∞`に溢れる`|η| ≳ 2e154`）か`±∞`のとき、
    /// 端のカテゴリの確率が1、他は0になる（`NaN`にならない）。
    fn check_probabilities_at_an_extreme_linear_predictor<L: OrderedLink>() {
        let cutpoints = [-1.0, 0.2, 1.7];
        for magnitude in [1e200, f64::MAX, f64::INFINITY] {
            assert_eq!(
                category_probabilities::<L>(magnitude, &cutpoints),
                [0.0, 0.0, 0.0, 1.0],
                "eta = {magnitude:e}"
            );
            assert_eq!(
                category_probabilities::<L>(-magnitude, &cutpoints),
                [1.0, 0.0, 0.0, 0.0],
                "eta = -{magnitude:e}"
            );
        }
    }

    #[test]
    fn category_probabilities_are_degenerate_at_an_extreme_linear_predictor() {
        check_probabilities_at_an_extreme_linear_predictor::<LogisticLink>();
        check_probabilities_at_an_extreme_linear_predictor::<NormalLink>();
    }

    #[test]
    fn interval_bounds_use_infinite_ends_for_the_extreme_categories() {
        let cutpoints = [-1.0, 0.5, 2.0];
        assert_eq!(
            interval_bounds(&cutpoints, 0, 0.5),
            (-1.5, f64::NEG_INFINITY)
        );
        assert_eq!(interval_bounds(&cutpoints, 2, 0.5), (1.5, 0.0));
        assert_eq!(interval_bounds(&cutpoints, 3, 0.5), (f64::INFINITY, 1.5));
    }

    #[test]
    fn category_probabilities_sum_to_one_and_log_likelihood_rejects_unordered_cutpoints() {
        let probs = category_probabilities::<LogisticLink>(0.3, &[-1.0, 0.2, 1.7]);
        assert_eq!(probs.len(), 4);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!((probs[0] - logistic(-1.3)).abs() < 1e-15);
        let probs = category_probabilities::<NormalLink>(0.3, &[-1.0, 0.2, 1.7]);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!((probs[0] - normal_cdf(-1.3)).abs() < 1e-15);
        assert!((probs[3] - normal_cdf(-1.4)).abs() < 1e-15);

        let x = Mat::from_fn(3, 1, |i, _| [0.0, 1.0, -1.0][i]);
        let category = [0, 1, 2];
        assert!(ordered_log_likelihood::<NormalLink>(&x, &category, &[0.4, -0.5, 0.5]).is_finite());
        assert_eq!(
            ordered_log_likelihood::<LogisticLink>(&x, &category, &[0.4, 0.5, 0.5]),
            f64::NEG_INFINITY
        );
        assert!(!cutpoints_increasing(&[0.0, f64::NAN]));
    }

    /// `η`による2階微分は、`a`・`b`の2階微分の和と（丸めの範囲で）一致し、端のカテゴリでも有限。
    fn check_eta_derivatives<L: OrderedLink>() {
        for (a, b) in [
            (1.0, -1.0),
            (0.2, -0.3),
            (5.0, 3.0),
            (f64::INFINITY, 0.5),
            (0.5, f64::NEG_INFINITY),
        ] {
            let t = interval_terms::<L>(a, b);
            let close = |x: f64, y: f64| (x - y).abs() < 1e-12 * y.abs().max(1.0);
            assert!(
                close(t.d2_eta, t.d2_upper + 2.0 * t.d2_cross + t.d2_lower),
                "({a},{b}) {t:?}"
            );
            assert!(
                close(t.d2_eta_upper, -(t.d2_upper + t.d2_cross)),
                "({a},{b}) {t:?}"
            );
            assert!(
                close(t.d2_eta_lower, -(t.d2_cross + t.d2_lower)),
                "({a},{b}) {t:?}"
            );
        }
    }

    #[test]
    fn eta_derivatives_match_the_sums_of_the_interval_derivatives() {
        check_eta_derivatives::<LogisticLink>();
        check_eta_derivatives::<NormalLink>();
    }

    /// 幅`δ = 2e-6`の狭い区間では`ℓ ≈ ln f(c - η) + ln δ`なので、`∂²ℓ/∂η² ≈ (ln f)''(0)`
    /// （ロジスティックは`-2f(0) = -0.5`、正規は`-1`）。`(A+B)²`の形はこれを`1e-6`の精度で返す
    /// （各項を足す形は`ε/δ² ≈ 5e-5`の誤差を持つ）。
    #[test]
    fn eta_second_derivative_is_accurate_for_a_narrow_interval() {
        let t = interval_terms::<LogisticLink>(1e-6, -1e-6);
        assert!((t.d2_eta + 0.5).abs() < 1e-6, "{}", t.d2_eta);
        let t = interval_terms::<NormalLink>(1e-6, -1e-6);
        assert!((t.d2_eta + 1.0).abs() < 1e-6, "{}", t.d2_eta);
    }
}
