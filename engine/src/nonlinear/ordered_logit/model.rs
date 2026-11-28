//! 順序ロジットの数式の部品: ロジスティック分布の`ln F`・`ln f`・`f'/f`、区間の確率の対数と
//! スコアの比（対数空間）、対数尤度、カテゴリ別確率。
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
//! `ln F(+∞) = 0`・`ln F(-∞) = -∞`として同じ式で扱う。片側だけをクランプする方法（Probitの
//! `U_CLAMP`）は、`a`・`b`の両方が同じ値にクランプされると`P = 0`になるので使わない。

use crate::nonlinear::common::{compensated_sum, linear_predictor};
use faer::Mat;

/// ロジスティック分布の`ln F(x)`。`x ≥ 0`は`-ln(1 + e^{-x})`、`x < 0`は`x - ln(1 + e^x)`
/// （どちらも指数がオーバーフローしない側）。`ln F(+∞) = 0`、`ln F(-∞) = -∞`。
pub(super) fn ln_cdf(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

/// ロジスティック分布の密度の対数`ln f(x) = ln F(x) + ln F(-x)`（`f = F(1-F)`）。`±∞`で`-∞`。
pub(super) fn ln_pdf(x: f64) -> f64 {
    ln_cdf(x) + ln_cdf(-x)
}

/// 密度の対数微分`g(x) = f'(x)/f(x) = 1 - 2F(x) = -tanh(x/2)`。`±∞`で`∓1`。
fn pdf_log_slope(x: f64) -> f64 {
    -(0.5 * x).tanh()
}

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
pub(super) fn ln_interval_prob(upper: f64, lower: f64) -> f64 {
    let (u, v) = if upper + lower > 0.0 {
        (-lower, -upper)
    } else {
        (upper, lower)
    };
    let ln_fu = ln_cdf(u);
    ln_fu + ln_one_minus_exp(ln_cdf(v) - ln_fu)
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
pub(super) fn interval_terms(upper: f64, lower: f64) -> IntervalTerms {
    let ln_p = ln_interval_prob(upper, lower);
    let d_upper = (ln_pdf(upper) - ln_p).exp();
    let d_lower = -(ln_pdf(lower) - ln_p).exp();
    let (slope_upper, slope_lower) = (pdf_log_slope(upper), pdf_log_slope(lower));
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
pub(super) fn cutpoints_increasing(cutpoints: &[f64]) -> bool {
    cutpoints.windows(2).all(|w| w[0] < w[1])
}

/// 対数尤度`Σᵢ ln Pᵢ`（補償和）。`params`は傾き`k`個の後に閾値。閾値が狭義単調増加でなければ`-∞`。
/// `x`は標準化空間・元のスケールのどちらでもよい（`params`と同じ空間のもの）。
pub(super) fn log_likelihood(x: &Mat<f64>, category: &[usize], params: &[f64]) -> f64 {
    let (slopes, cutpoints) = params.split_at(x.ncols());
    if !cutpoints_increasing(cutpoints) {
        return f64::NEG_INFINITY;
    }
    compensated_sum(category.iter().enumerate().map(|(i, &r)| {
        let (upper, lower) = interval_bounds(cutpoints, r, linear_predictor(x, i, slopes));
        ln_interval_prob(upper, lower)
    }))
}

/// 線形予測子`η`の観測の、全カテゴリの確率（`K = cutpoints.len() + 1`個、和は1）。
/// 各確率は対数空間の式から`exp(ln P)`で求める（裾で桁を失わない）。
pub(super) fn category_probabilities(eta: f64, cutpoints: &[f64]) -> Vec<f64> {
    (0..=cutpoints.len())
        .map(|r| {
            let (upper, lower) = interval_bounds(cutpoints, r, eta);
            ln_interval_prob(upper, lower).exp()
        })
        .collect()
}

#[cfg(test)]
mod tests {

    use super::*;

    fn logistic(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// `ln F`・`ln f`・`g`は素朴な式と（素朴な式が桁を失わない範囲で）一致し、裾・無限大でも有限
    /// または正しい極限を返す。
    #[test]
    fn link_functions_match_the_naive_formulas_and_limits() {
        for x in [-30.0, -3.0, -0.5, 0.0, 0.7, 4.0, 25.0] {
            let p: f64 = logistic(x);
            assert!(
                (ln_cdf(x) - p.ln()).abs() < 1e-14 * p.ln().abs().max(1.0),
                "{x}"
            );
            // `ln f(x) = -|x| - 2 ln(1 + e^{-|x|})`（素朴な`p(1-p)`は裾で`1-p`が桁を失う）。
            let exact_ln_pdf = -x.abs() - 2.0 * (-x.abs()).exp().ln_1p();
            assert!(
                (ln_pdf(x) - exact_ln_pdf).abs() < 1e-14 * exact_ln_pdf.abs().max(1.0),
                "{x}"
            );
            assert!((pdf_log_slope(x) - (1.0 - 2.0 * p)).abs() < 1e-14, "{x}");
        }
        assert_eq!(ln_cdf(f64::INFINITY), 0.0);
        assert_eq!(ln_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_pdf(f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_pdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        // 深い裾: `ln F(-800) ≈ -800`（素朴な式は`ln(0) = -∞`）。
        assert!((ln_cdf(-800.0) + 800.0).abs() < 1e-12);
    }

    /// 区間の確率は、素朴な差`F(a)-F(b)`が正確な範囲でそれと一致し、端のカテゴリ（`±∞`）でも
    /// 正しい。反転（`a + b > 0`）の有無で値が対称になる。
    #[test]
    fn ln_interval_prob_matches_the_difference_of_cdfs_and_handles_the_ends() {
        for (a, b) in [
            (1.0, -1.0),
            (0.3, -2.0),
            (2.5, 1.0),
            (-1.0, -4.0),
            (0.0, -0.1),
        ] {
            let expected = (logistic(a) - logistic(b)).ln();
            assert!(
                (ln_interval_prob(a, b) - expected).abs() < 1e-13,
                "({a},{b})"
            );
            assert!(
                (ln_interval_prob(-b, -a) - ln_interval_prob(a, b)).abs() < 1e-14,
                "symmetry ({a},{b})"
            );
        }
        assert!((ln_interval_prob(f64::INFINITY, 0.4) - (1.0 - logistic(0.4)).ln()).abs() < 1e-14);
        assert!((ln_interval_prob(0.4, f64::NEG_INFINITY) - logistic(0.4).ln()).abs() < 1e-14);
        assert_eq!(ln_interval_prob(1.0, 1.0), f64::NEG_INFINITY);
    }

    /// 深い裾（正の側の`a=40, b=39`。素朴な差は`1 - 1 = 0`）でも、反転と対数空間で正しい値を返す。
    /// 参照値は`F(-39) - F(-40) = e^{-39}(1-e^{-1})`に、`F(-x) = e^{-x}/(1+e^{-x})`の補正を入れた閉形式。
    #[test]
    fn ln_interval_prob_is_accurate_in_the_far_tail() {
        let exact = |x: f64| -x - (-x).exp().ln_1p(); // ln F(-x) for large x
        let expected = exact(39.0) + (-((exact(40.0) - exact(39.0)).exp())).ln_1p();
        let got = ln_interval_prob(40.0, 39.0);
        assert!(
            (got - expected).abs() < 1e-12 * expected.abs(),
            "{got} vs {expected}"
        );
        assert!(got.is_finite());
        // さらに深い裾（`P ≈ e^{-700}`）でも有限。
        assert!(ln_interval_prob(701.0, 700.0).is_finite());
    }

    /// `interval_terms`の微分を、`ln_interval_prob`の中心差分と照合する（端のカテゴリを含む）。
    #[test]
    fn interval_terms_match_finite_differences() {
        let h = 1e-5;
        for (a, b) in [
            (1.0, -1.0),
            (0.2, -0.3),
            (5.0, 3.0),
            (-2.0, -6.0),
            (f64::INFINITY, 0.5),
            (0.5, f64::NEG_INFINITY),
        ] {
            let t = interval_terms(a, b);
            let f = ln_interval_prob;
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
        }
    }

    /// 深い裾でもスコアの比は有限（`P`経由だと`0/0`）で、観測ごとの2×2のHessianは半正定値を
    /// 保つ（`-ℓ`のHessianが負にならない。尤度の凹性）。
    #[test]
    fn interval_terms_stay_finite_and_concave_in_the_far_tail() {
        for (a, b) in [
            (-200.0, -201.0),
            (301.0, 300.0),
            (60.0, -60.0),
            (-700.0, -900.0),
        ] {
            let t = interval_terms(a, b);
            assert!(
                t.d_upper.is_finite() && t.d_lower.is_finite(),
                "({a},{b}) {t:?}"
            );
            let (haa, hbb, hab) = (-t.d2_upper, -t.d2_lower, -t.d2_cross);
            assert!(haa >= -1e-12 * haa.abs().max(1.0), "({a},{b}) {t:?}");
            assert!(
                haa * hbb - hab * hab >= -1e-9 * (haa * hbb).abs().max(1.0),
                "({a},{b}) {t:?}"
            );
        }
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
        let probs = category_probabilities(0.3, &[-1.0, 0.2, 1.7]);
        assert_eq!(probs.len(), 4);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!((probs[0] - logistic(-1.3)).abs() < 1e-15);

        let x = Mat::from_fn(3, 1, |i, _| [0.0, 1.0, -1.0][i]);
        let category = [0, 1, 2];
        assert!(log_likelihood(&x, &category, &[0.4, -0.5, 0.5]).is_finite());
        assert_eq!(
            log_likelihood(&x, &category, &[0.4, 0.5, 0.5]),
            f64::NEG_INFINITY
        );
        assert!(!cutpoints_increasing(&[0.0, f64::NAN]));
    }

    /// `η`による2階微分は、`a`・`b`の2階微分の和と（丸めの範囲で）一致し、端のカテゴリでも有限。
    #[test]
    fn eta_derivatives_match_the_sums_of_the_interval_derivatives() {
        for (a, b) in [
            (1.0, -1.0),
            (0.2, -0.3),
            (5.0, 3.0),
            (f64::INFINITY, 0.5),
            (0.5, f64::NEG_INFINITY),
        ] {
            let t = interval_terms(a, b);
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

    /// 幅`δ = 2e-6`の狭い区間では`ℓ ≈ ln f(c - η) + ln δ`なので、`∂²ℓ/∂η² ≈ (ln f)''(0) = -2f(0) = -0.5`。
    /// `(A+B)²`の形はこれを`1e-6`の精度で返す（各項を足す形は`ε/δ² ≈ 5e-5`の誤差を持つ）。
    #[test]
    fn eta_second_derivative_is_accurate_for_a_narrow_interval() {
        let t = interval_terms(1e-6, -1e-6);
        assert!((t.d2_eta + 0.5).abs() < 1e-6, "{}", t.d2_eta);
    }
}
