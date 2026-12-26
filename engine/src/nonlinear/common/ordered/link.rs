//! 順序モデルのリンク（潜在変数の誤差分布）: `ln F`・`ln f`・`f'/f`の3つの関数を与えるトレイト
//! [`OrderedLink`]と、ロジスティック分布（順序ロジット）・標準正規分布（順序プロビット）の実装。
//!
//! 区間の確率の骨格（`model.rs`）と負の対数尤度・勾配・Hessian（`problem.rs`）は、リンクをこの3つの
//! 関数を通してだけ使う。関数はゼロサイズ型の関連関数なので、単相化されてホットループで
//! インライン化される（関数ポインタの組を渡す形にしない理由）。

use crate::shared::normal::{ln_normal_cdf, ln_normal_pdf};

/// 順序モデルの誤差分布。分布は0について対称（`F(-x) = 1 - F(x)`）であることを前提にする
/// （区間の確率の反転`P = F(-b) - F(-a)`に使う。ロジスティック・標準正規分布とも満たす）。
pub(crate) trait OrderedLink {
    /// `ln F(x)`。`ln F(+∞) = 0`、`ln F(-∞) = -∞`で、深い裾でも有限で桁を落とさないこと。
    fn ln_cdf(x: f64) -> f64;

    /// 密度の対数`ln f(x)`。`±∞`で`-∞`。
    fn ln_pdf(x: f64) -> f64;

    /// 密度の対数微分`g(x) = f'(x)/f(x)`。有限の`x`でだけ呼ばれる（端のカテゴリの`±∞`では
    /// スコアの比が0なので、呼び出し側が項を0にする。正規分布では`g(±∞) = ∓∞`で`0·∞`になるため）。
    fn pdf_log_slope(x: f64) -> f64;
}

/// 標準ロジスティック分布（順序ロジット）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct LogisticLink;

impl OrderedLink for LogisticLink {
    /// `x ≥ 0`は`-ln(1 + e^{-x})`、`x < 0`は`x - ln(1 + e^x)`（どちらも指数がオーバーフローしない側）。
    #[inline]
    fn ln_cdf(x: f64) -> f64 {
        if x >= 0.0 {
            -(-x).exp().ln_1p()
        } else {
            x - x.exp().ln_1p()
        }
    }

    /// `ln f(x) = ln F(x) + ln F(-x)`（`f = F(1-F)`）。
    #[inline]
    fn ln_pdf(x: f64) -> f64 {
        Self::ln_cdf(x) + Self::ln_cdf(-x)
    }

    /// `g(x) = 1 - 2F(x) = -tanh(x/2)`。
    #[inline]
    fn pdf_log_slope(x: f64) -> f64 {
        -(0.5 * x).tanh()
    }
}

/// 標準正規分布（順序プロビット）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormalLink;

impl OrderedLink for NormalLink {
    /// `ln Φ(x)`（[`ln_normal_cdf`]。深い左裾は漸近展開）。
    #[inline]
    fn ln_cdf(x: f64) -> f64 {
        ln_normal_cdf(x)
    }

    /// `ln φ(x) = -x²/2 - ½ln2π`。
    #[inline]
    fn ln_pdf(x: f64) -> f64 {
        ln_normal_pdf(x)
    }

    /// `g(x) = -x`。
    #[inline]
    fn pdf_log_slope(x: f64) -> f64 {
        -x
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::shared::normal::normal_cdf;

    fn logistic(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// ロジスティックの`ln F`・`ln f`・`g`は素朴な式と（素朴な式が桁を失わない範囲で）一致し、
    /// 裾・無限大でも有限または正しい極限を返す。
    #[test]
    fn logistic_link_matches_the_naive_formulas_and_limits() {
        for x in [-30.0, -3.0, -0.5, 0.0, 0.7, 4.0, 25.0] {
            let p: f64 = logistic(x);
            assert!(
                (LogisticLink::ln_cdf(x) - p.ln()).abs() < 1e-14 * p.ln().abs().max(1.0),
                "{x}"
            );
            // `ln f(x) = -|x| - 2 ln(1 + e^{-|x|})`（素朴な`p(1-p)`は裾で`1-p`が桁を失う）。
            let exact_ln_pdf = -x.abs() - 2.0 * (-x.abs()).exp().ln_1p();
            assert!(
                (LogisticLink::ln_pdf(x) - exact_ln_pdf).abs()
                    < 1e-14 * exact_ln_pdf.abs().max(1.0),
                "{x}"
            );
            assert!(
                (LogisticLink::pdf_log_slope(x) - (1.0 - 2.0 * p)).abs() < 1e-14,
                "{x}"
            );
        }
        assert_eq!(LogisticLink::ln_cdf(f64::INFINITY), 0.0);
        assert_eq!(LogisticLink::ln_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(LogisticLink::ln_pdf(f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(LogisticLink::ln_pdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        // 深い裾: `ln F(-800) ≈ -800`（素朴な式は`ln(0) = -∞`）。
        assert!((LogisticLink::ln_cdf(-800.0) + 800.0).abs() < 1e-12);
    }

    /// 正規の`ln F`・`ln f`・`g`は`Φ`・`φ`の対数と一致し、`Φ`が0にアンダーフローする深い裾でも有限。
    /// `g`は`φ'(x)/φ(x) = -x`を中心差分で確かめる。
    #[test]
    fn normal_link_matches_the_log_of_phi_and_stays_finite_in_the_far_tail() {
        let h = 1e-5;
        for x in [-8.0, -2.0, -0.3, 0.0, 1.1, 5.0] {
            assert!(
                (NormalLink::ln_cdf(x) - normal_cdf(x).ln()).abs() < 1e-14 * x.abs().max(1.0),
                "{x}"
            );
            let numeric = (NormalLink::ln_pdf(x + h) - NormalLink::ln_pdf(x - h)) / (2.0 * h);
            assert!((NormalLink::pdf_log_slope(x) - numeric).abs() < 1e-8, "{x}");
        }
        assert_eq!(normal_cdf(-40.0).ln(), f64::NEG_INFINITY, "premise");
        assert!(NormalLink::ln_cdf(-40.0).is_finite());
        assert!(NormalLink::ln_pdf(-40.0).is_finite());
        assert_eq!(NormalLink::ln_cdf(f64::INFINITY), 0.0);
        assert_eq!(NormalLink::ln_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(NormalLink::ln_pdf(f64::INFINITY), f64::NEG_INFINITY);
    }
}
