//! 自由度が大きいときのt・F・χ²分布の生存関数とtの分位点。
//!
//! `statrs`の`StudentsT`・`FisherSnedecor`・`ChiSquared`は、自由度が大きいと精度が落ちる。
//! 不完全ベータ・ガンマ関数の接頭辞`x^a(1-x)^b/B(a,b)`を`lnΓ`の差で作るため、`a = df/2`が大きいと
//! 約`a·ln a`の大きさの項が打ち消し合い、桁を失う（`sf`の相対誤差は`df=1e6`で約`4e-10`、`1e7`で
//! `2e-8`、`1e9`で`1e-6`。F・χ²も`1e8`で`1e-8`前後）。さらにt分布の`inverse_cdf`は、
//! 自由度が約`1e7`を超えると誤差が`1e-2`を超え、約`1.5e7`以上では反復が終わらない。
//!
//! ここでは自由度が[`LARGE_DF`]以上のときだけ、次の方法に切り替える。それ未満は`statrs`の値を使う
//! （`statrs`の相対誤差は`df=1e5`で約`2e-10`）。
//!
//! - **tとF**: 上側確率`I_x(a, b)`（`x = a/(a + b·f)`、tは`b=1/2`・`f=t²`）を、`x = e^{-τ}`の置換で
//!   `Γ(a+b)/(Γ(a)Γ(b)·a^b) · Σ_k h_k·a^{-k}·Γ(b+k, w0)`に展開する。`w0 = a·ln(1 + (b/a)·f)`、
//!   `h_k`は`((1-e^{-τ})/τ)^{b-1}`のべき級数の係数。上側不完全ガンマ`Γ(b+k, w0)`は漸化式で求め、
//!   接頭辞は`lnΓ`の差の代わりにStirling級数の差を`ln1p`で組み替えて桁落ちを避ける。
//! - **χ²**: 正則化上側不完全ガンマ`Q(a, x)`を、`a ≥ 10`ではStirling級数の接頭辞
//!   （`x^a e^{-x}/Γ(a) = exp(-a·ζ)·√(a/2π)·e^{-δ(a)}`、`ζ = λ-1-ln λ`、`λ = x/a`）で評価する。
//!   連分数・べき級数の本体は`statrs`と同じだが、接頭辞の桁落ちが無い。
//! - **tの分位点**: 正規分位点からのCornish-Fisher展開を初期値にして、ここの`sf`でニュートン法を解く。
//!   `statrs`の`inverse_cdf`は呼ばないので、終わらない反復を踏まない。
//!
//! 非心χ²（`noncentral_chi_squared.rs`）が使う中心χ²のcdfは`statrs`のままで、この補正の対象外。
//! NaNの扱いは自由度の大きさで異なる（大きい側はNaNを返し、小さい側と`d2`が大きいFは`statrs`に流す）
//! ため、呼び出し側は事前に弾く前提。
//!
//! Fの展開は`b = d1/2`が小さいときに効く（`b ≤ F_MAX_B`）。`d1`が大きいFは`statrs`の値にする。
//!
//! 精度は`scipy.stats`との比較（このファイルのテスト）で、tの`sf`は`df=1e5〜1e12`で`1e-11`以内、
//! F・χ²は`1e-9`以内（`d1`が大きく裾が極端な場合に最大）。tの分位点は`1e-12`以内。

use std::f64::consts::{PI, TAU};

use statrs::distribution::{
    ChiSquared, ContinuousCDF, FisherSnedecor, FisherSnedecorError, Normal, StudentsT,
    StudentsTError,
};
use statrs::function::gamma::ln_gamma;
use statrs::statistics::{Max, Min};

/// この自由度以上で、`statrs`ではなくこのモジュールの評価を使う。
/// `statrs`の`sf`はこの値で相対誤差が約`2e-10`、これ以上で悪化する。漸近展開は`df=1e3`でも
/// 約`4e-10`だが、裾（`τ`が大きい）の項数不足を避けるため`1e5`にしている。
pub(crate) const LARGE_DF: f64 = 1e5;

/// Fの漸近展開を使う`b = d1/2`の上限。これより大きい（`d1`が大きい）Fは`statrs`の値にする。
const F_MAX_B: f64 = 25.0;

/// 漸近展開の項数（`h_0 … h_K`）。`a ≥ 5e4`で`τ`は高々`0.014`（裾の確率が正規化数の範囲）。`b = 1/2`（t）では次の項は`1e-15`を
/// 下回り、`b = F_MAX_B`の極端な裾では約`1e-12`（Fの許容`1e-9`に収まる）。
const EXPANSION_TERMS: usize = 8;

/// Stirling級数の接頭辞を使う`a`の下限。`δ(a)`の打ち切り誤差は`a = 10`で約`1e-16`。
const STIRLING_MIN: f64 = 10.0;

/// 連分数・べき級数の最大反復回数。収束までの反復は`O(√a)`で、`a = 5e9`（`df = 1e10`）でも
/// 約`1e5`回。
const MAX_ITER: usize = 2_000_000;

/// 連分数の更新で0割りを避ける下限。
const TINY: f64 = 1e-300;

/// `lnΓ(z) = (z-½)ln z - z + ½ln2π + δ(z)`の`δ(z)`（Stirling級数の剰余、`z ≥ 10`）。
fn stirling_delta(z: f64) -> f64 {
    let z2 = 1.0 / (z * z);
    (1.0 / 12.0 - z2 * (1.0 / 360.0 - z2 * (1.0 / 1260.0 - z2 * (1.0 / 1680.0 - z2 / 1188.0)))) / z
}

/// `ε - ln(1+ε)`。小さい`|ε|`では`ε²/2 - ε³/3 + …`の級数で、桁落ちを避ける。
fn eps_minus_ln1p(eps: f64) -> f64 {
    if eps.abs() < 0.2 {
        let mut power = eps * eps;
        let mut sum = 0.0;
        let mut sign = 1.0;
        for n in 2..40 {
            sum += sign * power / f64::from(n);
            power *= eps;
            sign = -sign;
        }
        sum
    } else {
        eps - eps.ln_1p()
    }
}

/// 正則化上側不完全ガンマ関数`Q(a, x) = Γ(a, x)/Γ(a)`（`a > 0`）。`x ≤ 0`で1、`x = ∞`で0。
fn gamma_q(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    // 接頭辞`x^a e^{-x}/Γ(a)`
    let ln_prefix = if a >= STIRLING_MIN {
        -a * eps_minus_ln1p(x / a - 1.0) + 0.5 * (a / TAU).ln() - stirling_delta(a)
    } else {
        a * x.ln() - x - ln_gamma(a)
    };
    let prefix = ln_prefix.exp();
    if x < a + 1.0 {
        // べき級数`Σ x^n/(a(a+1)…(a+n))`
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut n = a;
        for _ in 0..MAX_ITER {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term < sum * f64::EPSILON {
                break;
            }
        }
        1.0 - prefix * sum
    } else {
        // 連分数（修正Lentz法）
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..MAX_ITER {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= 2.0 * f64::EPSILON {
                break;
            }
        }
        prefix * h
    }
}

/// `((1 - e^{-τ})/τ)^{b-1}`のべき級数の係数`h_0 … h_K`。
/// `ln((1-e^{-τ})/τ) = -τ/2 + τ²/24 - τ⁴/2880 + τ⁶/181440 - τ⁸/9676800`の指数関数
/// （`n·y_n = (b-1)·Σ k·L_k·y_{n-k}`）。
fn expansion_coefficients(b: f64) -> [f64; EXPANSION_TERMS + 1] {
    let mut ln_series = [0.0; EXPANSION_TERMS + 1];
    ln_series[1] = -0.5;
    ln_series[2] = 1.0 / 24.0;
    ln_series[4] = -1.0 / 2880.0;
    ln_series[6] = 1.0 / 181_440.0;
    ln_series[8] = -1.0 / 9_676_800.0;
    let c = b - 1.0;
    let mut y = [0.0; EXPANSION_TERMS + 1];
    y[0] = 1.0;
    for n in 1..=EXPANSION_TERMS {
        let mut acc = 0.0;
        for k in 1..=n {
            acc += k as f64 * ln_series[k] * y[n - k];
        }
        y[n] = c * acc / n as f64;
    }
    y
}

/// `Γ(a+b)/(Γ(a)·a^b)`の対数（`a ≥ 10`）。`lnΓ`の差を取らず、Stirling級数の差を`ln1p`で組み替える。
fn ln_gamma_ratio_over_power(a: f64, b: f64) -> f64 {
    let r = b / a;
    (a - 0.5) * r.ln_1p() + b * (a + b).ln() - b + stirling_delta(a + b)
        - stirling_delta(a)
        - b * a.ln()
}

/// `a`が大きいときの`I_x(a, b)`、`x = a/(a + b·f)`（`F(2b, 2a)`の上側確率`P(F > f)`）の漸近展開。
/// `a ≥ 5e4`・`b ≤ F_MAX_B`・`f > 0`を前提にする。
fn beta_upper_tail_large_a(a: f64, b: f64, f: f64) -> f64 {
    let w0 = a * (b / a * f).ln_1p();
    if w0.is_infinite() {
        return 0.0;
    }
    let coefficients = expansion_coefficients(b);
    // R_k = Γ(b+k, w0)/Γ(b)
    let mut r_k = if b == 0.5 {
        libm::erfc(w0.sqrt())
    } else {
        gamma_q(b, w0)
    };
    // `w0^{b+k} e^{-w0}/Γ(b)`（R_{k+1} = (b+k)·R_k + これ）
    let mut boundary = (b * w0.ln() - w0 - ln_gamma(b)).exp();
    let mut total = 0.0;
    let mut a_power = 1.0;
    for (k, h_k) in coefficients.iter().enumerate() {
        total += h_k * r_k / a_power;
        r_k = (b + k as f64) * r_k + boundary;
        boundary *= w0;
        a_power *= a;
    }
    ln_gamma_ratio_over_power(a, b).exp() * total
}

/// `1/√(ν π)·Γ((ν+1)/2)/Γ(ν/2)·(1+t²/ν)^{-(ν+1)/2}`の対数（`ν ≥ LARGE_DF`）。
fn ln_t_pdf_large(t: f64, df: f64) -> f64 {
    let a = df / 2.0;
    ln_gamma_ratio_over_power(a, 0.5) + 0.5 * a.ln()
        - 0.5 * (df * PI).ln()
        - 0.5 * (df + 1.0) * (t * t / df).ln_1p()
}

/// 自由度が大きいときも精度を保つStudentのt分布（位置0・尺度1）。
///
/// `df < LARGE_DF`では`statrs`の`StudentsT`にそのまま委譲する。
#[derive(Clone, Copy, Debug)]
pub(crate) struct StudentT {
    inner: StudentsT,
}

impl StudentT {
    /// 自由度`df`のt分布。`df`が正でない・NaNのときは`statrs`と同じエラー。
    pub(crate) fn new(df: f64) -> Result<Self, StudentsTError> {
        Ok(Self {
            inner: StudentsT::new(0.0, 1.0, df)?,
        })
    }

    /// 自由度。
    pub(crate) fn df(&self) -> f64 {
        self.inner.freedom()
    }

    /// 内部の`statrs`の分布（`df < LARGE_DF`の評価と、その分位点の仕上げ用）。
    pub(crate) fn statrs(&self) -> &StudentsT {
        &self.inner
    }

    /// 大きい自由度（漸近展開）を使うか。
    pub(crate) fn is_large(&self) -> bool {
        self.df() >= LARGE_DF && self.df().is_finite()
    }

    /// 上側確率`P(T > t)`の漸近展開。`is_large()`のときだけ使う。
    fn sf_large(&self, t: f64) -> f64 {
        let df = self.df();
        if t == 0.0 {
            return 0.5;
        }
        let half_two_sided = 0.5 * beta_upper_tail_large_a(df / 2.0, 0.5, t * t);
        if t > 0.0 {
            half_two_sided
        } else {
            1.0 - half_two_sided
        }
    }

    /// 上側確率`tail`に対する`t`（`P(T > t) = tail`）。`is_large()`のときだけ使う。
    ///
    /// 正規分位点からのCornish-Fisher展開を初期値にして、`sf(t) - tail = 0`を
    /// ニュートン法（`sf' = -pdf`）で解く。`tail ≤ 0`は`+∞`、`tail ≥ 1`は`-∞`、
    /// NaNはNaN。
    pub(crate) fn upper_quantile_large(&self, tail: f64) -> f64 {
        if tail.is_nan() {
            return f64::NAN;
        }
        if tail <= 0.0 {
            return f64::INFINITY;
        }
        if tail >= 1.0 {
            return f64::NEG_INFINITY;
        }
        if tail == 0.5 {
            return 0.0;
        }
        if tail > 0.5 {
            return -self.upper_quantile_large(1.0 - tail);
        }
        let df = self.df();
        let z = -Normal::standard().inverse_cdf(tail);
        let z2 = z * z;
        let mut t =
            z + z * (1.0 + z2) / (4.0 * df) + z * (3.0 + z2 * (16.0 + 5.0 * z2)) / (96.0 * df * df);
        for _ in 0..QUANTILE_MAX_STEPS {
            let pdf = ln_t_pdf_large(t, df).exp();
            let step = (self.sf_large(t) - tail) / pdf;
            if !(pdf > 0.0 && step.is_finite()) {
                break;
            }
            t += step;
            if step.abs() <= QUANTILE_REL_TOL * t.abs() {
                break;
            }
        }
        t
    }
}

/// 分位点のニュートン法の最大回数。初期値は`df ≥ 1e5`で`1e-9`程度の誤差で、通常は2〜3回で`sf`の精度に届く（`tail`が0.25付近のように
/// `sf`のノイズが効くと、判定を満たせず最大回数まで回るが、値は変わらない）。
const QUANTILE_MAX_STEPS: usize = 8;

/// 分位点のニュートン法を止めるステップ幅の相対値（`sf`の相対ノイズ約`1e-13`に合わせる）。
const QUANTILE_REL_TOL: f64 = 1e-13;

impl Min<f64> for StudentT {
    fn min(&self) -> f64 {
        f64::NEG_INFINITY
    }
}

impl Max<f64> for StudentT {
    fn max(&self) -> f64 {
        f64::INFINITY
    }
}

impl ContinuousCDF<f64, f64> for StudentT {
    fn cdf(&self, x: f64) -> f64 {
        if self.is_large() {
            self.sf_large(-x)
        } else {
            self.inner.cdf(x)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if self.is_large() {
            self.sf_large(x)
        } else {
            self.inner.sf(x)
        }
    }

    fn inverse_cdf(&self, p: f64) -> f64 {
        if self.is_large() {
            if p < 0.5 {
                -self.upper_quantile_large(p)
            } else {
                self.upper_quantile_large(1.0 - p)
            }
        } else {
            self.inner.inverse_cdf(p)
        }
    }
}

/// 自由度が大きいときも`sf`の精度を保つχ²分布。`df < LARGE_DF`では`statrs`の`ChiSquared`に委譲する。
#[derive(Clone, Debug)]
pub(crate) struct ChiSquare {
    df: f64,
    inner: ChiSquared,
}

impl ChiSquare {
    /// 自由度`df`のχ²分布。`df`が正でない・NaNのときは`statrs`と同じエラー。
    pub(crate) fn new(df: f64) -> Result<Self, statrs::distribution::GammaError> {
        Ok(Self {
            df,
            inner: ChiSquared::new(df)?,
        })
    }

    /// 生存関数`P(X > x)`。
    pub(crate) fn sf(&self, x: f64) -> f64 {
        if self.df >= LARGE_DF {
            gamma_q(self.df / 2.0, x / 2.0)
        } else {
            self.inner.sf(x)
        }
    }
}

/// 自由度が大きいときも`sf`の精度を保つF分布。`d2 < LARGE_DF`または`d1`が大きい
/// （`d1/2 > F_MAX_B`）ときは`statrs`の`FisherSnedecor`に委譲する。
#[derive(Clone, Debug)]
pub(crate) struct FSnedecor {
    d1: f64,
    d2: f64,
    inner: FisherSnedecor,
}

impl FSnedecor {
    /// 自由度`(d1, d2)`のF分布。自由度が正でない・NaNのときは`statrs`と同じエラー。
    pub(crate) fn new(d1: f64, d2: f64) -> Result<Self, FisherSnedecorError> {
        Ok(Self {
            d1,
            d2,
            inner: FisherSnedecor::new(d1, d2)?,
        })
    }

    /// 生存関数`P(F > x)`。
    pub(crate) fn sf(&self, x: f64) -> f64 {
        if self.d2 >= LARGE_DF && self.d1 / 2.0 <= F_MAX_B && x > 0.0 {
            beta_upper_tail_large_a(self.d2 / 2.0, self.d1 / 2.0, x)
        } else {
            self.inner.sf(x)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

    fn assert_rel(got: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            ((got - expected) / expected).abs() < tol,
            "{label}: {got:e} vs {expected:e}"
        );
    }

    /// `scipy.stats.t.sf(x, df)`との比較。
    #[test]
    fn t_sf_matches_scipy_for_large_df() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "t_sf_matches_scipy_for_large_df",
            || {
                #[rustfmt::skip]
        let cases: [(f64, f64, f64); 20] = [
            (0.5, 100000.0, 0.30853808882720896), (1.96, 100000.0, 0.02499928159715084),
            (5.0, 100000.0, 2.8713508393208397e-07), (12.0, 100000.0, 1.8722529059782093e-33),
            (0.5, 1000000.0, 0.3085375937361857), (1.96, 1000000.0, 0.024998033792634926),
            (5.0, 1000000.0, 2.8669989354453723e-07), (12.0, 1000000.0, 1.785842562382547e-33),
            (0.5, 10000000.0, 0.3085375442270074), (1.96, 10000000.0, 0.024997909012657114),
            (5.0, 10000000.0, 2.866564037504268e-07), (12.0, 10000000.0, 1.777416025467323e-33),
            (0.5, 1000000000.0, 0.30853753878099716), (1.96, 1000000000.0, 0.024997895286864812),
            (5.0, 1000000000.0, 2.8665162019758096e-07), (12.0, 1000000000.0, 1.7764914488706e-33),
            (0.5, 1000000000000.0, 0.308537538726042), (1.96, 1000000000000.0, 0.02499789514835908),
            (5.0, 1000000000000.0, 2.866515719275125e-07), (12.0, 1000000000000.0, 1.7764821214144394e-33),
        ];
                for (x, df, expected) in cases {
                    let t = StudentT::new(df).unwrap();
                    assert_rel(t.sf(x), expected, 1e-11, &format!("sf x={x} df={df}"));
                    // 対称性: cdf(-x) = sf(x)、sf(-x) = 1 - sf(x)
                    assert_rel(t.cdf(-x), expected, 1e-11, &format!("cdf x={x} df={df}"));
                }
                let t = StudentT::new(1e6).unwrap();
                assert_eq!(t.sf(0.0), 0.5);
                assert!((t.sf(-1.96) + t.sf(1.96) - 1.0).abs() < 1e-15);
            },
        );
    }

    /// `scipy.stats.t.isf(tail, df)`との比較。`statrs`の`inverse_cdf`は`df=1e7`で`6.8e-2`の誤差、
    /// `1.5e7`以上で反復が終わらないが、ここは終わる。
    #[test]
    fn t_quantile_matches_scipy_for_large_df() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "t_quantile_matches_scipy_for_large_df",
            || {
                #[rustfmt::skip]
        let cases: [(f64, f64, f64); 16] = [
            (0.25, 100000.0, 0.674492203553292), (0.025, 100000.0, 1.95998770753461),
            (0.005, 100000.0, 2.5758784699083757), (1e-06, 100000.0, 4.753704716391288),
            (0.25, 10000000.0, 0.6744897747295749), (0.025, 10000000.0, 1.9599642217672055),
            (0.005, 10000000.0, 2.575829795203749), (1e-06, 10000000.0, 4.753427112755577),
            (0.25, 1000000000.0, 0.6744897504414163), (0.025, 1000000000.0, 1.9599639869123253),
            (0.005, 1000000000.0, 2.5758293084654484), (1e-06, 1000000000.0, 4.753424336862212),
            (0.25, 1000000000000.0, 0.6744897501963267), (0.025, 1000000000000.0, 1.9599639845424264),
            (0.005, 1000000000000.0, 2.5758293035538173), (1e-06, 1000000000000.0, 4.7534243088509385),
        ];
                for (tail, df, expected) in cases {
                    let t = StudentT::new(df).unwrap();
                    assert_rel(
                        t.upper_quantile_large(tail),
                        expected,
                        1e-12,
                        &format!("tail={tail} df={df}"),
                    );
                    assert_rel(
                        t.inverse_cdf(1.0 - tail),
                        expected,
                        1e-9,
                        &format!("inverse_cdf tail={tail} df={df}"),
                    );
                    assert_rel(
                        -t.inverse_cdf(tail),
                        expected,
                        1e-12,
                        &format!("inverse_cdf lower tail={tail} df={df}"),
                    );
                }
            },
        );
    }

    /// `LARGE_DF`の直前（`statrs`）と直後（漸近展開）が、どちらもscipyと合う（境界で段差が出ない）。
    #[test]
    fn both_sides_of_large_df_match_scipy() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "both_sides_of_large_df_match_scipy",
            || {
                let below = StudentT::new(LARGE_DF - 1.0).unwrap();
                let at = StudentT::new(LARGE_DF).unwrap();
                let expected_below = [
                    0.30853808883271,
                    0.024999281611015497,
                    2.871350887705353e-07,
                ];
                let expected_at = [
                    0.30853808882720896,
                    0.02499928159715084,
                    2.8713508393208397e-07,
                ];
                for (i, x) in [0.5, 1.96, 5.0].into_iter().enumerate() {
                    assert_rel(below.sf(x), expected_below[i], 1e-9, "t.sf below");
                    assert_rel(at.sf(x), expected_at[i], 1e-11, "t.sf at");
                }
                assert_rel(
                    crate::shared::inference::UpperQuantile::upper_quantile(&below, 0.025),
                    1.9599877077718448,
                    1e-9,
                    "t quantile below",
                );
                assert_rel(
                    crate::shared::inference::UpperQuantile::upper_quantile(&at, 0.025),
                    1.95998770753461,
                    1e-12,
                    "t quantile at",
                );
                let c_below = ChiSquare::new(LARGE_DF - 1.0).unwrap();
                let c_at = ChiSquare::new(LARGE_DF).unwrap();
                assert_rel(
                    c_below.sf(100_300.0),
                    0.25019506108619327,
                    1e-9,
                    "chi2.sf below",
                );
                assert_rel(c_at.sf(100_300.0), 0.2509061081434188, 1e-10, "chi2.sf at");
            },
        );
    }

    /// 負の`t`、`d1=2`（`b=1`）、`d1/2`が`F_MAX_B`をまたぐFをscipyと比べる。
    #[test]
    fn t_negative_and_f_branch_boundaries_match_scipy() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "t_negative_and_f_branch_boundaries_match_scipy",
            || {
                assert_rel(
                    StudentT::new(1e7).unwrap().sf(-1.96),
                    0.9750020909873429,
                    1e-11,
                    "t.sf(-1.96)",
                );
                assert_rel(
                    StudentT::new(1e6).unwrap().sf(-5.0),
                    0.9999997133001065,
                    1e-11,
                    "t.sf(-5)",
                );
                assert_rel(
                    FSnedecor::new(2.0, 1e6).unwrap().sf(2.5),
                    0.0820855116550333,
                    1e-9,
                    "F(2)",
                );
                assert_rel(
                    FSnedecor::new(50.0, 1e7).unwrap().sf(1.3),
                    0.07536127078491167,
                    1e-9,
                    "F(50)",
                );
                assert_rel(
                    FSnedecor::new(52.0, 1e7).unwrap().sf(1.3),
                    0.07174989591042252,
                    1e-7,
                    "F(52)",
                );
                // 極端な裾はアンダーフローして0（負にならない）。
                let tiny = FSnedecor::new(5.0, 1e6).unwrap().sf(1e6);
                assert!((0.0..1e-300).contains(&tiny));
                // 自由度が無限大は`statrs`（正規分布）に流す。
                assert!(!StudentT::new(f64::INFINITY).unwrap().is_large());
            },
        );
    }

    #[test]
    fn t_quantile_edge_cases() {
        within_timeout(NUMERIC_TEST_LIMIT, "t_quantile_edge_cases", || {
            let t = StudentT::new(1e8).unwrap();
            assert_eq!(t.upper_quantile_large(0.0), f64::INFINITY);
            assert_eq!(t.upper_quantile_large(1.0), f64::NEG_INFINITY);
            assert_eq!(t.upper_quantile_large(0.5), 0.0);
            assert!(t.upper_quantile_large(f64::NAN).is_nan());
            assert!(t.upper_quantile_large(0.9) < 0.0);
        });
    }

    /// 閾値未満は`statrs`に委譲する。
    #[test]
    fn small_df_delegates_to_statrs() {
        let t = StudentT::new(30.0).unwrap();
        let s = StudentsT::new(0.0, 1.0, 30.0).unwrap();
        assert_eq!(t.sf(1.7), s.sf(1.7));
        assert_eq!(t.cdf(1.7), s.cdf(1.7));
        assert_eq!(t.inverse_cdf(0.975), s.inverse_cdf(0.975));
        assert_eq!(t.df(), 30.0);
        assert!(StudentT::new(0.0).is_err());
    }

    /// `scipy.stats.f.sf(f, d1, d2)`との比較。
    #[test]
    fn f_sf_matches_scipy_for_large_denominator_df() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "f_sf_matches_scipy_for_large_denominator_df",
            || {
                #[rustfmt::skip]
        let cases: [(f64, f64, f64, f64); 15] = [
            (0.8, 1.0, 100000.0, 0.3710955221992297), (2.2, 1.0, 100000.0, 0.13801388906318932),
            (6.0, 1.0, 100000.0, 0.014307581298288564), (0.8, 5.0, 1000000.0, 0.549416239304086),
            (2.2, 5.0, 1000000.0, 0.05138085587391599), (6.0, 5.0, 1000000.0, 1.475128835652847e-05),
            (0.8, 40.0, 100000000.0, 0.8122484947851422), (2.2, 40.0, 100000000.0, 1.8429189709965415e-05),
            (6.0, 40.0, 100000000.0, 2.3885020878863466e-30), (0.8, 5.0, 10000000000.0, 0.5494159513815755),
            (2.2, 5.0, 10000000000.0, 0.05137998357030861), (6.0, 5.0, 10000000000.0, 1.4748581309155688e-05),
            (0.8, 20.0, 10000000.0, 0.7166241594656224), (2.2, 20.0, 10000000.0, 0.0015049587278786842),
            (6.0, 20.0, 10000000.0, 2.852251979186921e-16),
        ];
                for (f, d1, d2, expected) in cases {
                    let dist = FSnedecor::new(d1, d2).unwrap();
                    assert_rel(
                        dist.sf(f),
                        expected,
                        1e-9,
                        &format!("f={f} d1={d1} d2={d2}"),
                    );
                }
            },
        );
    }

    #[test]
    fn f_sf_falls_back_to_statrs_outside_the_expansion_range() {
        let small = FSnedecor::new(5.0, 20.0).unwrap();
        let s = FisherSnedecor::new(5.0, 20.0).unwrap();
        assert_eq!(small.sf(2.0), s.sf(2.0));
        // d1が大きい、または統計量が0以下は`statrs`。
        let wide = FSnedecor::new(200.0, 1e7).unwrap();
        let sw = FisherSnedecor::new(200.0, 1e7).unwrap();
        assert_eq!(wide.sf(1.1), sw.sf(1.1));
        let large = FSnedecor::new(3.0, 1e7).unwrap();
        assert_eq!(large.sf(0.0), 1.0);
        assert_eq!(large.sf(f64::INFINITY), 0.0);
        assert!(FSnedecor::new(0.0, 5.0).is_err());
    }

    /// `scipy.stats.chi2.sf(x, k)`との比較（`x = k + z√(2k)`、`z = -3, 0.5, 5`）。
    #[test]
    fn chi_squared_sf_matches_scipy_for_large_df() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "chi_squared_sf_matches_scipy_for_large_df",
            || {
                #[rustfmt::skip]
        let cases: [(f64, f64, f64); 12] = [
            (98658.35921350012, 100000.0, 0.9987024652985166),
            (100223.60679774998, 100000.0, 0.3081439544451555),
            (102236.06797749978, 100000.0, 3.440388006836588e-07),
            (995757.3593128807, 1000000.0, 0.998666766700179),
            (1000707.1067811865, 1000000.0, 0.3084130685048562),
            (1007071.0678118655, 1000000.0, 3.038807047755859e-07),
            (99957573.5931288, 100000000.0, 0.9986517728355051),
            (100007071.06781186, 100000000.0, 0.30852509137375866),
            (100070710.67811866, 100000000.0, 2.8833764682507074e-07),
            (9999575735.931288, 10000000000.0, 0.9986502690989745),
            (10000070710.678118, 10000000000.0, 0.30853629398970095),
            (10000707106.781187, 10000000000.0, 2.868198153800407e-07),
        ];
                for (x, k, expected) in cases {
                    let chi2 = ChiSquare::new(k).unwrap();
                    assert_rel(chi2.sf(x), expected, 1e-10, &format!("x={x} k={k}"));
                }
            },
        );
    }

    #[test]
    fn chi_squared_small_df_and_edges() {
        let c = ChiSquare::new(3.0).unwrap();
        let s = ChiSquared::new(3.0).unwrap();
        assert_eq!(c.sf(2.5), s.sf(2.5));
        let large = ChiSquare::new(2e5).unwrap();
        assert_eq!(large.sf(0.0), 1.0);
        assert_eq!(large.sf(f64::INFINITY), 0.0);
        assert!(large.sf(f64::NAN).is_nan());
        assert!(ChiSquare::new(-1.0).is_err());
    }

    /// 内部の部品: `a < 10`の接頭辞（`ln_gamma`）の分岐と、`eps_minus_ln1p`の級数・直接の境界。
    #[test]
    fn gamma_q_small_shape_and_series_boundary() {
        // Q(0.5, w) = erfc(√w)
        for w in [0.1, 1.0, 3.0, 10.0] {
            assert_rel(gamma_q(0.5, w), libm::erfc(w.sqrt()), 1e-13, "q(0.5)");
        }
        // Q(1, x) = e^{-x}
        assert_rel(gamma_q(1.0, 2.0), (-2.0f64).exp(), 1e-14, "q(1)");
        // 級数と直接式の境界（|ε| = 0.2）でつながる。
        let below = eps_minus_ln1p(0.2 - 1e-12);
        let above = eps_minus_ln1p(0.2 + 1e-12);
        assert!((above / below - 1.0).abs() < 1e-10);
        assert!(gamma_q(f64::NAN, 1.0).is_nan());
    }
}
