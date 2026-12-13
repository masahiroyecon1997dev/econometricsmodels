//! 正規分布の裾を安定して計算する部品（逆ミルズ比、`Φ(x)-1/2`、生存関数、切断正規の密度比、
//! `ExpectedUncensored`の項）と、打ち切り境界から予測値を作る部品（`E[y|x]`・
//! `P(uncensored|x)`・限界効果の境界項）。
//!
//! ここは尤度用のクランプ（`nonlinear::common::clamped_pdf_cdf`、`|z|<=8.13`）を通さない。
//! 予測値と限界効果では、0であるべき確率・密度が残ると`μ`・境界の値・`z²`が掛かって増幅され、
//! 打ち切り範囲の外の予測値や、効かない境界で壊れる標準誤差になる。

use crate::shared::normal::{normal_cdf, normal_sf};
use statrs::distribution::{Continuous, Normal};

/// 逆ミルズ比・生存関数を連分数展開で評価する`a`の下限。連分数は`a>=3`で60段あれば相対誤差
/// `3e-17`以下に収束する。`a`がこれ未満では`normal_survival`（テイラー級数）で`Φ(-a)`を
/// 作って`φ(a)/Φ(-a)`を直接計算する。`a≈38`では`φ`・`Φ(-a)`がアンダーフローするため、
/// 裾は連分数でなければ評価できない。
const MILLS_CONTINUED_FRACTION_THRESHOLD: f64 = 3.0;

/// 連分数展開の段数（`a>=MILLS_CONTINUED_FRACTION_THRESHOLD`で倍精度に十分収束する）。
const MILLS_CONTINUED_FRACTION_DEPTH: u32 = 60;

/// `Φ(x)-1/2`（`x>=0`）を絶対誤差`≈5e-16`以下で計算する。`W=Φ(zb)-Φ(za)`で割る量は
/// `Φ`の誤差が`100`倍程度に増幅されて限界効果の標準誤差に現れる（`statrs`の`Normal::cdf`
/// （絶対誤差約`1.4e-11`）では`k=20`で相対`1e-8`ずれた。今の`Φ`は`libm::erfc`）ため、
/// `W`の裾の相対精度を保てるこの級数・連分数を使う。
/// `x<MILLS_CONTINUED_FRACTION_THRESHOLD`では`normal_cdf_minus_half_series`、それ以上では
/// `1/2-φ(x)/λ(x)`（`λ`は連分数、`Φ(x)`が1に近いので絶対誤差で足りる）。
fn normal_cdf_minus_half(normal: &Normal, x: f64) -> f64 {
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
fn inverse_mills_ratio_and_gap(normal: &Normal, a: f64) -> (f64, f64) {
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
fn inverse_mills_ratio_continued_fraction(a: f64, depth: u32) -> (f64, f64) {
    let mut t = a;
    for k in (2..=depth).rev() {
        t = a + f64::from(k) / t;
    }
    let gap = 1.0 / t;
    (a + gap, gap)
}

/// 片側の裾`Z|Z>a`について、`g=E[Z-a]=λ(a)-a`・`E[(Z-a)²]=1-a·g`・`Var[Z]=1-λ·g`。
///
/// `a>=MILLS_CONTINUED_FRACTION_THRESHOLD`では連分数の途中の値`t1=a+2/t2`・`t2=a+3/t3`から
/// `g=1/t1`・`E[(Z-a)²]=2/(t1·t2)`・`Var=(2·t1-t2)/(t1²·t2)`（`2·t1-t2=a+4/t2-3/t3`は
/// 正の項が支配するので桁落ちしない）を作る。`1-a·g`・`1-λ·g`は`O(z⁻²)`の量を`1`からの
/// 引き算で作るため、`a`が大きいと相対精度を失う。`a=+inf`では全て0。
struct TailMoments {
    gap: f64,
    second: f64,
    variance: f64,
}

fn tail_moments(normal: &Normal, a: f64) -> TailMoments {
    if a < MILLS_CONTINUED_FRACTION_THRESHOLD {
        let (lambda, gap) = inverse_mills_ratio_and_gap(normal, a);
        return TailMoments {
            gap,
            second: 1.0 - a * gap,
            variance: 1.0 - lambda * gap,
        };
    }
    if a.is_infinite() {
        return TailMoments {
            gap: 0.0,
            second: 0.0,
            variance: 0.0,
        };
    }
    let mut t = a;
    for k in (4..=MILLS_CONTINUED_FRACTION_DEPTH).rev() {
        t = a + f64::from(k) / t;
    }
    let t3 = t;
    let t2 = a + 3.0 / t3;
    let t1 = a + 2.0 / t2;
    TailMoments {
        gap: 1.0 / t1,
        second: (2.0 / t1) / t2,
        variance: ((a + 4.0 / t2 - 3.0 / t3) / t1) / t1 / t2,
    }
}

/// `0<=za<=zb`の上側裾での`(Pa, Pb, A, B)`。`Pa=φ(za)/W`・`Pb=φ(zb)/W`
/// （`W=Φ(zb)-Φ(za)`）、`A=Pa-za`・`B=zb+Pb`（`ExpectedUncensored`の式で`za`・`zb`との
/// 大きな数同士の差を避けるための量。`truncation_pdf_ratios`参照）。
///
/// `W`を直接作ると両方が裾にあるとき桁落ち・アンダーフローするため、`W=Φ(-za)-Φ(-zb)`を
/// `Φ(-za)`で割った比で表す。`p=λ(za)`・`q=λ(zb)`・`r=φ(zb)/φ(za)=exp(-(zb²-za²)/2)`と
/// すると`φ(zb)/Φ(-za)=r·p`・`Φ(-zb)/Φ(-za)=r·p/q`なので、`W/Φ(-za)=1-r·p/q`、
/// `Pa=p·q/(q-r·p)`、`Pb=r·p·q/(q-r·p)`となる（`q>p>=r·p`で分母は正）。
/// `A=(p-za)+(Pa-p)=gap_p+r·p²/(q-r·p)`は正の項の和で、`B=zb+Pb`も正の項の和。
///
/// 区間の幅`width=zb-za`は引数で受け取る（`(upper-lower)/σ`から直接作った値）。`μ`が境界から
/// 遠いと`za`と`zb`は同じ数に丸まり（`za≈1e16·width`以上）、引き算では幅が0になって`q-r·p=0`の
/// `0/0`になる。`r`が0に潰れる裾では`p·q/q`の形を通さず極限`(p, 0, gap_p, zb)`を返す
/// （`p·q`が`za≳1e154`で溢れ、`za=+inf`では`inf/inf`になる）。
fn upper_tail_pdf_ratios(normal: &Normal, za: f64, zb: f64, width: f64) -> TruncationRatios {
    debug_assert!(
        0.0 <= za && za <= zb && width > 0.0,
        "upper tail requires 0 <= za <= zb and a positive width"
    );
    let (p, gap_p) = inverse_mills_ratio_and_gap(normal, za);
    let tail = za >= MILLS_CONTINUED_FRACTION_THRESHOLD;
    let r = (-0.5 * width * (zb + za)).exp();
    if r == 0.0 {
        return TruncationRatios {
            pa: p,
            pb: 0.0,
            a_gap: gap_p,
            b_gap: zb,
            w: tail_moments(normal, za).variance,
            a_dist: gap_p,
            b_dist: zb,
        };
    }
    let (q, _) = inverse_mills_ratio_and_gap(normal, zb);
    let denom = q - r * p;
    let pa = p * q / denom;
    let pb = r * p * q / denom;
    let a_gap = gap_p + r * p * p / denom;
    let b_gap = zb + pb;
    if !tail {
        return TruncationRatios {
            pa,
            pb,
            a_gap,
            b_gap,
            w: 1.0 - pa * a_gap - pb * b_gap + 2.0 * pa * pb,
            a_dist: a_gap - pb,
            b_dist: b_gap - pa,
        };
    }
    // 区間の分布は`(Z|Z>za)`から`ρ=Φ(-zb)/Φ(-za)=r·p/q`の重みで`(Z|Z>zb)`を引いたもの。
    // `u=Z-za`の1次・2次モーメントを裾ごとの正の量（`tail_moments`）から作り、
    // `w=E[u²]-E[u]²`とする（`1-Pa·A-…`は`O(1)`同士の和で絶対誤差が`ε`になる）。
    // `E[u]=m-za`は`a_dist`そのもの
    let ta = tail_moments(normal, za);
    let tb = tail_moments(normal, zb);
    let rho = r * p / q;
    let one_minus_rho = denom / q;
    let m1 = (ta.gap - rho * (width + tb.gap)) / one_minus_rho;
    let m2 = (ta.second - rho * (width * width + 2.0 * width * tb.gap + tb.second)) / one_minus_rho;
    TruncationRatios {
        pa,
        pb,
        a_gap,
        b_gap,
        w: m2 - m1 * m1,
        a_dist: m1,
        b_dist: width - m1,
    }
}

/// `truncation_pdf_ratios`の返り値。`pa=φ(za)/W`・`pb=φ(zb)/W`（`W=Φ(zb)-Φ(za)`、
/// 境界が無い方向は0）、`a_gap=pa-za`・`b_gap=zb+pb`、`w=1+ρ2-ρ1²`（切断正規分布の分散。
/// 丸め誤差で`[0,1]`の外に出うるのでクランプは使う側）。`|z|`が大きい裾では`w≈1/z²`を
/// 相対精度で返す（`w_a=Pa(w-(A-Pb)²)`が`w`の絶対誤差に`Pa≈z`を掛けた誤差を持つため）。
/// この裾の式は連分数を使う`za>=MILLS_CONTINUED_FRACTION_THRESHOLD`で使う（`za=3`でも一般の式より
/// 狭い区間で精度が高く、実測は`docs/spec/tobit-spec.md`3.5節）。
/// `a_dist=E[Z|区間]-za`（`=A-Pb`）・`b_dist=zb-E[Z|区間]`（`=B-Pa`）は`w_a`・`w_b`の
/// `(a_dist)²`・`(b_dist)²`に使う。裾の式の分岐では`A`と`Pb`の引き算をせず作る
/// （それ以外の分岐は`a_gap-pb`・`b_gap-pa`）。
pub(super) struct TruncationRatios {
    pub(super) pa: f64,
    pub(super) pb: f64,
    pub(super) a_gap: f64,
    pub(super) b_gap: f64,
    pub(super) w: f64,
    pub(super) a_dist: f64,
    pub(super) b_dist: f64,
}

impl TruncationRatios {
    /// 符号反転`Z→-Z`で`(za,zb)→(-zb,-za)`に写した分布の値（`Pa↔Pb`・`A↔B`・`a_dist↔b_dist`、
    /// `w`は不変）。
    fn mirrored(self) -> Self {
        Self {
            pa: self.pb,
            pb: self.pa,
            a_gap: self.b_gap,
            b_gap: self.a_gap,
            w: self.w,
            a_dist: self.b_dist,
            b_dist: self.a_dist,
        }
    }
}

/// 非打ち切り領域`(za,zb)`（標準化した下限・上限。`None`はその方向の打ち切りなし）に
/// 切断した標準正規分布について、`W=Φ(zb)-Φ(za)`で割る量を`W→0`となる裾でも
/// 破綻しない形で返す（`TruncationRatios`）。`E[y|uncensored]`の`μ`からのずれ
/// `σ(Pa-Pb)`、切断分散比`w`など、`W`で割る量は全てこれで書ける。`A=Pa-za`・
/// `B=zb+Pb`は`|z|`が大きいと`Pa≈za`のように大きな数同士の差になるため、引き算せず
/// 直接計算して返す（`uncensored_w_and_s`が`z²`同士の桁落ちを避けるのに使う）。
///
/// - 片側のみ: 逆ミルズ比（左のみ`Pa=λ(za)`、`A=λ(za)-za`。右のみ`Pb=λ(-zb)`、
///   `B=λ(-zb)-(-zb)`）
/// - 両側で`za>=0`（上側の裾）: `upper_tail_pdf_ratios`
/// - 両側で`zb<=0`（下側の裾）: 符号反転`(za,zb)→(-zb,-za)`で上側の裾へ写し、
///   `(Pa,Pb)`と`(A,B)`をそれぞれ入れ替える
/// - 両側で`za<0<zb`: `W`が裾に潰れないので直接計算する（`A`・`B`は正の項の和）
///
/// `width`は両側のときの`zb-za`を`(upper-lower)/σ`から直接作った値（片側では使わない）。
fn truncation_pdf_ratios(
    normal: &Normal,
    za: Option<f64>,
    zb: Option<f64>,
    width: f64,
) -> TruncationRatios {
    match (za, zb) {
        (None, None) => TruncationRatios {
            pa: 0.0,
            pb: 0.0,
            a_gap: 0.0,
            b_gap: 0.0,
            w: 1.0,
            a_dist: 0.0,
            b_dist: 0.0,
        },
        (Some(a), None) => {
            let (lambda, gap) = inverse_mills_ratio_and_gap(normal, a);
            TruncationRatios {
                pa: lambda,
                pb: 0.0,
                a_gap: gap,
                b_gap: 0.0,
                w: tail_moments(normal, a).variance,
                a_dist: gap,
                b_dist: 0.0,
            }
        }
        (None, Some(b)) => {
            let (lambda, gap) = inverse_mills_ratio_and_gap(normal, -b);
            TruncationRatios {
                pa: 0.0,
                pb: lambda,
                a_gap: 0.0,
                b_gap: gap,
                w: tail_moments(normal, -b).variance,
                a_dist: 0.0,
                b_dist: gap,
            }
        }
        (Some(a), Some(b)) => {
            if a >= 0.0 {
                upper_tail_pdf_ratios(normal, a, b, width)
            } else if b <= 0.0 {
                upper_tail_pdf_ratios(normal, -b, -a, width).mirrored()
            } else {
                // `Φ(b)-Φ(a)=(Φ(b)-1/2)+(1/2-Φ(a))`は正の項の和（`a<0<b`）
                let mass = normal_cdf_minus_half(normal, b) + normal_cdf_minus_half(normal, -a);
                let pa = normal.pdf(a) / mass;
                let pb = normal.pdf(b) / mass;
                let (a_gap, b_gap) = (pa - a, b + pb);
                TruncationRatios {
                    pa,
                    pb,
                    a_gap,
                    b_gap,
                    w: 1.0 - pa * a_gap - pb * b_gap + 2.0 * pa * pb,
                    a_dist: a_gap - pb,
                    b_dist: b_gap - pa,
                }
            }
        }
    }
}

/// `ExpectedUncensored`の評価に使う、線形予測子`mu`での標準化境界と`TruncationRatios`。
/// `za`/`zb`は境界が無い方向を`0.0`のダミー値にする（対応する`pa`/`pb`が0なので
/// 以降の式に影響しない）。
pub(super) struct UncensoredTerms {
    pub(super) za: f64,
    pub(super) zb: f64,
    pub(super) ratios: TruncationRatios,
}

impl UncensoredTerms {
    pub(super) fn new(
        mu: f64,
        sigma: f64,
        lower: Option<f64>,
        upper: Option<f64>,
        normal: &Normal,
    ) -> Self {
        let za = lower.map(|l| (l - mu) / sigma);
        let zb = upper.map(|u| (u - mu) / sigma);
        let width = match (lower, upper) {
            (Some(l), Some(u)) => (u - l) / sigma,
            _ => f64::INFINITY,
        };
        Self {
            za: za.unwrap_or(0.0),
            zb: zb.unwrap_or(0.0),
            ratios: truncation_pdf_ratios(normal, za, zb, width),
        }
    }
}

/// `E[y|uncensored]=μ+σ·(Pa-Pb)`。
///
/// `μ`が非打ち切り領域の外にあるときは、近い側の境界を基準にした同値の式
/// `lower+σ·(A-Pb)`（`μ<=lower`）・`upper-σ·(B-Pa)`（`μ>=upper`）で評価する。
/// `μ+σ·(Pa-Pb)`のままだと`μ`と`σ·Pa≈lower-μ`が打ち消し合い、誤差が`ε·|μ|`になる
/// （境界との差`≈σ²/|μ-bound|`はすぐに丸めに埋もれる）。基準を境界にした式は`μ`を含まないので、
/// `μ=±inf`でも極限（境界）になる。
pub(super) fn uncensored_mean(
    mu: f64,
    sigma: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    normal: &Normal,
) -> f64 {
    let TruncationRatios {
        pa,
        pb,
        a_gap,
        b_gap,
        ..
    } = UncensoredTerms::new(mu, sigma, lower, upper, normal).ratios;
    match (lower, upper) {
        (Some(l), _) if mu <= l => l + sigma * (a_gap - pb),
        (_, Some(u)) if mu >= u => u - sigma * (b_gap - pa),
        _ => mu + sigma * (pa - pb),
    }
}

/// `G(z)=E[max(Z-z,0)]=φ(z)-z·Φ(-z)`（`Z`は標準正規、`z>=0`）。`z`が大きいと2項が打ち消し合う
/// ので、`z>=MILLS_CONTINUED_FRACTION_THRESHOLD`では`φ(z)·(λ(z)-z)/λ(z)`（超過分`λ-z`は
/// 連分数から引き算なしに得られる）。`z=+inf`では0。
fn expected_excess(normal: &Normal, z: f64) -> f64 {
    debug_assert!(z >= 0.0, "requires z >= 0");
    if z < MILLS_CONTINUED_FRACTION_THRESHOLD {
        normal.pdf(z) - z * normal_sf(z)
    } else {
        let (lambda, gap) = inverse_mills_ratio_and_gap(normal, z);
        normal.pdf(z) * gap / lambda
    }
}

/// `P(uncensored|x)=Φ(zb)-Φ(za)`（`za`・`zb`は標準化した下限・上限、`None`はその方向の
/// 打ち切りなし）。`μ`が下限より下（`za>0`）では上側確率の差で作り、`1-Φ(za)`が0に
/// 丸まらないようにする。
pub(super) fn prob_uncensored(za: Option<f64>, zb: Option<f64>) -> f64 {
    match za {
        Some(a) if a > 0.0 => normal_sf(a) - zb.map_or(0.0, normal_sf),
        _ => zb.map_or(1.0, normal_cdf) - za.map_or(0.0, normal_cdf),
    }
}

/// `E[y|x]`（`y`は潜在変数`μ+σZ`を`[lower, upper]`に打ち切った値）。
///
/// `μ`が非打ち切り領域の外にあるときは、近い側の境界を基準にする。`y-lower=σ·(max(Z-za,0)-
/// max(Z-zb,0))`なので`E[y|x]=lower+σ·(G(za)-G(zb))`（`μ<=lower`）、鏡像の
/// `upper-σ·(G(-zb)-G(-za))`（`μ>=upper`）。`G`は`expected_excess`。教科書の閉形式
/// `Φ(za)·lower+(1-Φ(zb))·upper+(Φ(zb)-Φ(za))·μ-σ(φ(zb)-φ(za))`はここでは`μ`と`σ·φ`の
/// 打ち消し合いで相対精度を失い（下限の`9σ`下で真値の約80倍）、`μ=±inf`では`0·inf`になる。
/// `W`で割らないので、非打ち切り区間が`σ`に比べて狭くても計算できる（`uncensored_mean`を
/// 経由しないのはこのため）。
///
/// 領域内の`μ`は閉形式のまま。`μ=±inf`（開いた側）では、打ち切り側の確率と密度がちょうど0に
/// なって`inf`が残る。
pub(super) fn expected_observed(
    mu: f64,
    sigma: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    normal: &Normal,
) -> f64 {
    let za = lower.map(|l| (l - mu) / sigma);
    let zb = upper.map(|u| (u - mu) / sigma);
    // 境界が無い方向の`G`は`G(+inf)=0`
    let excess = |z: Option<f64>| z.map_or(0.0, |z| expected_excess(normal, z));
    match (lower, upper) {
        (Some(l), _) if mu <= l => l + sigma * (excess(za) - excess(zb)),
        (_, Some(u)) if mu >= u => u - sigma * (excess(zb.map(|z| -z)) - excess(za.map(|z| -z))),
        _ => {
            let lower_mass = lower.zip(za).map_or(0.0, |(l, z)| normal_cdf(z) * l);
            let upper_mass = upper.zip(zb).map_or(0.0, |(u, z)| normal_sf(z) * u);
            let phi = |z: Option<f64>| z.map_or(0.0, |z| normal.pdf(z));
            lower_mass + upper_mass + prob_uncensored(za, zb) * mu - sigma * (phi(zb) - phi(za))
        }
    }
}

/// 限界効果の`w`・`s`が使う、打ち切り境界`bound`の`(z, φ(z))`（`z=(bound-μ)/σ`）。
///
/// `z`は`φ(z)`との積（`z·φ`・`z²·φ`）にだけ使う。境界が無い場合（`None`、`φ=0`）と`φ(z)`が
/// 0に潰れる場合（`|z|`が約38.6以上）はダミー値`z=0.0`を返し、`inf·0`を作らない。
pub(super) fn boundary_terms(
    bound: Option<f64>,
    mu: f64,
    sigma: f64,
    normal: &Normal,
) -> (f64, f64) {
    match bound {
        Some(c) => {
            let z = (c - mu) / sigma;
            let phi = normal.pdf(z);
            (if phi == 0.0 { 0.0 } else { z }, phi)
        }
        None => (0.0, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::super::target::uncensored_w_and_s;
    use super::super::test_support::*;
    use super::*;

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

    /// `(Pa,Pb)`と`ExpectedUncensored`の`(w, ∂w/∂μ, ∂w/∂σ)`を、70〜80桁の10進演算で
    /// 直接評価した参照値（定義通りに`φ/W`・`w=1+ρ2-ρ1²`・偏微分を計算。裾は`W=Φ(-za)-Φ(-zb)`を
    /// 連分数の`Φ(-z)`から、中央・級数側は`Φ(x)-1/2`のテイラー級数から作る）と突き合わせる。
    /// 左のみ・右のみ・両側の上側の裾・下側の裾（符号反転）・`zb`が遥か先で片側と一致する場合に
    /// 加え、切り替え点の前後の両側`(2.9,3.1)`・`(-3.2,-2.9)`・`(2.99,3.5)`、中央`(-1,1.5)`、
    /// 級数側の上側`(0.5,1)`を含む。`z=40`では`Φ(-40)≈3.7e-350`が倍精度でアンダーフローし、
    /// 直接計算では`W=0`になる領域。許容は実測（`w`の絶対誤差`2e-16`、`Pa`/`Pb`の相対`1e-16`、
    /// `s_beta`は`z=40`で`3e-15`、`s_sigma`は`z=40`で`1e-13`・`z=1000`で`9e-12`）の約10倍。
    /// 整理前の式（`ε·z³`の桁落ち）は`z=40`以上で許容を超える。
    #[test]
    fn uncensored_terms_and_w_match_high_precision_reference_in_extreme_tails() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        // (label, za, zb, Pa, Pb, w, w_a, w_b)
        #[allow(clippy::type_complexity)]
        let cases: [(&str, Option<f64>, Option<f64>, f64, f64, f64, f64, f64); 15] = [
            (
                "left-only z=40",
                Some(40.0),
                None,
                40.024_968_847_207_26,
                0.0,
                6.226_683_785_913_888e-4,
                -3.101_744_039_648_625e-5,
                0.0,
            ),
            (
                "left-only z=100",
                Some(100.0),
                None,
                100.009_998_000_999_26,
                0.0,
                9.994_004_994_826_346e-5,
                -1.997_602_995_862_343e-6,
                0.0,
            ),
            (
                "left-only z=1000",
                Some(1000.0),
                None,
                1_000.000_999_998,
                0.0,
                9.999_940_000_499_995e-7,
                -1.999_976_000_299_996e-9,
                0.0,
            ),
            (
                "right-only z=-40",
                None,
                Some(-40.0),
                0.0,
                40.024_968_847_207_26,
                6.226_683_785_913_888e-4,
                0.0,
                3.101_744_039_648_625e-5,
            ),
            (
                "two-sided upper (40,45)",
                Some(40.0),
                Some(45.0),
                40.024_968_847_207_26,
                2.064_208_671_428_423_9e-91,
                6.226_683_785_913_888e-4,
                -3.101_744_039_648_625e-5,
                5.108_980_927_616_573e-90,
            ),
            (
                "two-sided upper (30,31)",
                Some(30.0),
                Some(31.0),
                30.033_259_667_435_328,
                1.704_593_283_822_866_3e-12,
                1.103_771_511_835_282_2e-3,
                -7.309_993_169_431_127e-5,
                1.591_209_021_285_825_6e-12,
            ),
            (
                "two-sided upper (40,1000)",
                Some(40.0),
                Some(1000.0),
                40.024_968_847_207_26,
                0.0,
                6.226_683_785_913_888e-4,
                -3.101_744_039_648_625e-5,
                0.0,
            ),
            (
                "two-sided lower (-45,-40)",
                Some(-45.0),
                Some(-40.0),
                2.064_208_671_428_423_9e-91,
                40.024_968_847_207_26,
                6.226_683_785_913_888e-4,
                -5.108_980_927_616_573e-90,
                3.101_744_039_648_625e-5,
            ),
            (
                "two-sided lower (-31,-30)",
                Some(-31.0),
                Some(-30.0),
                1.704_593_283_822_866_3e-12,
                30.033_259_667_435_328,
                1.103_771_511_835_282_2e-3,
                -1.591_209_021_285_825_6e-12,
                7.309_993_169_431_127e-5,
            ),
            (
                "two-sided upper (12,12.5)",
                Some(12.0),
                Some(12.5),
                12.107_653_550_680_133,
                0.026_485_384_604_148_263,
                6.151_043_601_970_409e-3,
                -5.293_800_087_694_461_5e-3,
                4.483_156_195_574_498e-3,
            ),
            (
                "two-sided middle (-1,1.5)",
                Some(-1.0),
                Some(1.5),
                0.312_406_707_904_292_9,
                0.167_219_260_751_766_74,
                0.415_685_006_157_389_35,
                -0.279_844_332_730_801_1,
                0.237_423_265_323_732_5,
            ),
            (
                "two-sided series side (0.5,1)",
                Some(0.5),
                Some(1.0),
                2.348_945_555_820_274,
                1.614_405_096_978_975_4,
                0.020_517_995_256_376_27,
                -0.081_018_025_127_821_73,
                0.080_640_782_102_733_44,
            ),
            (
                "two-sided across switch (2.9,3.1)",
                Some(2.9),
                Some(3.1),
                6.627_104_844_212_096,
                3.637_032_252_118_688_6,
                0.003_269_960_658_955_57,
                -0.032_095_805_611_538_79,
                0.032_057_072_683_910_62,
            ),
            (
                "two-sided lower across switch (-3.2,-2.9)",
                Some(-3.2),
                Some(-2.9),
                2.022_684_343_271_988,
                5.050_188_210_696_992,
                0.007_176_245_277_561_196,
                -0.045_669_523_263_236_76,
                0.045_860_713_340_026_13,
            ),
            (
                "two-sided just above switch (2.99,3.5)",
                Some(2.99),
                Some(3.5),
                3.929_066_816_439_395_4,
                0.750_850_996_568_809_9,
                0.018_875_495_487_299_693,
                -0.065_024_874_586_292_15,
                0.063_574_225_828_370_7,
            ),
        ];
        // `mu=1, sigma=2`で`za=(lower-mu)/sigma`が上の値になるよう境界を逆算する
        let (mu, sigma) = (1.0, 2.0);
        for (label, za, zb, pa, pb, w, w_a, w_b) in cases {
            let lower = za.map(|z| mu + sigma * z);
            let upper = zb.map(|z| mu + sigma * z);
            let terms = UncensoredTerms::new(mu, sigma, lower, upper, &normal);
            // 切り替え点の手前（`a<3`）を通る級数側は`λ`の相対誤差が最大`4e-13`
            let near_switch = label.contains("switch");
            let ratio_rtol = if near_switch { 1e-12 } else { 1e-14 };
            assert_relative_eq(terms.ratios.pa, pa, ratio_rtol, &format!("{label}: Pa"));
            assert_relative_eq(terms.ratios.pb, pb, ratio_rtol, &format!("{label}: Pb"));

            let x_point = [1.0, 2.0];
            let (w_actual, s_beta, s_sigma) =
                uncensored_w_and_s(&x_point, mu, sigma, lower, upper, &normal);
            let z_scale = za.unwrap_or(0.0).abs().max(zb.unwrap_or(0.0).abs());
            // `w`は両側の一般の式`1-Pa·A-Pb·B+2·Pa·Pb`（`O(1)`同士の和）なので絶対誤差は数`ε`（片側・`za>=3`の裾は`tail_moments`で相対精度）。切り替え点付近の
            // 級数側は`Pa`・`Pb`・`A`・`B`の誤差（`λ`で最大`4e-13`、`gap`で最大`4e-12`）が`O(10)`倍で効く
            assert!(
                (w_actual - w).abs() <= if near_switch { 2e-12 } else { 2e-15 },
                "{label}: w actual={w_actual:e}, expected={w:e}"
            );
            let dw_dmu = -(w_a + w_b) / sigma;
            let dw_dsigma = -(za.unwrap_or(0.0) * w_a + zb.unwrap_or(0.0) * w_b) / sigma;
            assert!(
                (s_beta[1] - dw_dmu * x_point[1]).abs()
                    <= if near_switch {
                        5e-12
                    } else {
                        // `w_a=Pa(w-(m-za)²)`は旧式（`O(1)`同士の和）より`A`・`Pb`の誤差が`w_a`に直接入る分
                        // 大きく、`(0.5,1)`の`s_beta`で旧許容`2e-15`に対し実測`2.3e-15`
                        1e-15 * z_scale + 5e-15
                    },
                "{label}: s_beta actual={:e}, expected={:e}",
                s_beta[1],
                dw_dmu * x_point[1]
            );
            assert!(
                (s_sigma - dw_dsigma).abs()
                    <= if near_switch {
                        2e-11
                    } else {
                        1e-15 * z_scale * z_scale + 1e-15
                    },
                "{label}: s_sigma actual={s_sigma:e}, expected={dw_dsigma:e}"
            );
        }
    }

    /// `|z|`が大きい裾で`w`は相対精度で、`z·w_a`は絶対誤差`ε`級で求まる（一般の式`1-Pa·A-…`は`w`の絶対誤差が
    /// `ε`で、`w_a`に`Pa≈z`が掛かるため`z·w_a`の誤差が`ε·z²`になり、`z=1e8`で`2e2`になっていた）。
    /// 参照値は120桁の10進演算（連分数4000段の`λ`から`W=Φ(-za)-Φ(-zb)`を作り、定義通りに`w`・`w_a`・`w_b`を
    /// 評価）。`mu=0, sigma=1`で境界が`za`・`zb`そのもの。幅`0.01`は`MIN_UNCENSORED_WIDTH_RATIO`の下限、
    /// `(3,3.01)`〜`(25,25.01)`は裾専用の式（`za>=3`）の狭い区間、`(30,40)`・`(35,1000)`は`ρ`が0に潰れる広い区間、
    /// `(1e8,1e8+0.01)`は`za`と`zb`がほぼ同じ数に丸まる領域。
    /// `w_a`・`w_b`は`uncensored_w_and_s`が返さないので、`s_beta=-(w_a+w_b)/σ`・`s_sigma=-(za·w_a+zb·w_b)/σ`の
    /// 絶対誤差で照合する。許容は`ε·z·Pa·w`（`w_a`の絶対誤差の見積り）の定数倍に、狭い区間の`m-za`の
    /// 引き算の分（`(30,30.01)`で実測`2e-15`）を足したもの。
    #[test]
    #[allow(clippy::excessive_precision)]
    fn w_and_its_derivatives_are_accurate_far_in_the_tail() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        // (label, za, zb, Pa, Pb, w, w_a, w_b)
        #[allow(clippy::type_complexity)]
        let cases: [(&str, f64, Option<f64>, f64, f64, f64, f64, f64); 13] = [
            (
                "left-only z=1e4",
                1e4,
                None,
                1.00000000999999975e+04,
                0.0,
                9.99999940000004965e-09,
                -1.99999976000003019e-12,
                0.0,
            ),
            (
                "left-only z=1e8",
                1e8,
                None,
                1.00000000000000015e+08,
                0.0,
                9.99999999999999363e-17,
                -1.99999999999999764e-24,
                0.0,
            ),
            (
                "two-sided narrow (3,3.01)",
                3.0,
                Some(3.01),
                1.01509179006262201e+02,
                9.85042040474685336e+01,
                8.33292932161166985e-06,
                -1.66650519059577526e-03,
                1.66650494019943878e-03,
            ),
            (
                "two-sided narrow (5,5.01)",
                5.0,
                Some(5.01),
                1.02522519826418232e+02,
                9.75175615328713405e+01,
                8.33226191823032686e-06,
                -1.66623833186501811e-03,
                1.66623791486856490e-03,
            ),
            (
                "two-sided narrow (10,10.01)",
                10.0,
                Some(10.01),
                1.05085027207255635e+02,
                9.50801105680714329e+01,
                8.32913641707877224e-06,
                -1.66498865576367974e-03,
                1.66498782268363057e-03,
            ),
            (
                "two-sided narrow (25,25.01)",
                25.0,
                Some(25.01),
                1.13022058650492212e+02,
                8.80172668079783307e+01,
                8.30731821634794258e-06,
                -1.65627457724729739e-03,
                1.65627250382333383e-03,
            ),
            (
                "two-sided upper (30,30.01)",
                30.0,
                Some(30.01),
                1.15750663528931952e+02,
                8.57459131953836220e+01,
                8.29592700662174291e-06,
                -1.65173208334125766e-03,
                1.65172960073009371e-03,
            ),
            (
                "two-sided upper (30,40)",
                30.0,
                Some(40.0),
                3.00332596674336756e+01,
                2.98217966762281775e-151,
                1.10377151189009100e-03,
                -7.30999301578443830e-05,
                2.96234247941353246e-149,
            ),
            (
                "two-sided upper (35,1000)",
                35.0,
                Some(1000.0),
                3.50285249705966848e+01,
                0.0,
                8.12355168382632663e-04,
                -4.61948887113619803e-05,
                0.0,
            ),
            (
                "two-sided upper (50,50.05)",
                50.0,
                Some(50.05),
                5.44821020334869743e+01,
                4.46657655878069804e+00,
                1.56396382180210112e-04,
                -4.61158210062518042e-03,
                4.60993808710851057e-03,
            ),
            (
                "two-sided upper (1e3,1e3+0.01)",
                1000.0,
                Some(1000.01),
                1.00004639931025110e+03,
                4.53997662432613913e-02,
                9.95453877243554284e-07,
                -3.63451490743091834e-06,
                3.63256033671475930e-06,
            ),
            (
                "two-sided upper (1e4,1e4+0.01)",
                1e4,
                Some(10000.01),
                1.00000000999999975e+04,
                3.71989000595121467e-40,
                9.99999940000004965e-09,
                -1.99999976000003019e-12,
                3.64549220748835651e-44,
            ),
            (
                "two-sided upper (1e8,1e8+0.01)",
                1e8,
                Some(100000000.01),
                1.00000000000000015e+08,
                0.0,
                9.99999999999999363e-17,
                -1.99999999999999764e-24,
                0.0,
            ),
        ];
        for (label, za, zb, pa, pb, w, w_a, w_b) in cases {
            for mirror in [false, true] {
                // 鏡像（`(za,zb)→(-zb,-za)`）は`Pa↔Pb`・`w_a↔-w_b`・`w_b↔-w_a`
                let (lower, upper, pa_ref, pb_ref, w_a_ref, w_b_ref) = match (mirror, zb) {
                    (false, _) => (Some(za), zb, pa, pb, w_a, w_b),
                    (true, Some(b)) => (Some(-b), Some(-za), pb, pa, -w_b, -w_a),
                    (true, None) => (None, Some(-za), pb, pa, -w_b, -w_a),
                };
                let label = format!("{label} mirror={mirror}");
                let terms = UncensoredTerms::new(0.0, 1.0, lower, upper, &normal);
                // `Pa`・`Pb`は`1e-12`、`w`は`1e-9`（狭い区間`(3,3.01)`の実測が`7e-11`。`m-za`の引き算の分）
                assert_relative_eq(terms.ratios.pa, pa_ref, 1e-12, &format!("{label}: Pa"));
                assert_relative_eq(terms.ratios.pb, pb_ref, 1e-12, &format!("{label}: Pb"));
                assert_relative_eq(terms.ratios.w, w, 1e-9, &format!("{label}: w"));

                let (w_actual, s_beta, s_sigma) =
                    uncensored_w_and_s(&[1.0], 0.0, 1.0, lower, upper, &normal);
                assert_relative_eq(w_actual, w, 1e-9, &format!("{label}: clamped w"));
                let s_beta_ref = -(w_a_ref + w_b_ref);
                // `σ=1`なので`∂w/∂σ=-(za·w_a+zb·w_b)`。`za`・`zb`は鏡像で符号が反転する
                let (za_m, zb_m) = if mirror {
                    (-zb.unwrap_or(0.0), -za)
                } else {
                    (za, zb.unwrap_or(0.0))
                };
                let s_sigma_ref = -(za_m * w_a_ref + zb_m * w_b_ref);
                // `w_a`の絶対誤差の見積り`ε·z·Pa·w`の定数倍に、狭い区間の`m-za`の引き算の分
                // （実測`(3,3.01)`の`s_sigma`で`4e-15`）の`1e-14`を足す
                let scale = f64::EPSILON * za * pa.max(pb) * w;
                let tol = 1e-14 + 50.0 * scale;
                assert!(
                    (s_beta[0] - s_beta_ref).abs() <= tol + 1e-12 * s_beta_ref.abs(),
                    "{label}: s_beta actual={:e}, expected={s_beta_ref:e}",
                    s_beta[0]
                );
                assert!(
                    (s_sigma - s_sigma_ref).abs() <= tol + 1e-12 * s_sigma_ref.abs(),
                    "{label}: s_sigma actual={s_sigma:e}, expected={s_sigma_ref:e}, tol={tol:e}"
                );
            }
        }
    }

    /// 効かない有限境界が極端に遠くても（`-1e200`は`za·A≈z²`が溢れる）、限界効果の微分は`NaN`にならず、
    /// 境界を外した場合（`lower=None`）と一致する。
    #[test]
    fn a_non_binding_bound_beyond_overflow_changes_nothing() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let base = uncensored_w_and_s(&[1.0, 2.0], 0.3, 1.5, None, Some(1.0), &normal);
        for far in [-1e18, -1e100, -1e200, -1e300, -1e308] {
            let got = uncensored_w_and_s(&[1.0, 2.0], 0.3, 1.5, Some(far), Some(1.0), &normal);
            assert_eq!(got.0, base.0, "lower={far:e}: w");
            assert_eq!(got.1, base.1, "lower={far:e}: s_beta");
            assert_eq!(got.2, base.2, "lower={far:e}: s_sigma");
        }
        for far in [1e200, 1e300, 1e308] {
            let one_sided = uncensored_w_and_s(&[1.0], 0.3, 1.5, Some(-1.0), None, &normal);
            let got = uncensored_w_and_s(&[1.0], 0.3, 1.5, Some(-1.0), Some(far), &normal);
            assert_eq!(got.0, one_sided.0, "upper={far:e}: w");
            assert_eq!(got.1, one_sided.1, "upper={far:e}: s_beta");
            assert_eq!(got.2, one_sided.2, "upper={far:e}: s_sigma");
        }
    }

    /// 境界から極端に遠い観測（`za`が`1e154`〜`1e300`、`mu=±inf`で`za=±inf`）でも`w`・微分は有限で、
    /// 極限（`w→0`、微分→0）になる。`tail_moments`の`second`・`variance`が0に潰れ、`Pa=inf`の方向は微分を0にする。
    #[test]
    fn w_and_its_derivatives_vanish_at_extreme_distances() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        for (mu, lower, upper) in [
            (-1e154, Some(0.0), None),
            (-1e200, Some(0.0), None),
            (-1e300, Some(0.0), Some(1.0)),
            (f64::NEG_INFINITY, Some(0.0), None),
            (f64::NEG_INFINITY, Some(0.0), Some(1.0)),
            (1e200, None, Some(0.0)),
            (f64::INFINITY, None, Some(0.0)),
            (f64::INFINITY, Some(-1.0), Some(0.0)),
        ] {
            let (w, s_beta, s_sigma) = uncensored_w_and_s(&[1.0], mu, 1.0, lower, upper, &normal);
            let label = format!("mu={mu:e}, lower={lower:?}, upper={upper:?}");
            assert!(w.is_finite() && w < 1e-12, "{label}: w={w:e}");
            assert!(
                s_beta[0].is_finite() && s_beta[0].abs() < 1e-12,
                "{label}: s_beta={:e}",
                s_beta[0]
            );
            assert!(
                s_sigma.is_finite() && s_sigma.abs() < 1e-12,
                "{label}: s_sigma={s_sigma:e}"
            );
        }
    }
}
