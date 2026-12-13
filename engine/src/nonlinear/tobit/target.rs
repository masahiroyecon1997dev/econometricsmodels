//! 予測・限界効果の対象（`MarginalEffectsTarget`）ごとの値`predicted_value`と、`w`・`s`
//! （限界効果のデルタ法に使う）。

use super::mills::{
    TruncationRatios, UncensoredTerms, boundary_terms, expected_observed, prob_uncensored,
    uncensored_mean,
};
use crate::nonlinear::common::MleError;
use statrs::distribution::Normal;

/// `marginal_effects`が評価する対象（McDonald-Moffitt 1980）。Logit/Probitの
/// `dydx_and_jacobian`型の共通化はしない（対象ごとに式が異なり、
/// 同型の`(w,s)`分解に無理に収める価値がないと判断した。
/// `docs/spec/nonlinear-common.md`6章参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarginalEffectsTarget {
    /// 潜在変数の期待値 `E[y*|x] = x'β`
    ExpectedLatent,
    /// 打ち切りを考慮した観測値の期待値 `E[y|x]`（既定、実測`y`と直接比較できる量）
    ExpectedObserved,
    /// 非打ち切り確率 `P(uncensored|x)`
    ProbUncensored,
    /// 非打ち切り領域での条件付き期待値 `E[y|lower<y<upper,x]`（切断正規分布の平均）。
    /// 下限0のみの左打ち切りなら `E[y|y>0,x]`。`E[y|x]`との関係は
    /// `E[y|x]=lower·P(下限)+upper·P(上限)+P(uncensored|x)·E[y|lower<y<upper,x]`
    ExpectedUncensored,
}

/// `target`ごとの限界効果`dydx_j=w*βⱼ`（`marginal_effects_from_tobit_w_s`のdocコメント
/// 「数式」参照）における`w`とその勾配`(s_beta, s_sigma)`を、評価点`x_point`
/// （`k`要素、`at="overall"`なら観測`i`の行、`at="mean"`/`"median"`なら代表点）で計算する。
///
/// ## 数式
///
/// `μ=x_point'β`とし、`za=(lower-μ)/σ`・`zb=(upper-μ)/σ`（`None`の方向は`φ=0`かつ`Φ`は
/// 0/1の定数に相当する）とすると、非打ち切り確率は
/// `W(θ)=Φ(zb)-Φ(za)`（左のみ打ち切りなら`Φ(zb)=1`で`W=Φ(za)`相当、右のみなら
/// `Φ(za)=0`で`W=Φ(zb)`相当、両側打ち切りなら両方が効く——単一の式で3ケースとも
/// 表現できる）。
///
/// - `ExpectedLatent`（`E[y*|x]=x'β`）: `dydx_j=βⱼ`（`x_point`に依存しない自明な形。
///   `w=1`・`s_beta=0`・`s_sigma=0`）
/// - `ExpectedObserved`（`E[y|x]`）: `w=W(θ)`。`∂W/∂μ=(φ(za)-φ(zb))/σ`、
///   `∂W/∂σ=(za·φ(za)-zb·φ(zb))/σ`（`s_beta_m=∂W/∂μ・x_point[m]`、連鎖律`∂μ/∂βₘ=x_point[m]`）
/// - `ProbUncensored`（`P(uncensored|x)=W(θ)`自体）: `w=∂W/∂μ=(φ(za)-φ(zb))/σ`。
///   その勾配は`∂²W/∂μ²=(za·φ(za)-zb·φ(zb))/σ²`・
///   `∂(∂W/∂μ)/∂σ=(φ(za)(za²-1)-φ(zb)(zb²-1))/σ²`
/// - `ExpectedUncensored`（`E[y|uncensored,x]`）: `uncensored_w_and_s`
///
/// いずれも境界項がある方向のみ`φ≠0`となるため（`boundary_terms`のNone時`φ=0`）、
/// 左/右/両側打ち切りいずれでも同じ式で正しく計算できる（両側打ち切りは
/// McDonald-Moffitt(1980)の一般形、片側打ち切りはその特殊ケースとして導出済み、
/// `docs/spec/tobit-spec.md`3.5節参照）。
pub(super) fn target_w_and_s(
    target: MarginalEffectsTarget,
    x_point: &[f64],
    beta: &[f64],
    sigma: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    normal: &Normal,
) -> (f64, Vec<f64>, f64) {
    let k = beta.len();
    if target == MarginalEffectsTarget::ExpectedLatent {
        return (1.0, vec![0.0; k], 0.0);
    }

    let mu: f64 = (0..k).map(|m| x_point[m] * beta[m]).sum();
    if target == MarginalEffectsTarget::ExpectedUncensored {
        return uncensored_w_and_s(x_point, mu, sigma, lower, upper, normal);
    }
    let (za, phi_za) = boundary_terms(lower, mu, sigma, normal);
    let (zb, phi_zb) = boundary_terms(upper, mu, sigma, normal);

    match target {
        MarginalEffectsTarget::ExpectedLatent | MarginalEffectsTarget::ExpectedUncensored => {
            unreachable!("handled by early return above")
        }
        MarginalEffectsTarget::ExpectedObserved => {
            // `boundary_terms`の`z`はダミー値になりうるので、確率は元の`z`から作る
            let w = prob_uncensored(
                lower.map(|l| (l - mu) / sigma),
                upper.map(|u| (u - mu) / sigma),
            );
            let dw_dmu = (phi_za - phi_zb) / sigma;
            let s_beta: Vec<f64> = x_point.iter().map(|&x_m| dw_dmu * x_m).collect();
            let s_sigma = (za * phi_za - zb * phi_zb) / sigma;
            (w, s_beta, s_sigma)
        }
        MarginalEffectsTarget::ProbUncensored => {
            let w = (phi_za - phi_zb) / sigma;
            let dw_dmu = (za * phi_za - zb * phi_zb) / (sigma * sigma);
            let s_beta: Vec<f64> = x_point.iter().map(|&x_m| dw_dmu * x_m).collect();
            let s_sigma = (phi_za * (za * za - 1.0) - phi_zb * (zb * zb - 1.0)) / (sigma * sigma);
            (w, s_beta, s_sigma)
        }
    }
}

/// `ExpectedUncensored`を信頼できる精度で評価できる、非打ち切り区間の幅`(upper-lower)/σ`の下限。
/// `w`の絶対誤差は約`ε/δ²`、真値は`≈δ²/12`なので相対誤差は約`12ε/δ⁴`で、デルタ法に使う
/// `∂w/∂μ`・`∂w/∂σ`の誤差はさらに大きい（`ε/δ³`級。`|z|=10`で`δ=1e-3`の`s`は
/// 絶対`2e-8`で`w≈1e-7`の`1/5`）。`δ=1e-2`で`w`の相対誤差が全領域（`za∈[-10,10]`）で
/// `6e-7`以下（80桁参照の実測）、`δ=1e-3`では`w`の相対誤差が`3e-3`〜、`s`が`w`の1%超になる。
/// `σ̂`が区間幅の100倍以上（非打ち切りの確率が約0.4%未満）でほぼ識別できない当てはめのときだけ
/// 超える。
pub(super) const MIN_UNCENSORED_WIDTH_RATIO: f64 = 1e-2;

/// 両側打ち切りで非打ち切り区間が`σ`に比べて狭すぎる場合に
/// [`MleError::UncensoredIntervalTooNarrow`]を返す（`MIN_UNCENSORED_WIDTH_RATIO`）。
/// 片側打ち切りは区間が無限大なので常に`Ok`。幅`(upper-lower)/σ`はモデル（`σ̂`）で1つに
/// 決まり観測に依存しないので、呼び出しごとに1回検査すれば足りる。
pub(super) fn ensure_uncensored_interval_resolvable(
    lower: Option<f64>,
    upper: Option<f64>,
    sigma: f64,
) -> Result<(), MleError> {
    if let (Some(lower), Some(upper)) = (lower, upper)
        && (upper - lower) / sigma < MIN_UNCENSORED_WIDTH_RATIO
    {
        return Err(MleError::UncensoredIntervalTooNarrow {
            lower,
            upper,
            sigma,
        });
    }
    Ok(())
}

/// `ExpectedUncensored`（`m(μ,σ)=E[y|lower<y<upper,x]=μ+σ(Pa-Pb)`）の`(w, s_beta, s_sigma)`。
///
/// ## 数式
///
/// `m`は`x`に`μ=x'β`を通してしか依存しないので`dydx_j=w·βⱼ`、`w=∂m/∂μ`。
/// `Pa=φ(za)/W`・`Pb=φ(zb)/W`・`ρ1=Pa-Pb`・`ρ2=za·Pa-zb·Pb`とおくと
/// `w=1+ρ2-ρ1²`（切断正規分布の分散を`σ²`で割った値で、`(0,1)`に入る）。
/// `za`/`zb`についての偏微分は`W_a=-φa`・`W_b=φb`などから
///
/// - `∂ρ1/∂za=Pa(ρ1-za)`・`∂ρ1/∂zb=Pb(zb-ρ1)`
/// - `∂ρ2/∂za=Pa(1-za²+ρ2)`・`∂ρ2/∂zb=Pb(zb²-1-ρ2)`
/// - `w_a=∂ρ2/∂za-2ρ1∂ρ1/∂za`・`w_b=∂ρ2/∂zb-2ρ1∂ρ1/∂zb`
///
/// で、`∂za/∂μ=∂zb/∂μ=-1/σ`・`∂za/∂σ=-za/σ`・`∂zb/∂σ=-zb/σ`より
/// `∂w/∂μ=-(w_a+w_b)/σ`・`∂w/∂σ=-(za·w_a+zb·w_b)/σ`。左のみ打ち切り（`zb`なし）で
/// `Pa=λ(za)`とすると`w=1+za·λ-λ²`（McDonald-Moffittの`1-zλ-λ²`型の式）に一致する。
///
/// ## 数値安定性
///
/// 上の式をそのまま書くと、`|z|`が大きい裾（`Pa≈za`）では`za²`と`za·Pa`の大きな数同士の
/// 引き算になり、`w_a`の絶対誤差が`ε·z³`で増える（`z=72`の観測を含む実データで`s_sigma`の
/// 相対誤差が`5e-9`、限界効果の標準誤差が`1e-8`ずれた）。
/// `A=Pa-za`・`B=zb+Pb`（`truncation_pdf_ratios`が引き算なしに返す）で整理すると
///
/// - `w=1-Pa·A-Pb·B+2·Pa·Pb`
/// - `w_a=Pa(w-(m-za)²)`・`w_b=Pb((zb-m)²-w)`（`m-za=A-Pb`・`zb-m=B-Pa`。`Pa`・`Pb`が
///   境界の密度なので、切断分布の分散を境界で微分した形）
///
/// となり、`O(1)`同士の和で絶対誤差は`ε`程度に収まる。`W→0`となる裾でも`Pa`・`Pb`が直接
/// 計算されるため割り算は破綻しない。`|z|`が大きい裾では`w≈1/z²`なので、`w`の絶対誤差`ε`に
/// `Pa≈z`が掛かると`z·w_a`が`ε·z²`で崩れる。`za>=3`（連分数の領域）では`w`と`m-za`を
/// 正の項だけで作った相対精度の値（`mills.rs`の`tail_moments`）にして避ける。`Pa=0`（`Pb=0`）の
/// 方向は微分を0とし、`A`が`z²`で溢れる遠い境界（`|z|≳1e154`）でも`0·inf`の`NaN`にしない。
/// `w`は理論上`(0,1)`なので、丸め誤差で範囲外になった値が平均に混ざらないよう`[0,1]`に
/// クランプする（微分には素の値を使う）。
///
/// ## 既知の限界
///
/// - **`za<3`の絶対誤差**: 一般の式の`w`の絶対誤差は数`ε`で、`z·w_a`の誤差は`ε·z²`だが、
///   `za<3`では`z²`が小さいので問題にならない。区間が狭いときの桁落ちは次項。
/// - **非打ち切り区間が極端に狭い場合**: 区間幅`δ=zb-za=(upper-lower)/σ`が小さいと、上側/下側の
///   裾の`q-r·p`や中央の`W`・`1-Pa·A-Pb·B+…`が桁落ちする（`MIN_UNCENSORED_WIDTH_RATIO`の
///   docコメント参照）。この関数は`δ`を検査しない。`TobitEstimator`の`predict`・
///   `predict_new_data`・`marginal_effects`が入口で`ensure_uncensored_interval_resolvable`
///   により`δ<1e-2`を`MleError::UncensoredIntervalTooNarrow`として拒否する。
pub(super) fn uncensored_w_and_s(
    x_point: &[f64],
    mu: f64,
    sigma: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    normal: &Normal,
) -> (f64, Vec<f64>, f64) {
    let UncensoredTerms {
        za,
        zb,
        ratios:
            TruncationRatios {
                pa,
                pb,
                w: w_raw,
                a_dist,
                b_dist,
                ..
            },
    } = UncensoredTerms::new(mu, sigma, lower, upper, normal);
    let w = w_raw.clamp(0.0, 1.0);

    // `m-za=A-Pb`・`zb-m=B-Pa`（`m=E[Z|za<Z<zb]`）。境界の密度が0（`Pa=0`・`Pb=0`）の
    // 方向は微分も0で、`A`・`B`が`z`の2乗で溢れる遠い境界（`|z|≳1e154`）でも`0·inf`の
    // `NaN`にしないよう、式を評価しない
    let (w_a, za_w_a) = if pa == 0.0 || !pa.is_finite() {
        (0.0, 0.0)
    } else {
        let w_a = pa * (w_raw - a_dist * a_dist);
        (w_a, za * w_a)
    };
    let (w_b, zb_w_b) = if pb == 0.0 || !pb.is_finite() {
        (0.0, 0.0)
    } else {
        let w_b = pb * (b_dist * b_dist - w_raw);
        (w_b, zb * w_b)
    };
    let dw_dmu = -(w_a + w_b) / sigma;
    let s_beta: Vec<f64> = x_point.iter().map(|&x_m| dw_dmu * x_m).collect();
    let s_sigma = -(za_w_a + zb_w_b) / sigma;
    (w, s_beta, s_sigma)
}

/// `predict`が返す予測量`target`の値を、線形予測子`mu=x'β`・`σ`・打ち切り境界から計算する
/// （McDonald-Moffitt 1980）。左のみ・右のみ・両側打ち切りのいずれでも同じ関数で計算でき、
/// `mu=±inf`（`x'β`のオーバーフロー）では極限値になる。`target_w_and_s`はこの値の微分。
///
/// - `ExpectedObserved`（`E[y|x]`）: `expected_observed`
/// - `ProbUncensored`（`P(uncensored|x)=Φ(zb)-Φ(za)`）: `prob_uncensored`
/// - `ExpectedUncensored`（`E[y|lower<y<upper,x]=μ+σ(Pa-Pb)`）: `uncensored_mean`
pub(super) fn predicted_value(
    target: MarginalEffectsTarget,
    mu: f64,
    sigma: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    normal: &Normal,
) -> f64 {
    match target {
        MarginalEffectsTarget::ExpectedLatent => mu,
        MarginalEffectsTarget::ExpectedObserved => {
            expected_observed(mu, sigma, lower, upper, normal)
        }
        MarginalEffectsTarget::ProbUncensored => prob_uncensored(
            lower.map(|l| (l - mu) / sigma),
            upper.map(|u| (u - mu) / sigma),
        ),
        MarginalEffectsTarget::ExpectedUncensored => {
            uncensored_mean(mu, sigma, lower, upper, normal)
        }
    }
}

#[cfg(test)]
mod tests {

    use super::super::test_support::*;
    use super::*;

    use statrs::distribution::ContinuousCDF;
    use statrs::distribution::Normal;

    /// `(lower,upper)`の代表的な3構成（左のみ・右のみ・両側）。
    fn bounds_configs() -> [(Option<f64>, Option<f64>); 3] {
        [
            (Some(0.0), None),
            (None, Some(1.0)),
            (Some(-1.0), Some(1.5)),
        ]
    }

    /// 極端な入力（`z`が`1e8`、`w`が丸め誤差に支配される領域を含む）でも、`m`・`w`・`s`が
    /// 有限で、`w`は`[0,1]`に収まり`m`は非打ち切り領域`[lower,upper]`に収まる。
    #[test]
    fn expected_uncensored_stays_finite_and_bounded_for_extreme_inputs() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let sigma = 1.0;
        for (lower, upper) in bounds_configs() {
            for mu in [
                -1e8, -1e4, -100.0, -39.0, -8.0, 0.0, 0.5, 8.0, 39.0, 100.0, 1e4, 1e8,
            ] {
                let m = predicted_value(
                    MarginalEffectsTarget::ExpectedUncensored,
                    mu,
                    sigma,
                    lower,
                    upper,
                    &normal,
                );
                let (w, s_beta, s_sigma) = target_w_and_s(
                    MarginalEffectsTarget::ExpectedUncensored,
                    &[1.0],
                    &[mu],
                    sigma,
                    lower,
                    upper,
                    &normal,
                );
                let label = format!("lower={lower:?}, upper={upper:?}, mu={mu}");
                assert!(m.is_finite(), "{label}: m={m}");
                assert!(w.is_finite() && (0.0..=1.0).contains(&w), "{label}: w={w}");
                assert!(s_beta[0].is_finite(), "{label}: s_beta={}", s_beta[0]);
                assert!(s_sigma.is_finite(), "{label}: s_sigma={s_sigma}");
                // 非打ち切り領域への条件付き期待値は領域内（境界は丸め誤差分だけ許す）
                let eps = 1e-9 * (1.0 + m.abs());
                if let Some(l) = lower {
                    assert!(m >= l - eps, "{label}: m={m} < lower");
                }
                if let Some(u) = upper {
                    assert!(m <= u + eps, "{label}: m={m} > upper");
                }
            }
        }
    }

    /// 遠い裾では`E[y|uncensored]`は最寄りの境界に漸近する（`μ`が下限よりずっと下なら
    /// `m→lower`、上限よりずっと上なら`m→upper`）。素直な`φ/W`だと`W=0`で`NaN`になる領域。
    #[test]
    fn expected_uncensored_converges_to_nearest_bound_in_far_tail() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let m_left = predicted_value(
            MarginalEffectsTarget::ExpectedUncensored,
            -100.0,
            1.0,
            Some(0.0),
            None,
            &normal,
        );
        // 左のみ: m = μ+σλ(za), za=100 → λ=100.00999800099926 → m=0.00999800099926
        assert_relative_eq(m_left, 0.009_998_000_999_26, 1e-9, "left-only far tail");
        let m_right = predicted_value(
            MarginalEffectsTarget::ExpectedUncensored,
            100.0,
            1.0,
            None,
            Some(0.0),
            &normal,
        );
        assert_relative_eq(m_right, -0.009_998_000_999_26, 1e-9, "right-only far tail");
        let m_two_sided_above = predicted_value(
            MarginalEffectsTarget::ExpectedUncensored,
            1000.0,
            1.0,
            Some(-1.0),
            Some(2.0),
            &normal,
        );
        // 上限より遥か上（`zb=-998`）: m = μ - σ·λ(998) = 1000 - (998 + gap), gap = λ(998)-998 ≈ 1/(998+2/998)
        assert!(
            (m_two_sided_above - (2.0 - 1.0 / (998.0 + 2.0 / 998.0))).abs() < 1e-9,
            "m={m_two_sided_above}"
        );
    }

    /// `μ`が非打ち切り領域から`σ`の数千倍以上離れると、`E[y|uncensored]`は近い側の境界から
    /// `σ·(λ(z)-z)`だけ内側になる（`z`はその境界までの距離/`σ`。`λ(z)-z=1/z-2/z³+10/z⁵-…`。
    /// 両側の遠い側の境界の寄与は0）。反対側が無い（片側打ち切りで`μ`が領域内）なら`μ`。
    /// `μ+σ(Pa-Pb)`の形は誤差が`ε·|μ|`になり、両側の`za`と`zb`が同じ数に丸まる距離では`0/0`に
    /// なる。`z`が`f64`の範囲を超える`μ`（`±inf`を含む）では境界そのものになる。
    #[test]
    fn expected_uncensored_is_accurate_however_far_mu_is_from_the_bounds() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let distances = [
            1e5,
            1e8,
            1e12,
            1e14,
            1e15,
            1e16,
            1e17,
            1e20,
            1e155,
            1e300,
            f64::MAX,
            f64::INFINITY,
        ];
        let configs = [
            (Some(-1.0), Some(1.0)),
            (Some(0.0), None),
            (None, Some(0.0)),
        ];
        for (lower, upper) in configs {
            for sigma in [0.25, 1.0, 40.0] {
                for mu in distances.iter().flat_map(|&d| [-d, d]) {
                    let actual = predicted_value(
                        MarginalEffectsTarget::ExpectedUncensored,
                        mu,
                        sigma,
                        lower,
                        upper,
                        &normal,
                    );
                    let near = if mu < 0.0 { lower } else { upper };
                    let label = format!("lower={lower:?}, upper={upper:?}, sigma={sigma}, mu={mu}");
                    let Some(bound) = near else {
                        assert_eq!(actual, mu, "{label}");
                        continue;
                    };
                    let z = (bound - mu).abs() / sigma;
                    let offset = sigma * (1.0 / z - 2.0 / z.powi(3) + 10.0 / z.powi(5));
                    let expected = if mu < 0.0 {
                        bound + offset
                    } else {
                        bound - offset
                    };
                    let tol = 4.0 * f64::EPSILON * bound.abs() + 1e-14 * offset;
                    assert!(
                        (actual - expected).abs() <= tol,
                        "{label}: actual={actual:e}, expected={expected:e}"
                    );
                }
            }
        }
    }

    /// `E[y|x]`と`P(uncensored|x)`を、境界から`z·σ`だけ打ち切り側にある`μ`で、400桁の10進演算の
    /// 参照値と比べる。下限0の左打ち切りなら`E[y|x]=σ·G(z)`（`G(z)=E[max(Z-z,0)]`）・
    /// `P=Φ(-z)`、上限0の右打ち切りはその鏡像。尤度用のクランプ（`|z|<=8.13`）を通すと、
    /// この領域で`E[y|x]`が打ち切り範囲の外になり、`P`は`2.2e-16`より下がらない。
    #[test]
    fn expected_observed_and_prob_uncensored_match_references_beyond_one_bound() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        // (z, G(z), Φ(-z))
        let cases: [(f64, f64, f64); 9] = [
            (0.0, 0.398_942_280_401_432_7, 0.5),
            (0.5, 0.197_796_557_401_306_03, 0.308_537_538_725_986_9),
            (2.9, 0.000_541_673_848_662_143_7, 0.001_865_813_300_384_038),
            (
                3.0,
                0.000_382_154_317_047_723_6,
                0.001_349_898_031_630_094_6,
            ),
            (5.0, 5.346_165_533_832_815e-8, 2.866_515_718_791_939e-7),
            (
                9.0,
                1.224_779_180_843_489_7e-20,
                1.128_588_405_953_840_5e-19,
            ),
            (
                20.0,
                1.370_012_494_729_579_8e-90,
                2.753_624_118_606_233_7e-89,
            ),
            (30.0, 1.631_956_734_091_401e-199, 4.906_713_927_148_187e-198),
            (
                37.0,
                1.545_199_190_512_202_4e-301,
                5.725_571_222_524_577e-300,
            ),
        ];
        let sigma = 2.0;
        for (z, excess, tail) in cases {
            for (mu, lower, upper, sign) in [
                (-z * sigma, Some(0.0), None, 1.0),
                (z * sigma, None, Some(0.0), -1.0),
            ] {
                let value = |t| predicted_value(t, mu, sigma, lower, upper, &normal);
                let label = format!("lower={lower:?}, upper={upper:?}, z={z}");
                assert_relative_eq(
                    value(MarginalEffectsTarget::ExpectedObserved),
                    sign * sigma * excess,
                    1e-12,
                    &format!("E[y|x]: {label}"),
                );
                assert_relative_eq(
                    value(MarginalEffectsTarget::ProbUncensored),
                    tail,
                    1e-12,
                    &format!("P(uncensored): {label}"),
                );
            }
        }
    }

    /// 両側打ち切りで`μ`が区間の外にあるとき（境界基準の式で2つの`G`がどちらも0でない）、
    /// 400桁の10進演算の参照値と比べる。下限側は`[0, δσ]`の下の`μ=-zσ`で
    /// `E[y|x]=σ(G(z)-G(z+δ))`・`P=Φ(-z)-Φ(-z-δ)`、上限側はその鏡像。
    #[test]
    fn expected_observed_and_prob_uncensored_match_references_outside_two_bounds() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        // (z, δ, G(z)-G(z+δ), Φ(-z)-Φ(-z-δ))
        let cases: [(f64, f64, f64, f64); 4] = [
            (0.5, 0.5, 0.114_481_086_813_619_74, 0.149_882_284_794_529_84),
            (
                5.0,
                0.5,
                5.020_664_847_527_784_4e-8,
                2.676_620_094_133_062e-7,
            ),
            (
                9.0,
                1.0,
                1.224_704_435_240_943_8e-20,
                1.128_512_207_423_599_1e-19,
            ),
            (
                30.0,
                0.25,
                1.631_096_248_262_05e-199,
                4.904_105_286_862_446e-198,
            ),
        ];
        let sigma = 2.0;
        for (z, delta, excess, mass) in cases {
            let width = delta * sigma;
            for (mu, lower, upper, sign) in [
                (-z * sigma, 0.0, width, 1.0),
                (z * sigma, -width, 0.0, -1.0),
            ] {
                let value = |t| predicted_value(t, mu, sigma, Some(lower), Some(upper), &normal);
                let label = format!("lower={lower}, upper={upper}, z={z}");
                assert_relative_eq(
                    value(MarginalEffectsTarget::ExpectedObserved),
                    sign * sigma * excess,
                    1e-12,
                    &format!("E[y|x]: {label}"),
                );
                assert_relative_eq(
                    value(MarginalEffectsTarget::ProbUncensored),
                    mass,
                    1e-12,
                    &format!("P(uncensored): {label}"),
                );
            }
        }
    }

    /// `μ`が非打ち切り領域からどれほど離れても（`±inf`を含む）、`E[y|x]`は近い側の境界・
    /// `P(uncensored|x)`は0になる。反対側が無ければ`E[y|x]=μ`・`P=1`。非打ち切り区間が`σ`に
    /// 比べて極端に狭くても同じ。
    #[test]
    fn expected_observed_and_prob_uncensored_reach_their_limits_far_from_the_bounds() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let distances = [1e5, 1e8, 1e16, 1e155, 1e300, f64::MAX, f64::INFINITY];
        let configs = [
            (Some(-1.0), Some(1.0)),
            (Some(0.0), Some(1e-12)),
            (Some(0.0), None),
            (None, Some(0.0)),
        ];
        for (lower, upper) in configs {
            for sigma in [0.25, 1.0, 40.0] {
                for mu in distances.iter().flat_map(|&d| [-d, d]) {
                    let value = |t| predicted_value(t, mu, sigma, lower, upper, &normal);
                    let near = if mu < 0.0 { lower } else { upper };
                    let (observed, prob) = near.map_or((mu, 1.0), |bound| (bound, 0.0));
                    let label = format!("lower={lower:?}, upper={upper:?}, sigma={sigma}, mu={mu}");
                    assert_eq!(
                        value(MarginalEffectsTarget::ExpectedObserved),
                        observed,
                        "E[y|x]: {label}"
                    );
                    assert_eq!(
                        value(MarginalEffectsTarget::ProbUncensored),
                        prob,
                        "P(uncensored): {label}"
                    );
                }
            }
        }
    }

    /// データから遠く効かない境界を有限値で指定しても、`ExpectedObserved`と`ProbUncensored`は
    /// その境界が無い場合と同じ値になる（予測値と、限界効果の`w`・`s`）。0であるべき確率・密度が0でない値に丸められると、
    /// 境界の値・`z`・`z²`が掛かって大きな誤差になる。
    #[test]
    fn a_bound_far_from_mu_changes_nothing() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let targets = [
            MarginalEffectsTarget::ExpectedObserved,
            MarginalEffectsTarget::ProbUncensored,
        ];
        for target in targets {
            for far in [1e6, 1e18, 1e200] {
                for mu in [-3.0, 0.0, 3.0] {
                    for (with_far, without) in [
                        ((Some(-far), Some(1.0)), (None, Some(1.0))),
                        ((Some(-1.0), Some(far)), (Some(-1.0), None)),
                    ] {
                        let value = |(lower, upper)| {
                            predicted_value(target, mu, 1.0, lower, upper, &normal)
                        };
                        let derivatives = |(lower, upper)| {
                            target_w_and_s(target, &[1.0], &[mu], 1.0, lower, upper, &normal)
                        };
                        let label = format!("{target:?}, far={far}, mu={mu}, {with_far:?}");
                        assert_eq!(value(with_far), value(without), "{label}");
                        assert_eq!(derivatives(with_far), derivatives(without), "{label}");
                    }
                }
            }
        }
    }

    /// 全領域（左のみ・右のみ・両側、`za=0`・`zb=0`の領域境界を含む）で、
    /// `predicted_value`が独立の閉形式`expected_uncensored_closed_form`と一致する。
    #[test]
    fn predicted_value_expected_uncensored_matches_independent_closed_form() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        for (lower, upper) in bounds_configs() {
            for sigma in [0.8, 1.0, 3.0] {
                for mu in [-3.5, -1.5, -1.0, 0.0, 0.3, 1.0, 1.5, 2.5, 4.5] {
                    let actual = predicted_value(
                        MarginalEffectsTarget::ExpectedUncensored,
                        mu,
                        sigma,
                        lower,
                        upper,
                        &normal,
                    );
                    let expected = expected_uncensored_closed_form(mu, sigma, lower, upper);
                    assert!(
                        (actual - expected).abs() < 1e-9 * (1.0 + expected.abs()),
                        "lower={lower:?}, upper={upper:?}, sigma={sigma}, mu={mu}: \
                         actual={actual}, expected={expected}"
                    );
                }
            }
        }
    }

    /// 分解恒等式 `E[y|x]=lower·P(下限)+upper·P(上限)+P(uncensored|x)·E[y|uncensored,x]`
    /// （下限0のみの左打ち切りなら`E[y|x]=P(y>0|x)·E[y|y>0,x]`）。既存の
    /// `ExpectedObserved`・`ProbUncensored`と新`ExpectedUncensored`が互いに整合することの確認。
    #[test]
    fn expected_observed_equals_censoring_mass_plus_prob_uncensored_times_expected_uncensored() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        for (lower, upper) in bounds_configs() {
            for sigma in [0.8, 1.0, 3.0] {
                for mu in [-3.5, -1.0, 0.0, 0.7, 1.5, 2.5, 4.5] {
                    let predict =
                        |target| predicted_value(target, mu, sigma, lower, upper, &normal);
                    let p_lower = lower.map_or(0.0, |l| normal.cdf((l - mu) / sigma));
                    let p_upper = upper.map_or(0.0, |u| 1.0 - normal.cdf((u - mu) / sigma));
                    let decomposed = lower.unwrap_or(0.0) * p_lower
                        + upper.unwrap_or(0.0) * p_upper
                        + predict(MarginalEffectsTarget::ProbUncensored)
                            * predict(MarginalEffectsTarget::ExpectedUncensored);
                    let observed = predict(MarginalEffectsTarget::ExpectedObserved);
                    assert!(
                        (observed - decomposed).abs() < 1e-9 * (1.0 + observed.abs()),
                        "lower={lower:?}, upper={upper:?}, sigma={sigma}, mu={mu}: \
                         observed={observed}, decomposed={decomposed}"
                    );
                }
            }
        }
    }

    /// `w=∂m/∂μ`・`s_beta=∂w/∂μ·x`・`s_sigma=∂w/∂σ`を、独立の閉形式`m`の中心差分
    /// （`w`は`m`の`μ`微分、`s`は`w`の微分なので`m`の2階・3階の差分）と突き合わせる。
    /// 3構成 × `μ`・`σ`の格子で、領域の切り替え（`za>=0`・`zb<=0`・中央）をまたぐ。
    /// `w`の比較に使うオラクル`expected_uncensored_closed_form`は`statrs`の`cdf`（絶対誤差
    /// 約`1.4e-11`）を使うため、中心差分（`h=1e-4`）経由で約`1e-7`・`h`で割る分`1e-9`級の誤差を
    /// 含む（実測の最大差`1.1e-9`）。許容`1e-8`はその約10倍。`s`の比較は本番の`w`の差分なので
    /// 中心差分の打ち切り誤差`h²·|w'''|/6`だけ（実測の最大`1.4e-8`）で、許容は`1e-7`。
    #[test]
    fn target_w_and_s_expected_uncensored_matches_finite_differences_of_closed_form_mean() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let w_of = |mu: f64, sigma: f64, lower, upper| {
            target_w_and_s(
                MarginalEffectsTarget::ExpectedUncensored,
                &[1.0],
                &[mu],
                sigma,
                lower,
                upper,
                &normal,
            )
            .0
        };
        for (lower, upper) in bounds_configs() {
            for sigma in [0.7, 1.0, 2.5] {
                for mu in [-3.0, -1.0, -0.4, 0.0, 0.4, 1.0, 1.5, 2.0, 4.0] {
                    let h = 1e-4;
                    let m = |mu: f64, sigma: f64| {
                        expected_uncensored_closed_form(mu, sigma, lower, upper)
                    };
                    let label = format!("lower={lower:?}, upper={upper:?}, sigma={sigma}, mu={mu}");

                    let (w, s_beta, s_sigma) = target_w_and_s(
                        MarginalEffectsTarget::ExpectedUncensored,
                        &[1.0],
                        &[mu],
                        sigma,
                        lower,
                        upper,
                        &normal,
                    );
                    let w_fd = (m(mu + h, sigma) - m(mu - h, sigma)) / (2.0 * h);
                    assert!((w - w_fd).abs() < 1e-8, "{label}: w={w}, fd={w_fd}");
                    assert!((0.0..=1.0).contains(&w), "{label}: w={w}");

                    let dw_dmu_fd = (w_of(mu + h, sigma, lower, upper)
                        - w_of(mu - h, sigma, lower, upper))
                        / (2.0 * h);
                    assert!(
                        (s_beta[0] - dw_dmu_fd).abs() < 1e-7,
                        "{label}: s_beta={}, fd={dw_dmu_fd}",
                        s_beta[0]
                    );
                    let dw_dsigma_fd = (w_of(mu, sigma + h, lower, upper)
                        - w_of(mu, sigma - h, lower, upper))
                        / (2.0 * h);
                    assert!(
                        (s_sigma - dw_dsigma_fd).abs() < 1e-7,
                        "{label}: s_sigma={s_sigma}, fd={dw_dsigma_fd}"
                    );
                }
            }
        }
    }

    /// 非打ち切り区間の幅`(upper-lower)/σ`が`MIN_UNCENSORED_WIDTH_RATIO`未満のときだけ
    /// `UncensoredIntervalTooNarrow`を返す。境界ちょうど（`=1e-2`）は通し、片側打ち切り
    /// （`lower`か`upper`が`None`）は`σ`がどれほど大きくても通す。
    #[test]
    fn ensure_uncensored_interval_resolvable_rejects_only_narrow_two_sided_intervals() {
        // 幅/σ = 1/100 = 0.01（境界ちょうど）は通す
        assert!(ensure_uncensored_interval_resolvable(Some(0.0), Some(1.0), 100.0).is_ok());
        // 幅/σ = 1/100.5 < 0.01 は拒否し、境界とσを持つ
        match ensure_uncensored_interval_resolvable(Some(0.0), Some(1.0), 100.5) {
            Err(MleError::UncensoredIntervalTooNarrow {
                lower,
                upper,
                sigma,
            }) => {
                assert_eq!((lower, upper, sigma), (0.0, 1.0, 100.5));
            }
            other => panic!("expected UncensoredIntervalTooNarrow, got {other:?}"),
        }
        // 片側打ち切りは区間が無限大なので`σ`が巨大でも通す
        assert!(ensure_uncensored_interval_resolvable(Some(0.0), None, 1e12).is_ok());
        assert!(ensure_uncensored_interval_resolvable(None, Some(0.0), 1e12).is_ok());
        // 広い区間は通す
        assert!(ensure_uncensored_interval_resolvable(Some(-5.0), Some(5.0), 1.0).is_ok());
    }

    /// `fit()`を通さず`predicted_value`・`target_w_and_s`を直接検証するproperty-basedテスト。
    mod proptests {
        use super::*;

        use crate::shared::test_timeout::proptest_config;
        use proptest::prelude::*;

        // ── ExpectedUncensored（`E[y|lower<y<upper,x]`）の不変条件 ──────────
        // 以降は`fit()`を介さず`predicted_value`・`target_w_and_s`を直接検証する。
        // 乱数の`(μ, σ, lower, upper)`は、非打ち切り区間の幅/σが
        // `MIN_UNCENSORED_WIDTH_RATIO`以上になる範囲に限る（それ未満は`TobitEstimator`が
        // `UncensoredIntervalTooNarrow`で拒否する）。`μ`は`±60`まで振って`z`が数十に
        // なる裾（連分数・鏡像変換の分岐）も踏む。

        /// `(mu, sigma, lower, upper)`。`lower`/`upper`は片側・両側のいずれかで、
        /// 両側のときは幅が`σ`の`1/100`以上。
        type UncensoredCase = (f64, f64, Option<f64>, Option<f64>);

        fn uncensored_case_strategy() -> impl Strategy<Value = UncensoredCase> {
            (
                -60.0f64..60.0,
                0.2f64..5.0,
                -3.0f64..3.0,
                0.0f64..8.0,
                0u8..3,
            )
                .prop_map(|(mu, sigma, lower, width, kind)| {
                    // 幅の下限: `δ=width/σ>=0.01`を満たすよう`σ/100`以上にする
                    let width = width + sigma / 100.0;
                    let (lo, up) = match kind {
                        0 => (Some(lower), None),
                        1 => (None, Some(lower)),
                        _ => (Some(lower), Some(lower + width)),
                    };
                    (mu, sigma, lo, up)
                })
        }

        proptest! {
            #![proptest_config(proptest_config(512))]

            /// 分解恒等式: `E[y|x] = lower·P(下限) + upper·P(上限) + P(uncensored|x)·E[y|uncensored,x]`
            /// （下限0のみの左打ち切りなら`E[y|x]=P(y>0|x)·E[y|y>0,x]`）。`ExpectedObserved`・
            /// `ProbUncensored`・`ExpectedUncensored`（それぞれ別の実装）が、乱数の`(μ,σ,境界)`
            /// 全域で整合する。`P(下限)`・`P(上限)`は`statrs`の`cdf`（絶対誤差`1e-11`級）で作る。裾（`z`が数十）では
            /// `P(uncensored)≈0`なので右辺は`lower`/`upper`の項が支配する。
            #[test]
            fn decomposition_identity_holds_for_random_inputs(
                (mu, sigma, lower, upper) in uncensored_case_strategy(),
            ) {
                let normal = Normal::standard();
                let value = |t| predicted_value(t, mu, sigma, lower, upper, &normal);
                let p_lower = lower.map_or(0.0, |l| normal.cdf((l - mu) / sigma));
                let p_upper = upper.map_or(0.0, |u| 1.0 - normal.cdf((u - mu) / sigma));
                let decomposed = lower.unwrap_or(0.0) * p_lower
                    + upper.unwrap_or(0.0) * p_upper
                    + value(MarginalEffectsTarget::ProbUncensored)
                        * value(MarginalEffectsTarget::ExpectedUncensored);
                let observed = value(MarginalEffectsTarget::ExpectedObserved);
                prop_assert!(
                    (observed - decomposed).abs() <= 1e-8 * (1.0 + observed.abs()),
                    "observed={observed}, decomposed={decomposed}"
                );
            }

            /// 値域: `E[y|x]`は`[lower, upper]`に収まり（丸め誤差分だけ許す）、
            /// `P(uncensored|x)`は`[0,1]`。裾（`z`が数十）でも破れない。
            #[test]
            fn expected_observed_and_prob_uncensored_stay_in_their_ranges(
                (mu, sigma, lower, upper) in uncensored_case_strategy(),
            ) {
                let normal = Normal::standard();
                let value = |t| predicted_value(t, mu, sigma, lower, upper, &normal);
                let observed = value(MarginalEffectsTarget::ExpectedObserved);
                let prob = value(MarginalEffectsTarget::ProbUncensored);
                prop_assert!((0.0..=1.0).contains(&prob), "prob={prob}");
                let eps = 1e-12 * (1.0 + observed.abs());
                if let Some(l) = lower {
                    prop_assert!(observed >= l - eps, "observed={observed} < lower={l}");
                }
                if let Some(u) = upper {
                    prop_assert!(observed <= u + eps, "observed={observed} > upper={u}");
                }
            }

            /// 値域: `E[y|lower<y<upper,x]`は非打ち切り領域`[lower, upper]`に収まり
            /// （境界は丸め誤差分だけ許す）、重み`w`（切断分散/σ²）は`[0,1]`、`s_beta`・
            /// `s_sigma`は有限。裾（`z`が数十）でも破綻しない。
            #[test]
            fn expected_uncensored_stays_within_bounds_and_w_in_unit_interval(
                (mu, sigma, lower, upper) in uncensored_case_strategy(),
            ) {
                let normal = Normal::standard();
                let m = predicted_value(
                    MarginalEffectsTarget::ExpectedUncensored, mu, sigma, lower, upper, &normal,
                );
                let (w, s_beta, s_sigma) = target_w_and_s(
                    MarginalEffectsTarget::ExpectedUncensored,
                    &[1.0], &[mu], sigma, lower, upper, &normal,
                );
                prop_assert!(m.is_finite() && w.is_finite() && s_beta[0].is_finite() && s_sigma.is_finite());
                prop_assert!((0.0..=1.0).contains(&w), "w={w}");
                let eps = 1e-9 * (1.0 + m.abs());
                if let Some(l) = lower {
                    prop_assert!(m >= l - eps, "m={m} < lower={l}");
                }
                if let Some(u) = upper {
                    prop_assert!(m <= u + eps, "m={m} > upper={u}");
                }
            }

            /// 鏡像対称性: `(μ, lower, upper)→(-μ, -upper, -lower)`で、平均`m`は符号反転、
            /// 重み`w`は不変、`∂w/∂μ`は符号反転、`∂w/∂σ`は不変。左のみ↔右のみに入れ替わり、
            /// 両側の上側の裾（`za>=0`）↔下側の裾（`zb<=0`）が別の分岐（符号反転した
            /// `upper_tail_pdf_ratios`）を通るため、片方の分岐の符号・入れ替え（`Pa↔Pb`・`A↔B`）の
            /// バグを検出できる。
            #[test]
            fn mirror_symmetry_negates_mean_and_derivative_and_keeps_weight(
                (mu, sigma, lower, upper) in uncensored_case_strategy(),
            ) {
                let normal = Normal::standard();
                let (mirror_lower, mirror_upper) = (upper.map(|u| -u), lower.map(|l| -l));
                let m = predicted_value(
                    MarginalEffectsTarget::ExpectedUncensored, mu, sigma, lower, upper, &normal,
                );
                let m_mirror = predicted_value(
                    MarginalEffectsTarget::ExpectedUncensored, -mu, sigma, mirror_lower, mirror_upper, &normal,
                );
                let (w, s_beta, s_sigma) = target_w_and_s(
                    MarginalEffectsTarget::ExpectedUncensored, &[1.0], &[mu], sigma, lower, upper, &normal,
                );
                let (w_mirror, s_beta_mirror, s_sigma_mirror) = target_w_and_s(
                    MarginalEffectsTarget::ExpectedUncensored, &[1.0], &[-mu], sigma, mirror_lower, mirror_upper, &normal,
                );
                // `z`が数十の裾では`ε·z`〜`ε·z²`の丸め誤差があるので`z`に応じて許容を広げる
                let z_max = [lower, upper]
                    .iter()
                    .flatten()
                    .map(|b| ((b - mu) / sigma).abs())
                    .fold(0.0f64, f64::max);
                let tol = 1e-9 * (1.0 + z_max * z_max);
                prop_assert!((m + m_mirror).abs() <= 1e-9 * (1.0 + m.abs() + mu.abs()), "m={m}, mirror={m_mirror}");
                prop_assert!((w - w_mirror).abs() <= tol, "w={w}, mirror={w_mirror}");
                prop_assert!((s_beta[0] + s_beta_mirror[0]).abs() <= tol, "s_beta={}, mirror={}", s_beta[0], s_beta_mirror[0]);
                prop_assert!((s_sigma - s_sigma_mirror).abs() <= tol, "s_sigma={s_sigma}, mirror={s_sigma_mirror}");
            }

            /// 極端な距離（`|μ|`が`1e3`〜`1e300`で、境界の`z`が`1e2`〜`1e300`超）でも、`m`は最寄りの
            /// 境界に収まり、`w`は`[0,1]`、`s_beta`・`s_sigma`は有限。`μ`が打ち切られる側にあれば`w`・微分は0に近い。
            /// 鏡像対称性（`m`は符号反転、`w`・`s_sigma`は不変、`s_beta`は符号反転）も同じ領域で
            /// 成り立つ（`tail_moments`の`second`・`variance`が0に潰れる領域を含む）。
            #[test]
            fn extreme_distances_stay_finite_bounded_and_mirror_symmetric(
                exponent in 3.0f64..300.0,
                below in proptest::bool::ANY,
                (_, sigma, lower, upper) in uncensored_case_strategy(),
            ) {
                let normal = Normal::standard();
                let mu = if below { -1.0 } else { 1.0 } * 10f64.powf(exponent);
                let (mirror_lower, mirror_upper) = (upper.map(|u| -u), lower.map(|l| -l));
                let target = MarginalEffectsTarget::ExpectedUncensored;
                let m = predicted_value(target, mu, sigma, lower, upper, &normal);
                let (w, s_beta, s_sigma) =
                    target_w_and_s(target, &[1.0], &[mu], sigma, lower, upper, &normal);
                let m_mirror =
                    predicted_value(target, -mu, sigma, mirror_lower, mirror_upper, &normal);
                let (w_mirror, s_beta_mirror, s_sigma_mirror) =
                    target_w_and_s(target, &[1.0], &[-mu], sigma, mirror_lower, mirror_upper, &normal);
                prop_assert!(m.is_finite() && w.is_finite() && s_beta[0].is_finite() && s_sigma.is_finite());
                prop_assert!((0.0..=1.0).contains(&w), "w={w}");
                // `|μ|>=1e3`で境界は`|b|<=11`・`σ<=5`なので`|z|>100`。`μ`が境界の外側（打ち切られる側）
                // にあれば`w≈1/z²<1e-4`で微分も0に近く、境界が無い側にあれば区間は実数全体で`w=1`
                let censored_side = if below { lower.is_some() } else { upper.is_some() };
                if censored_side {
                    prop_assert!(w < 1e-3, "w={w}");
                    prop_assert!(s_beta[0].abs() < 1e-3 && s_sigma.abs() < 1e-3, "s_beta={}, s_sigma={s_sigma}", s_beta[0]);
                } else {
                    prop_assert!((w - 1.0).abs() < 1e-9, "w={w}");
                    prop_assert!(s_beta[0] == 0.0 && s_sigma == 0.0, "s_beta={}, s_sigma={s_sigma}", s_beta[0]);
                }
                let eps = 1e-9 * (1.0 + m.abs());
                if let Some(l) = lower {
                    prop_assert!(m >= l - eps, "m={m} < lower={l}");
                }
                if let Some(u) = upper {
                    prop_assert!(m <= u + eps, "m={m} > upper={u}");
                }
                prop_assert!((m + m_mirror).abs() <= 1e-9 * (1.0 + m.abs()), "m={m}, mirror={m_mirror}");
                prop_assert!((w - w_mirror).abs() <= 1e-12, "w={w}, mirror={w_mirror}");
                prop_assert!((s_beta[0] + s_beta_mirror[0]).abs() <= 1e-12, "s_beta mirror");
                prop_assert!((s_sigma - s_sigma_mirror).abs() <= 1e-12, "s_sigma mirror");
            }

            /// 片側打ち切りに、データから遠く効かない反対側の境界（`1e4`〜`1e300`先）を足しても、
            /// `m`・`w`・`s_beta`・`s_sigma`は変わらない（`za·A`が`z²`で溢れる`|z|>1e154`でも
            /// `NaN`にならず、境界なしと一致する）。左のみ・右のみの両方向を見る。
            #[test]
            fn a_far_non_binding_bound_changes_nothing(
                (mu, sigma, bound, _, kind) in (-60.0f64..60.0, 0.2f64..5.0, -3.0f64..3.0, 0.0f64..1.0, 0u8..2),
                exponent in 4.0f64..300.0,
            ) {
                let normal = Normal::standard();
                let far = 10f64.powf(exponent);
                let (lo, up, lo_far, up_far) = if kind == 0 {
                    (Some(bound), None, Some(bound), Some(bound + far))
                } else {
                    (None, Some(bound), Some(bound - far), Some(bound))
                };
                let target = MarginalEffectsTarget::ExpectedUncensored;
                let m = predicted_value(target, mu, sigma, lo, up, &normal);
                let m_far = predicted_value(target, mu, sigma, lo_far, up_far, &normal);
                let (w, s_beta, s_sigma) = target_w_and_s(target, &[1.0], &[mu], sigma, lo, up, &normal);
                let (w_far, s_beta_far, s_sigma_far) =
                    target_w_and_s(target, &[1.0], &[mu], sigma, lo_far, up_far, &normal);
                let z = ((bound - mu) / sigma).abs();
                let tol = 1e-9 * (1.0 + z * z);
                prop_assert!(w_far.is_finite() && s_beta_far[0].is_finite() && s_sigma_far.is_finite());
                prop_assert!((m - m_far).abs() <= 1e-9 * (1.0 + m.abs()), "m={m}, far={m_far}");
                prop_assert!((w - w_far).abs() <= tol, "w={w}, far={w_far}");
                prop_assert!((s_beta[0] - s_beta_far[0]).abs() <= tol, "s_beta={}, far={}", s_beta[0], s_beta_far[0]);
                prop_assert!((s_sigma - s_sigma_far).abs() <= tol, "s_sigma={s_sigma}, far={s_sigma_far}");
            }
        }
    }
}
