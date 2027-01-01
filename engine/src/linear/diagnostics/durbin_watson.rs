//! Durbin-Watson検定（1次の系列相関の検定）。統計量は時間順に並べた残差の差分から求め、
//! p値は正規誤差の下での統計量の分布（厳密）か、そのモーメントによる正規近似で求める。

use faer::Mat;

use super::aux_regression::{
    InterceptColumn, aux_fit_error, check_intercept_length, max_abs, scale_columns_by_norm,
};
use crate::linear::common::{DiagnosticTest, LeastSquaresError};
use crate::shared::covariance::time_ordering;
use crate::shared::error::CommonError;
use crate::shared::linear_algebra::checked_col_piv_qr;
use crate::shared::normal::{normal_cdf, normal_sf};

/// p値の求め方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurbinWatsonMethod {
    /// 正規誤差・`X`を所与とした統計量の厳密な分布（`MAM`の固有値による二次形式の比。`O(n³)`）。
    Exact,
    /// 統計量の平均・分散（`O(n k²)`）による正規近似。
    Normal,
}

/// 対立仮説。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurbinWatsonAlternative {
    /// 正の系列相関（統計量が小さいほど有意）。
    Greater,
    /// 負の系列相関（統計量が大きいほど有意）。
    Less,
    TwoSided,
}

/// Durbin-Watson検定の結果。
#[derive(Debug, Clone, PartialEq)]
pub struct DurbinWatsonTest {
    pub statistic: f64,
    pub p_value: f64,
    pub nobs: usize,
}

/// 統計量`d = Σ(û_t - û_{t-1})² / Σû_t²`（残差を時間順に並べる）とそのp値。
///
/// `A`を1階差分の二次形式の行列（対角は両端1・内側2、隣接は`-1`）、`M = I - X(X'X)⁻¹X'`とすると
/// `d = û'Aû / û'û`、`û = Mε`。正規誤差の下で`d`は`Σλ_i z_i² / Σ z_i²`（`z_i`は独立な標準正規、
/// `λ_i`は`MAM`の大きい方から`n - k`個の固有値）と同じ分布になる。
///
/// - `Exact`: `P(d < c) = P(Σ(λ_i - c) z_i² < 0)`をImhofの反転式の数値積分で求める。`MAM`は
///   `n × n`の稠密行列で固有分解は`O(n³)`・メモリ`O(n²)`。R `lmtest::dwtest`と違い、0に近い固有値も
///   捨てない（`n - k`個はすべて分布の一部）。
/// - `Normal`: `E[d] = P/(n-k)`、`Var[d] = 2(Q - P·E[d]) / ((n-k)(n-k+2))`（`P = tr(MA)`、
///   `Q = tr((MA)²)`）の正規分布（R `dwtest(exact = FALSE)`と同じ）。
///
/// p値は`Greater`が`P(d ≤ d_obs)`、`Less`が`1 - P(d ≤ d_obs)`、`TwoSided`が`2·min(両者)`。
/// 行は`time_order`の昇順に並べ替えて、`x_columns`と`residuals`の両方に適用する。
///
/// # Errors
/// - いずれかの列・`time_order`の長さが`residuals`と一致しない: `CommonError::DimensionMismatch`
/// - 残差が全て0・非有限、`n <= k`、または分布のモーメントが定義できない: `DiagnosticStatisticUndefined`
/// - 設計行列が特異: 補助回帰の診断系バリアント
pub fn durbin_watson_test(
    x_columns: &[Vec<f64>],
    intercept: InterceptColumn<'_>,
    residuals: &[f64],
    time_order: &[f64],
    alternative: DurbinWatsonAlternative,
    method: DurbinWatsonMethod,
) -> Result<DurbinWatsonTest, LeastSquaresError> {
    let undefined = || LeastSquaresError::DiagnosticStatisticUndefined {
        test: DiagnosticTest::DurbinWatson,
    };
    let n = residuals.len();
    for column in x_columns.iter().map(Vec::len).chain([time_order.len()]) {
        if column != n {
            return Err(CommonError::DimensionMismatch {
                y_rows: n,
                x_rows: column,
            }
            .into());
        }
    }
    check_intercept_length(intercept, n)?;
    let k = x_columns.len() + usize::from(intercept.is_present());
    if n <= k || n < 2 || residuals.iter().any(|u| !u.is_finite()) {
        return Err(undefined());
    }

    let order = time_ordering(time_order, n);
    // 最大絶対値で割る（二乗和の桁あふれ・アンダーフローを避ける。`d`は尺度に依らない）。
    let scale = max_abs(residuals);
    if !(scale.is_finite() && scale > 0.0) {
        return Err(undefined());
    }
    let sorted: Vec<f64> = order.iter().map(|&i| residuals[i] / scale).collect();
    let ssr: f64 = sorted.iter().map(|u| u * u).sum();
    let ssd: f64 = sorted.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    let statistic = ssd / ssr;
    if !(statistic.is_finite() && ssr > 0.0) {
        return Err(undefined());
    }

    // 時間順に並べた設計行列（定数を先頭に）の正規直交基底`Q`。
    let mut design = Mat::from_fn(n, k, |t, j| {
        if intercept.is_present() && j == 0 {
            intercept.value(order[t])
        } else {
            x_columns[j - usize::from(intercept.is_present())][order[t]]
        }
    });
    scale_columns_by_norm(&mut design, DiagnosticTest::DurbinWatson)?;
    crate::shared::parallelism::ensure_serial();
    let qr = checked_col_piv_qr(&design).map_err(|err| {
        let mut names: Vec<String> = Vec::with_capacity(k);
        if intercept.is_present() {
            names.push("const".to_string());
        }
        names.extend((0..x_columns.len()).map(|j| format!("x[{j}]")));
        aux_fit_error(
            DiagnosticTest::DurbinWatson,
            LeastSquaresError::from_rank_deficient(err, &design, &names),
        )
    })?;
    let q = qr.compute_thin_Q();
    let aq = apply_difference_form(&q);

    let (p_lower, p_upper) = match method {
        DurbinWatsonMethod::Exact => {
            let eigenvalues = residual_maker_eigenvalues(&q, &aq, n - k)?;
            exact_tails(statistic, &eigenvalues)
        }
        DurbinWatsonMethod::Normal => {
            let (mean, variance) = normal_moments(&q, &aq, n, k).ok_or_else(undefined)?;
            let z = (statistic - mean) / variance.sqrt();
            return finish(statistic, normal_cdf(z), normal_sf(z), n, alternative);
        }
    };
    finish(statistic, p_lower, p_upper, n, alternative)
}

/// 対立仮説に応じてp値を選ぶ。`lower = P(d ≤ d_obs)`、`upper`はその余事象。
fn finish(
    statistic: f64,
    lower: f64,
    upper: f64,
    nobs: usize,
    alternative: DurbinWatsonAlternative,
) -> Result<DurbinWatsonTest, LeastSquaresError> {
    let p_value = match alternative {
        DurbinWatsonAlternative::Greater => lower,
        DurbinWatsonAlternative::Less => upper,
        DurbinWatsonAlternative::TwoSided => 2.0 * lower.min(upper),
    }
    .clamp(0.0, 1.0);
    if !p_value.is_finite() {
        return Err(LeastSquaresError::DiagnosticStatisticUndefined {
            test: DiagnosticTest::DurbinWatson,
        });
    }
    Ok(DurbinWatsonTest {
        statistic,
        p_value,
        nobs,
    })
}

/// `A·v`（`A`は1階差分の二次形式の行列）を`q`の各列に適用する。
fn apply_difference_form(q: &Mat<f64>) -> Mat<f64> {
    let (n, k) = (q.nrows(), q.ncols());
    Mat::from_fn(n, k, |t, c| {
        let here = *q.get(t, c);
        let mut value = if t == 0 || t + 1 == n {
            here
        } else {
            2.0 * here
        };
        if t > 0 {
            value -= *q.get(t - 1, c);
        }
        if t + 1 < n {
            value -= *q.get(t + 1, c);
        }
        value
    })
}

/// `MAM`（`M = I - QQ'`）の、大きい方から`m`個の固有値。`MAM`は半正定値で、残りの`k`個は0。
///
/// `n × n`の行列は確保を試してから1つだけ作る（`Q`と`n × k`の量の積で各要素を直接埋め、
/// `n × n`の中間行列を持たない）。固有分解が内部で確保する作業領域も、確保できるか先に試す。
///
/// # Errors
/// 確保できない（要素数がオーバーフローする場合を含む）: `DurbinWatsonMatrixTooLarge`、
/// 固有分解が収束しない・非有限の固有値: `DiagnosticStatisticUndefined`
fn residual_maker_eigenvalues(
    q: &Mat<f64>,
    aq: &Mat<f64>,
    m: usize,
) -> Result<Vec<f64>, LeastSquaresError> {
    let (n, k) = (q.nrows(), q.ncols());
    let too_large = || LeastSquaresError::DurbinWatsonMatrixTooLarge { n_obs: n };
    let undefined = || LeastSquaresError::DiagnosticStatisticUndefined {
        test: DiagnosticTest::DurbinWatson,
    };
    let cells = n.checked_mul(n).ok_or_else(too_large)?;
    let mut mam = Mat::<f64>::new();
    mam.try_reserve(n, n).map_err(|_| too_large())?;
    // 固有分解の作業領域（同サイズの複製が数個）が確保できるかを先に試す（すぐ解放する）。
    Vec::<f64>::new()
        .try_reserve_exact(cells.checked_mul(3).ok_or_else(too_large)?)
        .map_err(|_| too_large())?;

    // `MAM = A - Q(AQ)' - (AQ - Q G)Q'`、`G = Q'AQ`。`B = AQ - Q G`は`n × k`。
    let g = q.transpose() * aq;
    let b = aq - q * &g;
    mam.resize_with(n, n, |i, j| {
        let a = if i == j {
            if i == 0 || i + 1 == n { 1.0 } else { 2.0 }
        } else if i.abs_diff(j) == 1 {
            -1.0
        } else {
            0.0
        };
        let correction: f64 = (0..k)
            .map(|c| *q.get(i, c) * *aq.get(j, c) + *b.get(i, c) * *q.get(j, c))
            .sum();
        a - correction
    });
    let all = mam
        .self_adjoint_eigenvalues(faer::Side::Lower)
        .map_err(|_| undefined())?;
    if all.iter().any(|v| !v.is_finite()) {
        return Err(undefined());
    }
    // 昇順なので末尾`m`個。丸めで負になった分は0に丸める。
    Ok(all[n - m..].iter().map(|v| v.max(0.0)).collect())
}

/// `d`の平均・分散（`P = tr(MA)`、`Q = tr((MA)²)`から）。
fn normal_moments(q: &Mat<f64>, aq: &Mat<f64>, n: usize, k: usize) -> Option<(f64, f64)> {
    let g = q.transpose() * aq;
    let trace_g: f64 = (0..k).map(|i| *g.get(i, i)).sum();
    let trace_g2: f64 = (0..k)
        .map(|i| (0..k).map(|j| *g.get(i, j) * *g.get(j, i)).sum::<f64>())
        .sum();
    // `tr(Q'A²Q) = ||AQ||²_F`。
    let norm_aq: f64 = (0..k)
        .map(|c| (0..n).map(|t| aq.get(t, c).powi(2)).sum::<f64>())
        .sum();
    let nf = n as f64;
    let p = 2.0 * (nf - 1.0) - trace_g;
    let qq = 2.0 * (3.0 * nf - 4.0) - 2.0 * norm_aq + trace_g2;
    let df = nf - k as f64;
    let mean = p / df;
    let variance = 2.0 / (df * (df + 2.0)) * (qq - p * mean);
    (mean.is_finite() && variance.is_finite() && variance > 0.0).then_some((mean, variance))
}

/// 下側確率`P(d ≤ c) = P(Σ(λ_i - c) z_i² < 0)`と上側確率`P(d > c)`を、Imhofの反転式の積分`I`から
/// それぞれ`1/2 - I/π`・`1/2 + I/π`として求める（`1 - 下側`を作らない）:
/// `I = ∫₀^∞ sin θ(u) / (u ρ(u)) du`、`θ = ½ Σ atan(w_i u)`、`ρ = Π (1 + w_i² u²)^{1/4}`、
/// `w_i = λ_i - c`。
///
/// 裾の確率が約`1e-15`より小さいと`1/2`との差の桁落ちで分解能を失い、0（または丸め誤差の値）になる。
fn exact_tails(c: f64, eigenvalues: &[f64]) -> (f64, f64) {
    let weights: Vec<f64> = eigenvalues.iter().map(|l| l - c).collect();
    if weights.iter().all(|&w| w > 0.0) {
        return (0.0, 1.0);
    }
    if weights.iter().all(|&w| w <= 0.0) {
        return (1.0, 0.0);
    }
    let log_rho = |u: f64| 0.25 * weights.iter().map(|w| (w * u).powi(2).ln_1p()).sum::<f64>();
    let theta = |u: f64| 0.5 * weights.iter().map(|w| (w * u).atan()).sum::<f64>();
    let (nodes, node_weights) = gauss_legendre_16();
    let panel = |lo: f64, hi: f64, f: &dyn Fn(f64) -> f64| -> f64 {
        let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        half * nodes
            .iter()
            .zip(&node_weights)
            .map(|(x, w)| w * f(mid + half * x))
            .sum::<f64>()
    };
    // 被積分関数`sin θ / (u ρ)`。
    let integrand = |u: f64| theta(u).sin() * (-log_rho(u)).exp() / u;
    // 対数軸の被積分関数（`u = e^s`、`du = u ds`）。
    let log_integrand = |s: f64| {
        let u = s.exp();
        theta(u).sin() * (-log_rho(u)).exp()
    };

    const NEGLIGIBLE: f64 = 40.0;
    // 線形区間`[0, u1]`: `ρ`が十分大きくなる（被積分関数が無視できる）所まで、`θ`が1区間で
    // `π`以上動かない幅で刻む。`ρ(1)`が小さければ`u1 = 1`にして以降は対数軸で続ける。
    let u1 = if log_rho(1.0) < NEGLIGIBLE {
        1.0
    } else {
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if log_rho(mid) < NEGLIGIBLE {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    };
    let max_slope = 0.5 * weights.iter().map(|w| w.abs()).sum::<f64>();
    let panels = ((max_slope * u1 / std::f64::consts::PI).ceil() as usize + 1).max(8);
    let width = u1 / panels as f64;
    let mut integral: f64 = (0..panels)
        .map(|i| panel(i as f64 * width, (i + 1) as f64 * width, &integrand))
        .sum();

    if log_rho(1.0) < NEGLIGIBLE {
        // 対数区間`s ∈ [0, ...)`。`dθ/ds ≤ m/4`なので、幅を`θ`の動きが`π`以内になるよう取る。
        let m = weights.len() as f64;
        let step = (4.0 * std::f64::consts::PI / m).min(0.25);
        let mut s = 0.0_f64;
        // `u = e^s`が桁あふれしない範囲（`w² u²`が有限）で止める。
        while s < 300.0 && log_rho(s.exp()) < NEGLIGIBLE + 5.0 {
            integral += panel(s, s + step, &log_integrand);
            s += step;
        }
    }
    let half_width = integral / std::f64::consts::PI;
    (
        (0.5 - half_width).clamp(0.0, 1.0),
        (0.5 + half_width).clamp(0.0, 1.0),
    )
}

/// 16点のGauss-Legendre則の節点と重み（区間`[-1, 1]`）。Legendre多項式の零点をNewton法で求める。
fn gauss_legendre_16() -> ([f64; 16], [f64; 16]) {
    const N: usize = 16;
    let mut nodes = [0.0; N];
    let mut weights = [0.0; N];
    for i in 0..N / 2 {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (N as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for j in 2..=N {
                let p2 = ((2 * j - 1) as f64 * x * p1 - (j - 1) as f64 * p0) / j as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = N as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / dp;
            x -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        nodes[i] = -x;
        nodes[N - 1 - i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
        weights[N - 1 - i] = weights[i];
    }
    (nodes, weights)
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    fn time(n: usize) -> Vec<f64> {
        (0..n).map(|t| t as f64).collect()
    }

    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        let (x, w) = gauss_legendre_16();
        assert!((w.iter().sum::<f64>() - 2.0).abs() < 1e-14);
        let m4: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(4)).sum();
        assert!((m4 - 0.4).abs() < 1e-14);
    }

    #[test]
    fn statistic_is_the_ratio_of_squared_differences_to_squared_residuals() {
        let resid = [1.0, -1.0, 2.0, 0.5, -0.5, 1.5, -2.0, 0.0];
        let x = vec![(0..8).map(|t| (t * t) as f64).collect::<Vec<f64>>()];
        let result = durbin_watson_test(
            &x,
            InterceptColumn::Ones,
            &resid,
            &time(8),
            DurbinWatsonAlternative::Greater,
            DurbinWatsonMethod::Normal,
        )
        .unwrap();
        let ssd: f64 = resid.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
        let ssr: f64 = resid.iter().map(|u| u * u).sum();
        assert!((result.statistic - ssd / ssr).abs() < 1e-14);
        assert_eq!(result.nobs, 8);
    }

    #[test]
    fn exact_tails_match_closed_forms() {
        let lower = |c: f64, ev: &[f64]| exact_tails(c, ev).0;
        // 固有値がすべて等しい（λ）と`d = λ`が確率1。
        assert_eq!(exact_tails(0.5, &[1.0, 1.0, 1.0]), (0.0, 1.0));
        assert_eq!(exact_tails(1.5, &[1.0, 1.0, 1.0]), (1.0, 0.0));
        // λ = (0, 2)・`c = 1`: `P(2 z2² < z1² + z2²) = P(z2² < z1²)` = 1/2。
        assert!((lower(1.0, &[0.0, 2.0]) - 0.5).abs() < 1e-12);
        // λ = (0, 1): `d = z2² / (z1² + z2²) ~ Beta(1/2, 1/2)`、`P(d ≤ c) = 2/π · asin(√c)`。
        for c in [0.1_f64, 0.25, 0.5, 0.9] {
            let expected = 2.0 / std::f64::consts::PI * f64::asin(c.sqrt());
            let (lo, hi) = exact_tails(c, &[0.0, 1.0]);
            assert!((lo - expected).abs() < 1e-12, "lower at {c}");
            assert!((hi - (1.0 - expected)).abs() < 1e-12, "upper at {c}");
        }
    }

    /// `X`に定数と1列を持つ設計の`Q`・`AQ`（時間順）。
    fn basis(n: usize) -> (Mat<f64>, Mat<f64>) {
        let design = Mat::from_fn(n, 2, |t, j| if j == 0 { 1.0 } else { ((t * t) % 7) as f64 });
        let q = design.qr().compute_thin_Q();
        let aq = apply_difference_form(&q);
        (q, aq)
    }

    #[test]
    fn residual_maker_eigenvalues_are_the_distribution_weights() {
        let (n, k) = (12, 2);
        let (q, aq) = basis(n);
        let eigenvalues = residual_maker_eigenvalues(&q, &aq, n - k).unwrap();
        assert_eq!(eigenvalues.len(), n - k);
        assert!(
            eigenvalues
                .iter()
                .all(|&l| (0.0..=4.0 + 1e-12).contains(&l))
        );
        // `tr(MAM) = tr(MA) = P`。
        let g = q.transpose() * &aq;
        let p = 2.0 * (n as f64 - 1.0) - (0..k).map(|i| *g.get(i, i)).sum::<f64>();
        assert!((eigenvalues.iter().sum::<f64>() - p).abs() < 1e-10);
    }

    #[test]
    fn normal_moments_match_the_moments_of_the_eigenvalue_ratio() {
        let (n, k) = (15, 2);
        let (q, aq) = basis(n);
        let (mean, variance) = normal_moments(&q, &aq, n, k).unwrap();
        // `d = Σλ z² / Σ z²`（`m = n - k`個）の平均は`Σλ / m`、分散は
        // `2 (m Σλ² - (Σλ)²) / (m² (m + 2))`。
        let eigenvalues = residual_maker_eigenvalues(&q, &aq, n - k).unwrap();
        let m = (n - k) as f64;
        let sum: f64 = eigenvalues.iter().sum();
        let sum_sq: f64 = eigenvalues.iter().map(|l| l * l).sum();
        assert!((mean - sum / m).abs() < 1e-10);
        assert!((variance - 2.0 * (m * sum_sq - sum * sum) / (m * m * (m + 2.0))).abs() < 1e-10);
    }

    /// 正規近似のp値は、`d`を平均・分散で標準化した`z`の`Φ(z)`（`shared::normal`の精度）。
    #[test]
    fn normal_method_p_value_is_the_normal_tail_of_the_standardized_statistic() {
        let x = vec![X1.to_vec(), X2.to_vec()];
        let n = RESID_A.len();
        let design = Mat::from_fn(n, 3, |t, j| if j == 0 { 1.0 } else { x[j - 1][t] });
        let q = design.qr().compute_thin_Q();
        let (mean, variance) = normal_moments(&q, &apply_difference_form(&q), n, 3).unwrap();
        for (alternative, sign) in [
            (DurbinWatsonAlternative::Greater, 1.0),
            (DurbinWatsonAlternative::Less, -1.0),
        ] {
            let result = durbin_watson_test(
                &x,
                InterceptColumn::Ones,
                &RESID_A,
                &time(n),
                alternative,
                DurbinWatsonMethod::Normal,
            )
            .unwrap();
            let z = (result.statistic - mean) / variance.sqrt();
            let expected = normal_cdf(sign * z);
            assert!(
                (result.p_value / expected - 1.0).abs() < 1e-13,
                "{alternative:?}: {} vs {expected}",
                result.p_value
            );
        }
    }

    #[test]
    fn tail_probabilities_sum_to_one_and_resolve_small_tails() {
        let (n, k) = (40, 2);
        let (q, aq) = basis(n);
        let eigenvalues = residual_maker_eigenvalues(&q, &aq, n - k).unwrap();
        for c in [0.2, 1.0, 2.0, 3.5] {
            let (lo, hi) = exact_tails(c, &eigenvalues);
            assert!((lo + hi - 1.0).abs() < 1e-12, "sum at {c}");
        }
        // 小さい側の裾も、別の積分から求めるので`1 - 大きい側`のような桁落ちで0にならない
        // （`1e-10`程度までは分解できる）。
        let (lo, _) = exact_tails(0.7, &eigenvalues);
        assert!(lo > 0.0 && lo < 1e-3);
    }

    #[test]
    fn alternatives_partition_the_probability() {
        let resid = RESID_A;
        let x = vec![X1.to_vec(), X2.to_vec()];
        let run = |alternative, method| {
            durbin_watson_test(
                &x,
                InterceptColumn::Ones,
                &resid,
                &time(15),
                alternative,
                method,
            )
            .unwrap()
        };
        for method in [DurbinWatsonMethod::Exact, DurbinWatsonMethod::Normal] {
            let greater = run(DurbinWatsonAlternative::Greater, method).p_value;
            let less = run(DurbinWatsonAlternative::Less, method).p_value;
            let two = run(DurbinWatsonAlternative::TwoSided, method).p_value;
            assert!((greater + less - 1.0).abs() < 1e-10);
            assert!((two - 2.0 * greater.min(less)).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_zero_residuals_and_dimension_mismatch() {
        let x = vec![vec![1.0, 2.0, 4.0, 3.0, 5.0]];
        let zero = [0.0; 5];
        assert!(matches!(
            durbin_watson_test(
                &x,
                InterceptColumn::Ones,
                &zero,
                &time(5),
                DurbinWatsonAlternative::Greater,
                DurbinWatsonMethod::Exact
            ),
            Err(LeastSquaresError::DiagnosticStatisticUndefined { .. })
        ));
        assert!(
            durbin_watson_test(
                &x,
                InterceptColumn::Ones,
                &[1.0, -1.0, 0.5, 0.2, -0.3],
                &time(4),
                DurbinWatsonAlternative::Greater,
                DurbinWatsonMethod::Exact
            )
            .is_err()
        );
    }
    #[test]
    fn durbin_watson_takes_the_intercept_column_as_given_for_weighted_models() {
        // `Values`で渡した切片列は、同じ列を`X`の先頭に明示して`Absent`で渡した場合と同じ設計行列になる。
        let s = sqrt_weights();
        let scaled = scale_by(&cols(&[&X1, &X2]), &s);
        let mut explicit = vec![s.clone()];
        explicit.extend(scaled.iter().cloned());
        let t = time(15);
        for method in [DurbinWatsonMethod::Exact, DurbinWatsonMethod::Normal] {
            let with_values = durbin_watson_test(
                &scaled,
                InterceptColumn::Values(&s),
                &RESID_A,
                &t,
                DurbinWatsonAlternative::Greater,
                method,
            )
            .unwrap();
            let as_column = durbin_watson_test(
                &explicit,
                InterceptColumn::Absent,
                &RESID_A,
                &t,
                DurbinWatsonAlternative::Greater,
                method,
            )
            .unwrap();
            assert_eq!(with_values, as_column, "{method:?}");
        }
    }

    #[test]
    fn durbin_watson_ones_equal_an_intercept_column_of_ones_and_a_wrong_length_is_rejected() {
        let x = cols(&[&X1, &X2]);
        let t = time(15);
        let ones = vec![1.0; 15];
        let run = |intercept| {
            durbin_watson_test(
                &x,
                intercept,
                &RESID_A,
                &t,
                DurbinWatsonAlternative::TwoSided,
                DurbinWatsonMethod::Normal,
            )
        };
        assert_eq!(
            run(InterceptColumn::Ones).unwrap(),
            run(InterceptColumn::Values(&ones)).unwrap()
        );
        let short = vec![1.0; 10];
        assert_eq!(
            run(InterceptColumn::Values(&short)).unwrap_err(),
            LeastSquaresError::InterceptColumnLengthMismatch {
                residual_rows: 15,
                intercept_rows: 10
            }
        );
    }
}
