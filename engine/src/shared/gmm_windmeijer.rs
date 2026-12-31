//! 2段階GMMの係数分散のWindmeijer（2005）補正（IVと固定効果つきのGMMが使う。行列だけを受け取り、
//! `IvInput`・系統のエラー型には依存しない）。
//!
//! 効率的2段階GMMの分散`(G'WG)⁻¹`（`W = S(β̂₁)⁻¹`）は、`S`を1段階目の推定値`β̂₁`から作ったことによる
//! ばらつきを無視するので、小標本で標準誤差が過小になる。補正は`D = ∂β̂₂/∂β̂₁'`（1段階目の推定値が
//! 2段階目の推定値に与える影響）を使って
//!
//! ```text
//! V_c = V₂ + D V₂ + V₂ D' + D V₁ D'
//! V₂  = (G'WG)⁻¹                         （G = Z'X、W = S(β̂₁)⁻¹）
//! V₁  = (G'W₀G)⁻¹ G'W₀ S(β̂₁) W₀G (G'W₀G)⁻¹   （1段階目の推定量の分散、W₀ = (Z'Z)⁻¹）
//! D_j = −V₂ G'W (∂S(β̂₁)/∂β_j) W Z'ê₂    （D の第j列。`∂W/∂β_j = −W(∂S/∂β_j)W`）
//! ```
//!
//! で求める（`S`・`Z'ê`・`Ω̂`は`n`で割らない和。小標本補正は呼び出し側が`V_c`全体に掛ける）。
//!
//! **計算は2段階目の白色化した座標`Z̃ = Z L⁻ᵀ`（`S(β̂₁) = LL'`）で行い、`S⁻¹`を作らない**
//! （`.claude/rules/engine-gmm-core.md`）。`Z`を`Z̃`に置き換えると、`S`・`∂S/∂β_j`・`Ω̂`は
//! `L⁻¹(・)L⁻ᵀ`に変わるだけで、同じ和の式で直接得られる。このとき`V₂ = (Ĝ'Ĝ)⁻¹`、
//! `D_j = −V₂ Ĝ' ∂S̃_j m̃`（`Ĝ = Z̃'X`、`m̃ = Z̃'ê₂`）になる。`V₁`も同じ考え方で、
//! 1段階目の`Z`のQR分解の`Q`（`W₀`で白色化した操作変数）から`S_Q`を組み、1段階目の解の
//! `covariance`に渡して得る。
//!
//! `∂S/∂β_j`は、`S`が残差のスコア`u_i = êᵢzᵢ`の双線形形式であることを使う（`∂ê_i/∂β_j = −x_ij`なので
//! スコアの微分は`du_i = −x_ij z_i`）: ロバストは`Σ(du_i u_i' + u_i du_i')`、クラスターはグループ内で
//! 合計したスコアの同じ形、HACは各ラグの自己共分散の同じ形を
//! カーネルの重みで足したもの。`Classical`の`S`は残差のスカラー倍の`Z'Z`で`β̂₂`が`S`のスケールに
//! 依存しないため補正は恒等的に0で、呼び出し側が弾く。
//!
//! テストはこのファイルの`mod tests`にある（有限差分での照合）。

use faer::{Mat, MatRef};

use crate::shared::covariance::{ResolvedHac, symmetric_toeplitz_product};
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::gmm::{GmmSolution, WhitenedInstruments, gmm_solve};
use crate::shared::gmm_weight::{WeightType, moment_covariance};
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;

/// 重みの種類に応じた、スコアの行列`u`（`ê_i z_i`）と、行から観測への対応。`β_j`によらないので、
/// `j`のループの外で一度だけ作る。行は、ロバストは観測、クラスターはグループごとの合計、HACは時系列順に
/// 並べた観測。
struct ScoreRows {
    u: Mat<f64>,
    /// HACのカーネルとバンド幅（ロバスト・クラスターは`None`）。
    hac: Option<(HacKernel, f64)>,
}

/// 重みの種類に応じて、スコアの行列`u`を作る。`z`は操作変数（白色化した`Z̃`でも`Z`でもよい）。
///
/// # Errors
/// `Classical`は`CommonError::Internal`（呼び出し側が事前に弾く）、`Cluster`で`cluster`が`None`のとき
/// `MissingClusterColumn`、`Hac`で`hac`が`None`のとき、バンド幅・時系列順が解決されていない`Internal`。
fn score_rows(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    residuals: &Mat<f64>,
) -> Result<ScoreRows, CommonError> {
    let (n, l) = (z.nrows(), z.ncols());
    let score = |i: usize, a: usize| *residuals.get(i, 0) * *z.get(i, a);
    match weight_type {
        WeightType::Classical => Err(CommonError::internal(
            "the Windmeijer correction is not defined for the classical weight",
        )),
        WeightType::Robust => Ok(ScoreRows {
            u: Mat::from_fn(n, l, score),
            hac: None,
        }),
        WeightType::Cluster { .. } => {
            let groups = cluster.ok_or(CommonError::MissingClusterColumn {
                setting: ClusterSetting::GmmWeightType,
            })?;
            let mut u = Mat::<f64>::zeros(groups.n_groups(), l);
            for (i, &code) in groups.codes().iter().enumerate() {
                for a in 0..l {
                    *u.get_mut(code, a) += score(i, a);
                }
            }
            Ok(ScoreRows { u, hac: None })
        }
        WeightType::Hac { .. } => {
            let hac = hac.ok_or_else(|| {
                CommonError::internal(
                    "the HAC bandwidth and time order of the weight were not resolved",
                )
            })?;
            Ok(ScoreRows {
                u: Mat::from_fn(n, l, |t, a| score(hac.order[t], a)),
                hac: Some((hac.kernel, hac.bandwidth)),
            })
        }
    }
}

/// `β_j`によるスコアの微分の行列`du`（`−x_ij z_i`。行の対応は[`score_rows`]の`u`と同じ）。
fn score_derivative_rows(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    x: &Mat<f64>,
    j: usize,
) -> Mat<f64> {
    let (n, l) = (z.nrows(), z.ncols());
    let derivative = |i: usize, a: usize| -(*x.get(i, j)) * *z.get(i, a);
    match (weight_type, cluster, hac) {
        (WeightType::Cluster { .. }, Some(groups), _) => {
            let mut du = Mat::<f64>::zeros(groups.n_groups(), l);
            for (i, &code) in groups.codes().iter().enumerate() {
                for a in 0..l {
                    *du.get_mut(code, a) += derivative(i, a);
                }
            }
            du
        }
        (WeightType::Hac { .. }, _, Some(hac)) => {
            Mat::from_fn(n, l, |t, a| derivative(hac.order[t], a))
        }
        _ => Mat::from_fn(n, l, derivative),
    }
}

/// `mat`の行`first..first + len`。
fn window(mat: &Mat<f64>, first: usize, len: usize) -> MatRef<'_, f64> {
    mat.as_ref().subrows(first, len)
}

/// `S`の`β_j`による偏微分に、ベクトル`m`（l×1）を掛けた`(∂S/∂β_j) m`を、`j = 0..k`の列に並べた
/// 行列（l×k）。`D`に必要なのはこの積だけなので、`∂S/∂β_j`（l×l）を作らず、行列とベクトルの積だけで
/// 求める（l×lを作ると`l`倍かかる）。
///
/// `S = Γ₀ + Σ_h w_h(Γ_h + Γ_h')`、`Γ_h = Σ_t u_t u_{t−h}'`の双線形性から
/// `∂Γ_h = Σ_t (du_t u_{t−h}' + u_t du_{t−h}')`。`a = u m`、`b = du m`（m行のベクトル）として
///
/// ```text
/// ∂Γ₀ m                 = du'a + u'b                           （ロバスト・クラスターはこれだけ）
/// (∂Γ_h + ∂Γ_h') m      = du_top'a_bot + u_top'b_bot + u_bot'b_top + du_bot'a_top
/// ```
///
/// （`top`は行`h..`、`bot`は行`..m−h`）。`Γ₀ = u'u`は対称で`∂Γ₀ = du'u + u'du`も対称なので、`h = 0`は
/// `Γ_h + Γ_h'`の形にせず1回だけ数える。Bartlett・Parzenはラグごとに足す（`O(L·n·l·k)`）。
///
/// QSは全ラグを使うので、重みを`T[t,s] = w_{|t−s|}`（対角は0）にまとめ、
/// `Σ_h w_h (∂Γ_h + ∂Γ_h') m = du'(T a) + u'(T b)`を使う（`T a`・`T b`は
/// [`symmetric_toeplitz_product`]で、全ての`j`の分を1度に作る。`O(n²k)`）。
///
/// `z`・`residuals`は`S`を作ったときと同じもの（`residuals`は`S`に使った1段階目の残差`ê₁`）。
/// `z`に白色化した`Z̃`を渡すと`L⁻¹(∂S/∂β_j)L⁻ᵀ m`が得られる。
///
/// # Errors
/// [`score_rows`]と同じ。
pub(crate) fn moment_covariance_derivative_products(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    residuals: &Mat<f64>,
    x: &Mat<f64>,
    m: &Mat<f64>,
) -> Result<Mat<f64>, CommonError> {
    let ScoreRows { u, hac: kernel } = score_rows(weight_type, cluster, hac, z, residuals)?;
    let (rows, l, k) = (u.nrows(), u.ncols(), x.ncols());
    let a = &u * m; // rows×1
    let derivative = |j| score_derivative_rows(weight_type, cluster, hac, z, x, j);
    let mut products = Mat::<f64>::zeros(l, k);

    if let Some((kernel @ HacKernel::QuadraticSpectral, bandwidth)) = kernel
        && kernel.max_lag(bandwidth, rows) > 0
    {
        // `[a, b_0, …, b_{k−1}]`をまとめて`T`に掛ける。
        let mut vectors = Mat::<f64>::zeros(rows, k + 1);
        for t in 0..rows {
            *vectors.get_mut(t, 0) = *a.get(t, 0);
        }
        for j in 0..k {
            let b = &derivative(j) * m;
            for t in 0..rows {
                *vectors.get_mut(t, j + 1) = *b.get(t, 0);
            }
        }
        let lagged = symmetric_toeplitz_product(&vectors, |lag| kernel.weight(lag, bandwidth));
        let total = &vectors + &lagged;
        let a_total = total.as_ref().subcols(0, 1);
        for j in 0..k {
            let du = derivative(j);
            let column =
                du.transpose() * a_total + u.transpose() * total.as_ref().subcols(j + 1, 1);
            for r in 0..l {
                *products.get_mut(r, j) = *column.get(r, 0);
            }
        }
        return Ok(products);
    }

    for j in 0..k {
        let du = derivative(j);
        let b = &du * m;
        let mut column = du.transpose() * &a + u.transpose() * &b;
        if let Some((kernel, bandwidth)) = kernel {
            for h in 1..=kernel.max_lag(bandwidth, rows) {
                let weight = kernel.weight(h, bandwidth);
                let (n_lag, top, bottom) = (rows - h, h, 0);
                let term = window(&du, top, n_lag).transpose() * window(&a, bottom, n_lag)
                    + window(&u, top, n_lag).transpose() * window(&b, bottom, n_lag)
                    + window(&u, bottom, n_lag).transpose() * window(&b, top, n_lag)
                    + window(&du, bottom, n_lag).transpose() * window(&a, top, n_lag);
                column += weight * term;
            }
        }
        for r in 0..l {
            *products.get_mut(r, j) = *column.get(r, 0);
        }
    }
    Ok(products)
}

/// Windmeijer補正済みの2段階GMMの係数分散`V_c = V₂ + D V₂ + V₂ D' + D V₁ D'`（k×k、対称化済み）。
/// 小標本補正は含まない（呼び出し側が`V_c`全体に掛ける）。
///
/// `V₂`は、2段階目の重みの元の`S(β̂₁)`（1段階目の残差`ê₁`で作った）を`Ω̂`にした効率的GMMの分散
/// `(G'S⁻¹G)⁻¹`で、補正なしの一般形のサンドイッチ（`Ω̂`が2段階目の残差`ê₂`で作る）とは過剰識別のとき
/// 値が違う（丁度識別では`D = 0`で一致する）。Windmeijer（2005）・`xtabond2`と同じ定義。
///
/// - `z`・`x`・`y`: 全操作変数（n×l）、構造方程式の設計行列（n×k）、被説明変数（n×1）。
/// - `first_residuals`: 1段階目（`W₀ = (Z'Z)⁻¹`）の残差`ê₁`。`S`を作ったもの。
/// - `solution`・`residuals`: 2段階目の解（`S(β̂₁)`で白色化済み）と残差`ê₂`。
/// - `weight_type`・`cluster`・`hac`: `S`を作ったときと同じ（バンド幅・時系列順は解決済みの値）。
///
/// 1段階目の解の`Q`（`Z`のQR）は、`GmmIteration`に持たせず、ここで作り直す（`O(nl²)`で、
/// 2段階目の白色化と同じ程度。FE-IVの`GmmIteration`の利用箇所を変えないため）。
///
/// # Errors
/// `Classical`は`Internal`（呼び出し側の`check_applicable`と二重の防御）。`Z`のQRや`Ĝ₀ = Q'X`の特異・
/// 悪条件は`NearSingularMatrix`（`GMM_WEIGHT`・`GMM_BREAD`）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn windmeijer_cov_params(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    first_residuals: &Mat<f64>,
    solution: &GmmSolution,
    residuals: &Mat<f64>,
) -> Result<Mat<f64>, CommonError> {
    if matches!(weight_type, WeightType::Classical) {
        return Err(CommonError::internal(
            "the Windmeijer correction is not defined for the classical weight",
        ));
    }
    let (l, k) = (z.ncols(), x.ncols());
    let z_tilde = solution.z_tilde();
    let g_hat = z_tilde.transpose() * x; // l×k
    let m_tilde = z_tilde.transpose() * residuals; // l×1
    // V₂ = (Ĝ'Ĝ)⁻¹ = R⁻¹R⁻ᵀ（`Ω̃ = I`の`covariance`。`B`も`B⁻¹`も作らない）。
    let v2 = solution.covariance(&Mat::identity(l, l)).0;

    // D の第j列: D_j = −V₂ Ĝ' ∂S̃_j m̃。`∂S̃_j m̃`を列に並べた l×k の行列が要る。
    let products = moment_covariance_derivative_products(
        weight_type,
        cluster,
        hac,
        z_tilde,
        first_residuals,
        x,
        &m_tilde,
    )?;
    let d = -(&v2 * g_hat.transpose() * products);

    // V₁: 1段階目（W₀ = (Z'Z)⁻¹）の推定量の、S(β̂₁)を使う分散。Q = Z R_Z⁻¹で組んだ S_Q を
    // 1段階目の解の`covariance`に渡す。
    let first = gmm_solve(x, y, WhitenedInstruments::from_instruments(z)?)?;
    // `Classical`以外では`ztz`は使われない。
    let s_q = moment_covariance(
        weight_type,
        cluster,
        hac,
        first.z_tilde(),
        first_residuals,
        &Mat::zeros(0, 0),
    )?;
    let v1 = first.covariance(&s_q).0;

    let dv2 = &d * &v2;
    let dv1d = &d * &v1 * d.transpose();
    Ok(Mat::from_fn(k, k, |a, b| {
        let upper = *v2.get(a, b) + *dv2.get(a, b) + *dv2.get(b, a) + *dv1d.get(a, b);
        let lower = *v2.get(b, a) + *dv2.get(b, a) + *dv2.get(a, b) + *dv1d.get(b, a);
        0.5 * (upper + lower)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::gmm::invert_spd;
    use crate::shared::gmm_iteration::{gmm_initial_step, gmm_reweighted_step};

    const N: usize = 60;

    /// 決定的な擬似乱数（[-1, 1)）。
    fn noise(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// `l`本の操作変数（定数・外生変数`k - 2`本・操作変数`l - k + 1`本）、`x = [定数, 外生変数, 内生変数]`
    /// （`k = 2`なら外生変数なし）、不均一分散・自己相関のある誤差。
    fn data(l: usize, k: usize) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let mut rng = noise(7);
        let first_instrument = k - 1;
        let rows: Vec<(Vec<f64>, f64, f64)> = (0..N)
            .map(|_| {
                let mut z = vec![1.0];
                z.extend((1..l).map(|_| rng()));
                let v = rng();
                let endog = 0.8 * z[first_instrument]
                    + 0.5 * z.get(first_instrument + 1).copied().unwrap_or(0.0)
                    + v;
                let e = (0.6 + 0.5 * z[first_instrument].abs()) * (0.7 * v + rng());
                let exog: f64 = (1..first_instrument).map(|a| z[a]).sum();
                (z, endog, 1.0 + 2.0 * endog + exog + e)
            })
            .collect();
        let z = Mat::from_fn(N, l, |i, a| rows[i].0[a]);
        let x = Mat::from_fn(
            N,
            k,
            |i, a| {
                if a + 1 == k { rows[i].1 } else { rows[i].0[a] }
            },
        );
        let y = Mat::from_fn(N, 1, |i, _| rows[i].2);
        (z, x, y)
    }

    fn cluster_weight() -> WeightType {
        let labels: Vec<String> = (0..N).map(|i| format!("g{}", i % 6)).collect();
        WeightType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&labels)),
        }
    }

    fn hac_weight(lags: usize) -> WeightType {
        WeightType::Hac {
            kernel: HacKernel::Bartlett,
            bandwidth: Some(lags as f64),
            time_order: (0..N).map(|i| i as f64).collect(),
        }
    }

    /// Bartlettの解決済みの設定。
    fn resolved(lags: usize, order: Vec<usize>) -> ResolvedHac {
        ResolvedHac {
            kernel: HacKernel::Bartlett,
            bandwidth: lags as f64,
            order,
        }
    }

    /// Parzen・QSのHAC（重みと解決済みの設定の組）。QSは非整数のバンド幅も通す。
    fn kernel_case(kernel: HacKernel, bandwidth: f64, reversed: bool) -> WeightCase {
        let time_order: Vec<f64> = (0..N)
            .map(|i| if reversed { (N - i) as f64 } else { i as f64 })
            .collect();
        let resolved = ResolvedHac::new(kernel, Some(bandwidth), &time_order, N).unwrap();
        let weight = WeightType::Hac {
            kernel,
            bandwidth: Some(bandwidth),
            time_order,
        };
        (weight, None, Some(resolved))
    }

    /// `(重み, クラスターのコード, HACの解決済みの設定)`。
    type WeightCase = (WeightType, Option<GroupCodes>, Option<ResolvedHac>);

    /// ロバスト・クラスター・HAC（Bartlettはラグ0（ロバストと同じ`S`）・3・時系列順が行順と逆の2。
    /// Parzen・QSは整数と非整数のバンド幅）。
    fn weights() -> Vec<WeightCase> {
        let cluster = cluster_weight();
        let codes = match &cluster {
            WeightType::Cluster { groups } => groups.clone(),
            _ => None,
        };
        vec![
            (WeightType::Robust, None, None),
            (cluster, codes, None),
            (hac_weight(0), None, Some(resolved(0, (0..N).collect()))),
            (hac_weight(3), None, Some(resolved(3, (0..N).collect()))),
            (
                hac_weight(2),
                None,
                Some(resolved(2, (0..N).rev().collect())),
            ),
            kernel_case(HacKernel::Parzen, 3.0, false),
            kernel_case(HacKernel::QuadraticSpectral, 2.5, false),
            kernel_case(HacKernel::QuadraticSpectral, 4.0, true),
        ]
    }

    fn residuals_at(x: &Mat<f64>, y: &Mat<f64>, beta: &Mat<f64>) -> Mat<f64> {
        y - x * beta
    }

    /// `(∂S/∂β_j) m`の解析式を、`(S(β + h e_j) − S(β − h e_j)) m / 2h`と照合する（`S`は`β`を通して
    /// 残差だけに依存）。`z`の行の並び（クラスター・時系列順）は`moment_covariance`と同じ入力で作る。
    #[test]
    fn derivative_products_match_finite_differences() {
        for k in [2, 3] {
            let (z, x, y) = data(5, k);
            let ztz = z.transpose() * &z;
            let beta = Mat::from_fn(k, 1, |i, _| 0.7 + 0.4 * i as f64);
            let e = residuals_at(&x, &y, &beta);
            let mut rng = noise(11);
            let m = Mat::from_fn(5, 1, |_, _| rng());
            for (weight, cluster, hac) in weights() {
                let analytic = moment_covariance_derivative_products(
                    &weight,
                    cluster.as_ref(),
                    hac.as_ref(),
                    &z,
                    &e,
                    &x,
                    &m,
                )
                .unwrap();
                for j in 0..k {
                    let h = 1e-6;
                    let s_at = |shift: f64| {
                        let mut b = beta.clone();
                        *b.get_mut(j, 0) += shift;
                        let e = residuals_at(&x, &y, &b);
                        moment_covariance(&weight, cluster.as_ref(), hac.as_ref(), &z, &e, &ztz)
                            .unwrap()
                    };
                    let numeric = (s_at(h) - s_at(-h)) * &m * (0.5 / h);
                    for a in 0..5 {
                        let scale = analytic.get(a, j).abs().max(1.0);
                        assert!(
                            (*numeric.get(a, 0) - *analytic.get(a, j)).abs() <= 1e-6 * scale,
                            "{weight:?} k={k} j={j} row {a}: {} vs {}",
                            numeric.get(a, 0),
                            analytic.get(a, j)
                        );
                    }
                }
            }
        }
    }

    /// 明示的な逆行列で書いた独立の`V_c`。`D`は、2段階目の写像`β̂₁ ↦ β̂₂(S(β̂₁))`の中心差分。
    fn oracle_cov_params(
        weight: &WeightType,
        cluster: Option<&GroupCodes>,
        hac: Option<&ResolvedHac>,
        z: &Mat<f64>,
        x: &Mat<f64>,
        y: &Mat<f64>,
    ) -> (Mat<f64>, Mat<f64>) {
        let (l, k) = (z.ncols(), x.ncols());
        let ztz = z.transpose() * z;
        let inv = |m: &Mat<f64>, dim| invert_spd(m, dim, CommonError::PerfectFit).unwrap();
        let w0 = inv(&ztz, l);
        let gram = |w: &Mat<f64>| x.transpose() * z * w * z.transpose() * x;
        let beta_with =
            |w: &Mat<f64>| inv(&gram(w), k) * (x.transpose() * z * w * z.transpose() * y);
        let beta1 = beta_with(&w0);
        let s_of = |beta: &Mat<f64>| {
            let e = residuals_at(x, y, beta);
            moment_covariance(weight, cluster, hac, z, &e, &ztz).unwrap()
        };
        let beta2_of = |beta: &Mat<f64>| beta_with(&inv(&s_of(beta), l));
        let s1 = s_of(&beta1);
        let w = inv(&s1, l);
        let v2 = inv(&gram(&w), k);
        let a = inv(&gram(&w0), k);
        let g = z.transpose() * x;
        let v1 = &a * g.transpose() * &w0 * &s1 * &w0 * &g * &a;
        let mut d = Mat::<f64>::zeros(k, k);
        for j in 0..k {
            let h = 1e-5 * (1.0 + beta1.get(j, 0).abs());
            let shifted = |shift: f64| {
                let mut b = beta1.clone();
                *b.get_mut(j, 0) += shift;
                beta2_of(&b)
            };
            let (up, down) = (shifted(h), shifted(-h));
            for r in 0..k {
                *d.get_mut(r, j) = (*up.get(r, 0) - *down.get(r, 0)) / (2.0 * h);
            }
        }
        let v_c = &v2 + &d * &v2 + &v2 * d.transpose() + &d * &v1 * d.transpose();
        (v_c, d)
    }

    /// 本体の`V_c`を呼ぶ（1段階目→2段階目を`gmm_iteration`の部品で組む）。
    fn engine_cov_params(
        weight: &WeightType,
        cluster: Option<&GroupCodes>,
        hac: Option<&ResolvedHac>,
        z: &Mat<f64>,
        x: &Mat<f64>,
        y: &Mat<f64>,
    ) -> Mat<f64> {
        let initial = gmm_initial_step(z, x, y).unwrap();
        let (solution, _) = gmm_reweighted_step(
            weight,
            cluster,
            hac,
            z,
            x,
            y,
            &initial.ztz,
            &initial.residuals,
        )
        .unwrap();
        let residuals = residuals_at(x, y, solution.beta());
        windmeijer_cov_params(
            weight,
            cluster,
            hac,
            z,
            x,
            y,
            &initial.residuals,
            &solution,
            &residuals,
        )
        .unwrap()
    }

    fn assert_close(actual: &Mat<f64>, expected: &Mat<f64>, rtol: f64, label: &str) {
        for a in 0..actual.nrows() {
            for b in 0..actual.ncols() {
                let (got, want) = (*actual.get(a, b), *expected.get(a, b));
                assert!(
                    (got - want).abs() <= rtol * want.abs().max(1e-8),
                    "{label} ({a},{b}): {got} vs {want}"
                );
            }
        }
    }

    /// 過剰識別: `V_c`が、`D`を数値微分で求めた独立の組み立てと一致する（ロバスト・クラスター・HAC。
    /// 傾きが1つ（`k = 2`）と2つ（`k = 3`）。`D`は`k×k`の全成分が効く）。
    #[test]
    fn windmeijer_cov_params_matches_the_finite_difference_oracle() {
        for (l, k) in [(5, 2), (5, 3)] {
            let (z, x, y) = data(l, k);
            for (weight, cluster, hac) in weights() {
                let (oracle, d) =
                    oracle_cov_params(&weight, cluster.as_ref(), hac.as_ref(), &z, &x, &y);
                assert!(
                    (0..k).any(|r| (0..k).any(|c| d.get(r, c).abs() > 1e-3)),
                    "the correction must be non-trivial for this test to mean anything: {weight:?}"
                );
                let actual = engine_cov_params(&weight, cluster.as_ref(), hac.as_ref(), &z, &x, &y);
                assert_close(&actual, &oracle, 1e-6, &format!("{weight:?} k={k}"));
            }
        }
    }

    /// 丁度識別では`β̂₂`が`S`に依らず`D = 0`なので、`V_c = V₂`（= 2SLSの頑健な分散と同じ式）。
    #[test]
    fn windmeijer_cov_params_equals_the_uncorrected_variance_when_just_identified() {
        for k in [2, 3] {
            let (z, x, y) = data(k, k);
            for (weight, cluster, hac) in weights() {
                let (oracle, d) =
                    oracle_cov_params(&weight, cluster.as_ref(), hac.as_ref(), &z, &x, &y);
                for r in 0..k {
                    for c in 0..k {
                        assert!(d.get(r, c).abs() < 1e-6, "{weight:?}: D = {}", d.get(r, c));
                    }
                }
                let actual = engine_cov_params(&weight, cluster.as_ref(), hac.as_ref(), &z, &x, &y);
                assert_close(&actual, &oracle, 1e-6, &format!("{weight:?} k={k}"));
            }
        }
    }

    /// `S`が`c`倍でも`D`は変わらず`V₂`・`V₁`が`c`倍になる、の帰結: 残差のスケール（`y`の単位）を`c`倍に
    /// すると、`β̂`は同じで`S`が`c²`倍、`V_c`も`c²`倍。
    #[test]
    fn windmeijer_cov_params_scales_with_the_square_of_the_outcome_scale() {
        let (z, x, y) = data(5, 2);
        let scaled_y = &y * 3.0;
        for (weight, cluster, hac) in weights() {
            let base = engine_cov_params(&weight, cluster.as_ref(), hac.as_ref(), &z, &x, &y);
            let scaled =
                engine_cov_params(&weight, cluster.as_ref(), hac.as_ref(), &z, &x, &scaled_y);
            assert_close(&scaled, &(&base * 9.0), 1e-8, &format!("{weight:?}"));
        }
    }

    /// `wald_coordinates_for`は`covariance`の逆の対応: 補正なしの分散から作ったミートが、`covariance`が
    /// 返す直交座標のミートと一致する（傾きが2つ以上の`R V Rᵀ`）。
    #[test]
    fn wald_coordinates_for_inverts_the_covariance_map() {
        let (z, x, y) = data(5, 3);
        let initial = gmm_initial_step(&z, &x, &y).unwrap();
        let (solution, s) = gmm_reweighted_step(
            &WeightType::Robust,
            None,
            None,
            &z,
            &x,
            &y,
            &initial.ztz,
            &initial.residuals,
        )
        .unwrap();
        assert_eq!(s.nrows(), 5);
        let omega_tilde = Mat::from_fn(5, 5, |a, b| if a == b { 2.0 + a as f64 } else { 0.3 });
        let (cov, wald) = solution.covariance(&omega_tilde);
        let rebuilt = solution.wald_coordinates_for(&cov);
        assert_close(&rebuilt.meat, &wald.meat, 1e-10, "meat");
        assert_eq!(rebuilt.coordinates, wald.coordinates);
    }

    #[test]
    fn classical_weight_is_rejected_as_an_internal_error() {
        let (z, x, y) = data(5, 2);
        let initial = gmm_initial_step(&z, &x, &y).unwrap();
        let residuals = initial.residuals.clone();
        let err = windmeijer_cov_params(
            &WeightType::Classical,
            None,
            None,
            &z,
            &x,
            &y,
            &initial.residuals,
            &initial.solution,
            &residuals,
        )
        .unwrap_err();
        assert!(matches!(err, CommonError::Internal { .. }), "{err:?}");
    }
}
