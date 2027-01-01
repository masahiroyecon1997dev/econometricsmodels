//! cov_type別の共分散行列（Classical・HC・Cluster・Driscoll-Kraay）の計算。FE固有の補正は
//! `fe_adjustment.rs`、cov_typeの振り分けは`panel_cov.rs`。

use faer::Mat;

use super::error::PanelError;
use crate::shared::covariance::{
    HcScale, classical_cov_params, cluster_correction, cluster_meat, default_hac_lags, hc_meat,
    hc_scales, kernel_meat, sandwich,
};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;

/// `(X̃'X̃)⁻¹`を求める（`X̃`は変換後の設計行列）。`shared::covariance::xtx_inverse`の薄いラッパーで、
/// 失敗を`PanelError`にする。
///
/// 呼び出し元は同じ`x`への回帰が成功した（＝特異でないと確認した）後に呼ぶので失敗しない想定だが、
/// 浮動小数点演算の境界的なケースに備えて`Result`化する。
pub(crate) fn xtx_inverse(x: &Mat<f64>) -> Result<Mat<f64>, PanelError> {
    crate::shared::covariance::xtx_inverse(x).map_err(|_| {
        CommonError::internal(
            "the Gram matrix of the transformed design matrix could not be inverted",
        )
        .into()
    })
}

/// classical: `σ̂² (X̃'X̃)⁻¹`（`σ̂² = SSR/df_resid`）。`df_resid`がFE（固定効果ダミーの数を引く）と
/// REで違うので、`σ̂²`はここで求めて共有の`classical_cov_params`に渡す。
pub(crate) fn panel_classical_cov_params(
    xtx_inv: &Mat<f64>,
    ssr: f64,
    df_resid: usize,
    k: usize,
) -> Mat<f64> {
    let sigma2 = ssr / (df_resid as f64);
    classical_cov_params(sigma2, xtx_inv, k)
}

/// `panel_hc_cov_params`が使うHCの種類（`shared::covariance::HcVariant`と同型だがHC0を含まない、
/// FE/REともにHC0はスコープ外、`fe.rs`モジュールdoc「`cov_type`対応」参照）。HC2/HC3は各行の
/// レバレッジ`h`（FEは`leverage_full`、REは`shared::covariance::leverages`の素のレバレッジ）を
/// バリアントに持つため、呼び出し側が`variant`と`h`の組み合わせを誤ることはない。
pub(crate) enum PanelHcVariant<'a> {
    Hc1,
    Hc2(&'a [f64]),
    Hc3(&'a [f64]),
}

/// HC1〜HC3の係数分散共分散行列（k×k）。共有の`hc_scales`・`hc_meat`を使い、スコアに依存する
/// 小標本補正とレバレッジをFE/RE用に決めて渡す（`fe.rs`モジュールdoc「`cov_type`対応」参照）:
/// - HC1: `w_i = n/df_resid`
/// - HC2/HC3: `w_i`はバリアントが持つレバレッジ`h`ベース
pub(crate) fn panel_hc_cov_params(
    x: &Mat<f64>,
    residuals: &[f64],
    xtx_inv: &Mat<f64>,
    df_resid: usize,
    variant: PanelHcVariant<'_>,
) -> Result<Mat<f64>, CommonError> {
    let n = x.nrows();
    let resid = |i: usize| residuals[i];
    let scale = match variant {
        PanelHcVariant::Hc1 => HcScale::Hc1 {
            factor: (n as f64 / df_resid as f64).sqrt(),
        },
        PanelHcVariant::Hc2(h) => HcScale::Hc2 { leverage: h },
        PanelHcVariant::Hc3(h) => HcScale::Hc3 { leverage: h },
    };
    let row_scales = hc_scales(n, resid, scale)?;
    let psi_hat = hc_meat(x, &row_scales);
    Ok(sandwich(xtx_inv, &psi_hat))
}

/// クラスターロバスト係数分散共分散行列（k×k）。`shared::covariance::cluster_cov_params`と同じ
/// Stata流`(G/(G-1))×((n-1)/(n-K))`小標本補正を使う（fixest（R）・Stataの`xtreg`/
/// `reghdfe`と数値一致させるためで、linearmodels方式の`n/(n-extra_df-k)`は使わない。
/// `fe.rs`モジュールdoc「`cov_type`対応」参照）。`G`はこの関数が
/// `groups`から数える（`shared::covariance::cluster_cov_params`と同じ）。`K`（`(n-1)/(n-K)`の分母）は
/// 呼び出し側が決める`k_correction`引数で渡す——FEは固定効果ダミーとクラスター変数の
/// ネスト関係で決まるfixest固有のK計算（`fe_cluster_k_correction`）、REは
/// 単純に`df_model`（FEのような固定効果ダミーのネスト補正が不要、`re.rs`のモジュールdoc参照）。
pub(crate) fn panel_cluster_cov_params(
    x: &Mat<f64>,
    residuals: &[f64],
    xtx_inv: &Mat<f64>,
    n: usize,
    k: usize,
    groups: &GroupCodes,
    k_correction: usize,
) -> Mat<f64> {
    let (s_hat, n_groups) = cluster_meat(groups, k, |i, a| residuals[i] * (*x.get(i, a)));
    let correction = cluster_correction(n_groups, n, k_correction);
    let cov_uncorrected = xtx_inv * &s_hat * xtx_inv;
    Mat::from_fn(k, k, |i, j| correction * (*cov_uncorrected.get(i, j)))
}

/// `FeCovType::Dk`/`ReCovType::Dk`の`bandwidth`（`Option<f64>`）を実際に使う
/// バンド幅（`f64`）に解決する。
///
/// `Some(bw)`の場合は、カーネルが値を受けるか（`HacKernel::accepts_bandwidth`）、次に
/// `0 <= bw <= t - 1`かを検証してそのまま使う（`t`はユニークな時点数。NaNは範囲外）。`None`の
/// 場合は`linearmodels`の`DriscollKraay`と同じ経験則`floor(4*(t/100)^(2/9))`で自動計算する
/// （`fe.rs`モジュールdoc「Driscoll-Kraay型パネルHAC」参照。式は
/// `shared::covariance::default_hac_lags`でOLS・IVのHACと共有するが、引数が観測数`n`では
/// なく時点数`t`になる点が異なる）。
///
/// `t < 2`は`bandwidth`の値によらず`PanelError::InsufficientDkPeriods`で拒否する
/// （fixest型の`G/(G-1)`相当補正を導入したことに伴う前提条件。同エラーの
/// docコメント参照）。この関数がDK計算の全呼び出し経路（`fe/fit.rs`/`re/fit.rs`/
/// `re/hausman.rs`の`re_hausman_test`）の共通の入口になっているため、ここ一箇所で検証すれば足りる。
pub(crate) fn resolve_dk_bandwidth(
    kernel: HacKernel,
    bandwidth: Option<f64>,
    t: usize,
) -> Result<f64, PanelError> {
    if t < 2 {
        return Err(PanelError::InsufficientDkPeriods { t_periods: t });
    }
    match bandwidth {
        Some(bw) => {
            if !kernel.accepts_bandwidth(bw) {
                return Err(PanelError::DkBandwidthNotInteger { bandwidth: bw });
            }
            if !(0.0..=(t - 1) as f64).contains(&bw) {
                return Err(PanelError::InvalidDkBandwidth { bandwidth: bw, t });
            }
            // 範囲内なので`abs`は`-0.0`を`0.0`にするだけ（`dk_bandwidth_used`に符号を残さない）。
            Ok(bw.abs())
        }
        None => Ok(default_hac_lags(t) as f64),
    }
}

/// DKで同時Wald検定の対象となる係数の数`q`が、時点数`t_periods`で支えられることを
/// 検証する（`t_periods > q`）。理由は`PanelError::InsufficientDkPeriodsForInference`の
/// docコメント参照（`validate_cluster_count_covers_slopes`のDK版）。
///
/// `t_periods > q`でも係数間の悪条件で部分行列が数値的にほぼ特異になるケースは
/// 事前判定できないため、`wald_f_test`内の`ensure_well_conditioned_symmetric_matrix`が
/// backstopとして残る。`resolve_dk_bandwidth`（`t_periods >= 2`を保証）の後に呼ぶ前提で、
/// そのとき`q == 0`（検定対象なし）は常に`Ok`。
pub(crate) fn validate_dk_periods_cover_tested_coefficients(
    t_periods: usize,
    q: usize,
) -> Result<(), PanelError> {
    if t_periods <= q {
        return Err(PanelError::InsufficientDkPeriodsForInference { t_periods, q });
    }
    Ok(())
}

/// DKの共分散が`q`個の傾き係数を支えられるバンド幅かを検証する（`bandwidth`は
/// [`resolve_dk_bandwidth`]が返した値。条件は`HacKernel::rank_deficient_bandwidth_limit`で、
/// 系列の長さは時点数`t_periods`）。
///
/// # Errors
/// QSのバンド幅が大きすぎるとき`PanelError::DkQsBandwidthTooLarge`。
pub(crate) fn validate_dk_rank(
    kernel: HacKernel,
    bandwidth: f64,
    t_periods: usize,
    q: usize,
) -> Result<(), PanelError> {
    match kernel.rank_deficient_bandwidth_limit(bandwidth, t_periods, q) {
        Some(max_bandwidth) => Err(PanelError::DkQsBandwidthTooLarge {
            bandwidth,
            t_periods,
            dimensions: q,
            max_bandwidth,
        }),
        None => Ok(()),
    }
}

/// Driscoll-Kraay型パネルHAC共分散行列（k×k）。
///
/// `Ŝ = Σ_t ξ_t ξ_t' + Σ_{l>=1} w_l (ξ_t ξ_{t-l}' + ξ_{t-l} ξ_t')`
/// （重み`w_l`と使うラグは`kernel`と`bandwidth`が決める。`HacKernel`参照）をまず求め、
/// 最後に`(t_periods/(t_periods-1)) × ((n-1)/(n-k_correction)) × (X̃'X̃)⁻¹ Ŝ (X̃'X̃)⁻¹`に
/// スケールする（fixestの`vcov="DK"`と数値一致させるためで、linearmodels方式の
/// `n/df_resid`は使わない。fixestは時点数`t_periods`を
/// クラスター数`G`相当として扱い、`K.fixef="full"`が既定（クラスター変数が無いため
/// ネスト判定自体が発生しない）——`k_correction`は呼び出し側がFE/REそれぞれの
/// `df_model`をそのまま渡す。`panel_cluster_cov_params`の`G/(G-1)×(n-1)/(n-K)`と
/// 同型の式に、`G`を`t_periods`（`time`のユニークな時点数）に置き換えたものと理解できる）。
///
/// `time`のコード（`GroupCodes`、コード順＝時系列順、`TimeKeys`のdoc参照）で集計して
/// `ξ_t`（時点`t`でのクロスセクション和）を求める。
///
/// **`bandwidth <= t_periods - 1`が呼び出し元の`resolve_dk_bandwidth`から保証される**
/// （詳細は`fe.rs`モジュールdoc「Driscoll-Kraay型パネルHAC」参照）。Bartlettは上限の
/// `bandwidth == t_periods - 1`でも最終ラグ項`l = bandwidth`を含める標準の形で、この境界では
/// fixestと一致しない（`docs/spec/fe-spec.md`3.3節）。
///
/// ラグの加重和は`kernel_meat`が行列積（`Par::Seq`を明示）で求める（OLS・2SLS・GMMのNewey-West
/// HACと同じ。`.claude/rules/rust-style.md`「パフォーマンス」参照）。
pub(crate) fn panel_driscoll_kraay_cov_params(
    x: &Mat<f64>,
    residuals: &[f64],
    xtx_inv: &Mat<f64>,
    time: &GroupCodes,
    k_correction: usize,
    kernel: HacKernel,
    bandwidth: f64,
) -> Mat<f64> {
    let s_hat = panel_driscoll_kraay_meat(x, residuals, time, kernel, bandwidth);
    let scale = driscoll_kraay_scale(x.nrows(), time.n_groups(), k_correction);
    let cov_uncorrected = xtx_inv * &s_hat * xtx_inv;
    Mat::from_fn(x.ncols(), x.ncols(), |i, j| {
        scale * (*cov_uncorrected.get(i, j))
    })
}

/// DKの`Ŝ = Σ_t ξ_t ξ_t' + Σ_l w_l (…)`（`ξ_t = Σ_{i∈t} ε_i x_i`、小標本補正の前）。`x`の列数を`k`とする
/// `k×k`行列。係数の共分散（`x`は変換後の設計行列）にも、GMMのモーメント条件の分散（`x`は変換後の
/// 操作変数）にも使う。`bandwidth <= t_periods - 1`が前提（[`panel_driscoll_kraay_cov_params`]のdoc）。
pub(super) fn panel_driscoll_kraay_meat(
    x: &Mat<f64>,
    residuals: &[f64],
    time: &GroupCodes,
    kernel: HacKernel,
    bandwidth: f64,
) -> Mat<f64> {
    let k = x.ncols();
    let t_periods = time.n_groups();
    let time_indices = time.group_indices();

    let mut xi = Mat::<f64>::zeros(t_periods, k);
    for (row, indices) in time_indices.iter().enumerate() {
        for &i in indices {
            let e = residuals[i];
            for col in 0..k {
                *xi.get_mut(row, col) += e * (*x.get(i, col));
            }
        }
    }

    // `Ŝ = Σ_t ξ_t ξ_t' + Σ_l w_l (…)`は、時点を行とみなした`ξ`（コード順＝時系列順）への
    // カーネル和で、Bartlettなら OLS・2SLS・GMMのNewey-West HACと同じ`kernel_meat`。
    let time_order: Vec<usize> = (0..t_periods).collect();
    kernel_meat(t_periods, k, kernel, bandwidth, &time_order, |t, a| {
        *xi.get(t, a)
    })
}

/// DKの小標本補正 `T/(T-1) × (n-1)/(n-K)`。
pub(super) fn driscoll_kraay_scale(n: usize, t_periods: usize, k_correction: usize) -> f64 {
    (t_periods as f64 / (t_periods as f64 - 1.0)) * ((n as f64 - 1.0) / ((n - k_correction) as f64))
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::shared::covariance::{HcVariant, hc_cov_params, leverages};

    #[test]
    fn validate_dk_periods_cover_tested_coefficients_rejects_t_at_or_below_q() {
        // `rank(S) ≤ t-1`のため`t > q`が必要。`t == q`が境界（拒否）、`t == q + 1`は通す。
        assert_eq!(
            validate_dk_periods_cover_tested_coefficients(6, 6),
            Err(PanelError::InsufficientDkPeriodsForInference { t_periods: 6, q: 6 })
        );
        assert_eq!(
            validate_dk_periods_cover_tested_coefficients(6, 20),
            Err(PanelError::InsufficientDkPeriodsForInference {
                t_periods: 6,
                q: 20
            })
        );
        assert_eq!(validate_dk_periods_cover_tested_coefficients(6, 5), Ok(()));
        // 検定対象なし（FEの固定効果のみモデル）は常に通す。
        assert_eq!(validate_dk_periods_cover_tested_coefficients(2, 0), Ok(()));
    }

    // ── panel_driscoll_kraay_cov_params ────────────────────────────────────

    /// 1変数・各時点1観測の入力で、`bandwidth`ごとの未スケール`Ŝ`を標準Bartlettカーネルの
    /// 定義式どおりに素朴な二重ループで求める（`panel_driscoll_kraay_cov_params`の
    /// 行列積による実装とは独立な手計算）。`skip_last_lag`が真なら`l = bandwidth`の項を
    /// 落とす（fixestの`bandwidth == T-1`での挙動の再現）。
    fn naive_bartlett_meat(xi: &[f64], bandwidth: usize, skip_last_lag: bool) -> f64 {
        let t_periods = xi.len();
        let mut meat: f64 = xi.iter().map(|v| v * v).sum();
        for l in 1..=bandwidth {
            if skip_last_lag && l == bandwidth {
                continue;
            }
            let weight = 1.0 - (l as f64) / ((bandwidth + 1) as f64);
            let gamma: f64 = (l..t_periods).map(|t| xi[t] * xi[t - l]).sum();
            meat += 2.0 * weight * gamma;
        }
        meat
    }

    #[test]
    fn panel_cluster_cov_params_uses_k_for_the_meat_and_k_correction_for_the_scale() {
        // meatの次元は`k`（傾き係数の数）、小標本補正`(n-1)/(n-K)`の`K`は別引数`k_correction`。
        // 2つが取り違えられないよう、`k=1`・`k_correction=3`として手計算と比べる。
        // クラスター a={行0,行2}、b={行1,行3}、スコア s_i = e_i x_i。
        let x_values = [1.0, 2.0, -1.0, 0.5];
        let residuals = [0.5, -1.0, 2.0, 1.5];
        let x = Mat::from_fn(4, 1, |i, _| x_values[i]);
        let xtx_inv = Mat::from_fn(1, 1, |_, _| 0.25);
        let groups = GroupCodes::from_labels(&labels(&["a", "b", "a", "b"]));

        let cov = panel_cluster_cov_params(&x, &residuals, &xtx_inv, 4, 1, &groups, 3);

        let s_a = residuals[0] * x_values[0] + residuals[2] * x_values[2];
        let s_b = residuals[1] * x_values[1] + residuals[3] * x_values[3];
        let meat = s_a * s_a + s_b * s_b;
        let correction = (2.0 / 1.0) * ((4.0 - 1.0) / (4.0 - 3.0));
        let expected = correction * 0.25 * meat * 0.25;
        assert!((*cov.get(0, 0) - expected).abs() < 1e-12 * expected.abs());
    }

    #[test]
    fn panel_driscoll_kraay_cov_params_matches_naive_bartlett_for_every_bandwidth_up_to_t_minus_1()
    {
        // T=5の各時点に1観測を置き、`ξ_t = e_t·x_t`を既知の値にする。`(X̃'X̃)⁻¹ = 1`・
        // `K = 1`（スケールが`T/(T-1)`のみ）にして、`Ŝ`の定義式との直接比較にする。
        //
        // `bandwidth = T-1 = 4`（許容範囲の上限ちょうど）の最終ラグ項`l = 4`
        // （`ξ_4 ξ_0`、重み`1/5`）が含まれることを固定する。fixestの`cpp_driscoll_kraay`は
        // この境界で最大ラグを`T-2`に切り詰める（ラグの個数と最大ラグの取り違え）ため
        // 最終ラグ項を落とし、本実装とは一致しない。本実装は標準の定義どおり含める
        // （`docs/spec/fe-spec.md`3.3節）。`bandwidth <= T-2`ではfixestと一致する。
        let ids: Vec<String> = (0..5).map(|t| t.to_string()).collect();
        let time = GroupCodes::from_labels(&ids);
        let x_values = [1.0, -2.0, 0.5, 3.0, -1.5];
        let residuals = [0.7, 1.1, -0.4, 0.9, 2.0];
        let x = Mat::from_fn(5, 1, |i, _| x_values[i]);
        let xtx_inv = Mat::from_fn(1, 1, |_, _| 1.0);
        let xi: Vec<f64> = x_values
            .iter()
            .zip(&residuals)
            .map(|(x, e)| x * e)
            .collect();
        let scale = 5.0 / 4.0 * (4.0 / (5.0 - 1.0));

        for bandwidth in 0..=4 {
            let cov = panel_driscoll_kraay_cov_params(
                &x,
                &residuals,
                &xtx_inv,
                &time,
                1,
                HacKernel::Bartlett,
                bandwidth as f64,
            );
            let expected = scale * naive_bartlett_meat(&xi, bandwidth, false);
            assert!(
                (*cov.get(0, 0) - expected).abs() < 1e-12 * expected.abs().max(1.0),
                "bandwidth={bandwidth}: got {}, expected {expected}",
                *cov.get(0, 0)
            );
        }

        // 境界で最終ラグ項が寄与していること（落とした値とは異なること）を確かめる。
        // これが成り立たないと上のループが境界での項の有無を区別できない。
        let full = naive_bartlett_meat(&xi, 4, false);
        let dropped = naive_bartlett_meat(&xi, 4, true);
        assert!((full - dropped).abs() > 1e-6);
    }

    /// Parzen・QSの重みの定義式を、`HacKernel`を使わずに直接書いたもの。
    fn hand_weight(kernel: HacKernel, lag: usize, bandwidth: f64) -> f64 {
        match kernel {
            HacKernel::Parzen => {
                let z = lag as f64 / (bandwidth + 1.0);
                if z <= 0.5 {
                    1.0 - 6.0 * z * z + 6.0 * z * z * z
                } else {
                    2.0 * (1.0 - z) * (1.0 - z) * (1.0 - z)
                }
            }
            HacKernel::QuadraticSpectral => {
                let x = lag as f64 / bandwidth;
                let z = 6.0 * std::f64::consts::PI * x / 5.0;
                25.0 / (12.0 * std::f64::consts::PI.powi(2) * x * x) * (z.sin() / z - z.cos())
            }
            HacKernel::Bartlett => unreachable!("covered by naive_bartlett_meat"),
        }
    }

    /// Parzenは`bandwidth`まで、QSは`bandwidth > 0`なら全ラグ`T - 1`まで足す。どちらも
    /// `bandwidth = 0`はラグ0だけ。QSは非整数の`bandwidth`も`j/L`にそのまま使う。
    #[test]
    fn panel_driscoll_kraay_cov_params_matches_naive_parzen_and_quadratic_spectral() {
        let ids: Vec<String> = (0..5).map(|t| t.to_string()).collect();
        let time = GroupCodes::from_labels(&ids);
        let x_values = [1.0, -2.0, 0.5, 3.0, -1.5];
        let residuals = [0.7, 1.1, -0.4, 0.9, 2.0];
        let x = Mat::from_fn(5, 1, |i, _| x_values[i]);
        let xtx_inv = Mat::from_fn(1, 1, |_, _| 1.0);
        let xi: Vec<f64> = x_values
            .iter()
            .zip(&residuals)
            .map(|(x, e)| x * e)
            .collect();
        let scale = 5.0 / 4.0 * (4.0 / (5.0 - 1.0));

        let integers = [0.0, 1.0, 2.0, 3.0, 4.0];
        let cases = integers
            .map(|bandwidth| (HacKernel::Parzen, bandwidth))
            .into_iter()
            .chain(
                integers
                    .into_iter()
                    .chain([0.5, 2.5, 3.75])
                    .map(|bandwidth| (HacKernel::QuadraticSpectral, bandwidth)),
            );
        for (kernel, bandwidth) in cases {
            let last_lag = match kernel {
                HacKernel::QuadraticSpectral if bandwidth > 0.0 => 4,
                _ => bandwidth as usize,
            };
            let mut meat: f64 = xi.iter().map(|v| v * v).sum();
            for l in 1..=last_lag {
                let gamma: f64 = (l..5).map(|t| xi[t] * xi[t - l]).sum();
                meat += 2.0 * hand_weight(kernel, l, bandwidth) * gamma;
            }

            let cov = panel_driscoll_kraay_cov_params(
                &x, &residuals, &xtx_inv, &time, 1, kernel, bandwidth,
            );

            let expected = scale * meat;
            assert!(
                (*cov.get(0, 0) - expected).abs() < 1e-12 * expected.abs().max(1.0),
                "{kernel:?} bandwidth={bandwidth}: got {}, expected {expected}",
                *cov.get(0, 0)
            );
        }
    }

    // ── resolve_dk_bandwidth ───────────────────────────────────────────────

    #[test]
    fn resolve_dk_bandwidth_accepts_the_closed_range_up_to_t_minus_1() {
        for kernel in [
            HacKernel::Bartlett,
            HacKernel::Parzen,
            HacKernel::QuadraticSpectral,
        ] {
            for bandwidth in [0.0, 2.0, 5.0] {
                assert_eq!(
                    resolve_dk_bandwidth(kernel, Some(bandwidth), 6),
                    Ok(bandwidth)
                );
            }
            // `-0.0`は`0.0`として返す。
            let zero = resolve_dk_bandwidth(kernel, Some(-0.0), 6).unwrap();
            assert!(zero == 0.0 && zero.is_sign_positive());
            // 省略時は`floor(4*(6/100)^(2/9))`。
            assert_eq!(resolve_dk_bandwidth(kernel, None, 6), Ok(2.0));
            for bandwidth in [-1.0, 6.0, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(
                    resolve_dk_bandwidth(kernel, Some(bandwidth), 6),
                    Err(PanelError::InvalidDkBandwidth { bandwidth, t: 6 })
                );
            }
            assert!(matches!(
                resolve_dk_bandwidth(kernel, Some(f64::NAN), 6),
                Err(PanelError::InvalidDkBandwidth { .. })
            ));
        }
    }

    /// 非整数はQSだけが受ける。Bartlett・Parzenは、範囲外の非整数も「整数でない」と報告する。
    #[test]
    fn resolve_dk_bandwidth_accepts_a_fraction_only_for_quadratic_spectral() {
        for bandwidth in [0.5, 2.5, 4.999] {
            assert_eq!(
                resolve_dk_bandwidth(HacKernel::QuadraticSpectral, Some(bandwidth), 6),
                Ok(bandwidth)
            );
        }
        for kernel in [HacKernel::Bartlett, HacKernel::Parzen] {
            for bandwidth in [0.5, 2.5, 5.5, -1.5] {
                assert_eq!(
                    resolve_dk_bandwidth(kernel, Some(bandwidth), 6),
                    Err(PanelError::DkBandwidthNotInteger { bandwidth })
                );
            }
        }
        // 上限は`t - 1`で、`t - 1`と`t`の間の非整数はQSでも範囲外。
        assert_eq!(
            resolve_dk_bandwidth(HacKernel::QuadraticSpectral, Some(5.5), 6),
            Err(PanelError::InvalidDkBandwidth {
                bandwidth: 5.5,
                t: 6
            })
        );
    }

    // ── classical・HC1〜HC3 ────────────────────────────────────────────────

    #[test]
    fn panel_classical_and_hc_cov_params_match_the_hand_computed_values() {
        // `k=1`・`x=[1,2,3]`なので`(x'x)⁻¹ = 1/14`、meatは`Σ w_i x_i² e_i²`
        // （`x_i² e_i²`は`0.25, 4, 36`）。レバレッジは渡した値がそのまま使われる。
        let x = Mat::from_fn(3, 1, |i, _| (i + 1) as f64);
        let residuals = [0.5, -1.0, 2.0];
        let xtx_inv = Mat::from_fn(1, 1, |_, _| 1.0 / 14.0);
        let h = [0.5, 0.2, 0.75];
        let check = |cov: Mat<f64>, expected: f64| {
            let actual = *cov.get(0, 0);
            assert!(
                (actual - expected).abs() < 1e-12 * expected,
                "{actual} vs {expected}"
            );
        };

        // `σ̂² = SSR/df_resid`。
        check(
            panel_classical_cov_params(&xtx_inv, 5.25, 2, 1),
            5.25 / 2.0 / 14.0,
        );
        // HC1の補正は`n/df_resid`（`n/(n-k)`ではないので、`df_resid=1`で区別する）。
        for (variant, meat) in [
            (PanelHcVariant::Hc1, 3.0 * (0.25 + 4.0 + 36.0)),
            (
                PanelHcVariant::Hc2(&h),
                0.25 / 0.5 + 4.0 / 0.8 + 36.0 / 0.25,
            ),
            (
                PanelHcVariant::Hc3(&h),
                0.25 / 0.25 + 4.0 / 0.64 + 36.0 / 0.0625,
            ),
        ] {
            let cov = panel_hc_cov_params(&x, &residuals, &xtx_inv, 1, variant).unwrap();
            check(cov, meat / (14.0 * 14.0));
        }
    }

    /// `df_resid = n - k`で素のレバレッジを渡せば、固定効果の無い最小二乗の`hc_cov_params`と同じ。
    #[test]
    fn panel_hc_cov_params_reduces_to_the_plain_hc_covariance() {
        let regressor = [0.4, 1.3, 2.1, 2.9, 4.4];
        let x = Mat::from_fn(5, 2, |i, j| if j == 0 { 1.0 } else { regressor[i] });
        let residuals = [0.3, -0.6, 0.5, 0.1, -0.3];
        let residual_column = Mat::from_fn(5, 1, |i, _| residuals[i]);
        let xtx_inv = xtx_inverse(&x).unwrap();
        let h = leverages(&x, &xtx_inv);

        for (panel, plain) in [
            (PanelHcVariant::Hc1, HcVariant::Hc1),
            (PanelHcVariant::Hc2(&h), HcVariant::Hc2),
            (PanelHcVariant::Hc3(&h), HcVariant::Hc3),
        ] {
            let actual = panel_hc_cov_params(&x, &residuals, &xtx_inv, 3, panel).unwrap();
            let expected = hc_cov_params(&x, &residual_column, &xtx_inv, plain).unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    let (a, e) = (*actual.get(i, j), *expected.get(i, j));
                    assert!((a - e).abs() <= 1e-12 * e.abs(), "({i}, {j}): {a} vs {e}");
                }
            }
        }
    }
}
