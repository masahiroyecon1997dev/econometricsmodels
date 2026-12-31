//! C統計量（difference-in-Hansen統計量、GMM distance test）の計算コア。
//!
//! 同じ構造方程式`y = Xβ + u`（`X = [x_exog, x_endog]`）を、検定するモーメント条件`B`を含む操作変数
//! の集合`Z_full`と、含まない集合`Z_c`の2通りで推定し、Hansen Jの差を`χ²(|B|)`で検定する。
//! `B`は次の2種類（同時に指定してよい）:
//!
//! - **内生変数の外生性**: `x_endog`の一部`B₁`を自分自身の操作変数として`Z_full`に加える
//!   （`Z_full`は`B₁`を外生変数として扱ったモデルの操作変数）。
//! - **除外操作変数の直交性**: `instruments`の一部`B₂`を`Z_c`から外す（`Z_full`は元の全操作変数）。
//!
//! `Z_full = [x_exog, B₁, instruments]`、`Z_c = [x_exog, instruments \ B₂]`で、`B = B₁ ∪ B₂`。
//!
//! 手順（Hayashi 2000, pp. 218-221 と 232-234、Baum-Schaffer-Stillman 2003 の4.4節。linearmodelsの
//! `IVGMMResults.c_stat`と同じ）:
//!
//! 1. `Z_full`で2段階GMMを推定する。1段階目の重みは`(Z_full'Z_full)⁻¹`、2段階目は1段階目の残差から
//!    作ったモーメント共分散`S_e`（`weight`が決める。`gmm_type`・`cov_type`には依存しない）の逆行列。
//!    このときのHansen Jが`J_e`。
//! 2. `Z_c`に対応する`S_e`の部分行列`S_c`を取り、`S_c⁻¹`を重みに`Z_c`でGMM推定する（`S_e⁻¹`の
//!    部分行列ではない）。このときのHansen Jが`J_c`。
//! 3. `C = J_e − J_c`を`χ²(|B|)`で検定する。
//!
//! 両方のJが同じ`S_e`から作られるので`C ≥ 0`が保証される（丸め誤差で負になる分は0に丸める）。
//! `Z_c`が丁度識別なら`J_c = 0`で、`C = J_e`。`S`は`n`で割らない生の和で、Jも`n`で割らない
//! （`docs/spec/iv-spec.md`3.5節参照）。
//!
//! IVのGMM（`iv::gmm::compute_c_statistic`）と固定効果つきGMM（within変換後の行列を渡す）が共有する。
//! 行列だけを受け取り、`IvInput`・系統のエラー型には依存しない。倍率`s_scale`と完全適合の判定の受け渡しは
//! このファイルの`mod tests`で、推定量を通すテストは`iv/gmm/c_statistic/tests/`と
//! `panel/fe_iv/gmm/fit/tests/c_statistic.rs`にある。

use crate::shared::large_df::ChiSquare;
use faer::Mat;

use super::covariance::ResolvedHac;
use super::error::{ClusterSetting, CommonError};
use super::gmm::hansen_j_statistic;
use super::gmm_cue::CueModel;
use super::gmm_iteration::{
    GmmType, gmm_initial_step, gmm_iterate, gmm_point_estimate, validate_gmm_iteration_settings,
};
use super::gmm_weight::{WeightType, moment_covariance};
use super::group_codes::GroupCodes;
use super::validation::validate_cluster_groups;

/// 検定するモーメント条件。添字は昇順・重複なしで、`x_endog`・`instruments`の列の位置を指す。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CStatisticTarget {
    /// 外生性を検定する内生変数（`x_endog`の列の位置）。
    pub endog: Vec<usize>,
    /// 直交性を検定する除外操作変数（`instruments`の列の位置）。
    pub instruments: Vec<usize>,
}

/// C統計量の結果。
#[derive(Debug, Clone, PartialEq)]
pub struct CStatistic {
    /// C統計量`J_e − J_c`。
    pub statistic: f64,
    /// `χ²(df)`の上側確率。
    pub p_value: f64,
    /// 自由度（検定するモーメント条件の数。内生変数と操作変数の数の和）。
    pub df: usize,
    /// 検定するモーメント条件を含むモデルのHansen J（`J_e`）。
    pub j_with_tested: f64,
    /// 検定するモーメント条件を含まないモデルのHansen J（`J_c`）。丁度識別なら0。
    pub j_without_tested: f64,
}

/// [`gmm_c_statistic`]に渡す行列。列の役割は`IvInput`と同じ（固定効果つきGMMではwithin変換後の列）。
pub(crate) struct CStatisticMatrices<'a> {
    /// 被説明変数（n, 1）。
    pub y: &'a Mat<f64>,
    /// 外生の説明変数（n, k_exog）。
    pub x_exog: &'a Mat<f64>,
    /// 内生変数（n, k_endog）。
    pub x_endog: &'a Mat<f64>,
    /// 除外操作変数（n, q）。
    pub instruments: &'a Mat<f64>,
}

/// C統計量をCUEで計算するときのオプティマイザの設定（`GmmType::Cue`の`max_iter`・`tol`）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CueSettings {
    /// オプティマイザの反復の上限。
    pub max_iter: i64,
    /// 収束判定の閾値。
    pub tol: f64,
}

impl CueSettings {
    /// `GmmType::Cue`と同じ範囲を検証する（この型はフィールドが公開で、検証せずに作れる）。
    ///
    /// # Errors
    /// `validate_gmm_iteration_settings`と同じ（`InvalidGmmMaxIter`・`InvalidGmmTol`）。
    pub(crate) fn validate(&self) -> Result<(), CommonError> {
        validate_gmm_iteration_settings(self.max_iter, self.tol)
    }
}

/// [`gmm_c_statistic`]の系統ごとの設定。
pub(crate) struct CStatisticSettings<'a> {
    /// `S_e`の種類（`gmm_type`・`cov_type`には依存しない）。
    pub weight: &'a WeightType,
    /// `S_e`にかける正の倍率。`1.0`なら補正しない。点推定は重みのスカラー倍で変わらず、`J_e`・`J_c`だけが
    /// `1 / s_scale`倍になる（固定効果つきGMMが、`Cluster`以外の重みで吸収した効果を補正し、`S`を
    /// `n/(n − neffects)`倍するために使う）。
    pub s_scale: f64,
    /// `Some`ならCUE版（`J_e`・`J_c`を`Z_full`・`Z_c`でのCUEの最小値にする）。`None`は2段階GMM。
    pub cue: Option<CueSettings>,
    /// 初期推定（`Z_full`の1段階GMM）の係数と残差の平方和から、構造残差が完全適合か。`S_e`が0に近い
    /// 行列になり、Jが丸め誤差から作られた無意味な値になる前に未定義とするため、系統ごとの判定を渡す。
    pub is_perfect_fit: &'a dyn Fn(&Mat<f64>, f64) -> bool,
}

/// `target`だけで決まる検査（`k_endog`・`q`は内生変数と除外操作変数の数）。行列を作る前に、列数だけで
/// 呼べる（固定効果つきGMMは、重いwithin変換より前に呼ぶ）。[`gmm_c_statistic`]も同じ検査を行う。
///
/// # Errors
/// - `CommonError::CStatisticNothingToTest`: `target`が空。
/// - `CommonError::CStatisticTooManyTestedInstruments`: 外した後の除外操作変数が内生変数の数より少ない。
/// - `target`の添字が範囲外・重複（呼び出し側の誤りで、`CommonError::Internal`）。
pub(crate) fn validate_c_statistic_target(
    target: &CStatisticTarget,
    k_endog: usize,
    q: usize,
) -> Result<(), CommonError> {
    if target.endog.is_empty() && target.instruments.is_empty() {
        return Err(CommonError::CStatisticNothingToTest);
    }
    validate_positions(&target.endog, k_endog, "x_endog")?;
    validate_positions(&target.instruments, q, "instruments")?;
    if q - target.instruments.len() < k_endog {
        return Err(CommonError::CStatisticTooManyTestedInstruments {
            n_tested: target.instruments.len(),
            n_instruments: q,
            n_endog: k_endog,
        });
    }
    Ok(())
}

/// C統計量を計算する。定義は上のモジュールdoc。
///
/// # Errors
///
/// - `CommonError::InvalidGmmMaxIter`・`InvalidGmmTol`: `settings.cue`が範囲外（他の検査より先）。
/// - `CommonError::CStatisticNothingToTest`: `target`が空。
/// - `CommonError::CStatisticTooManyTestedInstruments`: 外した後の除外操作変数が内生変数の数より少ない。
/// - `CommonError::CStatisticUndefined`: 必要な行列が特異（操作変数の共線、完全フィット、モーメント
///   共分散のランク落ち。クラスター数が`Z_full`の列数に足りない（CUEは`Z_full`の列数以下の）
///   場合を含む）。
/// - `weight`の設定の誤り（クラスター列が無い・行数が合わない・HACのバンド幅が範囲外）。HACの
///   `time_order`の長さは`n`と一致している前提（`engine_pybind`が保証する。`gmm_iterate`と同じ）。
/// - `target`の添字が範囲外・重複（呼び出し側の誤りで、`CommonError::Internal`）。
pub(crate) fn gmm_c_statistic(
    matrices: &CStatisticMatrices<'_>,
    target: &CStatisticTarget,
    settings: &CStatisticSettings<'_>,
) -> Result<CStatistic, CommonError> {
    super::parallelism::ensure_serial();

    let CStatisticMatrices {
        y,
        x_exog,
        x_endog,
        instruments,
    } = matrices;
    let n = y.nrows();
    let (k_exog, k_endog, q) = (x_exog.ncols(), x_endog.ncols(), instruments.ncols());
    if let Some(cue) = &settings.cue {
        cue.validate()?;
    }
    validate_c_statistic_target(target, k_endog, q)?;
    let df = target.endog.len() + target.instruments.len();

    // Z_full = [x_exog, B₁, instruments]。Z_cは、その列のうちB₂を除いたもの。
    let m_endog = target.endog.len();
    let z_full = Mat::from_fn(n, k_exog + m_endog + q, |i, j| {
        if j < k_exog {
            *x_exog.get(i, j)
        } else if j < k_exog + m_endog {
            *x_endog.get(i, target.endog[j - k_exog])
        } else {
            *instruments.get(i, j - k_exog - m_endog)
        }
    });
    let kept: Vec<usize> = (0..k_exog)
        .chain(
            (0..q)
                .filter(|j| !target.instruments.contains(j))
                .map(|j| k_exog + m_endog + j),
        )
        .collect();
    let z_restricted = Mat::from_fn(n, kept.len(), |i, a| *z_full.get(i, kept[a]));
    let x = Mat::from_fn(n, k_exog + k_endog, |i, j| {
        if j < k_exog {
            *x_exog.get(i, j)
        } else {
            *x_endog.get(i, j - k_exog)
        }
    });

    // CUEの`J_e`は、`S_e`のモーメントの行列が正方（`G == l_full`）だと係数に依らず`G`になる。
    let min_clusters = z_full.ncols() + usize::from(settings.cue.is_some());
    let prepared = prepare_weight(settings.weight, n, min_clusters, z_full.ncols())?;
    let ztz = z_full.transpose() * &z_full;

    let (j_with_tested, j_without_tested) = if let Some(cue) = &settings.cue {
        // CUE: `J_e`・`J_c`を、それぞれ`Z_full`・`Z_c`でのCUEの最小値にする。`S_c(β)`は`S_e(β)`の
        // 部分行列（`Z_c`で`S`を作れば同じ）なので、全ての`β`で`J_e(β) ≥ J_c(β)`、よって`C ≥ 0`。
        let minimum = |z: &Mat<f64>| -> Result<(f64, Mat<f64>), CommonError> {
            let step = gmm_initial_step(z, &x, y).map_err(undefined_if_singular)?;
            let ssr0: f64 = (0..n).map(|i| (*step.residuals.get(i, 0)).powi(2)).sum();
            if (settings.is_perfect_fit)(&step.beta, ssr0) {
                return Err(CommonError::CStatisticUndefined);
            }
            let gmm_type = GmmType::Cue {
                weight: settings.weight.clone(),
                max_iter: cue.max_iter,
                tol: cue.tol,
            };
            let iteration = gmm_iterate(
                &gmm_type,
                Some(settings.weight),
                prepared.cluster,
                z,
                &x,
                y,
                &step.ztz,
                step.solution,
                step.beta,
                step.residuals,
                step.classical_s,
            )
            .map_err(undefined_if_singular)?;
            // 最小化に失敗した`J`は上に外れた値で、差が意味を持たない。
            if !iteration.converged {
                return Err(CommonError::CStatisticUndefined);
            }
            let j = iteration
                .solution
                .hansen_j_statistic(&iteration.residuals, settings.s_scale);
            Ok((j, iteration.beta))
        };
        let (j_with_tested, beta_e) = minimum(&z_full)?;
        let j_without_tested = if kept.len() == x.ncols() {
            0.0
        } else {
            let (j_found, _) = minimum(&z_restricted)?;
            // 最小化は局所解で止まりうるので、`β̂_e`での`J_c`（`J_e(β̂_e) ≥ J_c(β̂_e)`）を上限にする。
            // これで`J_c`が`J_e`を超えることはなく、`C ≥ 0`が局所解でも保たれる。
            let ztz_c = z_restricted.transpose() * &z_restricted;
            let model = CueModel {
                classical_z_tilde: std::cell::OnceCell::new(),
                weight_type: settings.weight,
                cluster: prepared.cluster,
                hac: prepared.hac.as_ref(),
                z: &z_restricted,
                x: &x,
                y,
                ztz: &ztz_c,
            };
            let beta_values: Vec<f64> = (0..beta_e.nrows()).map(|j| *beta_e.get(j, 0)).collect();
            let j_at_beta_e = model.objective(&beta_values)? / settings.s_scale;
            j_found.min(j_at_beta_e)
        };
        (j_with_tested, j_without_tested)
    } else {
        // 1. Z_fullで2段階GMM: 1段階目の残差からS_eを作り、J_eを求める。
        let beta0 = gmm_point_estimate(&z_full, &x, y, &ztz).map_err(undefined_if_singular)?;
        let residuals0 = *y - &x * &beta0;
        let ssr0: f64 = (0..n).map(|i| (*residuals0.get(i, 0)).powi(2)).sum();
        if (settings.is_perfect_fit)(&beta0, ssr0) {
            return Err(CommonError::CStatisticUndefined);
        }
        let mut s_e = moment_covariance(
            settings.weight,
            prepared.cluster,
            prepared.hac.as_ref(),
            &z_full,
            &residuals0,
            &ztz,
        )?;
        if settings.s_scale != 1.0 {
            s_e = Mat::from_fn(s_e.nrows(), s_e.ncols(), |i, j| {
                settings.s_scale * *s_e.get(i, j)
            });
        }
        let beta_e = gmm_point_estimate(&z_full, &x, y, &s_e).map_err(undefined_if_singular)?;
        let j_with_tested = hansen_j(&z_full, &(*y - &x * &beta_e), &s_e)?;

        // 2. S_eの部分行列S_cを重みにZ_cで推定し、J_cを求める。Z_cが丁度識別ならモーメント条件を
        //    すべて0にできるのでJ_c = 0（推定せず厳密に0を返す）。
        let j_without_tested = if kept.len() == x.ncols() {
            0.0
        } else {
            let s_c = Mat::from_fn(kept.len(), kept.len(), |a, b| *s_e.get(kept[a], kept[b]));
            let beta_c =
                gmm_point_estimate(&z_restricted, &x, y, &s_c).map_err(undefined_if_singular)?;
            hansen_j(&z_restricted, &(*y - &x * &beta_c), &s_c)?
        };
        (j_with_tested, j_without_tested)
    };

    // 3. 共通のSなので差は理論上非負。丸め誤差の分だけ負になりうる。
    let statistic = (j_with_tested - j_without_tested).max(0.0);
    // `df >= 1`（上で空の`target`を弾いている）なので`ChiSquare::new`は失敗しない。
    let p_value = ChiSquare::new(df as f64)
        .map_err(|_| {
            CommonError::internal("the degrees of freedom of the C statistic are invalid")
        })?
        .sf(statistic);
    Ok(CStatistic {
        statistic,
        p_value,
        df,
        j_with_tested,
        j_without_tested,
    })
}

/// 添字が範囲内・昇順・重複なしであること（呼び出し側が保証する前提の検査）。
fn validate_positions(positions: &[usize], len: usize, what: &str) -> Result<(), CommonError> {
    let valid = positions.windows(2).all(|w| w[0] < w[1]) && positions.iter().all(|&p| p < len);
    if valid {
        Ok(())
    } else {
        Err(CommonError::internal(format!(
            "the tested positions in {what} must be increasing and below {len}"
        )))
    }
}

/// `S`の組み立てに要る前処理（`weight`に応じたクラスターのコードか、HACのカーネル・バンド幅・時系列順）。
struct PreparedWeight<'a> {
    cluster: Option<&'a GroupCodes>,
    hac: Option<ResolvedHac>,
}

/// `weight`から前処理を1度だけ作る（`time_order`の長さは`n`と一致している前提）。
///
/// クラスターは`S_e`（`l_full`×`l_full`）が`rank(S_e) ≤ G`なので、`G < l_full`は構造的に特異で、
/// 数値的な特異の検出に任せず未定義にする（`Z_full`は常に過剰識別なので丁度識別の補正は要らない）。
/// CUEは`G == l_full`も退化する（`validate_weight_type`参照）ので、呼び出し側が方式に応じた下限を
/// `min_clusters`で渡す。`Z_c`は`Z_full`より列が少ないので、この下限で足りる。HACのQSも、`n_moments`
/// （`l_full`）を支えられないバンド幅は未定義にする。
fn prepare_weight(
    weight: &WeightType,
    n: usize,
    min_clusters: usize,
    n_moments: usize,
) -> Result<PreparedWeight<'_>, CommonError> {
    let mut prepared = PreparedWeight {
        cluster: None,
        hac: None,
    };
    match weight {
        WeightType::Classical | WeightType::Robust => {}
        WeightType::Cluster { groups } => {
            let groups = groups.as_ref().ok_or(CommonError::MissingClusterColumn {
                setting: ClusterSetting::GmmWeightType,
            })?;
            let n_groups = validate_cluster_groups(groups, n, ClusterSetting::GmmWeightType)?;
            if n_groups < min_clusters {
                return Err(CommonError::CStatisticUndefined);
            }
            prepared.cluster = Some(groups);
        }
        WeightType::Hac {
            kernel,
            bandwidth,
            time_order,
        } => {
            let hac = ResolvedHac::new(*kernel, *bandwidth, time_order, n)?;
            // QSのバンド幅が大きく`S_e`の実効的なランクが`l_full`以下なら、クラスター数の不足と同じく未定義。
            if hac
                .kernel
                .rank_deficient_bandwidth_limit(hac.bandwidth, n, n_moments)
                .is_some()
            {
                return Err(CommonError::CStatisticUndefined);
            }
            prepared.hac = Some(hac);
        }
    }
    Ok(prepared)
}

/// 行列の特異性による失敗は、C統計量が定義できないことを表す。それ以外はそのまま返す。
fn undefined_if_singular(err: CommonError) -> CommonError {
    match err {
        CommonError::NearSingularMatrix { .. } => CommonError::CStatisticUndefined,
        other => other,
    }
}

/// `shared::gmm::hansen_j_statistic`の結果が有限でないときや`S`が正定値でないときは未定義。
fn hansen_j(z: &Mat<f64>, residuals: &Mat<f64>, s: &Mat<f64>) -> Result<f64, CommonError> {
    hansen_j_statistic(z, residuals, s)
        .ok()
        .filter(|j| j.is_finite())
        .ok_or(CommonError::CStatisticUndefined)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const N: usize = 40;

    /// 決定的な疑似データ。外生変数1個・内生変数1個・除外操作変数3個（内生変数は操作変数と誤差の両方に依存）。
    fn data() -> [Mat<f64>; 4] {
        let noise = |r: usize, k: f64| (r as f64 * k).sin();
        let instruments = Mat::from_fn(N, 3, |r, j| noise(r, 1.1 + 0.7 * j as f64));
        let x_exog = Mat::from_fn(N, 1, |r, _| noise(r, 0.37));
        let x_endog = Mat::from_fn(N, 1, |r, _| {
            0.6 * instruments.get(r, 0) + 0.5 * instruments.get(r, 1) + noise(r, 2.9)
        });
        let y = Mat::from_fn(N, 1, |r, _| {
            0.8 * x_exog.get(r, 0) + 0.5 * x_endog.get(r, 0) + noise(r, 4.3)
        });
        [y, x_exog, x_endog, instruments]
    }

    fn run(
        s_scale: f64,
        is_perfect_fit: &dyn Fn(&Mat<f64>, f64) -> bool,
        target: &CStatisticTarget,
    ) -> Result<CStatistic, CommonError> {
        let [y, x_exog, x_endog, instruments] = data();
        gmm_c_statistic(
            &CStatisticMatrices {
                y: &y,
                x_exog: &x_exog,
                x_endog: &x_endog,
                instruments: &instruments,
            },
            target,
            &CStatisticSettings {
                weight: &WeightType::Robust,
                s_scale,
                cue: None,
                is_perfect_fit,
            },
        )
    }

    fn target(endog: &[usize], instruments: &[usize]) -> CStatisticTarget {
        CStatisticTarget {
            endog: endog.to_vec(),
            instruments: instruments.to_vec(),
        }
    }

    /// `S_e`を`c`倍すると、点推定は変わらず`J_e`・`J_c`・`C`が`1/c`倍になる。自由度は変わらない。
    #[test]
    fn scaling_s_divides_the_statistics_and_keeps_the_degrees_of_freedom() {
        let never = |_: &Mat<f64>, _: f64| false;
        for target in [target(&[0], &[]), target(&[], &[2]), target(&[0], &[1])] {
            let base = run(1.0, &never, &target).unwrap();
            let scaled = run(2.5, &never, &target).unwrap();
            assert!(base.j_with_tested > 0.0 && base.j_without_tested > 0.0);
            for (got, want, what) in [
                (scaled.j_with_tested, base.j_with_tested, "J_e"),
                (scaled.j_without_tested, base.j_without_tested, "J_c"),
                (scaled.statistic, base.statistic, "C"),
            ] {
                assert!(
                    (got * 2.5 - want).abs() <= 1e-9 * want.abs(),
                    "{target:?} {what}: {got} vs {want} / 2.5"
                );
            }
            assert_eq!(scaled.df, base.df);
        }
    }

    /// 完全適合の判定には、初期推定の係数（`k × 1`）と残差の平方和が渡され、`true`なら未定義になる。
    #[test]
    fn the_perfect_fit_check_receives_the_initial_estimate_and_makes_the_statistic_undefined() {
        let seen = Cell::new((0_usize, -1.0_f64));
        let always = |beta0: &Mat<f64>, ssr0: f64| {
            assert_eq!(beta0.ncols(), 1);
            seen.set((beta0.nrows(), ssr0));
            true
        };
        let err = run(1.0, &always, &target(&[], &[2])).unwrap_err();
        assert_eq!(err, CommonError::CStatisticUndefined);
        let (k, ssr0) = seen.get();
        assert_eq!(k, 2);
        assert!(ssr0 > 0.0 && ssr0.is_finite());
    }
}
