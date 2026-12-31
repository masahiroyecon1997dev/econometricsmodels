//! `cov_type`別の共分散行列と推論の自由度を求める入口`panel_cov_params`。FE/REの違いは
//! `PanelStructure`で選ぶ。

use faer::Mat;

use super::cov_params::{
    PanelHcVariant, panel_classical_cov_params, panel_cluster_cov_params,
    panel_driscoll_kraay_cov_params, panel_hc_cov_params, resolve_dk_bandwidth,
    validate_dk_periods_cover_tested_coefficients, validate_dk_rank,
};
use super::cov_type::PanelCovType;
use super::error::{PanelDimension, PanelError};
use super::fe_adjustment::{
    DummyLeverageCache, fe_cluster_k_correction, leverage_full, two_group_split_is_degenerate,
};
use super::time_keys::TimeKeys;
use crate::shared::covariance::leverages;
use crate::shared::error::ClusterSetting;
use crate::shared::error_catalog::Stage;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;
use crate::shared::validation::{validate_cluster_count_covers_slopes, validate_cluster_groups};

/// 設計行列の変換の違い（FE固有の補正を使うか）。`panel_cov_params`が`cov_type`別の補正を
/// 切り替える。
#[derive(Clone, Copy)]
pub(crate) enum PanelStructure<'a> {
    /// FE: within変換後の設計行列には吸収した固定効果ダミーが無い。HC2/HC3のレバレッジは
    /// LSDV相当の`leverage_full`、クラスターのKはfixest流のネスト判定（`fe_cluster_k_correction`）、
    /// 2グループ退化（`DegenerateClusterTwoGroups`・`DegenerateDkTwoPeriods`）の検査を行う。
    FixedEffects {
        /// 吸収した効果の次元（`effects`の順。1つ目が`PanelCovInput::entity`と同じ個体で、1-wayは
        /// 個体のみ、2-wayは個体と時点、高次元は全ての列）。
        levels: &'a [&'a GroupCodes],
        /// HC2/HC3のダミーのレバレッジの置き場。同じ`levels`の回帰で使い回す。
        dummy_leverage: &'a DummyLeverageCache,
    },
    /// RE: 変換済み設計行列に省略された固定効果ダミーが無い。素のレバレッジ、クラスターのK
    /// は`df_model`、退化検査は不要。
    RandomEffects,
}

/// [`panel_cov_params`]の入力。FE（within変換後）・RE（θ変換後）・FEIV（`X̂`と構造残差）が
/// 同じ形で渡せるよう、計算に使う材料だけを借用で持つ。
///
/// `x`・`xtx_inv`・`residuals`は同じ回帰のものでなければならない。FE・REは変換後の設計行列`X̃`・
/// `(X̃'X̃)⁻¹`・その回帰の残差。2SLSに基づくFEIVは設計行列に`X̂`（変換後の外生変数と第一段階の
/// 予測値）、`xtx_inv`に`(X̂'X̂)⁻¹`、`residuals`に構造残差`y - Xβ̂`（実際の内生変数`X`を使う。
/// 第二段階の残差`y - X̂β̂`ではない）を渡す。操作変数も`entity`（2-wayは`time`）の同じ
/// `WithinTransform`で変換しておくこと（`FixedEffects`の2グループ退化の検査は、変換後の列が各水準内で
/// 和ゼロになる前提に立つ）。
pub(crate) struct PanelCovInput<'a> {
    /// 変換後の設計行列（n, k）。
    pub(crate) x: &'a Mat<f64>,
    /// `x`に対応する残差。`cov_type=Classical`の`σ̂² = Σr²/df_resid`もここから求める。
    pub(crate) residuals: &'a [f64],
    /// `(X'X)⁻¹`（k, k）。
    pub(crate) xtx_inv: &'a Mat<f64>,
    pub(crate) df_resid: usize,
    /// モデルの自由度（FEは`k + neffects`、REは係数の数）。DKとクラスターの小標本補正のKの既定値。
    pub(crate) df_model: usize,
    /// ロバスト検定（F検定）の対象になる傾き係数の数`q`（FEは`k`、REは定数項を除く`k - 1`）。
    /// クラスター数・時点数が`q`を超えるかの事前検証に使う。
    pub(crate) n_slopes: usize,
    /// 傾き係数のF検定をするか。`false`なら、クラスター数・時点数が`n_slopes`を超えるかの事前検証
    /// （F検定のための検査）を省き、標準誤差だけを計算する（FEIVの第一段階は、F検定をしないときに
    /// クラスター数が少なくても標準誤差は求める。IV本体と同じ）。標準誤差そのものに関わる検査
    /// （`G >= 2`・2グループ退化）は残す。FE・REの`fit()`は`true`。
    pub(crate) tests_slopes: bool,
    /// `effects`の1つ目の列名。`Cluster { groups: None }`のエラーの案内に載せるだけで、
    /// 計算には使わない。
    pub(crate) entity_name: &'a str,
    pub(crate) structure: PanelStructure<'a>,
}

/// [`panel_cov_params`]の結果。
pub(crate) struct PanelCov {
    pub(crate) cov_params: Mat<f64>,
    /// t検定・信頼区間・F検定の自由度。`Cluster`は`G-1`、`Dk`は`t_periods-1`
    /// （fixestの`ssc()`既定`t.df="min"`）、それ以外は`df_resid`。標準誤差のスケールに使う
    /// `K`とは別軸の値。
    pub(crate) df_inference: usize,
    /// `Dk`のとき実際に使われたバンド幅。`Dk`以外では`None`。
    pub(crate) dk_bandwidth_used: Option<f64>,
    /// `Cluster`のとき、クラスター数`G`（`df_inference + 1`）。`Cluster`以外では`None`。
    pub(crate) n_clusters: Option<usize>,
}

/// [`check_cov_requirements`]の材料。同名のフィールドの意味は[`PanelCovInput`]と同じ。
pub(crate) struct CovRequirements<'a> {
    pub(crate) n: usize,
    pub(crate) df_model: usize,
    pub(crate) n_slopes: usize,
    pub(crate) tests_slopes: bool,
    pub(crate) entity_name: &'a str,
    pub(crate) structure: PanelStructure<'a>,
    /// DKの時点数が足りないときに付ける、傾き係数の同時検定の段階（F検定かWald検定）。
    pub(crate) overall_test: Stage,
}

/// `cov_type`がデータの大きさに依る要件（クラスターの指定・クラスター数・時点数・DKのバンド幅の範囲・
/// 2グループの退化）を満たすかだけを検査する。残差を使わないので最小二乗より前に呼べる。要件の違反を
/// 特異行列・完全適合より先に報告するために使う。検査は[`panel_cov_params`]・`panel_moment_covariance`と
/// 同じ`cluster_setup`・`dk_setup`。それ以外の`cov_type`は何もしない。
///
/// # Errors
/// [`panel_cov_params`]の`Cluster`・`Dk`のエラーと同じ。
pub(crate) fn check_cov_requirements(
    cov_type: &PanelCovType,
    requirements: CovRequirements<'_>,
) -> Result<(), PanelError> {
    let CovRequirements {
        n,
        df_model,
        n_slopes,
        tests_slopes,
        entity_name,
        structure,
        overall_test,
    } = requirements;
    match cov_type {
        PanelCovType::Classical | PanelCovType::Hc1 | PanelCovType::Hc2 | PanelCovType::Hc3 => {
            Ok(())
        }
        PanelCovType::Cluster { groups } => cluster_setup(
            groups.as_ref(),
            entity_name,
            n,
            df_model,
            n_slopes,
            tests_slopes,
            structure,
        )
        .map(drop),
        PanelCovType::Dk {
            kernel,
            bandwidth,
            time,
        } => dk_setup(
            time,
            (*kernel, *bandwidth),
            n,
            n_slopes,
            tests_slopes,
            structure,
            overall_test,
        )
        .map(drop),
    }
}

/// `cov_type`に応じたパネル手法の係数分散共分散行列と推論の自由度。FE・REの`fit()`が共有する
/// （`FeCovType`・`ReCovType`は[`PanelCovType`]の別名）。計算式そのものは
/// `panel_{classical,hc,cluster,driscoll_kraay}_cov_params`が持ち、ここは`cov_type`ごとの
/// 事前検証・補正の選択・自由度の切り替えだけを担う。`structure`で渡すFE固有の補正は
/// `fe.rs`モジュールdoc「`cov_type`対応」参照。
///
/// # Errors
/// - `Cluster`: `groups`が`None`なら`ClusterColumnRequired`、長さ不一致・`G < 2`・`G <= q`（`validate_cluster_groups`・
///   `validate_cluster_count_covers_slopes`）、FEの`G=2`退化は`DegenerateClusterTwoGroups`
/// - `Dk`: 時点列の長さ不一致は`IdentifierDimensionMismatch`、バンド幅・時点数の不正
///   （`resolve_dk_bandwidth`・`validate_dk_periods_cover_tested_coefficients`）、FEの時点2つの
///   退化は`DegenerateDkTwoPeriods`
pub(crate) fn panel_cov_params(
    cov_type: &PanelCovType,
    input: &PanelCovInput<'_>,
) -> Result<PanelCov, PanelError> {
    let PanelCovInput {
        x,
        residuals,
        xtx_inv,
        df_resid,
        df_model,
        n_slopes,
        tests_slopes,
        entity_name,
        structure,
    } = *input;
    let n = x.nrows();
    let k = x.ncols();
    let plain = |cov_params: Mat<f64>| PanelCov {
        cov_params,
        df_inference: df_resid,
        dk_bandwidth_used: None,
        n_clusters: None,
    };

    match cov_type {
        // FEの`Q`を作らない経路（`fe/fit.rs`の`skips_q`）は、この枝と同じ式（`panel_classical_cov_params`）を
        // `x`なしで直接呼ぶ。この枝を変えるときは、そちらも合わせる。
        PanelCovType::Classical => {
            let ssr: f64 = residuals.iter().map(|r| r * r).sum();
            Ok(plain(panel_classical_cov_params(xtx_inv, ssr, df_resid, k)))
        }
        PanelCovType::Hc1 => Ok(plain(panel_hc_cov_params(
            x,
            residuals,
            xtx_inv,
            df_resid,
            PanelHcVariant::Hc1,
        )?)),
        PanelCovType::Hc2 | PanelCovType::Hc3 => {
            let h_plain = leverages(x, xtx_inv);
            let h = match structure {
                PanelStructure::FixedEffects {
                    levels,
                    dummy_leverage,
                } => leverage_full(&h_plain, levels, n, dummy_leverage)?,
                PanelStructure::RandomEffects => h_plain,
            };
            let variant = if matches!(cov_type, PanelCovType::Hc2) {
                PanelHcVariant::Hc2(&h)
            } else {
                PanelHcVariant::Hc3(&h)
            };
            Ok(plain(panel_hc_cov_params(
                x, residuals, xtx_inv, df_resid, variant,
            )?))
        }
        PanelCovType::Cluster { groups } => {
            let ClusterSetup {
                group_codes,
                n_groups,
                k_correction,
            } = cluster_setup(
                groups.as_ref(),
                entity_name,
                n,
                df_model,
                n_slopes,
                tests_slopes,
                structure,
            )?;
            let cov_params =
                panel_cluster_cov_params(x, residuals, xtx_inv, n, k, group_codes, k_correction);
            Ok(PanelCov {
                cov_params,
                df_inference: n_groups - 1,
                dk_bandwidth_used: None,
                n_clusters: Some(n_groups),
            })
        }
        PanelCovType::Dk {
            kernel,
            bandwidth,
            time: dk_time,
        } => {
            let DkSetup {
                time_codes,
                t_periods,
                bandwidth: bw,
            } = dk_setup(
                dk_time,
                (*kernel, *bandwidth),
                n,
                n_slopes,
                tests_slopes,
                structure,
                Stage::OverallFTest,
            )?;
            // fixestのDKは`K.fixef="full"`が既定（クラスター変数が無くネスト判定自体が発生しない、
            // `fe_cluster_k_correction`のdocコメント参照）。`K=df_model`をそのまま使う。
            let cov_params = panel_driscoll_kraay_cov_params(
                x, residuals, xtx_inv, time_codes, df_model, *kernel, bw,
            );
            Ok(PanelCov {
                cov_params,
                df_inference: t_periods - 1,
                dk_bandwidth_used: Some(bw),
                n_clusters: None,
            })
        }
    }
}

/// `Cluster`の事前検証と、小標本補正の`K`。[`panel_cov_params`]と`panel_moment_covariance`が共有する。
pub(super) struct ClusterSetup<'a> {
    pub(super) group_codes: &'a GroupCodes,
    pub(super) n_groups: usize,
    /// `(n-1)/(n-K)`の`K`。FEはfixest流のネスト判定（`fe_cluster_k_correction`）、REは`df_model`。
    pub(super) k_correction: usize,
}

/// `Cluster`の検証（グループの指定・長さ・`G >= 2`・`G > q`・FEの`G=2`退化）と補正の`K`を決める。
/// `n_slopes`は検定する傾き係数の数`q`。
///
/// # Errors
/// [`panel_cov_params`]の`Cluster`のエラーと同じ。
pub(super) fn cluster_setup<'a>(
    groups: Option<&'a GroupCodes>,
    entity_name: &str,
    n: usize,
    df_model: usize,
    n_slopes: usize,
    tests_slopes: bool,
    structure: PanelStructure<'_>,
) -> Result<ClusterSetup<'a>, PanelError> {
    // クラスターは明示指定だけ。`effects`の列を暗黙に使わない。
    let group_codes = groups.ok_or_else(|| PanelError::ClusterColumnRequired {
        setting: ClusterSetting::CovType,
        example: entity_name.to_string(),
    })?;
    let n_groups = validate_cluster_groups(group_codes, n, ClusterSetting::CovType)?;
    if tests_slopes {
        validate_cluster_count_covers_slopes(n_groups, n_slopes)?;
    }
    let k_correction = match structure {
        PanelStructure::FixedEffects { levels, .. } => {
            // F検定をするなら、直前の`G > q`により、ここで`G=2`なら`q`は高々1。
            if n_slopes >= 1 && n_groups == 2 && two_group_split_is_degenerate(levels, group_codes)
            {
                return Err(PanelError::DegenerateClusterTwoGroups);
            }
            fe_cluster_k_correction(levels, df_model, n_slopes, group_codes)
        }
        // REは固定効果ダミーのネスト補正が不要なため`K=df_model`をそのまま使う
        // （OLS自身の`cluster_cov_params`と数式的に同一になる）。
        PanelStructure::RandomEffects => df_model,
    };
    Ok(ClusterSetup {
        group_codes,
        n_groups,
        k_correction,
    })
}

/// `Dk`の事前検証と、実際に使うバンド幅。[`panel_cov_params`]と`panel_moment_covariance`が共有する。
pub(super) struct DkSetup<'a> {
    pub(super) time_codes: &'a GroupCodes,
    pub(super) t_periods: usize,
    pub(super) bandwidth: f64,
}

/// `Dk`の検証（時点列の長さ・バンド幅・`t_periods > q`・FEの時点2つの退化）とバンド幅の解決。
/// `overall_test`は、`t_periods <= q`のエラーに付ける傾き係数の同時検定の段階（F検定かWald検定か）。
///
/// # Errors
/// [`panel_cov_params`]の`Dk`のエラーと同じ。
pub(super) fn dk_setup<'a>(
    dk_time: &'a TimeKeys,
    (kernel, bandwidth): (HacKernel, Option<f64>),
    n: usize,
    n_slopes: usize,
    tests_slopes: bool,
    structure: PanelStructure<'_>,
    overall_test: Stage,
) -> Result<DkSetup<'a>, PanelError> {
    // 入力の検証を通らない`dk_time`（公開APIの`Dk.time`）の長さをここで検証する。
    // 合わないと退化判定の`zip`が黙って切り詰められ、DK計算は範囲外アクセスになる。
    if dk_time.len() != n {
        return Err(PanelError::IdentifierDimensionMismatch {
            dimension: PanelDimension::TIME,
            y_rows: n,
            other_rows: dk_time.len(),
        });
    }
    let time_codes = dk_time.codes();
    let t_periods = time_codes.n_groups();
    let bandwidth = resolve_dk_bandwidth(kernel, bandwidth, t_periods)?;
    if tests_slopes {
        validate_dk_periods_cover_tested_coefficients(t_periods, n_slopes)
            .and_then(|()| validate_dk_rank(kernel, bandwidth, t_periods, n_slopes))
            .map_err(|e| e.in_stage(overall_test))?;
    }
    if let PanelStructure::FixedEffects { levels, .. } = structure {
        // F検定をするなら、直前の`t_periods > q`により、ここで`t_periods=2`なら`q`は高々1。
        if n_slopes >= 1 && t_periods == 2 && two_group_split_is_degenerate(levels, time_codes) {
            return Err(PanelError::DegenerateDkTwoPeriods);
        }
    }
    Ok(DkSetup {
        time_codes,
        t_periods,
        bandwidth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::covariance::xtx_inverse;
    use crate::shared::error::CommonError;

    const RESIDUALS: [f64; 7] = [0.3, -0.3, 0.1, -0.4, 0.25, 0.05, -0.01];

    fn entity() -> GroupCodes {
        GroupCodes::from_labels(&["a", "a", "b", "b", "b", "b", "b"].map(String::from))
    }

    /// 個体ごとに平均を引く（within変換）。
    fn demean(raw: &[f64], entity: &GroupCodes) -> Vec<f64> {
        let (codes, sizes) = (entity.codes(), entity.counts());
        let mut means = vec![0.0; sizes.len()];
        for (v, &c) in raw.iter().zip(codes) {
            means[c] += v / sizes[c] as f64;
        }
        raw.iter().zip(codes).map(|(v, &c)| v - means[c]).collect()
    }

    fn cov_error(
        cov_type: &PanelCovType,
        x: &Mat<f64>,
        structure: PanelStructure<'_>,
    ) -> Option<PanelError> {
        let xtx_inv = xtx_inverse(x).unwrap();
        panel_cov_params(
            cov_type,
            &PanelCovInput {
                x,
                residuals: &RESIDUALS,
                xtx_inv: &xtx_inv,
                df_resid: 4,
                df_model: 3,
                n_slopes: x.ncols(),
                tests_slopes: true,
                entity_name: "entity",
                structure,
            },
        )
        .err()
    }

    /// FE: 2期間しかない個体の中でだけ動く列は、その個体の2行の（吸収した効果込みの）レバレッジを1にする。
    #[test]
    fn fixed_effects_hc2_and_hc3_reject_a_regressor_that_varies_in_one_two_period_entity() {
        let entity = entity();
        let x1 = demean(&[0.3, 1.1, 1.9, 3.2, 3.9, 5.2, 6.1], &entity);
        let d = demean(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &entity);
        let x = Mat::from_fn(7, 2, |i, j| if j == 0 { x1[i] } else { d[i] });
        let levels = [&entity];
        for cov_type in [PanelCovType::Hc2, PanelCovType::Hc3] {
            assert_eq!(
                cov_error(
                    &cov_type,
                    &x,
                    PanelStructure::FixedEffects {
                        levels: &levels,
                        dummy_leverage: &DummyLeverageCache::default()
                    }
                ),
                Some(PanelError::Common(CommonError::UnitLeverage {
                    n_affected: 2,
                    first_row: 0
                }))
            );
        }
        // HC1・classicalはレバレッジを使わない。
        for cov_type in [PanelCovType::Classical, PanelCovType::Hc1] {
            assert!(
                cov_error(
                    &cov_type,
                    &x,
                    PanelStructure::FixedEffects {
                        levels: &levels,
                        dummy_leverage: &DummyLeverageCache::default()
                    }
                )
                .is_none()
            );
        }
    }

    /// RE: 吸収した効果が無いので素のレバレッジ。1行だけ非ゼロの列がある行のレバレッジが1になる。
    #[test]
    fn random_effects_hc2_and_hc3_reject_a_regressor_that_is_nonzero_in_one_row() {
        let x = Mat::from_fn(7, 2, |i, j| if j == 0 { 1.0 } else { f64::from(i == 4) });
        for cov_type in [PanelCovType::Hc2, PanelCovType::Hc3] {
            assert_eq!(
                cov_error(&cov_type, &x, PanelStructure::RandomEffects),
                Some(PanelError::Common(CommonError::UnitLeverage {
                    n_affected: 1,
                    first_row: 4
                }))
            );
        }
        assert!(cov_error(&PanelCovType::Hc1, &x, PanelStructure::RandomEffects).is_none());
    }
}
