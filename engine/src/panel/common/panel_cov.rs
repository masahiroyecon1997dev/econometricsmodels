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
    use super::super::test_support::*;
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

    // ── 全分岐の自由度・FEとREの違い・検査順 ───────────────────────────────

    /// 3個体×4期のバランスパネルの、within変換済みの2列と残差。
    fn balanced_design() -> (Mat<f64>, [f64; 12], GroupCodes, TimeKeys) {
        let entity = codes(&["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]);
        let time = TimeKeys::lexicographic(labels(&[
            "1", "2", "3", "4", "1", "2", "3", "4", "1", "2", "3", "4",
        ]));
        let x1 = demean(
            &[0.3, 1.1, 1.9, 3.2, 3.9, 5.2, 6.1, 6.8, 8.4, 8.9, 10.2, 11.5],
            &entity,
        );
        let x2 = demean(
            &[2.0, 0.5, 1.7, 0.2, 3.1, 2.4, 0.9, 1.6, 0.4, 2.8, 1.2, 3.5],
            &entity,
        );
        let x = Mat::from_fn(12, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
        let residuals = [
            0.3, -0.5, 0.1, 0.1, -0.4, 0.25, 0.35, -0.2, 0.6, -0.1, -0.7, 0.2,
        ];
        (x, residuals, entity, time)
    }

    /// `balanced_design`の`n=12`・`k=2`に対する1-way FEの自由度（`df_resid=7`・`df_model=5`）で
    /// 共分散を計算する。REと比べるテストも同じ値を渡し、`structure`の違いだけを見る。
    fn balanced_cov(cov_type: &PanelCovType, structure: PanelStructure<'_>) -> PanelCov {
        let (x, residuals, ..) = balanced_design();
        let xtx_inv = xtx_inverse(&x).unwrap();
        panel_cov_params(
            cov_type,
            &PanelCovInput {
                x: &x,
                residuals: &residuals,
                xtx_inv: &xtx_inv,
                df_resid: 7,
                df_model: 5,
                n_slopes: 2,
                tests_slopes: true,
                entity_name: "firm",
                structure,
            },
        )
        .unwrap()
    }

    fn assert_cov_close(actual: &Mat<f64>, expected: &Mat<f64>, factor: f64) {
        for i in 0..2 {
            for j in 0..2 {
                let (a, e) = (*actual.get(i, j), factor * *expected.get(i, j));
                assert!((a - e).abs() <= 1e-12 * e.abs(), "({i}, {j}): {a} vs {e}");
            }
        }
    }

    fn dk(kernel: HacKernel, bandwidth: Option<f64>, time: &TimeKeys) -> PanelCovType {
        PanelCovType::Dk {
            kernel,
            bandwidth,
            time: time.clone(),
        }
    }

    #[test]
    fn each_cov_type_sets_the_inference_df_bandwidth_and_cluster_count() {
        let (.., entity, time) = balanced_design();
        let levels = [&entity];
        let cache = DummyLeverageCache::default();
        for structure in [
            PanelStructure::FixedEffects {
                levels: &levels,
                dummy_leverage: &cache,
            },
            PanelStructure::RandomEffects,
        ] {
            let summary = |cov_type: &PanelCovType| {
                let cov = balanced_cov(cov_type, structure);
                (cov.df_inference, cov.dk_bandwidth_used, cov.n_clusters)
            };
            for cov_type in [
                PanelCovType::Classical,
                PanelCovType::Hc1,
                PanelCovType::Hc2,
                PanelCovType::Hc3,
            ] {
                assert_eq!(summary(&cov_type), (7, None, None), "{cov_type:?}");
            }
            let cluster = PanelCovType::Cluster {
                groups: Some(entity.clone()),
            };
            assert_eq!(summary(&cluster), (2, None, Some(3)));
            assert_eq!(
                summary(&dk(HacKernel::Bartlett, Some(2.0), &time)),
                (3, Some(2.0), None)
            );
            // 既定のバンド幅は時点数4から`floor(4*(4/100)^(2/9)) = 1`（観測数12からではない）。
            assert_eq!(
                summary(&dk(HacKernel::Bartlett, None, &time)),
                (3, Some(1.0), None)
            );
        }
    }

    #[test]
    fn classical_hc1_and_dk_do_not_depend_on_the_structure() {
        let (.., entity, time) = balanced_design();
        let levels = [&entity];
        let cache = DummyLeverageCache::default();
        let fixed = PanelStructure::FixedEffects {
            levels: &levels,
            dummy_leverage: &cache,
        };
        for cov_type in [
            PanelCovType::Classical,
            PanelCovType::Hc1,
            dk(HacKernel::Bartlett, Some(2.0), &time),
        ] {
            let fe = balanced_cov(&cov_type, fixed).cov_params;
            let re = balanced_cov(&cov_type, PanelStructure::RandomEffects).cov_params;
            assert_cov_close(&fe, &re, 1.0);
        }
    }

    #[test]
    fn only_fixed_effects_add_the_dummy_leverage_to_hc2_and_hc3() {
        let (x, residuals, entity, _) = balanced_design();
        let xtx_inv = xtx_inverse(&x).unwrap();
        let plain = leverages(&x, &xtx_inv);
        // 1-wayのダミーのレバレッジは`1/T_i`（ここは全個体が4期）。
        let full: Vec<f64> = plain.iter().map(|h| h + 0.25).collect();
        let levels = [&entity];
        let cache = DummyLeverageCache::default();
        let fixed = PanelStructure::FixedEffects {
            levels: &levels,
            dummy_leverage: &cache,
        };
        for (structure, h) in [(fixed, &full), (PanelStructure::RandomEffects, &plain)] {
            for (cov_type, variant) in [
                (PanelCovType::Hc2, PanelHcVariant::Hc2(h)),
                (PanelCovType::Hc3, PanelHcVariant::Hc3(h)),
            ] {
                let expected = panel_hc_cov_params(&x, &residuals, &xtx_inv, 7, variant).unwrap();
                assert_cov_close(
                    &balanced_cov(&cov_type, structure).cov_params,
                    &expected,
                    1.0,
                );
            }
        }
    }

    /// クラスター＝個体だと、FEは個体の次元が入れ子になりKから個体数を引く
    /// （`K = df_model - 3 + 1 = 3`）。REは`K = df_model = 5`。違いは`(n-1)/(n-K)`だけ。
    #[test]
    fn only_fixed_effects_drop_the_nested_dimension_from_the_cluster_correction() {
        let (.., entity, _) = balanced_design();
        let levels = [&entity];
        let cache = DummyLeverageCache::default();
        let cluster = PanelCovType::Cluster {
            groups: Some(entity.clone()),
        };
        let fe = balanced_cov(
            &cluster,
            PanelStructure::FixedEffects {
                levels: &levels,
                dummy_leverage: &cache,
            },
        );
        let re = balanced_cov(&cluster, PanelStructure::RandomEffects);
        assert_cov_close(&fe.cov_params, &re.cov_params, (12.0 - 5.0) / (12.0 - 3.0));
    }

    /// `x`（k列）に対して`panel_cov_params`と`check_cov_requirements`の両方を呼び、同じエラーに
    /// なることを確かめて返す。残差は使わない検査なので0でよい。
    fn requirement_error(
        cov_type: &PanelCovType,
        k: usize,
        tests_slopes: bool,
        structure: PanelStructure<'_>,
    ) -> Option<PanelError> {
        let n = 6;
        let x = Mat::from_fn(n, k, |i, j| {
            ((i * (j + 2) + j) % 5) as f64 - 2.0 + i as f64 * 0.1
        });
        let xtx_inv = xtx_inverse(&x).unwrap();
        let computed = panel_cov_params(
            cov_type,
            &PanelCovInput {
                x: &x,
                residuals: &[0.0; 6],
                xtx_inv: &xtx_inv,
                df_resid: 3,
                df_model: k + 1,
                n_slopes: k,
                tests_slopes,
                entity_name: "firm",
                structure,
            },
        )
        .err();
        let checked = check_cov_requirements(
            cov_type,
            CovRequirements {
                n,
                df_model: k + 1,
                n_slopes: k,
                tests_slopes,
                entity_name: "firm",
                structure,
                overall_test: Stage::OverallFTest,
            },
        )
        .err();
        assert_eq!(computed, checked);
        computed
    }

    #[test]
    fn cluster_requirements_are_reported_in_order() {
        // 個体はa, b, cが2行ずつ。`split`はどの個体も2つのグループに1行ずつ分かれる。
        let entity = codes(&["a", "a", "b", "b", "c", "c"]);
        let split = codes(&["x", "y", "x", "y", "x", "y"]);
        let one = codes(&["x"; 6]);
        let levels = [&entity];
        let cache = DummyLeverageCache::default();
        let fixed = PanelStructure::FixedEffects {
            levels: &levels,
            dummy_leverage: &cache,
        };
        let cluster = |groups: Option<&GroupCodes>| PanelCovType::Cluster {
            groups: groups.cloned(),
        };
        for structure in [fixed, PanelStructure::RandomEffects] {
            let error = |cov_type, k| requirement_error(&cov_type, k, true, structure);
            assert_eq!(
                error(cluster(None), 1),
                Some(PanelError::ClusterColumnRequired {
                    setting: ClusterSetting::CovType,
                    example: "firm".to_string()
                })
            );
            // 行数の食い違いは、グループ数の不足より先。
            assert_eq!(
                error(cluster(Some(&codes(&["x"]))), 1),
                Some(PanelError::Common(CommonError::ClusterDimensionMismatch {
                    groups_rows: 1,
                    n: 6
                }))
            );
            assert_eq!(
                error(cluster(Some(&one)), 1),
                Some(PanelError::Common(CommonError::InsufficientClusters {
                    setting: ClusterSetting::CovType,
                    g: 1
                }))
            );
            // `G <= q`は、FEの2グループ退化より先。
            assert_eq!(
                error(cluster(Some(&split)), 2),
                Some(PanelError::Common(
                    CommonError::InsufficientClustersForInference { g: 2, q: 2 }
                ))
            );
        }
        assert_eq!(
            requirement_error(&cluster(Some(&split)), 1, true, fixed),
            Some(PanelError::DegenerateClusterTwoGroups)
        );
        assert_eq!(
            requirement_error(
                &cluster(Some(&split)),
                1,
                true,
                PanelStructure::RandomEffects
            ),
            None
        );
        // F検定をしないときは`G <= q`を調べない。2グループ退化は残る。
        assert_eq!(
            requirement_error(
                &cluster(Some(&split)),
                2,
                false,
                PanelStructure::RandomEffects
            ),
            None
        );
        assert_eq!(
            requirement_error(&cluster(Some(&split)), 2, false, fixed),
            Some(PanelError::DegenerateClusterTwoGroups)
        );
    }

    #[test]
    fn dk_requirements_are_reported_in_order() {
        let entity = codes(&["a", "a", "b", "b", "c", "c"]);
        let keys = |values: &[&str]| TimeKeys::lexicographic(labels(values));
        let short = keys(&["1"]);
        let single = keys(&["1"; 6]);
        let two = keys(&["1", "2", "1", "2", "1", "2"]);
        let levels = [&entity];
        let cache = DummyLeverageCache::default();
        let fixed = PanelStructure::FixedEffects {
            levels: &levels,
            dummy_leverage: &cache,
        };
        for structure in [fixed, PanelStructure::RandomEffects] {
            let error = |bandwidth, time: &TimeKeys, k| {
                requirement_error(
                    &dk(HacKernel::Bartlett, bandwidth, time),
                    k,
                    true,
                    structure,
                )
            };
            // 時点列の行数は、バンド幅より先。
            assert_eq!(
                error(Some(0.5), &short, 1),
                Some(PanelError::IdentifierDimensionMismatch {
                    dimension: PanelDimension::TIME,
                    y_rows: 6,
                    other_rows: 1
                })
            );
            assert_eq!(
                error(Some(0.5), &single, 1),
                Some(PanelError::InsufficientDkPeriods { t_periods: 1 })
            );
            // 非整数は範囲外より先。
            assert_eq!(
                error(Some(4.5), &two, 1),
                Some(PanelError::DkBandwidthNotInteger { bandwidth: 4.5 })
            );
            // バンド幅の範囲は、時点数と係数の数の比較より先。
            assert_eq!(
                error(Some(5.0), &two, 2),
                Some(PanelError::InvalidDkBandwidth {
                    bandwidth: 5.0,
                    t: 2
                })
            );
            // `t <= q`は、FEの時点2つの退化より先。
            assert_eq!(
                error(None, &two, 2),
                Some(
                    PanelError::InsufficientDkPeriodsForInference { t_periods: 2, q: 2 }
                        .in_stage(Stage::OverallFTest)
                )
            );
        }
        let cov_type = dk(HacKernel::Bartlett, None, &two);
        assert_eq!(
            requirement_error(&cov_type, 1, true, fixed),
            Some(PanelError::DegenerateDkTwoPeriods)
        );
        assert_eq!(
            requirement_error(&cov_type, 1, true, PanelStructure::RandomEffects),
            None
        );
        assert_eq!(
            requirement_error(&cov_type, 2, false, PanelStructure::RandomEffects),
            None
        );
        // F検定をしないときも、FEの時点2つの退化は残る。
        assert_eq!(
            requirement_error(&cov_type, 2, false, fixed),
            Some(PanelError::DegenerateDkTwoPeriods)
        );
    }

    /// 残差・レバレッジを使う`cov_type`には、事前に調べる要件が無い。
    #[test]
    fn classical_and_hc_have_no_requirements_to_check_in_advance() {
        for cov_type in [
            PanelCovType::Classical,
            PanelCovType::Hc1,
            PanelCovType::Hc2,
            PanelCovType::Hc3,
        ] {
            // 観測数より係数が多いような値でも、ここでは何も調べない。
            let requirements = CovRequirements {
                n: 1,
                df_model: 9,
                n_slopes: 9,
                tests_slopes: true,
                entity_name: "firm",
                structure: PanelStructure::RandomEffects,
                overall_test: Stage::OverallFTest,
            };
            assert_eq!(check_cov_requirements(&cov_type, requirements), Ok(()));
        }
    }
}
