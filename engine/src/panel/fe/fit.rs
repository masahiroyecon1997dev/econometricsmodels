//! `FeEstimator::fit`の本体。singleton検出・within変換・自由度検証・最小二乗・`cov_type`別の共分散・
//! 統計量の再計算をつなぐオーケストレーション。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く（`basic`・`reference`・`cov_type`・`validation`・`proptests`等）。

use crate::shared::large_df::StudentT;
use faer::Mat;

use super::FeEstimator;
use super::input::{FeAbsorption, FeCovType, FeEffects, FeInput};
use super::r_squared::{fe_r_squared_between, fe_r_squared_overall};
use super::within::{
    AbsorbedEffects, WithinOutput, validate_no_singleton_groups_multi_way,
    validate_no_singleton_groups_one_way, validate_no_singleton_groups_two_way,
    validate_no_zero_variance_regressors, within_transform_multi_way, within_transform_one_way,
    within_transform_two_way_with,
};
use crate::linear::common::LeastSquaresError;
use crate::linear::ols::OlsInput;
use crate::panel::common::{
    ColumnRole, CovRequirements, DummyLeverageCache, PanelCov, PanelCovInput, PanelDimension,
    PanelError, PanelStructure, absorbed_parameters, check_cov_requirements,
    ensure_no_constant_columns, leverage_full, overall_f_test, panel_classical_cov_params,
    panel_cov_params, validate_confidence_level,
};
use crate::shared::error::CommonError;
use crate::shared::error_catalog::Stage;
use crate::shared::goodness_of_fit::{gaussian_goodness_of_fit, is_perfect_fit};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::{InferenceTable, inference_table};
use crate::shared::orthonormal::{OrthonormalDesign, WaldCoordinates};
use crate::shared::validation::{column_is_zero_variance_with_noise, has_no_variation};

/// 固定効果が吸収する次元を返す（[`FeEffects::levels`]）。`FeEstimator::fit`が最初に呼ぶ。
fn absorbed_levels(effects: FeEffects, input: &FeInput) -> Result<Vec<&GroupCodes>, PanelError> {
    effects.levels(input.effect_codes())
}

/// 設定値の検査。データを見る検査（singleton・定数列・自由度など）より先に、
/// `confidence_level` → `max_iter` → `tol`の順で行う。
///
/// # Errors
/// `PanelError::WithinRegressionFailed`（`confidence_level`の範囲外）・`PanelError::InvalidMaxIter`・
/// `PanelError::InvalidTol`。
pub(in crate::panel) fn validate_fit_settings(
    confidence_level: f64,
    absorption: &FeAbsorption,
) -> Result<(), PanelError> {
    validate_confidence_level(confidence_level)?;
    absorption.validate()
}

/// 重いwithin変換の前にできる、データの検査（singleton・生の定数列・定数の`y`）。REの内部FEが、
/// 変換済みの列を`fit_from_within`へ渡す前に、`fit`と同じ順で行うために共有する。
///
/// 生の値が全ての行で同じ列は、固定効果を除く前に分かる。固定効果を除いた後で分散がなくなる
/// 場合（時間不変の列など）とは、エラーを分ける。
///
/// # Errors
/// `PanelError::SingletonGroup`・定数の列は`PanelError`の`ConstantColumn`系・`CommonError::OutcomeConstant`。
pub(in crate::panel) fn validate_fit_data(
    input: &FeInput,
    effects: FeEffects,
) -> Result<(), PanelError> {
    match effects {
        FeEffects::OneWay => validate_no_singleton_groups_one_way(input)?,
        FeEffects::TwoWay => validate_no_singleton_groups_two_way(input)?,
        FeEffects::MultiWay => validate_no_singleton_groups_multi_way(input)?,
    }
    ensure_no_constant_columns(ColumnRole::X, input.x_names(), input.x())?;
    if has_no_variation(input.y()) {
        return Err(CommonError::OutcomeConstant {
            column: input.dep_var_name().to_string(),
        }
        .into());
    }
    Ok(())
}

/// [`FeEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_fe(
    input: FeInput,
    effects: FeEffects,
    cov_type: FeCovType,
    confidence_level: f64,
    absorption: &FeAbsorption,
    release_design: bool,
) -> Result<FeEstimator, PanelError> {
    // faerのグローバル並列度をPar::Seqに固定する（`crate::shared::parallelism`。
    // `cargo test -p engine`でFeEstimator::fitを直接叩く経路でも担保するためここで呼ぶ、`.claude/rules/rust-style.md`「パフォーマンス」
    // 参照）。
    crate::shared::parallelism::ensure_serial();

    // 吸収する次元が`effects`と入力で食い違う入力（`time`の無い2-wayや、次元が足りない`MultiWay`）を、
    // ここで弾く。以降は後半（`fit_fe_from_within`）が同じ`levels`を作り直し、その長さだけで
    // 1-way/2-way/高次元を分岐する。
    absorbed_levels(effects, &input)?;

    validate_fit_settings(confidence_level, absorption)?;
    validate_fit_data(&input, effects)?;

    // HC2/HC3は固定効果ダミーのレバレッジが要る。組合せが欠ける2-wayと3次元以上は、最大の次元を除いた
    // 次元の水準数の合計の密な行列を解く。
    let leverage_needed = matches!(cov_type, FeCovType::Hc2 | FeCovType::Hc3);
    let within = match effects {
        FeEffects::OneWay => {
            let (y, x) = within_transform_one_way(&input);
            WithinOutput {
                y,
                x,
                absorbed: None,
                noise: 0.0,
                dummy_leverage: DummyLeverageCache::default(),
            }
        }
        FeEffects::TwoWay => within_transform_two_way_with(&input, absorption, leverage_needed)?,
        FeEffects::MultiWay => within_transform_multi_way(&input, absorption, leverage_needed)?,
    };

    fit_fe_from_within(
        input,
        effects,
        cov_type,
        confidence_level,
        within,
        true,
        release_design,
    )
}

/// `fit_fe_core_from_within`の結果。within変換済みの列から求める、係数・残差・共分散・F検定まで
/// （推論表・R²・AIC/BICを除く）。[`FeCore::into_estimator`]で`FeEstimator`にする。
///
/// 係数・残差・直交座標の`b̃`・`M̃`だけが要る呼び出し（FEIVのWu-Hausmanの補助回帰）は、`into_estimator`
/// を呼ばずにこれを読む。後半の統計量は、元の`y`・`x`の走査（between・overall R²）と`k`個の係数の
/// 推論表で、補助回帰では使われない。
pub(in crate::panel) struct FeCore {
    input: FeInput,
    effects: FeEffects,
    cov_type: FeCovType,
    /// 検査済みの信頼水準（区間を作る後半が使う）。
    confidence_level: f64,
    within_input: OlsInput,
    params: Mat<f64>,
    residuals: Mat<f64>,
    ssr: f64,
    df_model: usize,
    df_resid: usize,
    df_inference: usize,
    dk_bandwidth_used: Option<f64>,
    n_clusters: Option<usize>,
    n_groups: Vec<usize>,
    absorbed: Option<AbsorbedEffects>,
    cov_params: Mat<f64>,
    wald: Option<WaldCoordinates>,
    f_test: Option<(f64, f64)>,
}

impl FeCore {
    /// 係数`β̂`（`(k, 1)`）。
    pub(in crate::panel) fn params(&self) -> &Mat<f64> {
        &self.params
    }

    /// within回帰の残差（`(n, 1)`）。
    pub(in crate::panel) fn residuals(&self) -> &Mat<f64> {
        &self.residuals
    }

    /// t検定・F検定に使う自由度。
    pub(in crate::panel) fn df_inference(&self) -> usize {
        self.df_inference
    }

    /// 直交座標の`b̃`と`M̃`。傾き係数が無い（`k = 0`）ときは`None`。
    pub(in crate::panel) fn wald_coordinates(&self) -> Option<&WaldCoordinates> {
        self.wald.as_ref()
    }

    /// 推論表・パネル固有R²・AIC/BICを求めて`FeEstimator`にする（[`fit_fe_from_within`]の後半）。
    ///
    /// # Errors
    /// `CommonError::Internal`（`StudentT`を作れない。自由度は前半が保証するので到達しない）。
    pub(in crate::panel) fn into_estimator(self) -> Result<FeEstimator, PanelError> {
        let FeCore {
            input,
            effects,
            cov_type,
            confidence_level,
            within_input,
            params,
            residuals: residual_mat,
            ssr,
            df_model,
            df_resid,
            df_inference,
            dk_bandwidth_used,
            n_clusters,
            n_groups,
            absorbed,
            cov_params,
            wald: _,
            f_test,
        } = self;
        let n = input.nobs();
        let k = input.x_names().len();

        // `StudentT::new`は自由度が正でない場合に失敗するが、`df_inference`は
        // `df_resid >= 1`（関数冒頭の`n <= df_model`検証）・`n_groups - 1 >= 1`
        // （`validate_cluster_groups`が`n_groups >= 2`を保証）・`t_periods - 1 >= 1`
        // （`resolve_dk_bandwidth`が`PanelError::InsufficientDkPeriods`で`t_periods < 2`を
        // 拒否済み、`fe_estimator_fit_one_way_hac_with_single_time_period_is_rejected`参照）の
        // いずれかであり理論上到達不能（`ReEstimator::fit`と同じ「保証済みの不変条件に対する
        // 防御的`Result`化」、`.claude/rules/engine-testing.md`参照）。
        let t_dist =
            StudentT::new(df_inference as f64).map_err(|e| CommonError::internal(e.to_string()))?;
        let InferenceTable {
            std_errors,
            test_stats,
            p_values,
            conf_lower,
            conf_upper,
        } = inference_table(&params, &cov_params, &t_dist, confidence_level);

        // パネル固有R²（`fe.rs`のモジュールdoc「パネル固有R²」参照）。within R²は実際に使ったFE構造で
        // demeanした残差ベースで、切片なしのwithin変換後データへの最小二乗の適合度
        // （`has_intercept=false`、非中心化TSS）がそのままこの定義と一致する。
        // between/overallはlinearmodelsの`_rsquared`と完全一致させるため、変換前の元の
        // `y`/`x`から独立に計算し直す。
        let fit_stats = gaussian_goodness_of_fit(within_input.y(), ssr, k, false);
        let r_squared_within = fit_stats.r_squared;
        let r_squared_between =
            fe_r_squared_between(input.y(), input.x(), &params, input.entity_codes());
        let r_squared_overall = fe_r_squared_overall(input.y(), input.x(), &params);

        // `log_likelihood`自体は`SSR/n`のみに依存しdf非依存の式のためそのまま再利用できる
        // （`fe.rs`のモジュールdoc参照）。ペナルティ項の乗数だけ`k`から`df_model`に差し替える。
        let log_likelihood = fit_stats.log_likelihood;
        let aic = -2.0 * log_likelihood + 2.0 * (df_model as f64);
        let bic = -2.0 * log_likelihood + (n as f64).ln() * (df_model as f64);

        Ok(FeEstimator {
            input,
            effects,
            cov_type,
            within_input,
            params,
            residuals: residual_mat,
            log_likelihood,
            df_model,
            df_resid,
            df_inference,
            dk_bandwidth_used,
            n_clusters,
            n_groups,
            absorbed,
            std_errors,
            cov_params,
            test_stats,
            p_values,
            conf_lower,
            conf_upper,
            r_squared_within,
            r_squared_between,
            r_squared_overall,
            aic,
            bic,
            f_test,
        })
    }
}

/// within変換済みの列から、自由度の検証・最小二乗・`cov_type`別の共分散・統計量を求める
/// （[`fit_fe`]の後半）。FEIVの第一段階が、全列を1回だけ変換した結果を使い回すために呼ぶ。
///
/// `within`は`input`の`y`・`x`を、`effects`の次元で変換したもの（列の順も同じ）。singleton・生の定数列・
/// 変換の設定の検査は呼び出し側が済ませている前提で、ここでは行わない（変換後の分散ゼロの検出は
/// 行う）。`tests_overall_f`が`false`なら、傾き係数のF検定をせず（`f_statistic`は`None`）、
/// クラスター数・時点数が傾きの数以下でも標準誤差は計算する（`PanelCovInput::tests_slopes`）。
///
/// # Errors
/// [`fit_fe`]の、変換の後のエラーと同じ。
pub(in crate::panel) fn fit_fe_from_within(
    input: FeInput,
    effects: FeEffects,
    cov_type: FeCovType,
    confidence_level: f64,
    within: WithinOutput,
    tests_overall_f: bool,
    release_design: bool,
) -> Result<FeEstimator, PanelError> {
    fit_fe_core_from_within(
        input,
        effects,
        cov_type,
        confidence_level,
        within,
        tests_overall_f,
        release_design,
    )?
    .into_estimator()
}

/// [`fit_fe_from_within`]の前半: 係数・残差・共分散・F検定まで（推論表・R²・AIC/BICを除く）。
/// `confidence_level`は範囲を検査して[`FeCore`]に持たせる（区間は[`FeCore::into_estimator`]が作る）。
///
/// # Errors
/// [`fit_fe_from_within`]と同じ（後半の`into_estimator`だけが返す`Internal`を除く）。
pub(in crate::panel) fn fit_fe_core_from_within(
    input: FeInput,
    effects: FeEffects,
    cov_type: FeCovType,
    confidence_level: f64,
    within: WithinOutput,
    tests_overall_f: bool,
    release_design: bool,
) -> Result<FeCore, PanelError> {
    let WithinOutput {
        y,
        x,
        absorbed,
        noise,
        dummy_leverage,
    } = within;
    let levels = absorbed_levels(effects, &input)?;

    let n = input.nobs();
    let n_groups: Vec<usize> = levels.iter().map(|level| level.n_groups()).collect();
    let k = input.x_names().len();
    // `neffects`: 固定効果ダミーの実効パラメータ数（`fe-spec.md`3.2節）。2つ目以降の効果は
    // 定数項ぶんの重複が1つずつ生じるため、水準数の合計から引く（2-wayは`n_entities + n_periods - 1`）。
    let neffects = absorbed_parameters(&n_groups);
    let df_model = k + neffects;
    if n <= df_model {
        return Err(PanelError::InsufficientDegreesOfFreedom {
            n_obs: n,
            n_groups,
            k,
        });
    }
    let df_resid = n - df_model;

    validate_no_zero_variance_regressors(&input, &x, noise)?;

    // 被説明変数もwithin変換後に分散が残らなければ、固定効果が説明するものが無い
    // （個体内で定数、2-wayなら個体効果と時点効果だけで説明される）。説明変数と同じ
    // 相対閾値で判定する。
    if column_is_zero_variance_with_noise(input.y(), &y, noise) {
        return Err(PanelError::OutcomeConstantWithinEntity {
            column: input.dep_var_name().to_string(),
        });
    }

    // `cov_type`の要件（クラスター数・時点数・バンド幅の範囲）は、最小二乗の特異行列・完全適合より先に
    // 報告する。
    check_cov_requirements(
        &cov_type,
        CovRequirements {
            n,
            df_model,
            n_slopes: k,
            tests_slopes: tests_overall_f,
            entity_name: input.effect_names().get(PanelDimension::ENTITY),
            structure: PanelStructure::FixedEffects {
                levels: &levels,
                dummy_leverage: &dummy_leverage,
            },
            overall_test: Stage::OverallFTest,
        },
    )?;

    // `OlsInput::from_columns`が返しうる`LeastSquaresError::Common(DimensionMismatch)`は
    // ここでは理論上到達不能: `y`/`x`はどちらも`within_transform_*`が`input.y()`/
    // `input.x()`（`FeInput::from_group_codes`が既に同じ長さであることを検証済み）から
    // 1対1で生成した同じ長さの列であり、この関数内で長さがずれる操作をしていない。
    // それでも`Result`を返す契約（`from_columns`のシグネチャ）をそのまま守り、
    // `unwrap`はしない（`.claude/rules/engine-testing.md`の「理論上到達不能でも
    // `Result`化する」方針に揃える）。
    // `ỹ'ỹ`（within変換後の`y`の平均は0なので、総平方和は非中心化の`Σỹ²`）は、`y`を解放する前に求める。
    let sst_within: f64 = y.iter().map(|v| v * v).sum();
    let mut within_input = OlsInput::from_columns(
        &y,
        &x,
        input.x_names().to_vec(),
        false,
        input.dep_var_name().to_string(),
    )
    .map_err(|source| PanelError::WithinRegressionFailed { source })?;
    // `OlsInput`が行列として持つので、変換済みの列は解放する（以降の最小二乗・共分散の間、同じ列を
    // 二重に持たない）。
    drop(x);
    drop(y);

    // `fit_fe`と`prepare_within`（FEIVの第一段階）が先頭で検査済みで、ここでは通らない入力が無い
    // （`fit_fe_from_within`を単独で呼ぶ経路への備え）。
    validate_confidence_level(confidence_level)?;

    // `β̂`・残差は、within変換後の設計行列`X̃ = QR`の直交座標（`b̃ = Q'ỹ`、`β̂ = R⁻¹b̃`、
    // 残差`ỹ - Qb̃`）から求める。共分散・全体F検定と同じQR 1本で済ませ、ランク落ちは`R`（k×k）の
    // 列ピボットQRで判定する（n×kの列ピボットQRと`(X̃'X̃)⁻¹`を別に走らせない。`cov_type`ごとの
    // 標準誤差は下記でFE自身が計算し直すため、`OlsEstimator`の推論は使わない。`fe.rs`のモジュールdoc
    // 「`FeEstimator::fit`のパイプライン」参照）。`x=[]`（固定効果のみのモデル）だとwithin変換後の設計行列`x`も
    // 0列になり`k=0`になるが、`OrthonormalDesign`は0列も受理する。
    // classicalのmeatは`σ²I`で、`Q`の行を読まない。設計行列を手放すときは`Q`を組み立てず、Householder列から
    // `Q'y`と残差を求める（`n×k`の`Q`の分だけピークが下がる）。
    let skips_q = release_design && matches!(cov_type, FeCovType::Classical);
    let design = if release_design {
        let x = within_input.take_x();
        let factored = if skips_q {
            OrthonormalDesign::new_checked_owned_without_q(x)
        } else {
            OrthonormalDesign::new_checked_owned(x)
        };
        factored.map_err(|err| PanelError::WithinRegressionFailed {
            source: LeastSquaresError::from_rank_deficient(
                err.kind,
                &err.x,
                within_input.param_names(),
            ),
        })?
    } else {
        OrthonormalDesign::new_checked(within_input.x()).map_err(|err| {
            PanelError::WithinRegressionFailed {
                source: LeastSquaresError::from_rank_deficient(
                    err,
                    within_input.x(),
                    within_input.param_names(),
                ),
            }
        })?
    };
    let coordinates = design.coordinates(within_input.y());
    let params = design.coefficients(&coordinates);
    let residual_mat = design.residuals(within_input.y(), &coordinates);

    // `cov_type`別の共分散行列の計算に使う共通の材料（残差・SSR）。
    let residuals: Vec<f64> = (0..n).map(|i| *residual_mat.get(i, 0)).collect();
    let ssr: f64 = residuals.iter().map(|r| r * r).sum();

    // within回帰の残差が丸め誤差の範囲で0なら完全フィット。標準誤差とF検定が定義できない。
    // 交互射影が`y`に残す誤差（元の`y`の絶対値の最大の`noise`倍）の2乗和以下の残差も、完全適合とみなす。
    let y_scale = input.y().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if is_perfect_fit(ssr, sst_within, k) || ssr <= n as f64 * (noise * y_scale).powi(2) {
        return Err(PanelError::WithinRegressionFailed {
            source: CommonError::PerfectFit.into(),
        });
    }

    // `cov_type`別の共分散行列と、t検定・信頼区間・F検定の自由度`df_inference`
    // （`Cluster`は`G-1`、`Dk`は`t_periods-1`、それ以外は`df_resid`。標準誤差のスケールに使う
    // `K`（`fe_cluster_k_correction`）とは別軸の値）。FE固有の補正（フルレバレッジ・
    // fixest流のK・2グループ退化の検査）は`PanelStructure::FixedEffects`で渡す。
    // 係数の共分散・全体F検定・FE-IVのWu-Hausman検定は、上のQRの直交座標（`b̃`、ミート`M̃`）で
    // 求める。`V = B M B`（`B = (X̃'X̃)⁻¹`）を作ってから反転すると、傾きの相関が極端に高いときに
    // `B`の明示的な逆行列で桁落ちする。`M̃`は`panel_cov_params`に`x = Q`・`xtx_inv = 単位行列`を
    // 渡して得て（HC2/HC3のレバレッジは`‖q_i‖²`とダミー分の和）、`V = R⁻¹ M̃ R⁻ᵀ`と統計量の両方に
    // 使う（`shared::orthonormal`）。`Q`は共分散の計算後に捨てる。`k = 0`（固定効果のみ）は空の行列になる。
    let PanelCov {
        cov_params: meat,
        df_inference,
        dk_bandwidth_used,
        n_clusters,
    } = if skips_q {
        // `Q`を組み立てていないclassical: meatは`σ̂²I`で、`panel_cov_params`のclassicalの枝と同じ式を
        // 直接呼ぶ（`Q`の行を読まない。`cov_type`の検証もclassicalは無い）。
        PanelCov {
            cov_params: panel_classical_cov_params(&design.identity(), ssr, df_resid, k),
            df_inference: df_resid,
            dk_bandwidth_used: None,
            n_clusters: None,
        }
    } else {
        panel_cov_params(
            &cov_type,
            &PanelCovInput {
                x: design.q(),
                residuals: &residuals,
                xtx_inv: &design.identity(),
                df_resid,
                df_model,
                n_slopes: k,
                tests_slopes: tests_overall_f,
                entity_name: input.effect_names().get(PanelDimension::ENTITY),
                structure: PanelStructure::FixedEffects {
                    levels: &levels,
                    dummy_leverage: &dummy_leverage,
                },
            },
        )?
    };
    let cov_params = design.coefficient_covariance(&meat);
    let wald = (k > 0).then_some(WaldCoordinates { coordinates, meat });

    // 全体F検定（`fe.rs`のモジュールdoc「自由度とF統計量」）。傾きの共分散が特異で失敗したときだけ、
    // 原因がレバレッジ1の行かを調べる（HC2/HC3と同じ、吸収した効果込みのレバレッジ）ので、`Q`を
    // 手放す前に試す。成功する推定はレバレッジを求めない。
    let f_test = match &wald {
        Some(wald) if tests_overall_f => Some(overall_f_test(
            &wald.coordinates,
            &wald.meat,
            k,
            df_inference,
            || leverage_full(&design.row_leverages(), &levels, n, &dummy_leverage).ok(),
        )?),
        // 説明変数が無いモデル、またはF検定をしない呼び出し。検定対象が存在しないため
        // `OlsEstimator::fit`同様定義なし（`None`）。
        _ => None,
    };
    drop(design);

    Ok(FeCore {
        input,
        effects,
        cov_type,
        confidence_level,
        within_input,
        params,
        residuals: residual_mat,
        ssr,
        df_model,
        df_resid,
        df_inference,
        dk_bandwidth_used,
        n_clusters,
        n_groups,
        absorbed,
        cov_params,
        wald,
        f_test,
    })
}

#[cfg(test)]
mod tests;
