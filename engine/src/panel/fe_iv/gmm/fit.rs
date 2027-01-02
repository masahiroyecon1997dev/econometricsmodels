//! `FeGmmEstimator::fit`の本体。パイプラインの契約はモジュールdoc（`gmm.rs`）が正本。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く。

use super::hansen_j::fe_hansen_j;
use super::windmeijer::{check_applicable, fe_windmeijer_covariance};
use super::{FeGmmEstimator, FeGmmType};
use faer::Mat;

use crate::linear::common::LeastSquaresError;
use crate::panel::common::{
    CovRequirements, DummyLeverageCache, PanelCovType, PanelDimension, PanelError, PanelMoment,
    PanelMomentInput, PanelStructure, check_cov_requirements, leverage_full,
    panel_moment_covariance, validate_confidence_level,
};
use crate::panel::fe::{
    FeAbsorption, FeCovType, FeEffects, FeEstimator, fe_r_squared_between, fe_r_squared_overall,
};
use crate::panel::fe_iv::common::{
    FeIvInput, FirstStageArgs, FirstStageWithin, FirstStages, PrepareFor, WithinPrepared,
    WuHausmanContext, effect_names, fe_wu_hausman_test, mat_from_columns, pick_absorbed,
    prepare_within, run_first_stages, structural_fit_is_perfect,
};
use crate::shared::error::CommonError;
use crate::shared::error_catalog::Stage;
use crate::shared::gmm::GmmSolution;
use crate::shared::gmm_iteration::{GmmIteration, gmm_initial_step, gmm_iterate};
use crate::shared::gmm_weight::{WeightType, validate_weight_type};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::{InferenceTable, inference_table};
use crate::shared::linear_algebra::RankDeficient;
use crate::shared::normal::StandardNormal;
use crate::shared::orthonormal::{OrthonormalDesign, WaldCoordinates};
use crate::shared::wald::{name_unit_leverage_cause, wald_chi2_test};

/// [`FeGmmEstimator::fit_with_first_stages`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
///
/// 第一段階の`FeEstimator`は、GMMの点推定の前に内生変数ごとに推定し、部分F統計量と
/// Wu-Hausmanに要る量を取り出した直後に`consume`へ渡して手放す（FE-2SLSと同じ。`common/first_stage.rs`）。
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_fe_gmm<T>(
    input: FeIvInput,
    effects: FeEffects,
    gmm_type: FeGmmType,
    raise_on_non_convergence: bool,
    cov_type: FeCovType,
    confidence_level: f64,
    absorption: &FeAbsorption,
    windmeijer: bool,
    consume: impl FnMut(&str, FeEstimator) -> T,
) -> Result<(FeGmmEstimator, Vec<T>), PanelError> {
    // faerのグローバル並列度を`Par::Seq`に固定する（`FeEstimator::fit`と同じ理由）。
    crate::shared::parallelism::ensure_serial();

    // 吸収する次元の解決を先に評価する（`FeEstimator::fit`・`FeTwoSlsEstimator::fit`と同じ順序。2-wayで
    // `time`が無い入力などを、設定値の検査より先に弾く）。
    effects.levels(input.index().effect_codes())?;
    // 設定値は、データを見る検査より先に、`confidence_level` → `max_iter` → `tol` →
    // `gmm_max_iter` → `gmm_tol`の順に調べる（前の3つは`prepare_within`も同じ順で調べるので、ここでの検査と
    // 重複するが、反復の設定を`prepare_within`の前に挟むために先に行う）。
    validate_confidence_level(confidence_level)?;
    absorption.validate()?;
    // 共有の反復コアが受け取る型に直して検証する。`FeGmmType`は`Hac`の重みを持たない。
    let shared_type = gmm_type.to_gmm_type();
    shared_type.validate()?;
    if windmeijer {
        check_applicable(&gmm_type, &cov_type)?;
    }
    let weight_type = shared_type.weight_type();

    let n = input.nobs();
    let (k_exog, k_instruments) = (input.k_exog(), input.k_instruments());
    let k = input.k();
    let l = k_exog + k_instruments;

    let WithinPrepared {
        levels,
        tilde,
        absorbed,
        noise,
        n_groups,
        neffects,
        df_model,
        exog_range,
        endog_range,
        instrument_range,
        dummy_leverage,
    } = prepare_within(
        &input,
        effects,
        absorption,
        confidence_level,
        PrepareFor::Gmm(&cov_type),
    )?;

    // `weight_type=Cluster`のグループ（検証して返す）。識別と方式による閾値の違いは`validate_weight_type`が持つ。
    let weight_cluster_codes = validate_weight_type(&shared_type, n, k, l)?;
    // `cov_type`の要件は、点推定の特異行列・完全適合より先に報告する（重みの要件の次）。
    check_cov_requirements(
        &cov_type,
        CovRequirements {
            n,
            df_model,
            n_slopes: k,
            tests_slopes: true,
            entity_name: input.index().effect_name(PanelDimension::ENTITY),
            structure: PanelStructure::FixedEffects {
                levels: &levels,
                dummy_leverage: &dummy_leverage,
            },
            overall_test: Stage::OverallWaldTest,
        },
    )?;

    // 第一段階と、第一段階だけに依存する診断（弱操作変数・Wu-Hausman用の残差）を点推定の前に回す。
    // 共線な外生変数・操作変数をGMMの重み（`GMM_WEIGHT`）より先に、`stage=FIRST_STAGE`と`columns`つきで
    // 報告するため（FE-2SLS・`IV`と同じ。第一段階は点推定に依存しない）。
    let effect_names = effect_names(&input);
    let FirstStages {
        consumed,
        weak_instrument_f,
        summaries: mut first_stage_summaries,
    } = run_first_stages(
        &FirstStageArgs {
            input: &input,
            effects,
            cov_type: &cov_type,
            confidence_level,
            effect_names: &effect_names,
            tilde: &tilde,
            absorbed: &absorbed,
            noise,
            neffects,
            exog_range: &exog_range,
            instrument_range: &instrument_range,
            dummy_leverage: &dummy_leverage,
        },
        consume,
    )?;

    // Z̃ = [x̃_exog, z̃]（全操作変数）、X̃ = [x̃_exog, x̃_endog]（実際の内生変数）、ỹ。
    let column = |range: &std::ops::Range<usize>| -> Vec<&[f64]> {
        tilde[range.clone()].iter().map(Vec::as_slice).collect()
    };
    let (exog, endog, instruments) = (
        column(&exog_range),
        column(&endog_range),
        column(&instrument_range),
    );
    let z = mat_from_columns(n, &[exog.as_slice(), instruments.as_slice()].concat());
    let x = mat_from_columns(n, &[exog.as_slice(), endog.as_slice()].concat());
    let y = mat_from_columns(n, &[tilde[0].as_slice()]);

    let param_names = input.structural_param_names();

    check_endogenous_collinearity(&x, &param_names)?;

    // 初期推定: W₀ = (Z̃'Z̃)⁻¹（2SLSと同じ重み）。
    let initial = gmm_initial_step(&z, &x, &y)?;

    // 初期推定の残差が丸め誤差の範囲で0なら完全適合。重み行列`S`が0になって後段の逆行列が
    // 特異になる前に、原因が分かるエラーで止める。
    let sst_within: f64 = tilde[0].iter().map(|v| v * v).sum();
    let ssr0: f64 = (0..n).map(|i| (*initial.residuals.get(i, 0)).powi(2)).sum();
    if structural_fit_is_perfect(&input, &initial.beta, ssr0, sst_within, noise) {
        // GMMに第二段階は無いので、`stage`を付けずに返す（`iv::gmm`と同じ）。
        return Err(CommonError::PerfectFit.into());
    }

    // Windmeijer補正は`S`を作った1段階目の残差`ê₁`を使う（`gmm_iterate`は初期推定の残差を手放す）。
    let first_residuals = windmeijer.then(|| initial.residuals.clone());

    // 方式（`gmm_type`）に応じた回数の再推定。
    let GmmIteration {
        beta,
        solution,
        residuals,
        s_used,
        n_iter,
        converged,
        hac_used: _,
    } = gmm_iterate(&shared_type, weight_cluster_codes, &z, &x, &y, initial)?;

    if !converged && raise_on_non_convergence {
        return Err(CommonError::GmmNonConvergence {
            n_iter: n_iter as usize,
        }
        .into());
    }
    // 点推定に使った行列は、以降の共分散・診断では使わない（共分散は`solution`の白色化した`Z̃`から作る。
    // Windmeijer補正だけは`Z`・`X`・`y`を使うので、そのときは共分散の計算まで持つ）。
    // 共分散の計算の前に手放して、ピークメモリを増やさない。
    let windmeijer_inputs = match first_residuals {
        Some(first_residuals) => Some(WindmeijerInputs {
            z,
            x,
            y,
            first_residuals,
        }),
        None => {
            drop((z, x, y));
            None
        }
    };

    // Hansen J過剰識別検定（内生変数が無い・丁度識別のときは検定しない）。`Cluster`以外の`S`は、吸収した
    // 効果の分を`n/(n − neffects)`倍する（`hansen_j.rs`）。
    let (k_endog, k_instruments) = (input.k_endog(), input.k_instruments());
    let hansen_j = if k_endog > 0 && k_instruments > k_endog {
        Some(fe_hansen_j(
            &solution,
            &residuals,
            gmm_type.s_scale(residuals.nrows(), neffects),
            k_instruments - k_endog,
        )?)
    } else {
        None
    };

    let df_resid = n - df_model;
    let residual_values: Vec<f64> = (0..n).map(|i| *residuals.get(i, 0)).collect();
    let groups = input.index().effect_codes();
    let GmmCovariance {
        cov_params,
        wald_coordinates,
        dk_bandwidth_used,
        n_clusters: cov_n_clusters,
    } = gmm_covariance(GmmCovarianceInput {
        cov_type: &cov_type,
        weight_type,
        weight_cluster_codes,
        windmeijer_inputs,
        solution: &solution,
        residuals: &residuals,
        residual_values: &residual_values,
        df_resid,
        df_model,
        n_slopes: k,
        entity_name: input.index().effect_name(PanelDimension::ENTITY),
        levels: &levels,
        dummy_leverage: &dummy_leverage,
    })?;
    // クラスター数は`cov_type`側が先、無ければ`weight_type=Cluster`のグループ（IVのGMMと同じ優先順位）。
    let n_clusters = cov_n_clusters.or(weight_cluster_codes
        .as_ref()
        .map(|groups| groups.n_groups()));

    let normal = StandardNormal;
    let InferenceTable {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_table(&beta, &cov_params, &normal, confidence_level);
    let wald = gmm_wald_test(&wald_coordinates, &solution, k, &levels, &dummy_leverage)?;

    // 共分散・Waldに使った行列（白色化した`Z̃`を持つ`solution`、直交座標）は、以降の診断では
    // 使わない。Wu-Hausmanの補助回帰の前に手放して、ピークメモリを増やさない。
    drop((solution, wald_coordinates));

    // R²は構造残差ベース。between・overallは変換前の`y`と実際の`X`で`FeEstimator`と同じ式。
    let ssr: f64 = residual_values.iter().map(|r| r * r).sum();
    let structural_x = input.structural_columns();
    let r_squared_within = 1.0 - ssr / sst_within;
    let r_squared_between = fe_r_squared_between(input.y(), &structural_x, &beta, &groups[0]);
    let r_squared_overall = fe_r_squared_overall(input.y(), &structural_x, &beta);
    drop((structural_x, residual_values));

    // Wu-Hausmanは構造式のエラーが補助回帰のエラーに隠れないよう最後に回す（第一段階は点推定の前に回した）。
    let wu_hausman = fe_wu_hausman_test(WuHausmanContext {
        input: &input,
        effects,
        cov_type: &cov_type,
        confidence_level,
        groups,
        effect_names: &effect_names,
        tilde: &tilde,
        first_stages: &mut first_stage_summaries,
        noise,
        dummy_leverage: &dummy_leverage,
    })?;
    drop(first_stage_summaries);
    // 弱操作変数診断（Cragg-Donald・Kleibergen-Paap・有効F）が使う、第一段階のwithin変換済みの行列。
    let first_stage_within =
        FirstStageWithin::from_tilde(n, &tilde, &exog_range, &endog_range, &instrument_range);
    drop(tilde);
    let structural_absorbed = pick_absorbed(&absorbed, 0, 1..1 + k);
    drop(absorbed);

    let estimator = FeGmmEstimator {
        dummy_leverage,
        input,
        effects,
        gmm_type,
        param_names,
        params: beta,
        residuals,
        s_used,
        n_iter,
        converged,
        df_model,
        df_resid,
        n_groups,
        cov_type,
        windmeijer,
        dk_bandwidth_used,
        n_clusters,
        std_errors,
        cov_params,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        wald,
        r_squared_within,
        r_squared_between,
        r_squared_overall,
        hansen_j,
        first_stage_within,
        weak_instrument_f,
        wu_hausman,
        absorbed: structural_absorbed,
    };
    Ok((estimator, consumed))
}

/// 内生変数どうしの完全な共線（`Ĝ`のランク落ち`GMM_BREAD`の原因の1つ）は、構造式の`X̃`で調べて列名を
/// 報告する（FE-2SLSの第二段階と同じ`stage=SECOND_STAGE`。外生変数の共線は第一段階が先に報告する）。
/// 条件数が`MAX_EQUILIBRATED_CONDITION`を超えるだけの`X̃`（`GramMatrix`）は弾かない: GMMの推定量は`X̃`の
/// 正規方程式でなく`(X'ZWZ'X)⁻¹`を使うので、`X̃`単独の悪条件は推定の妨げにならない（`Ĝ`は`GMM_BREAD`が見る）。
/// `Q`は要らないので`R`だけを作る。
fn check_endogenous_collinearity(x: &Mat<f64>, param_names: &[String]) -> Result<(), PanelError> {
    if let Err(RankDeficient::Columns) = OrthonormalDesign::checked_r_factor(x) {
        return Err(PanelError::SecondStageFailed {
            source: LeastSquaresError::from_rank_deficient(RankDeficient::Columns, x, param_names),
        });
    }
    Ok(())
}

/// Windmeijer補正が読む、点推定に使った行列と1段階目の残差`ê₁`。
struct WindmeijerInputs {
    z: Mat<f64>,
    x: Mat<f64>,
    y: Mat<f64>,
    first_residuals: Mat<f64>,
}

/// [`gmm_covariance`]の入力。
struct GmmCovarianceInput<'a> {
    cov_type: &'a FeCovType,
    /// 点推定の重みの種類。`OneStep`は`None`。
    weight_type: Option<&'a WeightType>,
    weight_cluster_codes: Option<&'a GroupCodes>,
    /// Windmeijer補正を使うときだけ`Some`。
    windmeijer_inputs: Option<WindmeijerInputs>,
    solution: &'a GmmSolution,
    residuals: &'a Mat<f64>,
    /// `residuals`と同じ値の列。
    residual_values: &'a [f64],
    df_resid: usize,
    df_model: usize,
    n_slopes: usize,
    entity_name: &'a str,
    levels: &'a [&'a GroupCodes],
    dummy_leverage: &'a DummyLeverageCache,
}

/// [`gmm_covariance`]の戻り値。
struct GmmCovariance {
    cov_params: Mat<f64>,
    /// 全体Wald検定の直交座標。
    wald_coordinates: WaldCoordinates,
    dk_bandwidth_used: Option<f64>,
    /// `cov_type`側のクラスター数。
    n_clusters: Option<usize>,
}

/// 係数の共分散。`Ω̂`は`cov_type`ごとの小標本補正込み（`FeTwoSlsEstimator`と同じ`df_resid`・`K`）。
/// `windmeijer_inputs`があればWindmeijer補正後の共分散、無ければサンドイッチ。
fn gmm_covariance(input: GmmCovarianceInput<'_>) -> Result<GmmCovariance, PanelError> {
    let GmmCovarianceInput {
        cov_type,
        weight_type,
        weight_cluster_codes,
        windmeijer_inputs,
        solution,
        residuals,
        residual_values,
        df_resid,
        df_model,
        n_slopes,
        entity_name,
        levels,
        dummy_leverage,
    } = input;
    // `Ω̂`の計算に渡す情報。`z`・`ztz`以外はどちらの経路でも同じ。
    let moment_input = |z, ztz| PanelMomentInput {
        z,
        ztz,
        residuals: residual_values,
        df_resid,
        df_model,
        n_slopes,
        entity_name,
        levels,
        dummy_leverage,
    };
    match (windmeijer_inputs, weight_type) {
        (
            Some(WindmeijerInputs {
                z,
                x,
                y,
                first_residuals,
            }),
            Some(weight_type),
        ) => {
            // 補正の係数は`Ω̂`の小標本補正と同じ自由度・効果の情報から決める（`ztz`は使わない）。
            let no_ztz = Mat::zeros(0, 0);
            let corrected = fe_windmeijer_covariance(
                weight_type,
                cov_type,
                &moment_input(&z, &no_ztz),
                weight_cluster_codes,
                &z,
                &x,
                &y,
                &first_residuals,
                solution,
                residuals,
            )?;
            Ok(GmmCovariance {
                cov_params: corrected.cov_params,
                wald_coordinates: corrected.wald,
                dk_bandwidth_used: None,
                n_clusters: corrected.n_clusters,
            })
        }
        // `check_applicable`が`TwoStep`（`weight_type`が`Some`）を保証するので到達しない
        // （未補正の分散を黙って返さないための防御的な`Result`。`iv::gmm`と同じ）。
        (Some(_), None) => {
            Err(CommonError::internal("the weight of the Windmeijer correction is missing").into())
        }
        (None, _) => {
            // `Ω̂`は白色化した`Z̃ = Z L⁻ᵀ`から組み立てて、直接`Ω̃ = L⁻¹Ω̂L⁻ᵀ`を得る（`iv::gmm`と同じ。
            // HC2・HC3のレバレッジ`z_i'(Z'Z)⁻¹z_i`は`Z`の列の線形変換で変わらない）。
            let z_tilde = solution.z_tilde();
            // `Z̃'Z̃`は古典的な`Ω̂`にだけ使う（他では作らない。HC2・HC3のレバレッジは`Z̃`のQRから）。
            let ztz_tilde = if matches!(cov_type, PanelCovType::Classical) {
                z_tilde.transpose() * z_tilde
            } else {
                Mat::zeros(0, 0)
            };
            let PanelMoment {
                omega: omega_tilde,
                dk_bandwidth_used,
                n_clusters,
            } = panel_moment_covariance(cov_type, &moment_input(z_tilde, &ztz_tilde))?;
            let (cov_params, wald_coordinates) = solution.covariance(&omega_tilde);
            Ok(GmmCovariance {
                cov_params,
                wald_coordinates,
                dk_bandwidth_used,
                n_clusters,
            })
        }
    }
}

/// 傾き係数の全体Wald χ²検定の`(統計量, p値)`。
///
/// `n_slopes = 0`（`x_exog`も`x_endog`も無い）はバインディングが拒否するので、通常は`Some`。
fn gmm_wald_test(
    wald_coordinates: &WaldCoordinates,
    solution: &GmmSolution,
    n_slopes: usize,
    levels: &[&GroupCodes],
    dummy_leverage: &DummyLeverageCache,
) -> Result<Option<(f64, f64)>, PanelError> {
    if n_slopes == 0 {
        return Ok(None);
    }
    // 傾きの共分散が特異な原因がレバレッジ1の行なら、その行を名指しする（FE-2SLSと同じ）。レバレッジは
    // 残差が直交する列（`GmmSolution::effective_regressors`）に吸収した効果の分を足したもので、
    // 失敗したときだけ求める。
    let leverage = || {
        let design = OrthonormalDesign::new(&solution.effective_regressors()).ok()?;
        let n = design.q().nrows();
        leverage_full(&design.row_leverages(), levels, n, dummy_leverage).ok()
    };
    wald_chi2_test(
        &wald_coordinates.coordinates,
        &wald_coordinates.meat,
        0,
        n_slopes,
    )
    .map(Some)
    .map_err(|source| PanelError::WaldTestFailed {
        source: name_unit_leverage_cause(source, leverage),
    })
}

#[cfg(test)]
mod tests;
