//! `KClassEstimator::fit`の本体（第一段階・κ・点推定・共分散・検定をつなぐ）。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く。

use super::KClassEstimator;
use super::kappa::liml_kappa;
use super::solve::{KClassSolution, solve_k_class};
use crate::iv::common::{
    IvError, IvInput, KClassSpec, SecondStageData, hcat, residuals_on_original_scale,
    second_stage_data, structural_total_sum_of_squares, validate_iv_fit_inputs, wu_hausman_test,
};
use crate::iv::two_sls::{CovStage, covariance_stage, overid_test};
use crate::linear::common::LeastSquaresError;
use crate::linear::ols::CovType;
use crate::shared::error::{CommonError, MatrixKind};
use crate::shared::goodness_of_fit::is_perfect_fit;
use crate::shared::inference::{InferenceTable, inference_table};
use crate::shared::large_df::StudentT;
use crate::shared::orthonormal::OrthonormalDesign;
use crate::shared::validation::validate_has_regressors;
use crate::shared::wald::{name_unit_leverage_cause, wald_f_test};

/// [`KClassEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_k_class(
    input: IvInput,
    spec: KClassSpec,
    cov_type: CovType,
    confidence_level: f64,
) -> Result<KClassEstimator, IvError> {
    // faer のグローバル並列度を Par::Seq に固定する（`crate::shared::parallelism`）。
    crate::shared::parallelism::ensure_serial();

    validate_iv_fit_inputs(&input, &cov_type, confidence_level, None, Some(&spec))?;

    let SecondStageData {
        x_hat,
        first_stage_residuals,
        weak_instrument_f_statistics,
        param_names,
    } = second_stage_data(&input, &cov_type, confidence_level)?;

    let n = input.nobs();
    let k = x_hat.ncols();
    validate_has_regressors(n, k).map_err(|source| IvError::SecondStageFailed {
        source: source.into(),
    })?;
    let design =
        OrthonormalDesign::new_checked(&x_hat).map_err(|err| IvError::SecondStageFailed {
            source: LeastSquaresError::from_rank_deficient(err, &x_hat, &param_names),
        })?;
    drop(x_hat);

    let kappa = match spec {
        KClassSpec::Liml => liml_kappa(&input, &first_stage_residuals)?,
        KClassSpec::Fuller { alpha } => {
            // `n > l`は`validate_iv_fit_inputs`が検証済み。
            let l = input.k_exog() + input.k_instruments();
            let liml = liml_kappa(&input, &first_stage_residuals)?;
            // κが負になる`alpha`は弾く（指定のκが0以上であることと揃える）。
            let upper = liml * ((n - l) as f64);
            if alpha > upper {
                return Err(IvError::FullerAlphaTooLarge { alpha, upper });
            }
            // `alpha == upper`の丸め誤差で負にならないようにする。
            (liml - alpha / ((n - l) as f64)).max(0.0)
        }
        KClassSpec::Fixed { kappa } => kappa,
    };

    let x_structural = hcat(input.x_exog(), input.x_endog());
    let solution = solve_k_class(
        &design,
        &first_stage_residuals,
        &x_structural,
        input.y(),
        kappa,
    );
    drop(x_structural);
    let KClassSolution {
        params: beta,
        coordinates,
        h_inverse,
        residuals,
        ssr,
    } = solution.ok_or_else(|| match spec {
        // `κ ≤ 1`の`H`は`X̂'X̂`以上なので、正定値でなくなるのは`κ > 1`の指定だけ。
        KClassSpec::Fixed { kappa } if kappa > 1.0 => IvError::KappaTooLarge { kappa },
        _ => CommonError::NearSingularMatrix {
            matrix: MatrixKind::KClassMoment,
        }
        .into(),
    })?;

    let df_resid = n - k;
    let sst = structural_total_sum_of_squares(&input);
    if is_perfect_fit(ssr, sst, k) {
        return Err(CommonError::PerfectFit.into());
    }

    // meatは2SLSと同じ（`X̂ = QR`の直交座標で、スコアは`Q`と構造残差）。breadの`H̃⁻¹`を挟む。
    // classicalの`covariance_stage`は`s²I`を返すので、片側だけ掛けて`s²H̃⁻¹`にする。
    let CovStage {
        cov_params: meat,
        df_inference,
        hac_lags_used,
        n_clusters,
    } = covariance_stage(
        &cov_type,
        design.q(),
        &residuals,
        &design.identity(),
        ssr,
        df_resid,
    )?;
    let bread_meat = &meat * &h_inverse;
    let cov_coordinates = if matches!(cov_type, CovType::Classical) {
        bread_meat
    } else {
        &h_inverse * bread_meat
    };
    let cov_params = design.coefficient_covariance(&cov_coordinates);

    let k_constant = usize::from(input.has_intercept());
    let df_model = k - k_constant;
    // `b̃ = Rβ̂`と`R V R' = cov_coordinates`。`R⁻¹`が上三角なので、末尾の傾きの検定は直交座標の
    // 末尾ブロックだけで決まる。
    let (wald_statistic, wald_p_value) = if df_model == 0 {
        (None, None)
    } else {
        let (statistic, p_value) = wald_f_test(
            &coordinates,
            &cov_coordinates,
            k_constant,
            df_model,
            df_inference,
        )
        .map_err(|err| name_unit_leverage_cause(err, || Some(design.row_leverages())))?;
        (Some(statistic), Some(p_value))
    };
    drop(design);

    let t_dist =
        StudentT::new(df_inference as f64).map_err(|e| CommonError::internal(e.to_string()))?;
    let InferenceTable {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_table(&beta, &cov_params, &t_dist, confidence_level);

    let r_squared = 1.0 - ssr / sst;
    let adj_r_squared = 1.0 - ((n - k_constant) as f64 / df_resid as f64) * (1.0 - r_squared);

    let residual_columns: Vec<&[f64]> = first_stage_residuals.iter().map(Vec::as_slice).collect();
    let wu_hausman = wu_hausman_test(&input, &residual_columns, &cov_type, confidence_level)?;
    // 任意のκでは統計量がχ²に従う根拠が無いので、LIML・Fullerだけで計算する。
    let overid = match spec {
        KClassSpec::Liml | KClassSpec::Fuller { .. } => {
            overid_test(&input, &cov_type, hac_lags_used, &residuals, ssr)?
        }
        KClassSpec::Fixed { .. } => None,
    };
    let residuals = residuals_on_original_scale(&input, residuals);

    Ok(KClassEstimator {
        kappa,
        weak_instrument_f_statistics,
        params: beta,
        param_names,
        dep_var_name: input.dep_var_name().to_string(),
        cov_type,
        residuals,
        std_errors,
        cov_params,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        df_resid,
        df_inference,
        hac_lags_used,
        n_clusters,
        df_model,
        r_squared,
        adj_r_squared,
        wald_statistic,
        wald_p_value,
        wu_hausman_statistic: wu_hausman.as_ref().map(|t| t.statistic),
        wu_hausman_p_value: wu_hausman.as_ref().map(|t| t.p_value),
        wu_hausman_df: wu_hausman.as_ref().map(|t| t.df),
        overid_kind: overid.as_ref().map(|t| t.kind),
        overid_statistic: overid.as_ref().map(|t| t.statistic),
        overid_p_value: overid.as_ref().map(|t| t.p_value),
        overid_df: overid.as_ref().map(|t| t.df),
    })
}

#[cfg(test)]
mod tests;
