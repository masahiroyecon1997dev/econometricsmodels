//! Python境界の`fit`: `build_heckman_input`の後に`estimator`に応じて`HeckmanEstimator::fit`か
//! `fit_mle`を呼び、`HeckmanResult`を組み立てる。

use engine::nonlinear::common::MleFitOptions;
use engine::nonlinear::heckman::{HeckmanEstimator, HeckmanFitOptions};
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::input::{BuiltHeckmanInput, EstimatorCov, build_heckman_input, estimator_name};
use super::options::HeckmanOptions;
use super::result::HeckmanResult;
use crate::nonlinear::common::{mle_error_to_pyerr, solver_name};
use crate::shared::column_extraction::SelectedData;
use crate::shared::mat_conversion::mat_to_rows;

/// Heckmanを推定して`HeckmanResult`を返す。
///
/// # Errors
/// - `build_heckman_input`が返すエラー（列の抽出・役割・欠損値・`estimator`等の値）は
///   `ValidationError`
/// - `HeckmanEstimator::fit`・`fit_mle`が返す`MleError`は`mle_error_to_pyerr`で変換（詳細は
///   それぞれのdocコメント参照）
pub(crate) fn fit(
    py: Python<'_>,
    data: SelectedData,
    y: String,
    x: Vec<String>,
    selected: String,
    x_select: Vec<String>,
    options: &HeckmanOptions,
) -> PyResult<HeckmanResult> {
    let SelectedData { source, frame } = data;
    // 取り込み済みの`frame`以降はPythonオブジェクトに触れないので、GILを手放して走らせる
    // （結果の組み立てまで手放した側で行う）。
    py.detach(|| fit_frame(&frame, source, y, x, selected, x_select, options))
}

/// [`fit`]の純Rust部分。`source`は結果に載せるだけで、GILが要る操作はしない。
fn fit_frame(
    df: &DataFrame,
    source: Py<PyAny>,
    y: String,
    x: Vec<String>,
    selected: String,
    x_select: Vec<String>,
    options: &HeckmanOptions,
) -> PyResult<HeckmanResult> {
    let dep_var_name = y.clone();
    let selected_name = selected.clone();
    let BuiltHeckmanInput {
        input,
        estimator_cov,
        cov_type_name,
        solver,
    } = build_heckman_input(df, y, x, selected, x_select, options)?;

    let estimator = match estimator_cov {
        EstimatorCov::TwoStep(cov_type) => HeckmanEstimator::fit(
            input,
            HeckmanFitOptions {
                solver,
                max_iter: options.max_iter,
                tol: options.tol,
                raise_on_non_convergence: options.raise_on_non_convergence,
                cov_type,
                confidence_level: options.confidence_level,
            },
        ),
        EstimatorCov::Mle(cov_type) => HeckmanEstimator::fit_mle(
            input,
            MleFitOptions {
                solver,
                max_iter: options.max_iter,
                tol: options.tol,
                raise_on_non_convergence: options.raise_on_non_convergence,
                cov_type,
                confidence_level: options.confidence_level,
            },
        ),
    }
    .map_err(mle_error_to_pyerr)?;

    let df_model = estimator.df_model();
    Ok(HeckmanResult {
        n_clusters: estimator.n_clusters().map(|g| g as i64),
        cov_rank_bound: estimator.cov_rank_bound(),
        params: estimator.params().to_vec(),
        std_errors: estimator.std_errors().to_vec(),
        cov_params: mat_to_rows(estimator.cov_params()),
        test_stats: estimator.test_stats().to_vec(),
        stat_dist: estimator.stat_dist().name().to_string(),
        stat_df: estimator.stat_dist().df().map(|df| df as i64),
        p_values: estimator.p_values().to_vec(),
        conf_lower: estimator.conf_lower().to_vec(),
        conf_upper: estimator.conf_upper().to_vec(),
        outcome_param_names: estimator.outcome_param_names().to_vec(),
        selection_param_names: estimator.selection_param_names().to_vec(),
        dep_var_name,
        selected_name,
        sigma: estimator.sigma(),
        rho: estimator.rho(),
        rho_truncated: estimator.rho_truncated(),
        // two-stepには尤度が無く、`None`になる。
        log_likelihood: estimator.log_likelihood(),
        aic: estimator.aic(),
        bic: estimator.bic(),
        n_obs: estimator.n_obs(),
        n_selected: estimator.n_selected(),
        df_model,
        // two-stepは段階ごとに自由度が違い、モデルで1つの値が無い（`None`）。
        df_resid: estimator.df_resid(),
        wald_statistic: estimator.wald_statistic(),
        wald_p_value: estimator.wald_p_value(),
        wald_dist: "chi2".to_string(),
        wald_df: (df_model > 0).then_some(df_model),
        selection_bias_statistic: estimator.selection_bias_statistic(),
        selection_bias_p_value: estimator.selection_bias_p_value(),
        converged: estimator.converged(),
        n_iter: estimator.n_iter(),
        estimator: estimator_name(estimator.fitted().kind()).to_string(),
        cov_type: cov_type_name.to_string(),
        solver: solver_name(solver).to_string(),
        fitted: estimator.into_fitted(),
        source_data: source,
    })
}
