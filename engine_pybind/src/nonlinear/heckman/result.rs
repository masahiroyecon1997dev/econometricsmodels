//! `HeckmanResult`（Heckmanの推定結果）と、その`#[pymethods]`（`predict`・`augment`・`pred_table`・
//! `marginal_effects`）。
//!
//! 係数ごとの量は`[β, γ, β_λ]`（two-step）または`[β, γ, ρ, σ]`（最尤推定）の順の平坦な配列で持ち、
//! 方程式ごとの入れ子はPython側で組み立てる。

use engine::nonlinear::heckman::{HeckmanFitted, HeckmanTarget};
use engine::nonlinear::probit::ProbitInput;
use engine::shared::cov_rank::CovRankBound;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::input::{
    OutcomeColumns, check_selected_regressors, estimator_name, extract_outcome_columns,
    extract_selection_columns, parse_estimator, validate_heckman_roles,
};
use crate::nonlinear::common::{
    MARGINAL_EFFECTS_COV_LEVEL, MarginalEffectsResult, mle_error_to_pyerr,
    parse_marginal_effects_at,
};
use crate::shared::augment::append_optional_predicted_column;
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    extract_prediction_x_columns, select_columns, x_column_names,
};
use crate::shared::errors::guard;
use crate::shared::mat_conversion::mat_to_rows;
use crate::shared::option_values::parse_choice;

/// Estimation results for the Heckman sample selection model.
///
/// Structured data only (no `summary()`). `params`, `std_errors`, `test_stats`,
/// `p_values`, `conf_lower`, `conf_upper` and both axes of `cov_params` share one
/// order: the outcome equation (`outcome_param_names`), then the selection
/// equation (`selection_param_names`), then the auxiliary parameters: the
/// coefficient of the inverse Mills ratio (`"two_step"`), or `rho` and `sigma`
/// (`"mle"`).
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct HeckmanResult {
    /// Number of clusters `G` (`None` unless `cov_type="cluster"`).
    #[pyo3(get)]
    pub n_clusters: Option<i64>,
    /// `cov_params`のランクの上限がパラメータ数を下回るときの上限（`repr`と
    /// `cov_params_rank_deficient`が読む）。
    pub(crate) cov_rank_bound: Option<CovRankBound>,
    #[pyo3(get)]
    pub params: Vec<f64>,
    #[pyo3(get)]
    pub std_errors: Vec<f64>,
    #[pyo3(get)]
    pub cov_params: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub test_stats: Vec<f64>,
    /// Distribution of `test_stats`: always `"normal"`.
    #[pyo3(get)]
    pub stat_dist: String,
    /// Degrees of freedom of the t distribution (always `None`).
    #[pyo3(get)]
    pub stat_df: Option<i64>,
    #[pyo3(get)]
    pub p_values: Vec<f64>,
    #[pyo3(get)]
    pub conf_lower: Vec<f64>,
    #[pyo3(get)]
    pub conf_upper: Vec<f64>,
    /// Names of the outcome equation's coefficients (`"const"` first when an
    /// intercept is included).
    #[pyo3(get)]
    pub outcome_param_names: Vec<String>,
    /// Names of the selection equation's coefficients (`"const"` first when an
    /// intercept is included).
    #[pyo3(get)]
    pub selection_param_names: Vec<String>,
    #[pyo3(get)]
    pub dep_var_name: String,
    /// Column name of the selection indicator.
    #[pyo3(get)]
    pub selected_name: String,
    /// Standard deviation of the outcome equation's error.
    #[pyo3(get)]
    pub sigma: f64,
    /// Correlation between the two errors, in `[-1, 1]`.
    #[pyo3(get)]
    pub rho: f64,
    /// Whether the estimate of `rho` was outside `[-1, 1]` and was set to the bound.
    /// Always `False` for the maximum likelihood estimator.
    #[pyo3(get)]
    pub rho_truncated: bool,
    /// Log-likelihood. `None` for the two-step estimator, which has no likelihood;
    /// `aic` and `bic` are then `None` too.
    #[pyo3(get)]
    pub log_likelihood: Option<f64>,
    #[pyo3(get)]
    pub aic: Option<f64>,
    #[pyo3(get)]
    pub bic: Option<f64>,
    /// Number of rows, including the ones not selected.
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_selected: usize,
    /// Number of slope coefficients of the outcome equation.
    #[pyo3(get)]
    pub df_model: usize,
    /// `n_obs` minus the number of parameters. `None` for the two-step estimator
    /// (the two steps have different degrees of freedom).
    #[pyo3(get)]
    pub df_resid: Option<i64>,
    /// Wald test statistic that all slope coefficients of the outcome equation are
    /// zero. `NaN` when `df_model == 0`.
    #[pyo3(get)]
    pub wald_statistic: f64,
    #[pyo3(get)]
    pub wald_p_value: f64,
    /// Distribution of `wald_statistic`: always `"chi2"`.
    #[pyo3(get)]
    pub wald_dist: String,
    #[pyo3(get)]
    pub wald_df: Option<usize>,
    /// Test of no selection bias: the z statistic of the inverse Mills ratio
    /// coefficient (`"two_step"`) or of `atanh(rho)` (`"mle"`).
    #[pyo3(get)]
    pub selection_bias_statistic: f64,
    #[pyo3(get)]
    pub selection_bias_p_value: f64,
    /// Whether the optimizer of the first-stage probit (`"two_step"`) or of
    /// the joint likelihood (`"mle"`) converged. With `"mle"`, it is also
    /// `False` for a stop at a point that is not a maximum.
    #[pyo3(get)]
    pub converged: bool,
    /// Iterations of that optimizer.
    #[pyo3(get)]
    pub n_iter: usize,
    /// Estimator actually used: `"two_step"` or `"mle"`.
    #[pyo3(get)]
    pub estimator: String,
    #[pyo3(get)]
    pub cov_type: String,
    #[pyo3(get)]
    pub solver: String,
    /// Not exposed to Python; only the post-estimation methods read it.
    pub(super) fitted: HeckmanFitted,
    /// The `polars.DataFrame` kept by `fit()`: a shallow copy of the one passed in.
    pub(super) source_data: Py<PyAny>,
}

// `x`・`selected`・`x_select`は状態に入れない（`source_data`の列から作り直せる）。入れるのは、列名・
// 切片の有無・係数・分散共分散行列・`selection`が持つ`V_γ`と、推定量の種類。
impl crate::shared::pickle::PickleFieldFromSource for HeckmanFitted {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use crate::shared::pickle::{PickleField, to_tuple};
        let input = self.selection().input();
        let has_intercept = self.include_intercept();
        let x_names = x_column_names(self.outcome_param_names(), has_intercept).to_vec();
        let x_select_names = x_column_names(input.param_names(), has_intercept).to_vec();
        to_tuple(
            py,
            vec![
                x_names.to_py(py)?,
                x_select_names.to_py(py)?,
                input.dep_var_name().to_string().to_py(py)?,
                has_intercept.to_py(py)?,
                self.params().to_vec().to_py(py)?,
                self.cov_params().to_py(py)?,
                self.selection().cov_params().to_py(py)?,
                estimator_name(self.kind()).to_string().to_py(py)?,
                self.cov_standardized().to_py(py)?,
                self.selection().cov_standardized().to_py(py)?,
            ],
        )
    }

    fn from_py(obj: &Bound<'_, PyAny>, source: &Bound<'_, PyAny>) -> Option<Self> {
        use crate::shared::pickle::{PickleField, from_tuple};
        let items = from_tuple(obj, 10)?;
        let x_names: Vec<String> = PickleField::from_py(&items[0])?;
        let x_select_names: Vec<String> = PickleField::from_py(&items[1])?;
        let selected_name: String = PickleField::from_py(&items[2])?;
        let has_intercept: bool = PickleField::from_py(&items[3])?;
        let params: Vec<f64> = PickleField::from_py(&items[4])?;
        let estimator: String = PickleField::from_py(&items[7])?;
        let kind = parse_estimator(&estimator).ok()?;
        // 列を読む前に`fit()`と同じ役割の検査と係数の数の確認を通す（改ざんされた列名から巨大な行列を
        // 確保しないため）。
        let k_constant = usize::from(has_intercept);
        let p = x_names.len() + x_select_names.len() + 2 * k_constant + kind.n_auxiliary();
        validate_heckman_roles(
            None,
            &x_names,
            &selected_name,
            &x_select_names,
            has_intercept,
        )
        .ok()?;
        if params.len() != p {
            return None;
        }
        let mut columns = vec![selected_name.clone()];
        columns.extend(x_names.iter().cloned());
        columns.extend(x_select_names.iter().cloned());
        let data = select_columns(source, "source_data", &columns).ok()?;
        let outcome = extract_outcome_columns(&data.frame, &x_names, &selected_name).ok()?;
        check_selected_regressors(&outcome, &x_names, &selected_name).ok()?;
        let x_select = extract_selection_columns(&data.frame, &x_select_names).ok()?;
        let OutcomeColumns { x, selected } = outcome;
        if selected.is_empty() {
            return None;
        }

        let mut outcome_param_names = Vec::with_capacity(x_names.len() + k_constant);
        if has_intercept {
            outcome_param_names.push("const".to_string());
        }
        outcome_param_names.extend(x_names);
        let selection_input = ProbitInput::from_columns(
            &selected,
            &x_select,
            x_select_names,
            has_intercept,
            selected_name,
        )
        .ok()?;
        HeckmanFitted::from_parts(
            kind,
            selection_input,
            PickleField::from_py(&items[6])?,
            PickleField::from_py(&items[9])?,
            x,
            outcome_param_names,
            params,
            PickleField::from_py(&items[5])?,
            PickleField::from_py(&items[8])?,
        )
        .ok()
    }
}

crate::shared::pickle::impl_pickle_state!(HeckmanResult {
    n_clusters,
    cov_rank_bound,
    params,
    std_errors,
    cov_params,
    test_stats,
    stat_dist,
    stat_df,
    p_values,
    conf_lower,
    conf_upper,
    outcome_param_names,
    selection_param_names,
    dep_var_name,
    selected_name,
    sigma,
    rho,
    rho_truncated,
    log_likelihood,
    aic,
    bic,
    n_obs,
    n_selected,
    df_model,
    df_resid,
    wald_statistic,
    wald_p_value,
    wald_dist,
    wald_df,
    selection_bias_statistic,
    selection_bias_p_value,
    converged,
    n_iter,
    estimator,
    cov_type,
    solver,
    source_data,
} rebuilt_from(source_data) {
    fitted
});

impl HeckmanResult {
    /// `new_data`の予測値。`target`が使う列だけを取り込む。1つ目の値は予測値を計算した
    /// `new_data`の浅いコピー（`augment()`が列を足す先）。
    fn predict_new(
        &self,
        new_data: &Bound<'_, PyAny>,
        target: HeckmanTarget,
    ) -> PyResult<(Py<PyAny>, Vec<Option<f64>>)> {
        let has_intercept = self.fitted.include_intercept();
        let (uses_x, uses_x_select) = match target {
            HeckmanTarget::ExpectedLatent => (true, false),
            HeckmanTarget::ProbSelected => (false, true),
            HeckmanTarget::ExpectedSelected => (true, true),
        };
        let outcome_names = self.fitted.outcome_param_names();
        let selection_names = self.fitted.selection_param_names();
        let mut columns = Vec::new();
        if uses_x {
            columns.extend_from_slice(x_column_names(outcome_names, has_intercept));
        }
        if uses_x_select {
            columns.extend_from_slice(x_column_names(selection_names, has_intercept));
        }
        let data = select_columns(new_data, "new_data", &columns)?;
        let extract = |used: bool, names: &[String], argument: &'static str, df: &DataFrame| {
            if used {
                let source = ColumnSource::new(argument, "new_data");
                extract_prediction_x_columns(df, names, has_intercept, source)
            } else {
                Ok(Vec::new())
            }
        };
        let x = extract(uses_x, outcome_names, "x", &data.frame)?;
        let x_select = extract(uses_x_select, selection_names, "x_select", &data.frame)?;
        let values = self
            .fitted
            .predict_new_data(target, data.frame.height(), &x, &x_select)
            .into_iter()
            .map(Some)
            .collect();
        Ok((data.source, values))
    }
}

#[pymethods]
impl HeckmanResult {
    /// `True` if `cov_params` is rank-deficient because `cov_type` sums the scores over too
    /// few clusters or periods for the number of parameters. `False` does not guarantee that
    /// `cov_params` has full rank.
    #[getter]
    fn cov_params_rank_deficient(&self) -> bool {
        self.cov_rank_bound.is_some()
    }

    /// `(rank bound, clusters or periods)` if `cov_params_rank_deficient`, for `repr`.
    #[getter(_cov_rank_bound)]
    fn rank_bound_and_groups(&self) -> Option<(usize, usize)> {
        self.cov_rank_bound.map(|b| (b.bound, b.n_groups))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    /// Predicted values for the training data used in `fit()`, or for `new_data`
    /// when given.
    ///
    /// `target` selects the quantity: `"expected_latent"` (`x'b`, the default),
    /// `"expected_selected"` (the expectation of the outcome given selection) or
    /// `"prob_selected"` (the probability of selection). For the training data, a
    /// row is null when a column the target uses is null; `new_data` must have no
    /// nulls in the columns the target uses.
    ///
    /// # Errors
    /// - `target` is not one of the three known values (case-insensitive):
    ///   `ValidationError`
    /// - A column the target uses is missing from `new_data`, cannot be cast to a
    ///   numeric type, or contains missing/NaN/infinite values: `ValidationError`
    #[pyo3(signature = (new_data=None, target="expected_latent".to_string()))]
    fn predict(
        &self,
        new_data: Option<&Bound<'_, PyAny>>,
        target: String,
    ) -> PyResult<pyo3_polars::PySeries> {
        guard(|| {
            // `augment()`の列名`predicted_{target}`と同じ名前にする。
            let name = format!("predicted_{}", target.to_lowercase());
            let target = parse_heckman_target(&target)?;
            let values = match new_data {
                Some(new_data) => self.predict_new(new_data, target)?.1,
                None => self.fitted.predict(target),
            };
            Ok(crate::shared::series::optional_float_series(&name, values))
        })
    }

    /// The source data (training data, or `new_data` when given) with the predicted
    /// values appended as a new column named `"predicted_{target}"`.
    ///
    /// Same `target` and `new_data` semantics as `predict()`.
    ///
    /// # Errors
    /// - Same as `predict()`.
    /// - The source data already has a column named `"predicted_{target}"`:
    ///   `ValidationError`
    #[pyo3(signature = (new_data=None, target="expected_latent".to_string()))]
    fn augment(
        &self,
        py: Python<'_>,
        new_data: Option<&Bound<'_, PyAny>>,
        target: String,
    ) -> PyResult<Py<PyAny>> {
        guard(|| {
            let column_name = format!("predicted_{}", target.to_lowercase());
            let target = parse_heckman_target(&target)?;
            let (source, values) = match new_data {
                Some(new_data) => self.predict_new(new_data, target)?,
                None => (self.source_data.clone_ref(py), self.fitted.predict(target)),
            };
            append_optional_predicted_column(source.bind(py), &column_name, values)
        })
    }

    /// 2x2 classification table of the selection equation, `table[actual][predicted]`,
    /// over all training rows. The predicted class is 1 when the probability of
    /// selection exceeds `threshold`.
    #[pyo3(signature = (threshold=0.5))]
    fn pred_table(&self, threshold: f64) -> PyResult<Vec<Vec<f64>>> {
        guard(|| Ok(mat_to_rows(&self.fitted.pred_table(threshold))))
    }

    /// Marginal effects with delta-method standard errors, for the same `target`
    /// values as `predict()`.
    ///
    /// The rows are the variables of `x` (`"expected_latent"`), of `x_select`
    /// (`"prob_selected"`), or of either (`"expected_selected"`: those of `x`
    /// first), without the intercept. `at` is evaluated over all rows.
    ///
    /// # Errors
    /// - `at` is not one of `"overall"`, `"mean"`, `"median"` (case-insensitive):
    ///   `ValidationError`
    /// - `target` is not one of the three known values (case-insensitive):
    ///   `ValidationError`
    /// - `confidence_level` is outside `(0, 1)`: `ValidationError`
    #[pyo3(signature = (
        at="overall".to_string(),
        target="expected_latent".to_string(),
        confidence_level=0.95,
    ))]
    fn marginal_effects(
        &self,
        py: Python<'_>,
        at: String,
        target: String,
        confidence_level: f64,
    ) -> PyResult<MarginalEffectsResult> {
        guard(|| {
            let at = parse_marginal_effects_at(&at)?;
            let target = parse_heckman_target(&target)?;
            // 推定量だけを使う純Rustの計算なので、GILを手放して走らせる。
            let effects = py
                .detach(|| self.fitted.marginal_effects(at, target, confidence_level))
                .map_err(mle_error_to_pyerr)?;
            Ok(MarginalEffectsResult::from_engine(&effects))
        })
    }

    /// Covariance matrix of the marginal effects (delta method), as
    /// `(param_names, rows)`, in the order of `marginal_effects()`.
    ///
    /// # Errors
    /// - `at` or `target` is not a known value: `ValidationError`
    #[pyo3(signature = (at="overall".to_string(), target="expected_latent".to_string()))]
    fn marginal_effects_cov(
        &self,
        py: Python<'_>,
        at: String,
        target: String,
    ) -> PyResult<(Vec<String>, Vec<Vec<f64>>)> {
        guard(|| {
            let at = parse_marginal_effects_at(&at)?;
            let target = parse_heckman_target(&target)?;
            let effects = py
                .detach(|| {
                    self.fitted
                        .marginal_effects(at, target, MARGINAL_EFFECTS_COV_LEVEL)
                })
                .map_err(mle_error_to_pyerr)?;
            Ok((effects.param_names().to_vec(), mat_to_rows(effects.cov())))
        })
    }
}

/// `target`文字列（大文字小文字を区別しない）を`HeckmanTarget`にする。
///
/// # Errors
/// `target`が既知の値のいずれでもない: `ValidationError`
fn parse_heckman_target(target: &str) -> PyResult<HeckmanTarget> {
    parse_choice(
        "target",
        target,
        &[
            ("expected_latent", HeckmanTarget::ExpectedLatent),
            ("expected_selected", HeckmanTarget::ExpectedSelected),
            ("prob_selected", HeckmanTarget::ProbSelected),
        ],
    )
}
