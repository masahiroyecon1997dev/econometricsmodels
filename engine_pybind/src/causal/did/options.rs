//! DIDの推定オプション。

use pyo3::prelude::*;

use crate::shared::column_extraction::extract_column_list;
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_int, extract_strict_opt_column,
    extract_strict_text,
};

/// Estimation options for DID (difference-in-differences).
///
/// All arguments are keyword-only.
///
/// Options by purpose:
///
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`.
/// - Comparisons: `control_group`, `anticipation`.
/// - Covariate adjustment: `covariates`.
/// - Event study: `relative_time`.
/// - Data without an entity column: `repeated_cross_section`.
/// - Confidence intervals: `confidence_level`.
// module/from_py_objectの理由は`OLSOptions`と同じ（`engine_pybind/src/linear/ols/options.rs`参照）。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct DIDOptions {
    /// Standard error type: "robust" (default) or "cluster". Case-insensitive. "robust" treats
    /// the sampled units as independent: entities for panel data, and rows for repeated cross
    /// sections. "cluster" treats the groups of `cluster` as independent. No small-sample
    /// correction is applied.
    #[pyo3(get)]
    pub cov_type: String,

    /// Confidence level for confidence intervals, in the range (0, 1). Defaults to 0.95.
    #[pyo3(get)]
    pub confidence_level: f64,

    /// Column name of the clusters, such as the state in which a policy is adopted. Required
    /// when `cov_type="cluster"` and rejected otherwise. For panel data it must be constant
    /// within each entity.
    #[pyo3(get)]
    pub cluster: Option<String>,

    /// Column names of numeric covariates. Defaults to `[]` (no covariates). When given, every
    /// ATT(g,t) is estimated with the doubly robust estimator of Sant'Anna and Zhao (2020), so
    /// that parallel trends need to hold only conditional on them. An intercept is added; for a
    /// categorical variable, create dummy columns and leave one category out. Panel data use the
    /// value in the earlier of the two compared periods, and repeated cross sections the value of
    /// each row. Control units with an estimated propensity score of 0.995 or more get no weight
    /// in the average over the control units (they are counted in the `n_trimmed` column of
    /// `group_time_effects`). Reading this attribute returns a copy: assign a new list to change
    /// it.
    #[pyo3(get)]
    pub covariates: Vec<String>,

    /// Control units: "never_treated" (default), the units that are never treated in the data,
    /// or "not_yet_treated", which also includes the units of other cohorts that are untreated,
    /// and not in an anticipation period, in both compared periods (the base period and `t`).
    /// Case-insensitive.
    #[pyo3(get)]
    pub control_group: String,

    /// Number of periods before the treatment in which units may already react to it. The base
    /// period moves that many periods earlier. It is counted in periods of the data whatever
    /// `relative_time` is. Defaults to 0.
    #[pyo3(get)]
    pub anticipation: i64,

    /// How the time since the start of the treatment is counted: "periods" (default), the
    /// number of periods of the data, in time order, or "values", the difference of the time
    /// values, which needs an integer time column. Case-insensitive.
    #[pyo3(get)]
    pub relative_time: String,

    /// Set to `True` together with `entity=None` for repeated cross sections, where each row is
    /// a different unit. Either one without the other raises `ValidationError`. Defaults to
    /// `False`.
    #[pyo3(get)]
    pub repeated_cross_section: bool,
}

crate::shared::pickle::impl_pickle_state!(DIDOptions {
    cov_type,
    confidence_level,
    cluster,
    covariates,
    control_group,
    anticipation,
    relative_time,
    repeated_cross_section,
});

impl DIDOptions {
    /// このオプションが指名するデータの列（`covariates`・`cluster`）。使われるかどうかに
    /// よらず返す。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.covariates
            .iter()
            .chain(&self.cluster)
            .cloned()
            .collect()
    }
}

#[pymethods]
impl DIDOptions {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    #[new]
    #[pyo3(signature = (
        *,
        cov_type = "robust".to_string(),
        confidence_level = 0.95,
        cluster = None,
        covariates = Vec::new(),
        control_group = "never_treated".to_string(),
        anticipation = 0,
        relative_time = "periods".to_string(),
        repeated_cross_section = false,
    ))]
    // 引数は公開するオプションと1対1で、すべてキーワード専用。
    #[allow(clippy::too_many_arguments)]
    fn new(
        #[pyo3(from_py_with = crate::shared::option_values::cov_type_arg)] cov_type: String,
        #[pyo3(from_py_with = crate::shared::option_values::confidence_level_arg)]
        confidence_level: f64,
        #[pyo3(from_py_with = crate::shared::option_values::cluster_arg)] cluster: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::covariates_arg)] covariates: Vec<
            String,
        >,
        #[pyo3(from_py_with = crate::shared::option_values::control_group_arg)]
        control_group: String,
        #[pyo3(from_py_with = crate::shared::option_values::anticipation_arg)] anticipation: i64,
        #[pyo3(from_py_with = crate::shared::option_values::relative_time_arg)]
        relative_time: String,
        #[pyo3(from_py_with = crate::shared::option_values::repeated_cross_section_arg)]
        repeated_cross_section: bool,
    ) -> Self {
        Self {
            cov_type,
            confidence_level,
            cluster,
            covariates,
            control_group,
            anticipation,
            relative_time,
            repeated_cross_section,
        }
    }

    #[setter]
    fn set_cov_type(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.cov_type = extract_strict_text(value, "cov_type")?;
        Ok(())
    }

    #[setter]
    fn set_confidence_level(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.confidence_level = extract_strict_float(value, "confidence_level")?;
        Ok(())
    }

    #[setter]
    fn set_cluster(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.cluster = extract_strict_opt_column(value, "cluster")?;
        Ok(())
    }

    #[setter]
    fn set_covariates(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.covariates = extract_column_list(value, "covariates")?;
        Ok(())
    }

    #[setter]
    fn set_control_group(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.control_group = extract_strict_text(value, "control_group")?;
        Ok(())
    }

    #[setter]
    fn set_anticipation(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.anticipation = extract_strict_int(value, "anticipation")?;
        Ok(())
    }

    #[setter]
    fn set_relative_time(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.relative_time = extract_strict_text(value, "relative_time")?;
        Ok(())
    }

    #[setter]
    fn set_repeated_cross_section(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.repeated_cross_section = extract_strict_bool(value, "repeated_cross_section")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "DIDOptions(cov_type={}, confidence_level={}, cluster={}, covariates={}, \
             control_group={}, anticipation={}, relative_time={}, repeated_cross_section={})",
            self.cov_type.py_repr(),
            self.confidence_level.py_repr(),
            self.cluster.py_repr(),
            self.covariates.py_repr(),
            self.control_group.py_repr(),
            self.anticipation.py_repr(),
            self.relative_time.py_repr(),
            self.repeated_cross_section.py_repr()
        )
    }
}
