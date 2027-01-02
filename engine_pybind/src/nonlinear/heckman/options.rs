//! `HeckmanOptions`（Heckmanの推定オプション）。

use crate::nonlinear::common::resolve_mle_tol_default;
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_int, extract_strict_opt_column,
    extract_strict_text,
};
use pyo3::prelude::*;

/// Estimation options for the Heckman sample selection model.
///
/// All arguments are keyword-only.
///
/// Options by purpose:
///
/// - Estimator: `estimator`.
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`.
/// - Optimizer (of the selection probit, or of the joint likelihood with
///   `estimator="mle"`): `solver`, `max_iter`, `tol`, `raise_on_non_convergence`.
/// - Confidence intervals: `confidence_level`.
/// - Model: `include_intercept`.
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct HeckmanOptions {
    /// Estimator: `"two_step"` (default; Heckman's two-step estimator) or
    /// `"mle"` (joint maximum likelihood of both equations). Case-insensitive.
    #[pyo3(get)]
    pub estimator: String,

    /// Standard error type. Case-insensitive.
    ///
    /// With `estimator="two_step"`: "classical" (Heckman's correction for the two
    /// steps), "hc0", "hc1" or "cluster". With `estimator="mle"`: "classical"
    /// (inverse of the observed information), "opg", "hc0", "hc1" or "cluster".
    #[pyo3(get)]
    pub cov_type: String,

    /// Whether to automatically add an intercept column to both equations.
    #[pyo3(get)]
    pub include_intercept: bool,

    /// Confidence level for confidence intervals, in the range (0, 1).
    /// Defaults to 0.95 (a 95% confidence interval).
    #[pyo3(get)]
    pub confidence_level: f64,

    /// Column name to use as the cluster group key when `cov_type="cluster"`.
    /// Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub cluster: Option<String>,

    /// Optimization solver: one of "newton" (default), "bfgs", "lbfgs".
    /// Case-insensitive.
    ///
    /// With `estimator="two_step"`, `solver`, `max_iter`, `tol` and
    /// `raise_on_non_convergence` apply to the selection probit. With `"mle"` they
    /// apply to the joint likelihood only: the starting values are two-step
    /// estimates computed with default settings.
    #[pyo3(get)]
    pub solver: String,

    /// Maximum number of iterations, an integer from 1 to 10,000 (anything else
    /// raises `ValidationError`).
    #[pyo3(get)]
    pub max_iter: i64,

    /// Convergence tolerance, interpreted as in
    /// `ProbitOptions.tol`: the default depends on `solver` (`1e-6` for `"newton"`,
    /// `1e-8` for `"bfgs"` and `"lbfgs"`) and is resolved once, when the options
    /// object is created. As there, a stop more than `0.01` standard errors
    /// from the maximum counts as not converged
    /// (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`); pass a smaller `tol` then.
    #[pyo3(get)]
    pub tol: f64,

    /// If true (default), raise `ComputationError` when the optimizer fails to
    /// converge (including a stop too far from the maximum, see `tol`), when
    /// the selection equation is separated or, with
    /// `estimator="mle"`, when the estimate of `rho` runs to -1 or 1
    /// (`SELECTION_CORRELATION_AT_BOUND`). If false, continue with the final
    /// iterate and return a result with `converged=False`. An error is still
    /// raised if the result cannot be computed (for example the covariance matrix
    /// or the second step).
    #[pyo3(get)]
    pub raise_on_non_convergence: bool,
}

crate::shared::pickle::impl_pickle_state!(HeckmanOptions {
    estimator,
    cov_type,
    include_intercept,
    confidence_level,
    cluster,
    solver,
    max_iter,
    tol,
    raise_on_non_convergence,
});

impl HeckmanOptions {
    /// このオプションが指名するデータの列（`cluster`）。使われるかどうか（`cov_type`）にはよらず、
    /// 指名されたものを全て返す。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.cluster.iter().cloned().collect()
    }
}

#[pymethods]
impl HeckmanOptions {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    #[new]
    #[pyo3(signature = (
        *,
        estimator = "two_step".to_string(),
        cov_type = "classical".to_string(),
        include_intercept = true,
        confidence_level = 0.95,
        cluster = None,
        solver = "newton".to_string(),
        max_iter = 35,
        tol = None,
        raise_on_non_convergence = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        #[pyo3(from_py_with = crate::shared::option_values::estimator_arg)] estimator: String,
        #[pyo3(from_py_with = crate::shared::option_values::cov_type_arg)] cov_type: String,
        #[pyo3(from_py_with = crate::shared::option_values::include_intercept_arg)]
        include_intercept: bool,
        #[pyo3(from_py_with = crate::shared::option_values::confidence_level_arg)] confidence_level: f64,
        #[pyo3(from_py_with = crate::shared::option_values::cluster_arg)] cluster: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::solver_arg)] solver: String,
        #[pyo3(from_py_with = crate::shared::option_values::max_iter_arg)] max_iter: i64,
        #[pyo3(from_py_with = crate::shared::option_values::tol_arg)] tol: Option<f64>,
        #[pyo3(from_py_with = crate::shared::option_values::raise_on_non_convergence_arg)]
        raise_on_non_convergence: bool,
    ) -> Self {
        // `tol`の既定値はsolver依存（理由は`resolve_mle_tol_default`参照）。
        let tol = resolve_mle_tol_default(&solver, tol);
        Self {
            estimator,
            cov_type,
            include_intercept,
            confidence_level,
            cluster,
            solver,
            max_iter,
            tol,
            raise_on_non_convergence,
        }
    }

    #[setter]
    fn set_estimator(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.estimator = extract_strict_text(value, "estimator")?;
        Ok(())
    }

    #[setter]
    fn set_cov_type(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.cov_type = extract_strict_text(value, "cov_type")?;
        Ok(())
    }

    #[setter]
    fn set_include_intercept(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.include_intercept = extract_strict_bool(value, "include_intercept")?;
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
    fn set_solver(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.solver = extract_strict_text(value, "solver")?;
        Ok(())
    }

    #[setter]
    fn set_max_iter(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.max_iter = extract_strict_int(value, "max_iter")?;
        Ok(())
    }

    #[setter]
    fn set_tol(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.tol = extract_strict_float(value, "tol")?;
        Ok(())
    }

    #[setter]
    fn set_raise_on_non_convergence(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.raise_on_non_convergence = extract_strict_bool(value, "raise_on_non_convergence")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "HeckmanOptions(estimator={}, cov_type={}, include_intercept={}, \
             confidence_level={}, cluster={}, solver={}, max_iter={}, tol={}, \
             raise_on_non_convergence={})",
            self.estimator.py_repr(),
            self.cov_type.py_repr(),
            self.include_intercept.py_repr(),
            self.confidence_level.py_repr(),
            self.cluster.py_repr(),
            self.solver.py_repr(),
            self.max_iter.py_repr(),
            self.tol.py_repr(),
            self.raise_on_non_convergence.py_repr()
        )
    }
}
