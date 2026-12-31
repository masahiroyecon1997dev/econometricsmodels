//! `IVOptions`（IVの推定オプション）。

use crate::linear::common::HacArgs;
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_opt_bool, extract_strict_opt_column,
    extract_strict_opt_float, extract_strict_opt_int, extract_strict_opt_text, extract_strict_text,
};
use pyo3::prelude::*;

/// Estimation options for IV (2SLS, GMM, LIML and k-class).
///
/// All arguments are keyword-only.
///
/// A single options class serves every estimator; fields that apply to only some
/// of them are documented as such.
///
/// Options by purpose:
///
/// - Estimator: `estimator`; with `"kclass"` also `kappa` (required), with
///   `"liml"` optionally `fuller_alpha`.
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`; with
///   `"hac"` also `hac_time` (required), `hac_bandwidth` and `hac_kernel`.
/// - GMM only: `gmm_type`, `gmm_weight_type` (the weight matrix of the point
///   estimate, with the same `cluster`, `hac_time`, `hac_bandwidth` and `hac_kernel` fields).
/// - GMM, `gmm_type="iterated"` or `"cue"` only: `gmm_max_iter`, `gmm_tol`,
///   `raise_on_non_convergence`.
/// - GMM, `gmm_type="two_step"` only: `windmeijer` (the Windmeijer 2005
///   correction of the standard errors).
/// - Confidence intervals: `confidence_level`.
/// - Model: `include_intercept`; `weight` (an analytic weight column, not for
///   `estimator="gmm"`).
// 各フィールドの意味・既定値の根拠は`docs/spec/iv-spec.md`。
// module/from_py_objectの理由は`OLSOptions`/`LogitOptions`と同じ
// （`engine_pybind/src/linear/ols/options.rs`のコメント参照）。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct IVOptions {
    /// Estimator: "2sls" (default), "gmm", "liml" or "kclass". Case-insensitive.
    ///
    /// "liml" is limited-information maximum likelihood, or Fuller's modification of it
    /// with `fuller_alpha`. "kclass" is the k-class estimator with a given `kappa`.
    #[pyo3(get)]
    pub estimator: String,

    /// The constant `kappa` of the k-class estimator, a finite number of at least 0: 0 gives
    /// the OLS coefficients and 1 the 2SLS coefficients. Required with `estimator="kclass"`;
    /// specifying it with any other estimator raises `ValidationError`. The robust,
    /// cluster and HAC standard errors are built for `kappa` close to 1, so at
    /// `kappa=0` they do not equal those of OLS.
    #[pyo3(get)]
    pub kappa: Option<f64>,

    /// Fuller's modification of LIML, a positive finite number (1 and 4 are the usual choices): the
    /// `kappa` used is the LIML value minus `fuller_alpha / (n - l)`, where `n` is the number of
    /// observations and `l` the number of exogenous variables and excluded instruments, including
    /// the constant. A value so large that `kappa` would be negative raises `ComputationError` at
    /// `fit()`. `None` (default) is plain LIML. Specifying it with any estimator other than "liml"
    /// raises `ValidationError`.
    #[pyo3(get)]
    pub fuller_alpha: Option<f64>,

    /// Standard error type: one of "classical", "hc0" through "hc3", "hac", "cluster".
    /// Case-insensitive. For `estimator="gmm"`, this is independent of `gmm_weight_type`
    /// (the weight matrix used for point estimation, see `gmm_weight_type` below), except
    /// with `windmeijer=True`, which requires the two to match.
    #[pyo3(get)]
    pub cov_type: String,

    /// Whether to automatically add an intercept column to `x_exog`.
    /// `x_endog`/`instruments` never get an automatic intercept column.
    #[pyo3(get)]
    pub include_intercept: bool,

    /// Column name of an analytic weight (the error variance is proportional to `1 / weight`), as
    /// in `WLS`: the chosen estimator is applied to the data multiplied by the square root of the
    /// weight, including the intercept. Every weight must be finite and strictly positive, and the
    /// column must differ from `y`; it may also be one of `x_exog`, `x_endog` or `instruments`.
    /// Weights are not normalized, and multiplying all of them by a constant changes no result.
    /// `residuals` stay on the original scale, and `first_stage()` returns `WLSResults` instead of
    /// `OLSResults`. Every estimator except "gmm" supports it; specifying it with `estimator="gmm"`
    /// raises `ValidationError`.
    #[pyo3(get)]
    pub weight: Option<String>,

    /// Confidence level for confidence intervals, in the range (0, 1).
    /// Defaults to 0.95 (a 95% confidence interval).
    #[pyo3(get)]
    pub confidence_level: f64,

    /// Column name to use as the cluster group key. Used by `cov_type="cluster"` and,
    /// with `estimator="gmm"`, by `gmm_weight_type="cluster"` (also when
    /// `cov_type` is not "cluster"). Specifying it when neither uses it raises
    /// `ValidationError`.
    #[pyo3(get)]
    pub cluster: Option<String>,

    /// Bandwidth of the HAC kernel, used by `cov_type="hac"` and, with `estimator="gmm"`, by
    /// `gmm_weight_type="hac"`. With `hac_kernel="bartlett"` or `"parzen"` it is the number of
    /// lags and must be a whole number; with "qs" it is a scale that may be fractional, and
    /// every lag is used (0 uses lag 0 only). Must be from 0 to `n - 1`; with "qs" it also has a
    /// lower upper limit (see `hac_kernel`). When `None`, computed automatically via
    /// `floor(4 * (n / 100) ** (2 / 9))`, whatever `hac_kernel` is. Specifying it when neither
    /// uses it raises `ValidationError`.
    #[pyo3(get)]
    pub hac_bandwidth: Option<f64>,

    /// Kernel that weights the lags of the HAC covariance and of the "hac" GMM weight matrix:
    /// one of "bartlett" (Newey-West), "parzen" or "qs" (quadratic spectral),
    /// case-insensitive. `None` (default) means "bartlett". With bandwidth `L`, "bartlett" and
    /// "parzen" give weights to lags 1 to `L` only, while "qs" gives a weight to every lag, so
    /// its running time grows with the square of `n`. A "qs" bandwidth must be below
    /// `1.2 * n / q` (`q` slope coefficients) with `cov_type="hac"` and below `1.2 * n / l`
    /// (`l` instruments including the exogenous regressors and the constant) with
    /// `gmm_weight_type="hac"`, or `fit()` raises `ValidationError`; some diagnostics have
    /// their own limits. The formulas and limits are on the definitions pages.
    /// Specifying it when neither `cov_type` nor `gmm_weight_type` is "hac" raises
    /// `ValidationError`.
    #[pyo3(get)]
    pub hac_kernel: Option<String>,

    /// Column name giving the time order for HAC, used by `cov_type="hac"` and, with
    /// `estimator="gmm"`, by `gmm_weight_type="hac"`. Required when either is "hac"
    /// (omitting it raises `ValidationError`): the row order of the data is never assumed
    /// to be the time order. Specifying it when neither uses it raises `ValidationError`.
    #[pyo3(get)]
    pub hac_time: Option<String>,

    /// GMM estimation type: "one_step" (weight matrix `(Z'Z)^-1` only), "two_step"
    /// (efficient two-step GMM), "iterated" (repeat until convergence), or "cue"
    /// (continuously updated GMM).
    ///
    /// "cue" minimizes the Hansen J statistic itself over the coefficients, starting from
    /// the two-step estimate. The weight matrix is updated at every trial coefficient, so no
    /// first-step estimate of the weight matrix is used. The objective is not convex, so the
    /// result is the local minimum found from the two-step estimate and no global search is
    /// made. With an exactly identified model it equals the 2SLS estimate.
    ///
    /// Case-insensitive. `None` (default) means "two_step" for `estimator="gmm"`.
    /// Specifying it with another estimator raises `ValidationError`.
    #[pyo3(get)]
    pub gmm_type: Option<String>,

    /// Weight matrix used for GMM point estimation: one of "classical" (homoskedastic),
    /// "robust" (heteroskedasticity-robust), "cluster", "hac" (kernel HAC, see `hac_kernel`). Same vocabulary
    /// as `cov_type`. Case-insensitive. `None` (default) means "classical" for
    /// `gmm_type="two_step"`/`"iterated"`/`"cue"`. Specifying it with another estimator or
    /// `gmm_type="one_step"` (which does not use a weight matrix) raises `ValidationError`.
    /// "cluster"/"hac" draw from the same `cluster`/`hac_bandwidth`/`hac_kernel`/`hac_time` fields as
    /// `cov_type` (there are no separate fields for GMM).
    #[pyo3(get)]
    pub gmm_weight_type: Option<String>,

    /// Maximum number of GMM estimations for `gmm_type="iterated"`, counting the initial
    /// estimate, or maximum number of optimizer iterations for `gmm_type="cue"`; an integer
    /// from 3 to 10,000 (use `gmm_type="two_step"` for two steps). `None` (default) means
    /// 100. Specifying it with any other `gmm_type` or with another estimator raises
    /// `ValidationError`.
    #[pyo3(get)]
    pub gmm_max_iter: Option<i64>,

    /// Convergence tolerance for `gmm_type="iterated"`: iteration stops once every
    /// coefficient changes by less than this relative to its previous value (with an absolute
    /// floor of 1e-8, so that coefficients near zero converge). For `gmm_type="cue"` the same
    /// coefficient criterion applies to the last optimizer step and, in addition, the Newton
    /// step from the final point (the distance to the minimum, in units of the standard
    /// errors of the two-step estimate) must be shorter than this tolerance. `None` (default)
    /// means 1e-6. Specifying it with any other `gmm_type` or with another estimator
    /// raises `ValidationError`.
    #[pyo3(get)]
    pub gmm_tol: Option<f64>,

    /// Whether to raise an error if `gmm_type="iterated"` or `"cue"` does not converge within
    /// `gmm_max_iter`. If `False`, returns the result with `converged=False` instead of
    /// raising. `None` (default) means `True`. Specifying it with any other `gmm_type`
    /// (which never checks convergence) or with another estimator raises
    /// `ValidationError`.
    #[pyo3(get)]
    pub raise_on_non_convergence: Option<bool>,

    /// Whether to apply the Windmeijer (2005) finite-sample correction to the covariance
    /// matrix of the coefficients of two-step GMM, which accounts for the first-step
    /// estimate used to build the weight matrix. Standard errors, test statistics, p-values,
    /// confidence intervals and the overall Wald test follow from the corrected covariance
    /// matrix; the coefficients and the Hansen J statistic do not change. Defaults to
    /// `False`. `True` requires `estimator="gmm"`, `gmm_type="two_step"` and `gmm_weight_type`
    /// of "robust", "cluster" or "hac", and `cov_type` matching the weight ("hc0" or "hc1"
    /// for "robust", "cluster" for "cluster", "hac" for "hac"; the `cluster`, `hac_bandwidth`,
    /// `hac_kernel` and `hac_time` fields are shared). Otherwise it raises `ValidationError`.
    #[pyo3(get)]
    pub windmeijer: bool,
}

crate::shared::pickle::impl_pickle_state!(IVOptions {
    estimator,
    cov_type,
    include_intercept,
    weight,
    confidence_level,
    cluster,
    hac_bandwidth,
    hac_kernel,
    hac_time,
    gmm_type,
    gmm_weight_type,
    gmm_max_iter,
    gmm_tol,
    raise_on_non_convergence,
    windmeijer,
    kappa,
    fuller_alpha,
});

impl IVOptions {
    /// `hac_*`の指定。
    pub(crate) fn hac_args(&self) -> HacArgs<'_> {
        HacArgs {
            bandwidth: self.hac_bandwidth,
            kernel: self.hac_kernel.as_deref(),
            time: self.hac_time.as_deref(),
        }
    }

    /// このオプションが指名するデータの列（`weight`・`cluster`・`hac_time`）。使われるかどうか
    /// （`cov_type`等）にはよらず、指名されたものを全て返す。`fit()`はこれらと`y`・`x`等だけを
    /// データから取り込む。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.weight
            .iter()
            .chain(&self.cluster)
            .chain(&self.hac_time)
            .cloned()
            .collect()
    }
}

#[pymethods]
impl IVOptions {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    #[new]
    #[pyo3(signature = (
        *,
        estimator = "2sls".to_string(),
        cov_type = "classical".to_string(),
        include_intercept = true,
        weight = None,
        confidence_level = 0.95,
        cluster = None,
        hac_bandwidth = None,
        hac_kernel = None,
        hac_time = None,
        gmm_type = None,
        gmm_weight_type = None,
        gmm_max_iter = None,
        gmm_tol = None,
        raise_on_non_convergence = None,
        windmeijer = false,
        kappa = None,
        fuller_alpha = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        #[pyo3(from_py_with = crate::shared::option_values::estimator_arg)] estimator: String,
        #[pyo3(from_py_with = crate::shared::option_values::cov_type_arg)] cov_type: String,
        #[pyo3(from_py_with = crate::shared::option_values::include_intercept_arg)]
        include_intercept: bool,
        #[pyo3(from_py_with = crate::shared::option_values::weight_arg)] weight: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::confidence_level_arg)] confidence_level: f64,
        #[pyo3(from_py_with = crate::shared::option_values::cluster_arg)] cluster: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::hac_bandwidth_arg)]
        hac_bandwidth: Option<f64>,
        #[pyo3(from_py_with = crate::shared::option_values::hac_kernel_arg)] hac_kernel: Option<
            String,
        >,
        #[pyo3(from_py_with = crate::shared::option_values::hac_time_arg)] hac_time: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::gmm_type_arg)] gmm_type: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::gmm_weight_type_arg)]
        gmm_weight_type: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::gmm_max_iter_arg)] gmm_max_iter: Option<
            i64,
        >,
        #[pyo3(from_py_with = crate::shared::option_values::gmm_tol_arg)] gmm_tol: Option<f64>,
        #[pyo3(from_py_with = crate::shared::option_values::opt_raise_on_non_convergence_arg)]
        raise_on_non_convergence: Option<bool>,
        #[pyo3(from_py_with = crate::shared::option_values::windmeijer_arg)] windmeijer: bool,
        #[pyo3(from_py_with = crate::shared::option_values::kappa_arg)] kappa: Option<f64>,
        #[pyo3(from_py_with = crate::shared::option_values::fuller_alpha_arg)] fuller_alpha: Option<
            f64,
        >,
    ) -> Self {
        Self {
            estimator,
            cov_type,
            include_intercept,
            weight,
            confidence_level,
            cluster,
            hac_bandwidth,
            hac_kernel,
            hac_time,
            gmm_type,
            gmm_weight_type,
            gmm_max_iter,
            gmm_tol,
            raise_on_non_convergence,
            windmeijer,
            kappa,
            fuller_alpha,
        }
    }

    #[setter]
    fn set_kappa(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.kappa = extract_strict_opt_float(value, "kappa")?;
        Ok(())
    }

    #[setter]
    fn set_fuller_alpha(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.fuller_alpha = extract_strict_opt_float(value, "fuller_alpha")?;
        Ok(())
    }

    #[setter]
    fn set_include_intercept(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.include_intercept = extract_strict_bool(value, "include_intercept")?;
        Ok(())
    }

    #[setter]
    fn set_weight(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.weight = extract_strict_opt_column(value, "weight")?;
        Ok(())
    }

    #[setter]
    fn set_confidence_level(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.confidence_level = extract_strict_float(value, "confidence_level")?;
        Ok(())
    }

    #[setter]
    fn set_hac_bandwidth(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.hac_bandwidth = extract_strict_opt_float(value, "hac_bandwidth")?;
        Ok(())
    }

    #[setter]
    fn set_hac_kernel(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.hac_kernel = extract_strict_opt_text(value, "hac_kernel")?;
        Ok(())
    }

    #[setter]
    fn set_gmm_max_iter(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.gmm_max_iter = extract_strict_opt_int(value, "gmm_max_iter")?;
        Ok(())
    }

    #[setter]
    fn set_gmm_tol(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.gmm_tol = extract_strict_opt_float(value, "gmm_tol")?;
        Ok(())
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
    fn set_cluster(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.cluster = extract_strict_opt_column(value, "cluster")?;
        Ok(())
    }

    #[setter]
    fn set_hac_time(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.hac_time = extract_strict_opt_column(value, "hac_time")?;
        Ok(())
    }

    #[setter]
    fn set_gmm_weight_type(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.gmm_weight_type = extract_strict_opt_text(value, "gmm_weight_type")?;
        Ok(())
    }

    #[setter]
    fn set_gmm_type(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.gmm_type = extract_strict_opt_text(value, "gmm_type")?;
        Ok(())
    }

    #[setter]
    fn set_raise_on_non_convergence(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.raise_on_non_convergence = extract_strict_opt_bool(value, "raise_on_non_convergence")?;
        Ok(())
    }

    #[setter]
    fn set_windmeijer(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.windmeijer = extract_strict_bool(value, "windmeijer")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "IVOptions(estimator={}, cov_type={}, include_intercept={}, weight={}, \
             confidence_level={}, cluster={}, hac_bandwidth={}, hac_kernel={}, hac_time={}, \
             gmm_type={}, gmm_weight_type={}, gmm_max_iter={}, gmm_tol={}, \
             raise_on_non_convergence={}, windmeijer={}, kappa={}, fuller_alpha={})",
            self.estimator.py_repr(),
            self.cov_type.py_repr(),
            self.include_intercept.py_repr(),
            self.weight.py_repr(),
            self.confidence_level.py_repr(),
            self.cluster.py_repr(),
            self.hac_bandwidth.py_repr(),
            self.hac_kernel.py_repr(),
            self.hac_time.py_repr(),
            self.gmm_type.py_repr(),
            self.gmm_weight_type.py_repr(),
            self.gmm_max_iter.py_repr(),
            self.gmm_tol.py_repr(),
            self.raise_on_non_convergence.py_repr(),
            self.windmeijer.py_repr(),
            self.kappa.py_repr(),
            self.fuller_alpha.py_repr(),
        )
    }
}

/// `build_iv_input`などのテストで使う既定の`IVOptions`（`estimator="2sls"`・
/// `cov_type="classical"`・`include_intercept=true`）。フィールドごとに上書きして使う。
#[cfg(test)]
pub(super) fn default_options() -> IVOptions {
    IVOptions::new(
        "2sls".to_string(),
        "classical".to_string(),
        true,
        None,
        0.95,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
}
