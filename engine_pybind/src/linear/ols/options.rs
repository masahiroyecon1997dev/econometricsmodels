//! `OLSOptions`（OLSの推定オプション）。

use crate::linear::common::HacArgs;
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_opt_column, extract_strict_opt_float,
    extract_strict_opt_text, extract_strict_text,
};
use pyo3::prelude::*;

/// Estimation options for OLS.
///
/// All arguments are keyword-only.
///
/// Options by purpose:
///
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`; with
///   `"hac"` also `hac_time` (required), `hac_bandwidth` and `hac_kernel`.
/// - Confidence intervals: `confidence_level`.
/// - Model: `include_intercept`.
// 各フィールドの意味・既定値の根拠は`docs/spec/ols-spec.md`「API引数」。
// `fit_ols`がPython側から`OLSOptions`インスタンスを引数として受け取るため、
// `FromPyObject`実装を明示的に維持する（pyo3 0.28以降、Cloneを実装する#[pyclass]の
// FromPyObject自動導出はopt-inに変更されたため）。
// module: PyO3の#[pyclass]はデフォルトで__module__="builtins"になり、
// mkdocstrings（griffe）がPythonでの再エクスポートのalias解決に失敗する原因になる。
// 実際のインポート元(`econometricsmodels._lib`)を明示する。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct OLSOptions {
    /// Standard error type: one of "classical" (default), "hc0", "hc1", "hc2", "hc3",
    /// "hac", "cluster". Case-insensitive.
    #[pyo3(get)]
    pub cov_type: String,

    /// Whether to automatically add an intercept column.
    /// When true, a column of all 1.0 is prepended to the design matrix.
    /// If the user's `x` already contains a constant column while this is true,
    /// the resulting perfect collinearity raises `ComputationError` (singular matrix).
    #[pyo3(get)]
    pub include_intercept: bool,

    /// Confidence level for confidence intervals, in the range (0, 1).
    /// Defaults to 0.95 (a 95% confidence interval). This is the coverage, not the
    /// significance level `alpha`.
    #[pyo3(get)]
    pub confidence_level: f64,

    /// Column name to use as the cluster group key. Required when `cov_type="cluster"`
    /// (omitting it raises `ValidationError`); specifying it with any other `cov_type`
    /// also raises `ValidationError`.
    #[pyo3(get)]
    pub cluster: Option<String>,

    /// Bandwidth of the HAC kernel when `cov_type="hac"`. With `hac_kernel="bartlett"` or
    /// `"parzen"` it is the number of lags and must be a whole number; with "qs" it is a scale
    /// that may be fractional, and every lag is used (0 uses lag 0 only). Must be from 0 to
    /// `n - 1`; with "qs" it also has a lower upper limit (see `hac_kernel`). When `None`,
    /// computed automatically via `floor(4 * (n / 100) ** (2 / 9))`, whatever `hac_kernel` is.
    /// Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub hac_bandwidth: Option<f64>,

    /// Kernel that weights the lags of the HAC covariance when `cov_type="hac"`: one of
    /// "bartlett" (Newey-West), "parzen" or "qs" (quadratic spectral), case-insensitive.
    /// `None` (default) means "bartlett". With bandwidth `L`, "bartlett" and "parzen" give
    /// weights to lags 1 to `L` only, while "qs" gives a weight to every lag, so its running time
    /// grows with the square of `n`. A "qs" bandwidth must be below `1.2 * n / q` (`q` slope
    /// coefficients), or `fit()` raises `ValidationError`. The formulas are on the OLS
    /// definitions page. Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub hac_kernel: Option<String>,

    /// Column name giving the time order for HAC. Required when
    /// `cov_type="hac"` (omitting it raises `ValidationError`): the row order
    /// of `data` is never assumed to be the time order. Specifying it with
    /// any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub hac_time: Option<String>,
}

crate::shared::pickle::impl_pickle_state!(OLSOptions {
    cov_type,
    include_intercept,
    confidence_level,
    cluster,
    hac_bandwidth,
    hac_kernel,
    hac_time,
});

impl OLSOptions {
    /// `hac_*`の指定。
    pub(crate) fn hac_args(&self) -> HacArgs<'_> {
        HacArgs {
            bandwidth: self.hac_bandwidth,
            kernel: self.hac_kernel.as_deref(),
            time: self.hac_time.as_deref(),
        }
    }

    /// このオプションが指名するデータの列（`cluster`・`hac_time`）。使われるかどうか（`cov_type`）には
    /// よらず、指名されたものを全て返す。`fit()`はこれらと`y`・`x`だけをデータから取り込む。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.cluster.iter().chain(&self.hac_time).cloned().collect()
    }
}

#[pymethods]
impl OLSOptions {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    #[new]
    #[pyo3(signature = (
        *,
        cov_type = "classical".to_string(),
        include_intercept = true,
        confidence_level = 0.95,
        cluster = None,
        hac_bandwidth = None,
        hac_kernel = None,
        hac_time = None,
    ))]
    fn new(
        #[pyo3(from_py_with = crate::shared::option_values::cov_type_arg)] cov_type: String,
        #[pyo3(from_py_with = crate::shared::option_values::include_intercept_arg)]
        include_intercept: bool,
        #[pyo3(from_py_with = crate::shared::option_values::confidence_level_arg)] confidence_level: f64,
        #[pyo3(from_py_with = crate::shared::option_values::cluster_arg)] cluster: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::hac_bandwidth_arg)]
        hac_bandwidth: Option<f64>,
        #[pyo3(from_py_with = crate::shared::option_values::hac_kernel_arg)] hac_kernel: Option<
            String,
        >,
        #[pyo3(from_py_with = crate::shared::option_values::hac_time_arg)] hac_time: Option<String>,
    ) -> Self {
        Self {
            cov_type,
            include_intercept,
            confidence_level,
            cluster,
            hac_bandwidth,
            hac_kernel,
            hac_time,
        }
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

    fn __repr__(&self) -> String {
        format!(
            "OLSOptions(cov_type={}, include_intercept={}, confidence_level={}, \
             cluster={}, hac_bandwidth={}, hac_kernel={}, hac_time={})",
            self.cov_type.py_repr(),
            self.include_intercept.py_repr(),
            self.confidence_level.py_repr(),
            self.cluster.py_repr(),
            self.hac_bandwidth.py_repr(),
            self.hac_kernel.py_repr(),
            self.hac_time.py_repr()
        )
    }
}
