//! WLSの推定オプション・結果、およびPython（polars DataFrame + `y`/`x`/`weight`列名 +
//! オプション）から`engine::linear::wls::WlsEstimator`を呼び出し、結果をPython側に返す
//! ところまでの一連の処理。
//!
//! `weight`は`y`と同じく`data`内の列名を指すトップレベル引数として扱う
//! （`docs/spec/wls-spec.md`「API引数」参照）。`WLSOptions`は`OLSOptions`と
//! フィールド構成が完全に同一の独立したpyclassである（下記
//! `WLSOptions`のdocコメント参照）。エラー変換（`least_squares_error_to_pyerr`）・
//! `cov_type`のパース（`parse_cov_kind`・`check_cov_options`・`resolve_cov_type`）は`super::common`のものをそのまま再利用する
//! （`LeastSquaresError`がOLS・WLS共通のエラー型のため。`.claude/rules/rust-style.md`
//! 「系統内で共有するロジックはcommon.rsに置く」）。`Mat<f64>`→`Vec<f64>`変換（`mat_to_vec`）は
//! 系統によらず使うため`crate::shared::mat_conversion`のものを再利用する。
//!
//! 【言語方針】`.claude/rules/rust-style.md`「言語方針」参照。
//! 公開API（`WLSOptions`/`WLSResult`）のdocコメントは英語。それ以外（このファイルの
//! 説明・非公開関数のdocコメント等）は日本語のまま。

use crate::linear::common::HacArgs;
use crate::shared::errors::guard;
use crate::shared::hac_kernel::kernel_name;
use engine::linear::ols::OlsEstimator;
use engine::linear::wls::{WlsEstimator, WlsInput, weighted_fit_from_scaled};
use engine::shared::cov_rank::CovRankBound;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::common::{
    check_cov_options, least_squares_error_to_pyerr, parse_cov_kind, predict_out_of_sample,
    resolve_cov_type,
};
use super::diagnostics::{
    BreuschGodfreyTestOutput, BreuschPaganTestOutput, DiagnosticModel, DurbinWatsonTestOutput,
    JarqueBeraTestOutput, ResetTestOutput, WhiteTestOutput, run_breusch_godfrey_test,
    run_breusch_pagan_test, run_durbin_watson_test, run_jarque_bera_test, run_reset_test,
    run_white_test,
};
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{SelectedData, extract_f64_column, extract_f64_columns};
use crate::shared::mat_conversion::{mat_to_rows, mat_to_vec};
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_opt_column, extract_strict_opt_float,
    extract_strict_opt_text, extract_strict_text,
};
use crate::shared::validation::validate_weighted_roles;

/// Estimation options for WLS.
///
/// All arguments are keyword-only.
///
/// `weight` is not an option: it is a top-level argument of `WLS`, next to `y` and `x`.
///
/// Options by purpose:
///
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`; with
///   `"hac"` also `hac_time` (required), `hac_bandwidth` and `hac_kernel`.
/// - Confidence intervals: `confidence_level`.
/// - Model: `include_intercept`.
// 各フィールドの意味・既定値の根拠は`docs/spec/wls-spec.md`「API引数」。
// `OLSOptions`と同じフィールド構成だが、将来WLS固有のオプションを足してもOLS利用者に
// 影響しないよう、結果型`WLSResult`と同様に独立した型にしている。このフィールドの重複は
// 意図的に共通baseへ切り出さない（`#[pyclass]`のコンストラクタはフラットなキーワード引数前提で、
// 共通型を挟むとPython側のAPIの形に影響するため。`IVOptions`も同じ方針）。
// `fit`がPython側から`WLSOptions`インスタンスを引数として受け取るため、
// `FromPyObject`実装を明示的に維持する（`OLSOptions`と同じ理由、pyo3 0.28以降、Cloneを
// 実装する#[pyclass]のFromPyObject自動導出はopt-inに変更されたため）。
// module: PyO3の#[pyclass]はデフォルトで__module__="builtins"になり、
// mkdocstrings（griffe）がPythonでの再エクスポートのalias解決に失敗する原因になる。
// 実際のインポート元(`econometricsmodels._lib`)を明示する。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct WLSOptions {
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
    /// `n - 1`. When `None`, computed automatically via `floor(4 * (n / 100) ** (2 / 9))`, whatever
    /// `hac_kernel` is. Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub hac_bandwidth: Option<f64>,

    /// Kernel that weights the lags of the HAC covariance when `cov_type="hac"`: one of
    /// "bartlett" (Newey-West), "parzen" or "qs" (quadratic spectral), case-insensitive.
    /// `None` (default) means "bartlett". With bandwidth `L`, "bartlett" and "parzen" give
    /// weights to lags 1 to `L` only, while "qs" gives a weight to every lag, so its running time
    /// grows with the square of `n`; keep a "qs" bandwidth small relative to `n` divided by the
    /// number of coefficients. The formulas are on the OLS definitions page. Specifying it with
    /// any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub hac_kernel: Option<String>,

    /// Column name giving the time order for HAC. Required when
    /// `cov_type="hac"` (omitting it raises `ValidationError`): the row order
    /// of `data` is never assumed to be the time order. Specifying it with
    /// any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub hac_time: Option<String>,
}

crate::shared::pickle::impl_pickle_state!(WLSOptions {
    cov_type,
    include_intercept,
    confidence_level,
    cluster,
    hac_bandwidth,
    hac_kernel,
    hac_time,
});

impl WLSOptions {
    /// `hac_*`の指定。
    pub(crate) fn hac_args(&self) -> HacArgs<'_> {
        HacArgs {
            bandwidth: self.hac_bandwidth,
            kernel: self.hac_kernel.as_deref(),
            time: self.hac_time.as_deref(),
        }
    }

    /// このオプションが指名するデータの列（`cluster`・`hac_time`）。使われるかどうか（`cov_type`等）には
    /// よらず、指名されたものを全て返す。`fit()`はこれらと`y`・`x`等だけをデータから取り込む。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.cluster.iter().chain(&self.hac_time).cloned().collect()
    }
}

#[pymethods]
impl WLSOptions {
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
            "WLSOptions(cov_type={}, include_intercept={}, confidence_level={}, \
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

/// Estimation results for WLS.
///
// `OLSResult`と同じフィールド構成だが、将来WLS固有の項目（重み付き残差等）を足しても
// `OLSResult`に影響しないよう独立した型にしている（`docs/spec/wls-spec.md`「結果構造体」）。
// `get_all`ではなく個別`#[pyo3(get)]`にしている理由は`OLSResult`と同じ
// （`fitted_values`/`has_intercept`をPython側に公開しないため）。
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct WLSResult {
    /// `cov_params`のランクの上限がパラメータ数を下回るときの上限（`repr`と
    /// `cov_params_rank_deficient`が読む）。
    pub(crate) cov_rank_bound: Option<CovRankBound>,
    #[pyo3(get)]
    pub params: Vec<f64>,
    #[pyo3(get)]
    pub std_errors: Vec<f64>,
    /// Covariance matrix of the coefficients under `cov_type`, one row per entry of
    /// `param_names` (same order on both axes).
    #[pyo3(get)]
    pub cov_params: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub test_stats: Vec<f64>,
    /// Distribution of `test_stats`; always `"t"` for WLS.
    #[pyo3(get)]
    pub stat_dist: String,
    /// Degrees of freedom of the t distribution (always `Some` for WLS). May differ from
    /// `df_resid` (e.g. cluster-robust inference uses `G - 1`, where `G` is the number of
    /// clusters).
    #[pyo3(get)]
    pub stat_df: Option<i64>,
    #[pyo3(get)]
    pub p_values: Vec<f64>,
    #[pyo3(get)]
    pub conf_lower: Vec<f64>,
    #[pyo3(get)]
    pub conf_upper: Vec<f64>,
    #[pyo3(get)]
    pub param_names: Vec<String>,
    /// Original-scale (unweighted) residuals `y_i - x_i'β̂`. Not the weighted residuals
    /// used internally for the standard error calculations.
    pub residuals: Vec<f64>,
    #[pyo3(get)]
    pub dep_var_name: String,
    #[pyo3(get)]
    pub n_obs: usize,
    /// Standard error type actually used (echoes `WLSOptions.cov_type`, normalized to
    /// lowercase; e.g. `"classical"`, `"hc1"`, `"hac"`, `"cluster"`).
    #[pyo3(get)]
    pub cov_type: String,
    /// Bandwidth of the HAC kernel actually used: the explicit `hac_bandwidth` if given,
    /// otherwise the value chosen automatically, `floor(4 * (n / 100) ** (2 / 9))`. It is a
    /// `float` even when the value is a whole number. `None` unless `cov_type="hac"`.
    #[pyo3(get)]
    pub hac_bandwidth_used: Option<f64>,
    /// HAC kernel actually used: "bartlett" (also when `hac_kernel` was not given), "parzen" or
    /// "qs". `None` unless `cov_type="hac"`.
    #[pyo3(get)]
    pub hac_kernel_used: Option<String>,
    /// Number of clusters `G` used by the cluster-robust covariance (the p-values and
    /// confidence intervals use `G - 1` degrees of freedom). `None` unless
    /// `cov_type="cluster"`.
    #[pyo3(get)]
    pub n_clusters: Option<i64>,
    /// Name of the cluster column actually used (echoes `WLSOptions.cluster`). `None`
    /// unless `cov_type="cluster"`.
    #[pyo3(get)]
    pub cluster_used: Option<String>,
    #[pyo3(get)]
    pub r_squared: f64,
    #[pyo3(get)]
    pub adj_r_squared: f64,
    /// Overall F-test statistic of the slope coefficients. `None` when the test is not
    /// defined: there are no slope coefficients.
    #[pyo3(get)]
    pub f_statistic: Option<f64>,
    /// P-value of `f_statistic` (`None` exactly when `f_statistic` is `None`).
    #[pyo3(get)]
    pub f_p_value: Option<f64>,
    /// Numerator degrees of freedom of `f_statistic` (`None` when `f_statistic` is `None`).
    #[pyo3(get)]
    pub f_df_num: Option<usize>,
    /// Denominator degrees of freedom of `f_statistic` (`None` when `f_statistic` is `None`).
    /// Follows `cov_type` like the t-tests, so it equals `stat_df` whenever `f_statistic` is
    /// not `None`: the number of clusters minus 1 for `"cluster"` and `df_resid` otherwise.
    /// Use it to recompute the p-value from `f_statistic`.
    #[pyo3(get)]
    pub f_df_denom: Option<usize>,
    /// Residual degrees of freedom (`n - k`).
    #[pyo3(get)]
    pub df_resid: usize,
    /// Model degrees of freedom (number of slope coefficients, excluding the intercept).
    #[pyo3(get)]
    pub df_model: usize,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub bic: f64,
    /// The `confidence_level` of the options used by `fit()`. Not exposed to Python directly;
    /// `augment(interval=...)` uses it as the default level.
    confidence_level: f64,
    /// Original-scale (unweighted) fitted values for the training data (`ŷ = Xβ̂`),
    /// cached at fit time. Not exposed to Python directly; only `predict(new_data=None)`
    /// reads it (same design as `OLSResult`).
    fitted_values: Vec<f64>,
    /// Whether `fit()` was called with `include_intercept=True`. Not exposed to
    /// Python; only `predict()` reads it to decide whether to auto-prepend a
    /// constant column for out-of-sample data (same reasoning as `OLSResult`).
    has_intercept: bool,
    /// Name of the weight column in `source_data`. Not exposed to Python; the post-estimation
    /// tests read the column to rebuild `sqrt(w)`. `Some` for every result a user holds: `fit()`
    /// sets it, and so does `IV`'s `fit` for the first-stage results of a weighted fit.
    weight_name: Option<String>,
    /// The `polars.DataFrame` kept by `fit()`: a shallow copy of the one passed in.
    /// `augment(new_data=None)` appends
    /// the predicted column to it, so every column is kept, including the ones the model
    /// does not read. `WLS.fit()` attaches it after building the result, and so does `IV`'s `fit` for the
    /// first-stage results of a weighted fit (the same `DataFrame` object as the `IVResult`'s, not a
    /// copy), so it is never `None` for a result a user holds.
    source_data: Option<Py<PyAny>>,
}

crate::shared::pickle::impl_pickle_state!(WLSResult {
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
    param_names,
    residuals,
    dep_var_name,
    n_obs,
    cov_type,
    hac_bandwidth_used,
    hac_kernel_used,
    n_clusters,
    cluster_used,
    r_squared,
    adj_r_squared,
    f_statistic,
    f_p_value,
    f_df_num,
    f_df_denom,
    df_resid,
    df_model,
    log_likelihood,
    aic,
    bic,
    confidence_level,
    fitted_values,
    has_intercept,
    weight_name,
    source_data,
});

#[pymethods]
impl WLSResult {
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

    /// Residuals as a `polars.Series` named `residuals`, in observation order.
    #[getter]
    fn residuals(&self) -> pyo3_polars::PySeries {
        crate::shared::series::residuals_series(&self.residuals)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    /// Predicted values.
    ///
    /// With `new_data=None` (default), returns the fitted values for the training
    /// data used in `fit()`, on the original (unweighted) scale — `ŷ = Xβ̂`, the same
    /// scale as `residuals`. With `new_data`
    /// given, computes out-of-sample predictions for a new polars DataFrame: it must
    /// contain columns with the same names as the `x` columns passed at fit time
    /// (matched by name; column order does not matter). Weights play no role in
    /// either case — the predicted value is `x_i'β̂` regardless of `new_data`, and
    /// out-of-sample observations have no weight to apply. If `include_intercept=True`
    /// was used at fit time, the constant column is added automatically and must not
    /// be included in `new_data`.
    ///
    /// # Errors
    /// - A required `x` column is missing from `new_data`, cannot be cast to a
    ///   numeric type, or contains missing/NaN/infinite values: `ValidationError`
    ///   (the same checks as `fit()`, except that the magnitude of the values is not limited).
    #[pyo3(signature = (new_data=None))]
    fn predict(&self, new_data: Option<&Bound<'_, PyAny>>) -> PyResult<pyo3_polars::PySeries> {
        guard(|| {
            let Some(new_data) = new_data else {
                return Ok(crate::shared::series::float_series(
                    "predicted",
                    &self.fitted_values,
                ));
            };

            let predicted = predict_out_of_sample(
                new_data,
                &self.param_names,
                &self.params,
                self.has_intercept,
            )?;
            Ok(crate::shared::series::float_series_owned(
                "predicted",
                predicted,
            ))
        })
    }

    /// The source data (training data, or `new_data` when given) with the predicted values
    /// appended as a `"predicted"` column, and optionally an interval for them.
    ///
    /// Same `new_data`/`include_intercept` semantics and added columns as `OLSResult::augment()`
    /// (without `new_data`: `"residuals"`, `"predicted"`, and with `interval` also `"lower"` and
    /// `"upper"`; with `new_data`: no `"residuals"`). The predicted values and the confidence
    /// interval (`interval="confidence"`) do not use the weights. The prediction interval
    /// (`interval="prediction"`, only for `cov_type="classical"`) uses the error variance of a new
    /// observation, `s2 / w0` with `s2 = sum(w * u^2) / df_resid`, so `new_data` must contain the
    /// weight column (under the name used in `fit()`, read but not added to the output). Without
    /// `new_data` the weights of `fit()` are used.
    ///
    /// # Errors
    /// - Same as `predict()`: a required `x` column missing from `new_data`,
    ///   non-numeric, or containing missing/NaN/infinite values: `ValidationError`.
    /// - The source data already has a column named `"predicted"` (or `"lower"`, `"upper"`
    ///   when `interval` is given, or `"residuals"` without `new_data`): `ValidationError`
    ///   (would otherwise silently overwrite it).
    /// - `interval` is not `"confidence"`, `"prediction"` or `None`, or `confidence_level` is not
    ///   strictly between 0 and 1: `ValidationError`. `confidence_level` is not a real number:
    ///   `TypeError`.
    /// - `interval="prediction"` with a `cov_type` other than `"classical"`, or with `new_data`
    ///   that lacks the weight column or has a weight that is not positive: `ValidationError`.
    #[pyo3(signature = (new_data=None, *, interval=None, confidence_level=None))]
    fn augment(
        &self,
        py: Python<'_>,
        new_data: Option<&Bound<'_, PyAny>>,
        interval: Option<&str>,
        confidence_level: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        guard(|| {
            crate::linear::interval::augment(
                &self.interval_model(),
                &self.fitted_values,
                new_data,
                &|| self.retained_source(py),
                interval,
                confidence_level,
            )
        })
    }

    /// White test for heteroskedasticity.
    ///
    /// For a `WLSResult` the residuals are the weighted ones, `sqrt(w) * u`: the test asks whether the
    /// errors are homoskedastic after weighting (whether the weights remove the heteroskedasticity).
    /// The auxiliary regression uses the original regressors, not the weighted ones.
    ///
    /// Regresses the squared residuals on the independent variables, their squares and
    /// their pairwise products (always with a constant, even when the model was fitted
    /// with `include_intercept=False`) and returns either the LM version
    /// (`statistic="lm"`, `n * R^2`, chi-squared) or the F version (`statistic="f"`).
    /// Terms that are constant or numerically identical to an earlier term (for example
    /// the square of a 0/1 dummy) are dropped, as is a term that is nearly a linear
    /// combination of the constant and earlier terms (the later term is the one dropped).
    /// The degrees of freedom count the terms that remain. The test does not depend on `cov_type`.
    ///
    /// # Errors
    /// - `statistic` is not `"lm"` or `"f"`: `ValidationError`.
    /// - Every regressor is constant: `ValidationError`.
    /// - Too few observations for the auxiliary regression: `ValidationError`.
    /// - The auxiliary design matrix is still singular after dropping, or its R-squared
    ///   is undefined: `ComputationError`.
    #[pyo3(signature = (statistic="lm"))]
    fn white_test(&self, py: Python<'_>, statistic: &str) -> PyResult<WhiteTestOutput> {
        guard(|| run_white_test(self, py, statistic))
    }

    /// Breusch-Pagan test for heteroskedasticity.
    ///
    /// For a `WLSResult` the residuals are the weighted ones, `sqrt(w) * u`: the test asks whether the
    /// errors are homoskedastic after weighting. `variables` (default: the model's independent
    /// variables) are the original columns, not weighted.
    ///
    /// Regresses the squared residuals on a constant and the columns named in `variables`
    /// (always with a constant, even when the model was fitted with `include_intercept=False`)
    /// and returns either the LM version (`statistic="lm"`, chi-squared) or the F version
    /// (`statistic="f"`). With `studentize=True` (default) the LM statistic is Koenker's
    /// `n * R^2`, which does not assume normal errors. With `studentize=False` it is the
    /// original Breusch-Pagan `ESS / 2` of the auxiliary regression of `u^2 / mean(u^2)`,
    /// which assumes normal errors. The F version does not depend on `studentize`.
    ///
    /// `variables` is a list of column names of the data passed to `fit()`. It need not be
    /// the model's independent variables: any numeric column may be used, including one
    /// that is not in the model. When it is `None`, the independent variables of the model
    /// are used. Variables that are constant or numerically identical to an earlier one
    /// (for example a copy of a dummy) are dropped, as is a variable that is nearly a linear
    /// combination of the constant and earlier variables (the later one is dropped, as for
    /// the White test). The degrees of freedom count the variables that remain. The test does not
    /// depend on `cov_type`.
    ///
    /// # Errors
    /// - `variables` is not a `list` of `str`: `TypeError`. `statistic` is not a `str`:
    ///   `TypeError`. `studentize` is not a `bool`: `TypeError`.
    /// - `statistic` is not `"lm"` or `"f"`, `variables` is empty or names a column twice, a
    ///   column does not exist, has an unsupported dtype or contains missing values, NaN or
    ///   infinity, every variable is constant, or too few observations for the auxiliary
    ///   regression: `ValidationError`.
    /// - The auxiliary design matrix is still singular after dropping, or its R-squared
    ///   is undefined: `ComputationError`.
    #[pyo3(signature = (variables=None, statistic="lm", studentize=true))]
    fn breusch_pagan_test(
        &self,
        py: Python<'_>,
        variables: Option<&Bound<'_, PyAny>>,
        statistic: &str,
        studentize: bool,
    ) -> PyResult<BreuschPaganTestOutput> {
        guard(|| run_breusch_pagan_test(self, py, variables, statistic, studentize))
    }

    /// Breusch-Godfrey test for serial correlation of the errors.
    ///
    /// For a `WLSResult` the test is applied to the weighted model: the residuals `sqrt(w) * u`, the
    /// regressors scaled by `sqrt(w)`, and `sqrt(w)` as the intercept column.
    ///
    /// Regresses the residuals on the model's independent variables and their own lags
    /// 1 to `nlags` (in the order given by the `time` column; lags before the first
    /// observation are 0), and tests that the lag coefficients are zero. The auxiliary
    /// regression uses the model's regressors as they are: no constant is added to a
    /// model fitted with `include_intercept=False`. Returns the LM version
    /// (`statistic="lm"`, `n * R^2`, chi-squared) or the F version (`statistic="f"`).
    /// The test does not depend on `cov_type`.
    ///
    /// `time` names a column of the data passed to `fit()`; the row order is never
    /// assumed to be the time order. The values only give the order (no gaps are
    /// checked): lags are taken in that order.
    ///
    /// # Errors
    /// - `time` or `statistic` is not a `str`, or `nlags` is not an `int` (`bool` and `float`
    ///   included): `TypeError`.
    /// - `statistic` is not `"lm"` or `"f"`, `nlags < 1`, or too few observations for the
    ///   auxiliary regression (`n <= k + nlags`): `ValidationError`.
    /// - `time` does not exist, has an unsupported dtype, or contains missing values, NaN,
    ///   infinity or duplicates: `ValidationError`.
    /// - The auxiliary design matrix is singular, or the residuals are all zero / fitted
    ///   exactly by the auxiliary regression: `ComputationError`.
    #[pyo3(signature = (time, nlags, statistic=None))]
    fn breusch_godfrey_test(
        &self,
        py: Python<'_>,
        time: &Bound<'_, PyAny>,
        nlags: &Bound<'_, PyAny>,
        statistic: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BreuschGodfreyTestOutput> {
        guard(|| run_breusch_godfrey_test(self, py, time, nlags, statistic))
    }

    /// Jarque-Bera test for normality of the residuals.
    ///
    /// For a `WLSResult` the residuals are the weighted ones, `sqrt(w) * u`.
    ///
    /// `JB = n / 6 * (S^2 + (K - 3)^2 / 4)` with `n` the number of observations and `S` and
    /// `K` the skewness and kurtosis of the residuals (centered at their mean; `K` is 3 for a
    /// normal distribution). It is asymptotically chi-squared with 2 degrees of freedom under
    /// normal errors and does not adjust for the number of coefficients. It uses only the
    /// residuals, so it needs no retained source data and does not depend on `cov_type`.
    ///
    /// # Errors
    /// - The residuals are constant (zero variance) or the statistic is not finite:
    ///   `ComputationError`.
    #[pyo3(signature = ())]
    fn jarque_bera_test(&self, py: Python<'_>) -> PyResult<JarqueBeraTestOutput> {
        guard(|| run_jarque_bera_test(self, py))
    }

    /// RESET test (Ramsey's test for functional form misspecification).
    ///
    /// For a `WLSResult` the test is applied to the weighted model: the residuals `sqrt(w) * u`, the
    /// regressors scaled by `sqrt(w)`, `sqrt(w)` as the intercept column, and the weighted fitted
    /// values `sqrt(w) * fitted` for the powers.
    ///
    /// Adds the powers `powers` of the fitted values to the model's independent variables and
    /// tests that their coefficients are all zero, as the LM version (`statistic="lm"`,
    /// `n * (SSR_r - SSR_u) / SSR_r`, chi-squared) or the F version (`statistic="f"`). The
    /// degrees of freedom are the rank of the added columns: a power whose column is a linear
    /// combination of the model's columns or of an earlier power (for example when the fitted
    /// values take only a few distinct values) is dropped and listed in `dropped_powers`.
    ///
    /// `powers` is a `list` or `tuple` of distinct `int` values, each 2 or more. It uses the
    /// model's independent variables as they are, so the test does not depend on `cov_type`.
    ///
    /// # Errors
    /// - `powers` is not a `list` or `tuple` of `int`: `TypeError`. `statistic` is not a `str`:
    ///   `TypeError`.
    /// - `powers` is empty, has a repeated value or a value below 2, `statistic` is not
    ///   `"lm"` or `"f"`, or there are not more observations than the model's columns plus
    ///   `len(powers)`: `ValidationError`.
    /// - No added column adds rank (every power is a linear combination of the model's
    ///   columns), the residuals are zero or not finite, or the added columns fit the
    ///   residuals exactly: `ComputationError`.
    #[pyo3(signature = (powers, statistic="lm"))]
    fn reset_test(
        &self,
        py: Python<'_>,
        powers: &Bound<'_, PyAny>,
        statistic: &str,
    ) -> PyResult<ResetTestOutput> {
        guard(|| run_reset_test(self, py, powers, statistic))
    }

    /// Durbin-Watson test for first-order serial correlation of the errors.
    ///
    /// For a `WLSResult` the test is applied to the weighted model: the residuals `sqrt(w) * u`, the
    /// regressors scaled by `sqrt(w)`, and `sqrt(w)` as the intercept column.
    ///
    /// The statistic is `d = sum((u_t - u_(t-1))^2) / sum(u_t^2)` with the residuals taken in
    /// the order of the `time` column. The p-value is exact under normal errors given `X`
    /// (`method="exact"`, from the eigenvalues of `M A M`, `O(n^3)`) or the normal
    /// approximation from the moments of `d` (`method="normal"`, `O(n k^2)`). `alternative`
    /// is `"greater"` (positive autocorrelation, small `d`), `"less"` or `"two-sided"`
    /// (twice the smaller tail). The test does not depend on `cov_type`.
    ///
    /// # Errors
    /// - `time`, `alternative` or `method` is not a `str`: `TypeError`.
    /// - `alternative` or `method` is not one of the allowed values, or `time` does not exist,
    ///   has an unsupported dtype, or contains missing values, NaN, infinity or duplicates:
    ///   `ValidationError`.
    /// - The residuals are all zero or the statistic's distribution is undefined, or the
    ///   design matrix is singular: `ComputationError`.
    #[pyo3(signature = (time, alternative=None, method=None))]
    fn durbin_watson_test(
        &self,
        py: Python<'_>,
        time: &Bound<'_, PyAny>,
        alternative: Option<&Bound<'_, PyAny>>,
        method: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<DurbinWatsonTestOutput> {
        guard(|| run_durbin_watson_test(self, py, time, alternative, method))
    }
}

impl WLSResult {
    /// `augment(interval=...)`が借りる値。
    fn interval_model(&self) -> crate::linear::interval::IntervalModel<'_> {
        crate::linear::interval::IntervalModel {
            param_names: &self.param_names,
            params: &self.params,
            cov_params: &self.cov_params,
            has_intercept: self.has_intercept,
            cov_type: &self.cov_type,
            stat_df: self.stat_df,
            df_resid: self.df_resid,
            fit_confidence_level: self.confidence_level,
            residuals: &self.residuals,
            weight_name: self.weight_name.as_deref(),
        }
    }

    /// 結果を組み立てた側が、`fit()`に渡された`polars.DataFrame`への参照を付ける（GILを持って呼ぶ。
    /// `OLSResult::retain_source`と同じ）。
    pub(crate) fn retain_source(&mut self, source: Py<PyAny>) {
        self.source_data = Some(source);
    }

    /// 元のデータ（`fit()`に渡された`polars.DataFrame`）。`WLS.fit()`と`IVResult`の`fit`が結果を組み立てた後に
    /// 必ず付けるので`None`にはならない。`None`なら到達不能な状態として`INTERNAL_ERROR`。
    fn retained_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::shared::retained_frame::retained_source(self.source_data.as_ref(), py, "a WLSResult")
    }

    /// 全フィールドの複製（`source_data`は同じDataFrameへの参照を増やすだけ）。`Py<PyAny>`は`Clone`を
    /// 実装しないので`#[derive(Clone)]`ではなく、`IVResult`が保持する第一段階の結果から
    /// `first_stage()`の戻り値を作るのに使う（`OLSResult::clone_ref`と同じ）。フィールドは分割代入で
    /// 網羅するので、足し忘れはコンパイルエラーになる。
    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        let Self {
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
            param_names,
            residuals,
            dep_var_name,
            n_obs,
            cov_type,
            hac_bandwidth_used,
            hac_kernel_used,
            n_clusters,
            cluster_used,
            r_squared,
            adj_r_squared,
            f_statistic,
            f_p_value,
            f_df_num,
            f_df_denom,
            df_resid,
            df_model,
            log_likelihood,
            aic,
            bic,
            confidence_level,
            fitted_values,
            has_intercept,
            weight_name,
            source_data,
        } = self;
        Self {
            cov_rank_bound: *cov_rank_bound,
            params: params.clone(),
            std_errors: std_errors.clone(),
            cov_params: cov_params.clone(),
            test_stats: test_stats.clone(),
            stat_dist: stat_dist.clone(),
            stat_df: *stat_df,
            p_values: p_values.clone(),
            conf_lower: conf_lower.clone(),
            conf_upper: conf_upper.clone(),
            param_names: param_names.clone(),
            residuals: residuals.clone(),
            dep_var_name: dep_var_name.clone(),
            n_obs: *n_obs,
            cov_type: cov_type.clone(),
            hac_bandwidth_used: *hac_bandwidth_used,
            hac_kernel_used: hac_kernel_used.clone(),
            n_clusters: *n_clusters,
            cluster_used: cluster_used.clone(),
            r_squared: *r_squared,
            adj_r_squared: *adj_r_squared,
            f_statistic: *f_statistic,
            f_p_value: *f_p_value,
            f_df_num: *f_df_num,
            f_df_denom: *f_df_denom,
            df_resid: *df_resid,
            df_model: *df_model,
            log_likelihood: *log_likelihood,
            aic: *aic,
            bic: *bic,
            confidence_level: *confidence_level,
            fitted_values: fitted_values.clone(),
            has_intercept: *has_intercept,
            weight_name: weight_name.clone(),
            source_data: source_data.as_ref().map(|data| data.clone_ref(py)),
        }
    }
}

impl DiagnosticModel for WLSResult {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn has_intercept(&self) -> bool {
        self.has_intercept
    }

    fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    fn fitted_values(&self) -> &[f64] {
        &self.fitted_values
    }

    fn retained_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Self::retained_source(self, py)
    }

    /// 重みの列名。`WLS.fit()`と重みありIVの第一段階が必ず付ける（`None`は到達不能）。
    fn weight_name(&self) -> Option<&str> {
        self.weight_name.as_deref()
    }
}

/// 重み付きIVの第一段階（`sqrt(w)`倍済みの列で推定した`OlsEstimator`）を`WLSResult`に変換する。
/// 係数・標準誤差・検定・全体F・自由度は変換後データへの代入のまま正しく、残差・当てはめ値・
/// R²・調整済みR²・対数尤度・AIC・BICはWLSと同じ元スケール・重み付きの値にする
/// （`engine::linear::wls::weighted_fit_from_scaled`）。`cov_type_name`・`cluster_used`は
/// `ols_estimator_to_result`と同じ契約で、呼び出し元が正規形を渡す。`weight_name`は`IVOptions.weight`
/// （事後診断が`sqrt(w)`を作り直すための重みの列名）。`source_data`は`None`で返し、`IVResult`の`fit`が
/// `retain_source`で元のデータへの参照を付ける。
pub(crate) fn wls_estimator_to_result_from_scaled(
    estimator: &OlsEstimator,
    sqrt_weights: &[f64],
    cov_type_name: String,
    cluster_used: Option<String>,
    weight_name: Option<String>,
    confidence_level: f64,
) -> WLSResult {
    let fit = weighted_fit_from_scaled(estimator, sqrt_weights);
    WLSResult {
        cov_rank_bound: estimator.cov_rank_bound(),
        params: mat_to_vec(estimator.params()),
        std_errors: mat_to_vec(estimator.std_errors()),
        cov_params: mat_to_rows(estimator.cov_params()),
        test_stats: mat_to_vec(estimator.test_stats()),
        stat_dist: estimator.stat_dist().name().to_string(),
        stat_df: estimator.stat_dist().df().map(|df| df as i64),
        p_values: mat_to_vec(estimator.p_values()),
        conf_lower: mat_to_vec(estimator.conf_lower()),
        conf_upper: mat_to_vec(estimator.conf_upper()),
        param_names: estimator.input().param_names().to_vec(),
        residuals: fit.residuals,
        dep_var_name: estimator.input().dep_var_name().to_string(),
        n_obs: estimator.input().nobs(),
        cov_type: cov_type_name,
        hac_bandwidth_used: estimator.hac_bandwidth_used(),
        hac_kernel_used: estimator
            .hac_kernel_used()
            .map(|kernel| kernel_name(kernel).to_string()),
        n_clusters: estimator.n_clusters().map(|g| g as i64),
        cluster_used: estimator.n_clusters().and(cluster_used),
        r_squared: fit.r_squared,
        adj_r_squared: fit.adj_r_squared,
        f_statistic: estimator.f_statistic(),
        f_p_value: estimator.f_p_value(),
        f_df_num: estimator.f_df().map(|(num, _)| num),
        f_df_denom: estimator.f_df().map(|(_, denom)| denom),
        df_resid: estimator.df_resid(),
        df_model: estimator.df_model(),
        log_likelihood: fit.log_likelihood,
        aic: fit.aic,
        bic: fit.bic,
        confidence_level,
        fitted_values: fit.fitted_values,
        has_intercept: estimator.input().has_intercept(),
        weight_name,
        source_data: None,
    }
}

/// Pythonから渡された `data` / `y` / `x` / `weight` / `options` を検証し、
/// `engine::linear::wls::WlsEstimator::fit`を呼び出してWLSを推定し、`WLSResult`として返す。
///
/// # Errors
/// - 列の抽出時に発覚する問題（列が存在しない、数値/文字列型にキャストできない、
///   欠損値・NaN・無限大を含む等）は`column_extraction`の責務で`ValidationError`
/// - `y`と`x`の重複、`weight`と`y`の重複（`weight`と`x`の重複は許容、
///   下記コメント参照）、`include_intercept=true`のときの`"const"`列との衝突は
///   ここ（受け口）の責務で`ValidationError`（OLSの`fit`と同じパターン）
/// - `cov_type`の文字列が不正な場合は`ValidationError`
/// - それ以外（観測数不足・信頼水準の範囲外・特異行列・クラスター数不足・
///   `hac_bandwidth`の範囲外・クラスターキー未指定・重みの次元不一致・非正の重み等）は
///   `engine::linear::common::LeastSquaresError`から`least_squares_error_to_pyerr`で変換
pub fn fit(
    py: Python<'_>,
    data: SelectedData,
    y: String,
    x: Vec<String>,
    weight: String,
    options: &WLSOptions,
) -> PyResult<WLSResult> {
    let SelectedData { source, frame } = data;
    // 取り込み済みの`frame`以降はPythonオブジェクトに触れないので、GILを手放して走らせる
    // （他のPythonスレッドを止めず、複数のfitをスレッドで並行できる）。結果の組み立てまで
    // 手放した側で行うため、`source`（`Py<PyAny>`は`Send`）もクロージャに渡す。
    py.detach(|| fit_frame(&frame, source, y, x, weight, options))
}

/// [`fit`]の純Rust部分（GILを手放した状態で走る）。`PyErr`は遅延生成でGILを要求しない
/// ので、ここで`?`により返してよい。`source`は結果に載せるだけで、GILが要る操作はしない。
fn fit_frame(
    df: &DataFrame,
    source: Py<PyAny>,
    y: String,
    x: Vec<String>,
    weight: String,
    options: &WLSOptions,
) -> PyResult<WLSResult> {
    // DataFrameを見ない検査を先に行う（報告順は`ols/estimator.rs`の`fit`と同じ）。
    let cov_kind = parse_cov_kind(&options.cov_type)?;
    check_cov_options(cov_kind, options.cluster.as_deref(), options.hac_args())?;

    // 誤って同じ列を複数の役割に指定するミスを、分かりやすいエラーで早期に防ぐ
    // （`docs/spec/wls-spec.md`「API引数」参照）。`weight`と`x`の重複は禁止しない
    // （重みに使った列を説明変数としても含める実務上の利用例があるため。
    // `weight == y`は`y`を独立変数としても使うのと同型の致命的な問題のため引き続き禁止）。
    validate_weighted_roles(&y, &x, &weight, options.include_intercept)?;

    // ── y列の抽出 ──────────────────────────────────────────────────────
    let y_slice = extract_f64_column(df, &y, ColumnSource::new("y", "data"))?;

    // ── x列の抽出 ──────────────────────────────────────────────────────
    let x_slices = extract_f64_columns(df, &x, ColumnSource::new("x", "data"))?;

    // ── weight列の抽出 ─────────────────────────────────────────────────
    // NaN/無限大・欠損値の検証はextract_f64_columnがy/xと同じ経路で行う。0以下の値
    // （analytic weightとして不正）の検証はengine側（LeastSquaresError::NonPositiveWeight）に
    // 委ねる（`docs/spec/wls-spec.md`「エラー型」参照）。
    let weight_slice = extract_f64_column(df, &weight, ColumnSource::new("weight", "data"))?;

    // ── cov_type固有の追加列の抽出（該当するcov_typeのときのみ、OLSと同じ）─────
    let cov_type = resolve_cov_type(df, cov_kind, options.cluster.as_deref(), options.hac_args())?;

    let wls_estimator = WlsEstimator::fit(
        WlsInput {
            y: &y_slice,
            x_columns: &x_slices,
            x_names: x,
            include_intercept: options.include_intercept,
            dep_var_name: y,
            weights: &weight_slice,
            weight_name: weight.clone(),
        },
        cov_type,
        options.confidence_level,
    )
    .map_err(least_squares_error_to_pyerr)?;

    let estimator = wls_estimator.estimator();

    Ok(WLSResult {
        cov_rank_bound: estimator.cov_rank_bound(),
        params: mat_to_vec(estimator.params()),
        std_errors: mat_to_vec(estimator.std_errors()),
        cov_params: mat_to_rows(estimator.cov_params()),
        test_stats: mat_to_vec(estimator.test_stats()),
        stat_dist: estimator.stat_dist().name().to_string(),
        stat_df: estimator.stat_dist().df().map(|df| df as i64),
        p_values: mat_to_vec(estimator.p_values()),
        conf_lower: mat_to_vec(estimator.conf_lower()),
        conf_upper: mat_to_vec(estimator.conf_upper()),
        param_names: estimator.input().param_names().to_vec(),
        residuals: wls_estimator.residuals().to_vec(),
        dep_var_name: estimator.input().dep_var_name().to_string(),
        n_obs: estimator.input().nobs(),
        cov_type: cov_kind.name().to_string(),
        hac_bandwidth_used: estimator.hac_bandwidth_used(),
        hac_kernel_used: estimator
            .hac_kernel_used()
            .map(|kernel| kernel_name(kernel).to_string()),
        n_clusters: estimator.n_clusters().map(|g| g as i64),
        cluster_used: estimator.n_clusters().and(options.cluster.clone()),
        // r_squared/adj_r_squared/log_likelihood/aic/bicは`estimator`（変換後データに対する
        // OLS）ではなく`wls_estimator`側の値を使う。元の（変換前の）y・weightsを使って
        // 計算し直したもので、`estimator`側の値は変換のヤコビアン補正等が欠けており
        // statsmodelsと一致しない（`engine::linear::wls`モジュール冒頭のdocコメント参照）。
        r_squared: wls_estimator.r_squared(),
        adj_r_squared: wls_estimator.adj_r_squared(),
        f_statistic: estimator.f_statistic(),
        f_p_value: estimator.f_p_value(),
        f_df_num: estimator.f_df().map(|(num, _)| num),
        f_df_denom: estimator.f_df().map(|(_, denom)| denom),
        df_resid: estimator.df_resid(),
        df_model: estimator.df_model(),
        log_likelihood: wls_estimator.log_likelihood(),
        aic: wls_estimator.aic(),
        bic: wls_estimator.bic(),
        confidence_level: options.confidence_level,
        fitted_values: wls_estimator.fitted_values().to_vec(),
        has_intercept: estimator.input().has_intercept(),
        weight_name: Some(weight),
        source_data: Some(source),
    })
}
