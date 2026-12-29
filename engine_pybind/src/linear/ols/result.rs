//! `OLSResult`（OLSの推定結果）と、その`#[pymethods]`（`predict`・`augment`・事後診断の入口）。

use crate::linear::common::predict_out_of_sample;
use crate::shared::errors::guard;
use engine::shared::cov_rank::CovRankBound;
use pyo3::prelude::*;

use crate::linear::diagnostics::{
    BreuschGodfreyTestOutput, BreuschPaganTestOutput, DiagnosticModel, DurbinWatsonTestOutput,
    JarqueBeraTestOutput, ResetTestOutput, WhiteTestOutput, run_breusch_godfrey_test,
    run_breusch_pagan_test, run_durbin_watson_test, run_jarque_bera_test, run_reset_test,
    run_white_test,
};

/// Estimation results for OLS.
///
/// Structured data only (no `summary()`). All array-valued fields (`params`,
/// `std_errors`, etc.) share the same order as `param_names`.
// `OLSResult`はRust側で組み立ててPythonに返すだけの型で、Python側からの生成・引数として
// 受け取ることは想定していないため`skip_from_py_object`（`OLSOptions`の`from_py_object`とは
// 対照的。pyo3 0.28以降、Cloneを実装する#[pyclass]のFromPyObject自動導出はopt-inになった）。
//
// `get_all`（クラス単位で全フィールドに#[pyo3(get)]を付与する）ではなく、フィールドごとに
// 個別`#[pyo3(get)]`を付ける方式にしている。`fitted_values`（`predict(new_data=None)`が
// 返す値のキャッシュ、`docs/spec/ols-spec.md`「predict()」）はPython側に独立したプロパティとして
// 公開しない設計上の決定のため、この1フィールドだけ`#[pyo3(get)]`を付けずに残す必要がある。
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct OLSResult {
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
    /// Distribution of `test_stats`; always `"t"` for OLS.
    #[pyo3(get)]
    pub stat_dist: String,
    /// Degrees of freedom of the t distribution (always `Some` for OLS). May differ from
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
    pub residuals: Vec<f64>,
    #[pyo3(get)]
    pub dep_var_name: String,
    #[pyo3(get)]
    pub n_obs: usize,
    /// Standard error type actually used (echoes `OLSOptions.cov_type`, normalized to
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
    /// Name of the cluster column actually used (echoes `OLSOptions.cluster`). `None`
    /// unless `cov_type="cluster"`.
    #[pyo3(get)]
    pub cluster_used: Option<String>,
    #[pyo3(get)]
    pub r_squared: f64,
    #[pyo3(get)]
    pub adj_r_squared: f64,
    /// Overall F-test statistic of the slope coefficients. `None` when the test is not
    /// defined: there are no slope coefficients (intercept only), or, for a first-stage regression of
    /// `IVResults.first_stage()` with `cov_type="cluster"`, the number of clusters is not larger
    /// than the number of slope coefficients.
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
    pub(super) confidence_level: f64,
    /// Fitted values for the training data (`ŷ = Xβ̂`), cached at fit time.
    /// Not exposed to Python directly; only `predict(new_data=None)` reads it (there is
    /// no separate `fitted_values` property).
    pub(super) fitted_values: Vec<f64>,
    /// Whether `fit()` was called with `include_intercept=True`. Not exposed to
    /// Python; only `predict()` reads it to decide whether to auto-prepend a
    /// constant column for out-of-sample data.
    ///
    /// This must NOT be inferred from `param_names[0] == "const"`: when
    /// `include_intercept=False`, a user-supplied `x` column may legitimately be
    /// named `"const"` (the collision check in `fit()` only rejects that name when
    /// `include_intercept=True`), which would make such an inference silently
    /// wrong instead of erroring.
    pub(super) has_intercept: bool,
    /// The `polars.DataFrame` kept by `fit()`: a shallow copy of the one passed in.
    /// `augment(new_data=None)` appends
    /// the predicted column to it (so every column is kept), and the diagnostic tests read the
    /// columns they need from it on demand.
    ///
    /// `None` only while a result is being built by `ols_estimator_to_result`; `fit()` and
    /// `IVResult`'s `fit` attach the shallow copy (a reference, not a deep copy) before the result
    /// reaches the user, so the methods that read it treat `None` as an internal error.
    pub(super) source_data: Option<Py<PyAny>>,
}

crate::shared::pickle::impl_pickle_state!(OLSResult {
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
    source_data,
});

impl OLSResult {
    /// 全フィールドの複製（`source_data`は同じDataFrameへの参照を増やすだけで、データはコピーしない）。
    /// `Py<PyAny>`は`Clone`を実装しない（参照カウントの増加にGILが要る）ため`#[derive(Clone)]`ではなく、
    /// `IVResult`が保持する第一段階の結果から`first_stage()`の戻り値を作るのに使う。
    /// フィールドは分割代入で網羅するので、足し忘れはコンパイルエラーになる。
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
            source_data: source_data.as_ref().map(|data| data.clone_ref(py)),
        }
    }
}

impl OLSResult {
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
            weight_name: None,
        }
    }
}

// `#[pymethods]`ブロックの外に置く非公開実装（pyo3は`#[pymethods]`内の全メソッドを
// Python公開シグネチャとして扱おうとするため、Pythonへ公開しないヘルパーはこちらに置く）。
impl OLSResult {
    /// 元のデータ（`fit()`に渡された`polars.DataFrame`）。`OLS.fit()`と`IVResult`の`fit`が結果を
    /// 組み立てた後に必ず付けるので`None`にはならない（pickleにも含まれる）。`None`なら到達不能な
    /// 状態として`INTERNAL_ERROR`。
    pub(super) fn retained_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::shared::retained_frame::retained_source(
            self.source_data.as_ref(),
            py,
            "an OLSResult",
        )
    }

    /// 結果を組み立てた側が、`fit()`に渡された`polars.DataFrame`への参照を付ける（GILを持って呼ぶ）。
    /// `IVResult.first_stage()`の結果は、`IVResult`と同じDataFrameを指す（コピーしない）。
    pub(crate) fn retain_source(&mut self, source: Py<PyAny>) {
        self.source_data = Some(source);
    }
}

impl DiagnosticModel for OLSResult {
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

    fn weight_name(&self) -> Option<&str> {
        None
    }
}

#[pymethods]
impl OLSResult {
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
    /// data used in `fit()`. With `new_data` given, computes out-of-sample
    /// predictions for a new polars DataFrame: it must contain columns with the same
    /// names as the `x` columns passed at fit time (matched by name; column order
    /// does not matter). If `include_intercept=True` was used at fit time, the
    /// constant column is added automatically and must not be included in `new_data`.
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
    /// Same `new_data`/`include_intercept` semantics as `predict()`, but returns a polars
    /// DataFrame (original columns plus the new ones, row order preserved). Without `new_data`
    /// the original-scale residuals are appended first, as a `"residuals"` column, so the columns
    /// added are `"residuals"`, `"predicted"`, and with `interval` also `"lower"` and `"upper"`.
    /// With `new_data` there is no `"residuals"` column.
    ///
    /// `interval="confidence"` gives the confidence interval of the mean of `y` at each row,
    /// `x0'b +/- t * sqrt(x0' V x0)`, with `V` the covariance matrix of the coefficients under
    /// `cov_type` and the degrees of freedom of the coefficient t-tests. `interval="prediction"`
    /// gives the interval for a new observation, `x0'b +/- t * sqrt(s2 + x0' V x0)` with
    /// `s2 = SSR / df_resid`, and needs `cov_type="classical"`. `confidence_level` defaults to the
    /// one used in `fit()`; it is not used when `interval` is `None`.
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
    /// - `interval="prediction"` with a `cov_type` other than `"classical"`: `ValidationError`.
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
