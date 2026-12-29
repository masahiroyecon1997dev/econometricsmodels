//! `IVResult`（IVの推定結果）と、その`#[pymethods]`（`first_stage`など）。

use crate::linear::ols::OLSResult;
use crate::linear::wls::WLSResult;
use crate::shared::errors::{guard, internal_error};
use crate::shared::option_values::extract_strict_float;
use engine::shared::cov_rank::CovRankBound;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

use super::diagnostics::{
    CStatisticOutput, CraggDonaldOutput, EffectiveFOutput, KleibergenPaapOutput, run_c_stat,
    run_cragg_donald, run_effective_f, run_kleibergen_paap,
};
use super::options::IVOptions;

/// Estimation results for IV (2SLS, GMM, LIML and k-class).
///
/// Structured data only (no `summary()`). All array-valued fields (`params`,
/// `std_errors`, etc.) share the same order as `param_names`.
///
/// `test_stats` holds the z-statistics (`estimator="gmm"`) or t-statistics
/// (every other estimator); `stat_dist`/`stat_df` say which distribution (and, for
/// `"t"`, how many degrees of freedom) that is.
///
/// The first-stage regressions are not a field: `first_stage()` is a separate method.
/// `weak_instrument_f_statistics` and `first_stage()` are computed the same way for
/// every estimator. `wu_hausman_*` is also computed for every estimator (it follows
/// `cov_type`, not the GMM weight), and `overid_*` is the overidentification test: for
/// `estimator="2sls"` and `"liml"` it follows `cov_type` (the Sargan test with
/// `"classical"`, the Hansen J test that is robust to the chosen covariance otherwise),
/// for `estimator="gmm"` it is the Hansen J test, and `estimator="kclass"` has none.
// `first_stage()`（内生変数ごとの第一段階回帰結果）はフィールドに含めず別メソッドとして公開する。
// `LogitResult`/`ProbitResult`が`predict()`用に推定量そのものを非公開フィールドとして保持する
// のと同じパターンだが、`IVResult`は`estimator`（2sls/gmm）非依存の非公開フィールド
// `first_stage: Vec<(String, OLSResult)>`から構築する。`engine::iv::common::compute_first_stage`が
// `estimator`によらず同じ第一段階回帰を計算するため、`fit`でこの表現に詰め替えるだけで済む。
// `weak_instrument_f_statistics`・`first_stage`は`compute_first_stage`、`wu_hausman_*`は
// `TwoSlsEstimator`・`GmmEstimator`、`overid_*`は`TwoSlsEstimator::overid_*`/`GmmEstimator::hansen_j_*`から埋める。
// `IVResult`はRust側で組み立ててPythonに返すだけの型で、Python側からの生成・引数として
// 受け取ることは想定していないため`skip_from_py_object`（`IVOptions`の`from_py_object`とは
// 対照的、`OLSResult`/`LogitResult`と同じ理由）。
//
// `Clone`を派生しない: `first_stage`の要素`OLSResult`が、GILなしでは複製できない`Py<PyAny>`
// （`source_data`）を持つため`Clone`を実装していない。複製が要るときは`OLSResult::clone_ref`を使う。
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct IVResult {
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
    /// Distribution of `test_stats`: `"t"` or `"normal"`.
    #[pyo3(get)]
    pub stat_dist: String,
    /// Degrees of freedom of the t distribution (`None` for `"normal"`). May differ from
    /// `df_resid` (e.g. cluster-robust inference uses `G - 1`).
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
    #[pyo3(get)]
    pub df_resid: usize,
    #[pyo3(get)]
    pub df_model: usize,
    /// Whether GMM iteration converged (`estimator="gmm"` only). Always `true` for
    /// the other estimators (they are closed forms, so convergence is
    /// trivially satisfied). Also always `true` for `gmm_type="one_step"`/`"two_step"` —
    /// convergence is only actually checked for `gmm_type="iterated"` and `"cue"`.
    #[pyo3(get)]
    pub converged: bool,
    /// Number of GMM estimations actually run, counting the initial estimate
    /// (`estimator="gmm"` only): 1 for "one_step", 2 for "two_step", at most `gmm_max_iter`
    /// for "iterated". For "cue", the number of optimizer iterations (2 when exactly
    /// identified, where no optimization is run). Always `1` for the other estimators.
    #[pyo3(get)]
    pub n_iter: i64,
    /// Standard error type actually used (echoes `IVOptions.cov_type`, normalized to
    /// lowercase; e.g. `"classical"`, `"hc1"`, `"hac"`, `"cluster"`).
    #[pyo3(get)]
    pub cov_type: String,
    /// Bandwidth of the HAC kernel actually used: the explicit `hac_bandwidth` if given,
    /// otherwise the value chosen automatically, `floor(4 * (n / 100) ** (2 / 9))`. It is a
    /// `float` even when the value is a whole number. `Some` when `cov_type="hac"` or, with
    /// `estimator="gmm"` and `gmm_type` `"two_step"`/`"iterated"`/`"cue"`,
    /// `gmm_weight_type="hac"` (both share `hac_bandwidth`, so the value is the same); `None`
    /// otherwise.
    #[pyo3(get)]
    pub hac_bandwidth_used: Option<f64>,
    /// HAC kernel actually used: "bartlett" (also when `hac_kernel` was not given), "parzen" or
    /// "qs". `Some` in the same cases as `hac_bandwidth_used`.
    #[pyo3(get)]
    pub hac_kernel_used: Option<String>,
    /// Number of clusters `G` actually used: `Some` when `cov_type="cluster"` (the p-values and
    /// confidence intervals then use `G - 1` degrees of freedom) or, with `estimator="gmm"` and
    /// `gmm_type` `"two_step"`/`"iterated"`/`"cue"`, `gmm_weight_type="cluster"` (both share `cluster`,
    /// so the value is the same); `None` otherwise.
    #[pyo3(get)]
    pub n_clusters: Option<i64>,
    /// Name of the cluster column actually used (echoes `IVOptions.cluster`); `Some` under
    /// the same condition as `n_clusters`, `None` otherwise.
    #[pyo3(get)]
    pub cluster_used: Option<String>,
    /// Estimator actually used (echoes `IVOptions.estimator`, normalized to
    /// lowercase): `"2sls"`, `"gmm"`, `"liml"` or `"kclass"`.
    #[pyo3(get)]
    pub estimator: String,
    /// Weight matrix actually used for GMM point estimation (echoes
    /// `IVOptions.gmm_weight_type`, normalized to lowercase; e.g. `"classical"`,
    /// `"robust"`, `"cluster"`, `"hac"`). `Some` only for `estimator="gmm"` (mirrors
    /// `overid_statistic`/`wu_hausman_statistic`'s use of `None` for "not applicable to
    /// this estimator"); always `None` for the other estimators, which have no such concept, and
    /// for `gmm_type="one_step"`, which does not use a weight type.
    #[pyo3(get)]
    pub gmm_weight_type: Option<String>,
    /// GMM estimation type actually used (echoes `IVOptions.gmm_type`, normalized to
    /// lowercase): `"one_step"`, `"two_step"`, `"iterated"` or `"cue"`. `None` for the other estimators.
    #[pyo3(get)]
    pub gmm_type: Option<String>,
    /// Whether the Windmeijer (2005) correction was applied to `cov_params` (echoes
    /// `IVOptions.windmeijer`). Always `False` unless `estimator="gmm"`.
    #[pyo3(get)]
    pub windmeijer: bool,
    /// The constant `kappa` of the k-class estimator that was used: for `estimator="liml"` the LIML
    /// value (with Fuller's modification, the modified one) and for `estimator="kclass"`
    /// the given `kappa`. `None` for `estimator="2sls"` and `"gmm"`.
    #[pyo3(get)]
    pub kappa: Option<f64>,
    #[pyo3(get)]
    pub wald_statistic: f64,
    #[pyo3(get)]
    pub wald_p_value: f64,
    /// Distribution of `wald_statistic`: `"f"` for every estimator but GMM (the Wald statistic
    /// divided by the number of slope coefficients), `"chi2"` for `estimator="gmm"` (the
    /// undivided Wald statistic).
    #[pyo3(get)]
    pub wald_dist: String,
    /// Numerator degrees of freedom of `wald_statistic` (number of slope coefficients).
    #[pyo3(get)]
    pub wald_df_num: Option<usize>,
    /// Denominator degrees of freedom of `wald_statistic` for `"f"` (`df_resid`, or `G - 1`
    /// with cluster-robust inference). `None` for `"chi2"`.
    #[pyo3(get)]
    pub wald_df_denom: Option<usize>,
    #[pyo3(get)]
    pub r_squared: f64,
    #[pyo3(get)]
    pub adj_r_squared: f64,
    // 順序を持たないので、公開するのは`x_endog`の順の`dict`に直すgetter。
    pub weak_instrument_f_statistics: HashMap<String, f64>,
    /// Numerator degrees of freedom of the weak-instrument F statistics (number of excluded
    /// instruments; the same for every endogenous variable). Never `None`, because `x_endog`
    /// always has at least one variable.
    #[pyo3(get)]
    pub weak_instrument_f_df_num: Option<usize>,
    /// Denominator degrees of freedom of the weak-instrument F statistics (residual df of
    /// the first-stage regressions; the same for every endogenous variable). Never `None`,
    /// because `x_endog` always has at least one variable.
    #[pyo3(get)]
    pub weak_instrument_f_df_denom: Option<usize>,
    /// Which test `overid_statistic` holds: `"sargan"` or `"hansen_j"` (the formula used, not
    /// the value: `estimator="gmm"` is always `"hansen_j"`). `None` exactly when
    /// `overid_statistic` is `None`.
    #[pyo3(get)]
    pub overid_test: Option<String>,
    /// Overidentification test statistic. For `estimator="2sls"` it follows `cov_type`:
    /// the Sargan statistic with `"classical"`, otherwise the Hansen J statistic with the
    /// weight matrix of the covariance (`"hc0"` to `"hc3"` give the same value: the weight
    /// is the plain robust one, without small-sample or leverage corrections). For
    /// `estimator="gmm"` it is the Hansen J statistic. `None` when just identified
    /// (`len(instruments) == len(x_endog)`, degrees of freedom 0), for `estimator="kclass"`,
    /// and for 2SLS and LIML when the
    /// weight matrix of the covariance is singular (the fit still succeeds): always with
    /// `cov_type="cluster"` and fewer clusters than the exogenous regressors (including the
    /// constant) and the excluded instruments together, and rarely for numerical reasons,
    /// for example with nearly collinear regressors.
    #[pyo3(get)]
    pub overid_statistic: Option<f64>,
    #[pyo3(get)]
    pub overid_p_value: Option<f64>,
    /// Degrees of freedom of the chi-squared overidentification test
    /// (`len(instruments) - len(x_endog)`); `None` under the same conditions as
    /// `overid_statistic`.
    #[pyo3(get)]
    pub overid_df: Option<usize>,
    /// Wu-Hausman endogeneity test statistic (joint test over all endogenous
    /// variables, regression-based / `wooldridge_regression` formulation). Always computed
    /// under the `cov_type` in `options` (unlike `weak_instrument_f_statistics`, which is
    /// always classical; `linearmodels`' `wooldridge_regression` uses the same covariance as
    /// the underlying model, and this mirrors that). `None` when the augmented regression
    /// cannot be estimated (e.g. the augmented design is singular; `y` is exactly explained by
    /// the second-stage regressors and the first-stage residuals, so the augmented regression
    /// fits perfectly; or there are too few observations or clusters for the extra residual
    /// columns) — this does not fail
    /// `fit()` itself, since the other results remain valid. Computed for both
    /// estimators; with the same data and `cov_type` the value is identical for every
    /// estimator (the test uses neither the second-stage coefficients nor the GMM weight).
    #[pyo3(get)]
    pub wu_hausman_statistic: Option<f64>,
    /// P-value of the Wu-Hausman test. `None` exactly when `wu_hausman_statistic` is `None`.
    #[pyo3(get)]
    pub wu_hausman_p_value: Option<f64>,
    /// Numerator degrees of freedom of the Wu-Hausman F test (the number of endogenous
    /// variables). `None` exactly when `wu_hausman_statistic` is `None`.
    #[pyo3(get)]
    pub wu_hausman_df_num: Option<usize>,
    /// Denominator degrees of freedom of the Wu-Hausman F test. `None` exactly when
    /// `wu_hausman_statistic` is `None`.
    #[pyo3(get)]
    pub wu_hausman_df_denom: Option<usize>,
    // `first_stage()`が読む。Python側には公開しない（`OLSResult`の`fitted_values`/
    // `has_intercept`、`LogitResult`/`ProbitResult`の`estimator`と同じ位置づけ）。
    // `estimator`非依存（`engine::iv::common::compute_first_stage`から構築）。
    pub(super) first_stage: Vec<(String, FirstStageResult)>,
    // 弱操作変数の診断（`cragg_donald()`・`kleibergen_paap()`・`effective_f()`）が、`fit()`と同じ
    // `IvInput`を作り直すために保持する。`source_data`は`fit()`に渡された`polars.DataFrame`
    // （参照を増やすだけでコピーしない）、`options`は`fit()`に渡した`IVOptions`の複製、
    // `x_exog`・`x_endog`・`instruments`は列名（`y`の列名は`dep_var_name`）。Python側には公開しない。
    // `source_data`と`options`は`fit`が結果を組み立てた後でGILを持って付ける（`OLSResult`と同じ）。
    // `source_data`は`first_stage`の各結果にも同じ参照を付ける（`retain_source`）。
    pub(super) source_data: Option<Py<PyAny>>,
    pub(super) options: Option<IVOptions>,
    pub(super) x_exog: Vec<String>,
    pub(super) x_endog: Vec<String>,
    pub(super) instruments: Vec<String>,
}

/// 内生変数名をキーにした値を、`x_endog`の順の`dict`にする（IV・FEIVの結果が共有する）。
/// `HashMap`をそのまま返すと、`dict`の順序が指定順にならず、実行ごとに変わる。
pub(crate) fn dict_in_x_endog_order<'py>(
    py: Python<'py>,
    x_endog: &[String],
    values: &HashMap<String, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for name in x_endog {
        let value = values
            .get(name)
            .ok_or_else(|| internal_error("an endogenous variable without its statistic"))?;
        dict.set_item(name, value)?;
    }
    Ok(dict)
}

impl IVResult {
    /// `fit`が結果を組み立てた後、診断が入力を作り直すための元のデータとオプションを付ける（GILを持って呼ぶ）。
    /// 第一段階の結果も同じ行に対する回帰なので、同じDataFrameへの参照を持たせる（`augment()`と事後診断のため。
    /// 参照を増やすだけでコピーしない。`FEIVResult::retain_source`と同じ）。
    pub(super) fn retain_source(&mut self, py: Python<'_>, source: Py<PyAny>, options: IVOptions) {
        for (_, first_stage) in &mut self.first_stage {
            first_stage.retain_source(source.clone_ref(py));
        }
        self.source_data = Some(source);
        self.options = Some(options);
    }

    /// 元のデータ（`fit()`に渡された`polars.DataFrame`）。`fit`が必ず付けるので`None`にはならない
    /// （pickleにも含まれる）。`None`なら到達不能な状態として`INTERNAL_ERROR`。
    pub(super) fn retained_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::shared::retained_frame::retained_source(self.source_data.as_ref(), py, "an IVResult")
    }

    /// `fit()`に渡した`IVOptions`の複製。`retained_source`と同じく`None`にはならない。
    pub(super) fn retained_options(&self) -> PyResult<IVOptions> {
        self.options
            .clone()
            .ok_or_else(|| internal_error("an IVResult without its options"))
    }
}

// 保持するオプション（`IVOptions`）は、それ自身の`__reduce__`でpickleされるオブジェクトとして状態に入れる。
impl crate::shared::pickle::PickleField for IVOptions {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Py::new(py, self.clone())?.into_bound(py).into_any())
    }

    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        let options = obj.cast::<IVOptions>().ok()?.try_borrow().ok()?;
        Some(options.clone())
    }
}

/// 内生変数ごとの第一段階の結果。重みなしは`OLSResult`、重みあり（`IVOptions.weight`）は`WLSResult`
/// （構造方程式と同じ重みのWLS。R²・対数尤度が重み付きの式になる）。
#[derive(Debug)]
pub(crate) enum FirstStageResult {
    Ols(OLSResult),
    Wls(WLSResult),
}

impl FirstStageResult {
    /// 第一段階の残差（`OLSResult`は元の尺度。`WLSResult`も元の尺度）。GMMのWu-Hausmanが借用するのは
    /// 重みなし（GMMは重み未対応）の`Ols`だけで、`Wls`は呼ばれない。
    pub(super) fn residuals(&self) -> &[f64] {
        match self {
            Self::Ols(result) => &result.residuals,
            Self::Wls(result) => &result.residuals,
        }
    }

    /// `fit()`に渡された`polars.DataFrame`への参照を付ける（GILを持って呼ぶ。コピーしない）。
    fn retain_source(&mut self, source: Py<PyAny>) {
        match self {
            Self::Ols(result) => result.retain_source(source),
            Self::Wls(result) => result.retain_source(source),
        }
    }

    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        match self {
            Self::Ols(result) => Self::Ols(result.clone_ref(py)),
            Self::Wls(result) => Self::Wls(result.clone_ref(py)),
        }
    }

    /// `first_stage()`の戻り値と`__reduce__`の状態に入れる、Pythonのオブジェクト（複製）。
    pub(super) fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.clone_ref(py) {
            Self::Ols(result) => Ok(Py::new(py, result)?.into_bound(py).into_any()),
            Self::Wls(result) => Ok(Py::new(py, result)?.into_bound(py).into_any()),
        }
    }

    fn from_py(item: &Bound<'_, PyAny>) -> Option<Self> {
        let py = item.py();
        if let Ok(result) = item.cast::<OLSResult>() {
            return Some(Self::Ols(result.try_borrow().ok()?.clone_ref(py)));
        }
        let result = item.cast::<WLSResult>().ok()?;
        Some(Self::Wls(result.try_borrow().ok()?.clone_ref(py)))
    }
}

// 第一段階の結果（`OLSResult`・`WLSResult`）は、それぞれの`__reduce__`でpickleされるオブジェクトとして状態に入れる。
impl crate::shared::pickle::PickleField for Vec<(String, FirstStageResult)> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items = self
            .iter()
            .map(|(name, result)| Ok((name.clone(), result.to_py(py)?)))
            .collect::<PyResult<Vec<_>>>()?;
        items.into_bound_py_any(py)
    }

    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        let items: Vec<(String, Bound<'_, PyAny>)> = obj.extract().ok()?;
        items
            .into_iter()
            .map(|(name, item)| Some((name, FirstStageResult::from_py(&item)?)))
            .collect()
    }
}

crate::shared::pickle::impl_pickle_state!(IVResult {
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
    df_resid,
    df_model,
    converged,
    n_iter,
    cov_type,
    hac_bandwidth_used,
    hac_kernel_used,
    n_clusters,
    cluster_used,
    estimator,
    gmm_weight_type,
    gmm_type,
    windmeijer,
    kappa,
    wald_statistic,
    wald_p_value,
    wald_dist,
    wald_df_num,
    wald_df_denom,
    r_squared,
    adj_r_squared,
    weak_instrument_f_statistics,
    weak_instrument_f_df_num,
    weak_instrument_f_df_denom,
    overid_test,
    overid_statistic,
    overid_p_value,
    overid_df,
    wu_hausman_statistic,
    wu_hausman_p_value,
    wu_hausman_df_num,
    wu_hausman_df_denom,
    first_stage,
    source_data,
    options,
    x_exog,
    x_endog,
    instruments,
});

#[pymethods]
impl IVResult {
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

    /// The data passed to `fit()` with the residuals appended as a new `"residuals"` column
    /// (row order preserved).
    ///
    /// # Errors
    /// - The data already has a column named `"residuals"`: `ValidationError` (would otherwise
    ///   silently overwrite it).
    fn augment(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        guard(|| {
            let source = self.retained_source(py)?;
            crate::shared::augment::append_residuals(&source, &self.residuals)
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    /// Weak-instrument diagnostic: the partial F-statistic for each endogenous
    /// variable (keyed by variable name, in the order of `x_endog`), testing the excluded
    /// instruments' joint significance after partialling out `x_exog`.
    /// **Not** the same as the plain F-statistic of the corresponding regression in
    /// `first_stage()`, which includes `x_exog`'s contribution too.
    /// Computed the same way for every estimator.
    #[getter]
    fn weak_instrument_f_statistics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        guard(|| dict_in_x_endog_order(py, &self.x_endog, &self.weak_instrument_f_statistics))
    }

    /// Per-endogenous-variable first-stage regression results
    /// (`x_endog[i] ~ x_exog + instruments`), keyed by the endogenous variable name, in the
    /// order of `x_endog`.
    ///
    /// Each value is a full `OLSResults` (the same type OLS's `fit_ols` returns) — the
    /// first stage is a genuine, valid OLS regression in its own right, so no IV-specific
    /// result type is needed. Its `f_statistic`/`f_p_value`
    /// include `x_exog`'s contribution and are **not** the weak-instrument partial
    /// F-statistic (`weak_instrument_f_statistics`, computed separately).
    /// Computed the same way for every estimator.
    fn first_stage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        guard(|| {
            // `self.first_stage`は`x_endog`の順の`Vec`なので、挿入順がそのまま`x_endog`の順になる。
            let dict = PyDict::new(py);
            for (name, result) in &self.first_stage {
                dict.set_item(name, result.to_py(py)?)?;
            }
            Ok(dict)
        })
    }

    /// Cragg-Donald statistic for the joint strength of the instruments, with the Stock-Yogo
    /// critical values where they are tabulated.
    ///
    /// A post-estimation diagnostic: never computed by `fit()`. It re-reads the variables from
    /// the copy of the data kept at `fit()` and recomputes the statistic on every call. Homoskedastic, so it does not
    /// depend on `cov_type`. With one
    /// endogenous variable it equals the partial F-statistic in `weak_instrument_f_statistics`.
    /// The same for every estimator, except that `"liml"` and `"kclass"` have no critical
    /// values (the tables are for 2SLS).
    ///
    /// Raises
    /// ------
    /// ComputationError
    ///     The statistic is undefined for these data (collinear instruments, a perfectly
    ///     fitted first stage, ...).
    fn cragg_donald(&self, py: Python<'_>) -> PyResult<CraggDonaldOutput> {
        guard(|| run_cragg_donald(self, py))
    }

    /// Kleibergen-Paap rk LM and rk Wald F statistics, robust to the `cov_type` of the fit.
    ///
    /// A post-estimation diagnostic: never computed by `fit()`. The covariance of the
    /// first-stage scores follows `cov_type`, `cluster`, `hac_bandwidth`, `hac_kernel` and `hac_time` of the
    /// options passed to `fit()`. Either statistic may be `None` when only the other is
    /// defined.
    ///
    /// Raises
    /// ------
    /// ComputationError
    ///     Neither statistic is defined for these data.
    fn kleibergen_paap(&self, py: Python<'_>) -> PyResult<KleibergenPaapOutput> {
        guard(|| run_kleibergen_paap(self, py))
    }

    /// Montiel Olea-Pflueger effective F statistic and its critical values.
    ///
    /// A post-estimation diagnostic: never computed by `fit()`. Defined for one endogenous
    /// variable; the covariance follows the options passed to `fit()`.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     `alpha` is not a real number.
    /// ValidationError
    ///     `alpha` is not strictly between 0 and 1, or there is not exactly one endogenous
    ///     variable.
    /// ComputationError
    ///     The statistic is undefined for these data.
    fn effective_f(&self, py: Python<'_>, alpha: &Bound<'_, PyAny>) -> PyResult<EffectiveFOutput> {
        guard(|| {
            let alpha = extract_strict_float(alpha, "alpha")?;
            run_effective_f(self, py, alpha)
        })
    }

    /// C statistic (difference-in-Hansen test) of the exogeneity of endogenous variables
    /// and of the orthogonality of excluded instruments.
    ///
    /// A post-estimation diagnostic: never computed by `fit()`. The model is estimated twice by
    /// two-step GMM, with and without the tested moment conditions, from the same covariance of
    /// the moment conditions; the statistic is the difference of the two Hansen J statistics.
    /// The weight follows `gmm_weight_type` for `estimator="gmm"` (`cluster`, `hac_bandwidth`, `hac_kernel` and
    /// `hac_time` included) and the `cov_type` family otherwise (also for
    /// `gmm_type="one_step"`, which has no weight matrix).
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     `variables` or `instruments` is not a list of str.
    /// ValidationError
    ///     Nothing is tested, a list is empty or repeats a name, a name is not an endogenous
    ///     variable (instrument) of the model, or too many instruments are tested.
    /// ComputationError
    ///     The statistic is undefined for these data.
    #[pyo3(signature = (variables=None, instruments=None))]
    fn c_stat(
        &self,
        py: Python<'_>,
        variables: Option<&Bound<'_, PyAny>>,
        instruments: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CStatisticOutput> {
        guard(|| run_c_stat(self, py, variables, instruments))
    }
}
