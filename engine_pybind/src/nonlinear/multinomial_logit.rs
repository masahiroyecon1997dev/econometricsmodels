//! MultinomialLogitの推定オプション・結果、およびPython（polars DataFrame + 列名 + オプション）から
//! `engine::nonlinear::multinomial_logit`（最尤推定・標準誤差・適合度統計量・カテゴリ別確率）を呼び出し、
//! 結果をPython側に返すところまでの一連の処理。
//!
//! 構成は`logit.rs`と同じ（`build_multinomial_logit_input`はプレーンな`polars::DataFrame`を受け取り、
//! `fit`がGILを手放して`fit_frame`を走らせる）。Logitとの違い:
//!
//! - オプションに基準カテゴリ`base_category`がある。`y`のコードに無い値はengineが`y`の検査の後で弾く。
//! - `_lib`の結果は係数ごとの量を平坦な長さ`(J-1)k`（基準以外のカテゴリが外側）で持ち、`param_names`は
//!   1つの方程式の`k`個。カテゴリと係数名の入れ子はPythonのラッパーが組み立てる。
//! - `predict()`はカテゴリごとの`J`本の列（基準を含む）を返し、Pythonのラッパーが`categories`をキーにした
//!   `dict`にする。`augment()`は`predicted_probability_<コード>`を`J`列足す。`pred_table()`は`J×J`。
//! - `marginal_effects()`は順序モデルと同じ形（（`x`の列, カテゴリ）の行。基準カテゴリを含む）。
//! - pickleの状態に`categories`と指定された`base_category`を持たせる（`from_parts`が`source_data`の`y`との
//!   整合を検査する）。
//!
//! 【言語方針】公開API（`MultinomialLogitOptions`/`MultinomialLogitResult`）のdocコメントと、
//! `ValidationError`のメッセージ文字列は英語。それ以外は日本語。

use crate::shared::errors::guard;
use engine::nonlinear::common::MleFitOptions;
use engine::nonlinear::multinomial_logit::{
    MultinomialLogitEstimator, MultinomialLogitFitted, MultinomialLogitInput,
};
use engine::shared::cov_rank::CovRankBound;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::common::{
    BuiltMleInput, CategoryMarginalEffectsCov, CategoryMarginalEffectsResult,
    MARGINAL_EFFECTS_COV_LEVEL, MleColumnSpec, ProbabilityColumns, extract_mle_columns,
    mle_error_to_pyerr, parse_marginal_effects_at, predict_out_of_sample, resolve_mle_tol_default,
    solver_name,
};
use crate::shared::augment::append_predicted_columns;
use crate::shared::column_extraction::{SelectedData, x_column_names};
use crate::shared::mat_conversion::mat_to_rows;
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_int, extract_strict_opt_column,
    extract_strict_opt_int, extract_strict_text,
};

/// `augment()`が足す列の名前の接頭辞。`predict()`の辞書のキー（`str(code)`）を後ろに付ける。
const AUGMENT_COLUMN_PREFIX: &str = "predicted_probability_";

/// Estimation options for MultinomialLogit.
///
/// All arguments are keyword-only.
///
/// Options by purpose:
///
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`.
/// - Optimizer: `solver`, `max_iter`, `tol`, `raise_on_non_convergence`.
/// - Confidence intervals: `confidence_level`.
/// - Model: `include_intercept`, `base_category`.
// `LogitOptions`に`base_category`を足したもの。共通フィールドの署名・既定値・setter・docは
// `tests/cross_method/test_mle_options_consistency.py`がLogitと照合する（`tol`のdocは順序モデルと同じく、
// 分離の近くの一致の目安を述べない形で、`bfgs`/`lbfgs`と`newton`の差の数値だけが手法ごとの実測値）。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct MultinomialLogitOptions {
    /// Standard error type: one of "classical", "opg", "hc0",
    /// "hc1", "cluster". Case-insensitive.
    #[pyo3(get)]
    pub cov_type: String,

    /// Whether to automatically add an intercept column.
    /// When true, a column of all 1.0 is prepended to the design matrix.
    /// If the user's `x` already contains a constant column while this is true,
    /// the resulting perfect collinearity raises `ComputationError` (singular
    /// design matrix).
    #[pyo3(get)]
    pub include_intercept: bool,

    /// Confidence level for confidence intervals, in the range (0, 1).
    /// Defaults to 0.95 (a 95% confidence interval).
    #[pyo3(get)]
    pub confidence_level: f64,

    /// Column name to use as the cluster group key when `cov_type="cluster"`.
    /// Refers to a column in `data` rather than being passed as a separate array.
    /// Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub cluster: Option<String>,

    /// Optimization solver: one of "newton" (default), "bfgs", "lbfgs".
    /// Case-insensitive.
    #[pyo3(get)]
    pub solver: String,

    /// Maximum number of solver iterations, an integer from 1 to 10,000 (anything else
    /// raises `ValidationError`).
    #[pyo3(get)]
    pub max_iter: i64,

    /// Convergence tolerance on the norm of the gradient of the log-likelihood.
    /// The gradient is taken in the solver's internal, rescaled parameterization,
    /// not with respect to the reported coefficients (see "Solvers and
    /// convergence" in the definitions of Logit, MultinomialLogit, OrderedLogit
    /// or OrderedProbit).
    ///
    /// What the threshold applies to depends on `solver`:
    ///
    /// - `"newton"`: the total gradient norm must fall below `tol` (default
    ///   `1e-6`). It also reports convergence when the gradient has stopped
    ///   decreasing at floating-point precision and its norm is below
    ///   `1e4 * tol`.
    /// - `"bfgs"` and `"lbfgs"`: the total gradient norm divided by the number of
    ///   observations must fall below `tol` (default `1e-8`), matching
    ///   statsmodels, which passes the log-likelihood divided by `nobs` to
    ///   scipy's optimizers.
    ///
    /// A `tol` passed explicitly is interpreted as described for the chosen
    /// `solver`. The two defaults are not interchangeable: swapping them
    /// measurably degrades speed or precision.
    ///
    /// `"bfgs"` and `"lbfgs"` also report convergence when the line search can no
    /// longer make progress because the log-likelihood has reached
    /// floating-point precision (common with very large samples) and the
    /// gradient norm is below 100 times the threshold above. This window widens
    /// if you loosen `tol`.
    ///
    /// Meeting one of the criteria above is not enough on its own. `fit()` also
    /// estimates how far the stopping point is from the maximum, in classical
    /// standard errors (the Newton decrement). Above `0.01` the fit counts as
    /// not converged: it raises `ComputationError`
    /// (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`), or returns `converged=False` with
    /// `raise_on_non_convergence=False`. If this happens, pass a smaller `tol`;
    /// increasing `max_iter` does not help. A looser `tol` therefore cannot make
    /// a stop farther than that count as converged.
    ///
    /// Because `"bfgs"` and `"lbfgs"` stop at a convergence criterion, their
    /// estimate falls short of the exact maximum by roughly the Newton step at
    /// the stopping point. In the verification scenarios the
    /// coefficients and standard errors differ from those of `solver="newton"`
    /// by about `4e-6` in relative terms. A smaller `tol` often brings them
    /// closer, but a run also stops when the log-likelihood no longer changes
    /// within floating-point precision, and then a smaller `tol` changes
    /// nothing.
    ///
    /// The solver-dependent default is resolved once, when the options object is
    /// created. Changing `solver` afterwards does not change `tol`, so set both
    /// together if you change `solver`.
    #[pyo3(get)]
    pub tol: f64,

    /// If true (default), raise `ComputationError` when the fit does not
    /// converge: the solver does not meet its criterion within `max_iter`
    /// iterations, or it stops too far from the maximum (see `tol`). If false,
    /// return the result at the final iterate instead (with `converged=False`).
    #[pyo3(get)]
    pub raise_on_non_convergence: bool,

    /// Outcome code of the base category, whose coefficients are fixed at zero.
    /// `None` (default) uses the smallest code in `y`. A code that does not occur
    /// in `y` raises `ValidationError`. The fitted probabilities do not depend on
    /// this choice; the coefficients are measured relative to it.
    #[pyo3(get)]
    pub base_category: Option<i64>,
}

crate::shared::pickle::impl_pickle_state!(MultinomialLogitOptions {
    cov_type,
    include_intercept,
    confidence_level,
    cluster,
    solver,
    max_iter,
    tol,
    raise_on_non_convergence,
    base_category,
});

impl MultinomialLogitOptions {
    /// このオプションが指名するデータの列（`cluster`）。`LogitOptions::data_columns`と同じ。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.cluster.iter().cloned().collect()
    }
}

#[pymethods]
impl MultinomialLogitOptions {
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
        solver = "newton".to_string(),
        max_iter = 35,
        tol = None,
        raise_on_non_convergence = true,
        base_category = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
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
        #[pyo3(from_py_with = crate::shared::option_values::base_category_arg)]
        base_category: Option<i64>,
    ) -> Self {
        // `tol`の既定値はsolver依存（理由は`resolve_mle_tol_default`参照）。
        let tol = resolve_mle_tol_default(&solver, tol);
        Self {
            cov_type,
            include_intercept,
            confidence_level,
            cluster,
            solver,
            max_iter,
            tol,
            raise_on_non_convergence,
            base_category,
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
    fn set_solver(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.solver = extract_strict_text(value, "solver")?;
        Ok(())
    }

    #[setter]
    fn set_raise_on_non_convergence(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.raise_on_non_convergence = extract_strict_bool(value, "raise_on_non_convergence")?;
        Ok(())
    }

    #[setter]
    fn set_base_category(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.base_category = extract_strict_opt_int(value, "base_category")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "MultinomialLogitOptions(cov_type={}, include_intercept={}, confidence_level={}, cluster={}, solver={}, max_iter={}, tol={}, raise_on_non_convergence={}, base_category={})",
            self.cov_type.py_repr(),
            self.include_intercept.py_repr(),
            self.confidence_level.py_repr(),
            self.cluster.py_repr(),
            self.solver.py_repr(),
            self.max_iter.py_repr(),
            self.tol.py_repr(),
            self.raise_on_non_convergence.py_repr(),
            self.base_category.py_repr()
        )
    }
}

/// Estimation results for MultinomialLogit.
///
/// Structured data only (no `summary()`). The coefficient-level fields
/// (`params`, `std_errors`, etc.) are flat lists with one block per category
/// other than the base category (in the order of `categories`), each block in the
/// order of `param_names`.
///
/// `predict()` / `augment()` / `pred_table()` / `marginal_effects()` /
/// `marginal_effects_cov()` are separate methods, not fields.
// `LogitResult`と同じ設計（`skip_from_py_object`・フィールドごとの`#[pyo3(get)]`・`Clone`なし）。
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct MultinomialLogitResult {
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
    /// Covariance matrix of the coefficients under `cov_type`, one row per entry of
    /// `params` (same order on both axes).
    #[pyo3(get)]
    pub cov_params: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub test_stats: Vec<f64>,
    /// Distribution of `test_stats`: always `"normal"`.
    #[pyo3(get)]
    pub stat_dist: String,
    /// Degrees of freedom of the t distribution (always `None`, since `stat_dist` is
    /// `"normal"`).
    #[pyo3(get)]
    pub stat_df: Option<i64>,
    #[pyo3(get)]
    pub p_values: Vec<f64>,
    #[pyo3(get)]
    pub conf_lower: Vec<f64>,
    #[pyo3(get)]
    pub conf_upper: Vec<f64>,
    /// Names of the coefficients of one category (the same for every category):
    /// `"const"` when an intercept is included, then the columns of `x`.
    #[pyo3(get)]
    pub param_names: Vec<String>,
    /// The outcome codes, in increasing order, including the base category.
    #[pyo3(get)]
    pub categories: Vec<i64>,
    /// The outcome code of the base category.
    #[pyo3(get)]
    pub base_category: i64,
    #[pyo3(get)]
    pub dep_var_name: String,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub log_likelihood_null: f64,
    #[pyo3(get)]
    pub lr_statistic: f64,
    #[pyo3(get)]
    pub lr_p_value: f64,
    /// Degrees of freedom of the chi-squared likelihood-ratio test: `df_model`,
    /// or `None` when that is 0 (one column in `x` and `include_intercept=False`).
    #[pyo3(get)]
    pub lr_df: Option<usize>,
    #[pyo3(get)]
    pub pseudo_r_squared: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub bic: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub df_model: usize,
    #[pyo3(get)]
    pub df_resid: i64,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub n_iter: usize,
    /// Standard error type actually used (echoes `MultinomialLogitOptions.cov_type`,
    /// normalized to lowercase; e.g. `"classical"`, `"opg"`, `"hc1"`, `"cluster"`).
    #[pyo3(get)]
    pub cov_type: String,
    /// Optimization solver actually used (echoes `MultinomialLogitOptions.solver`,
    /// normalized to lowercase; one of `"newton"`, `"bfgs"`, `"lbfgs"`).
    #[pyo3(get)]
    pub solver: String,
    /// Not exposed to Python; only the post-estimation methods read it.
    fitted: MultinomialLogitFitted,
    /// The `polars.DataFrame` kept by `fit()`: a shallow copy of the one passed in.
    /// `augment(new_data=None)` appends
    /// the predicted columns to it, so every column is kept, including the ones the model
    /// does not read.
    source_data: Py<PyAny>,
}

// 入力データのうち`y`・`x`は状態に入れない（`source_data`の列から作り直せる）。入れるのは、`x`の列名・`y`の列名・
// 切片の有無・指定された基準カテゴリ・カテゴリのコード・パラメータ・分散共分散行列（元の尺度と標準化した座標）。`categories`は、`from_parts`が
// 「`source_data`の`y`が保存時のカテゴリのコードで書かれているか」を検査するために入れる。列が無い・不整合なら
// `PICKLE_FORMAT_MISMATCH`。
impl crate::shared::pickle::PickleFieldFromSource for MultinomialLogitFitted {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use crate::shared::pickle::{PickleField, to_tuple};
        let input = self.input();
        to_tuple(
            py,
            vec![
                x_column_names(input.param_names(), input.has_intercept())
                    .to_vec()
                    .to_py(py)?,
                input.dep_var_name().to_string().to_py(py)?,
                input.has_intercept().to_py(py)?,
                input.base_category().to_py(py)?,
                self.categories().to_vec().to_py(py)?,
                self.params().to_vec().to_py(py)?,
                self.cov_params().to_py(py)?,
                self.cov_standardized().to_py(py)?,
            ],
        )
    }

    fn from_py(obj: &Bound<'_, PyAny>, source: &Bound<'_, PyAny>) -> Option<Self> {
        use crate::nonlinear::common::rebuild_columns;
        use crate::shared::pickle::{PickleField, from_tuple};
        let items = from_tuple(obj, 8)?;
        let x_names: Vec<String> = PickleField::from_py(&items[0])?;
        let dep_var_name: String = PickleField::from_py(&items[1])?;
        let has_intercept: bool = PickleField::from_py(&items[2])?;
        let base_category: Option<i64> = PickleField::from_py(&items[3])?;
        let categories: Vec<i64> = PickleField::from_py(&items[4])?;
        let params: Vec<f64> = PickleField::from_py(&items[5])?;
        // 1つの方程式の係数の数が`x`の列数と合うかを、列を読む前に確かめる。
        let n_equations = categories.len().checked_sub(1).filter(|&m| m > 0)?;
        if !params.len().is_multiple_of(n_equations) {
            return None;
        }
        let k = params.len() / n_equations;
        let (y, x) = rebuild_columns(source, &dep_var_name, &x_names, has_intercept, k)?;
        let input = MultinomialLogitInput::from_columns(
            &y,
            &x,
            x_names,
            has_intercept,
            dep_var_name,
            base_category,
        )
        .ok()?;
        MultinomialLogitFitted::from_parts(
            input,
            categories,
            params,
            PickleField::from_py(&items[6])?,
            PickleField::from_py(&items[7])?,
        )
        .ok()
    }
}

crate::shared::pickle::impl_pickle_state!(MultinomialLogitResult {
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
    param_names,
    categories,
    base_category,
    dep_var_name,
    log_likelihood,
    log_likelihood_null,
    lr_statistic,
    lr_p_value,
    lr_df,
    pseudo_r_squared,
    aic,
    bic,
    n_obs,
    df_model,
    df_resid,
    converged,
    n_iter,
    cov_type,
    solver,
    source_data,
} rebuilt_from(source_data) {
    fitted
});

impl MultinomialLogitResult {
    /// `new_data`（`Some`のとき）または学習データの、カテゴリごとの確率の列（`categories`の順）。
    fn probability_columns(
        &self,
        new_data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<ProbabilityColumns> {
        let Some(new_data) = new_data else {
            return Ok((None, self.fitted.predict()));
        };
        let input = self.fitted.input();
        let (source, probabilities) = predict_out_of_sample(
            new_data,
            input.param_names(),
            input.has_intercept(),
            |x_columns| Ok(self.fitted.predict_new_data(x_columns)),
        )?;
        Ok((Some(source), probabilities))
    }

    /// `predict()`の列の名前（`augment()`の列名と同じ。`categories`の順）。
    fn probability_column_names(&self) -> impl Iterator<Item = String> + '_ {
        self.fitted
            .categories()
            .iter()
            .map(|code| format!("{AUGMENT_COLUMN_PREFIX}{code}"))
    }
}

#[pymethods]
impl MultinomialLogitResult {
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

    /// Predicted probability of every category for the training data used in
    /// `fit()`, or for `new_data` when given: one list per category (in the order
    /// of `categories`), each with one value per observation.
    ///
    /// # Errors
    /// - A required `x` column is missing from `new_data`, cannot be cast to a
    ///   numeric type, or contains missing/NaN/infinite values: `ValidationError`.
    #[pyo3(signature = (new_data=None))]
    fn predict(&self, new_data: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<pyo3_polars::PySeries>> {
        guard(|| {
            let (_, probabilities) = self.probability_columns(new_data)?;
            Ok(self
                .probability_column_names()
                .zip(probabilities)
                .map(|(name, values)| crate::shared::series::float_series_owned(&name, values))
                .collect())
        })
    }

    /// The source data (training data, or `new_data` when given) with one
    /// `"predicted_probability_<code>"` column per category appended, in the order
    /// of `categories`.
    ///
    /// # Errors
    /// - Same as `predict()`.
    /// - The source data already has a column with one of those names:
    ///   `ValidationError` (would otherwise silently overwrite it).
    #[pyo3(signature = (new_data=None))]
    fn augment(&self, py: Python<'_>, new_data: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        guard(|| {
            let (new_data_copy, probabilities) = self.probability_columns(new_data)?;
            let source = new_data_copy.as_ref().unwrap_or(&self.source_data).bind(py);
            let columns = self.probability_column_names().zip(probabilities).collect();
            append_predicted_columns(source, columns)
        })
    }

    /// J x J classification table `table[actual][predicted]`, rows and columns in
    /// the order of `categories`.
    ///
    /// The predicted category is the one with the highest predicted probability
    /// (ties go to the lower code). There is no `new_data` argument: the table
    /// describes the training data only.
    fn pred_table(&self) -> PyResult<Vec<Vec<f64>>> {
        guard(|| Ok(mat_to_rows(&self.fitted.pred_table())))
    }

    /// Marginal effects of each column of `x` on the probability of each category
    /// (the base category included), with delta-method standard errors. One row per
    /// (column of `x`, category).
    ///
    /// Independent of `fit()`'s `confidence_level` (re-evaluated here so callers can
    /// use a different confidence level without re-fitting).
    ///
    /// # Errors
    /// - `at` is not one of `"overall"`, `"mean"`, `"median"` (case-insensitive):
    ///   `ValidationError`
    /// - `confidence_level` is outside `(0, 1)`: `ValidationError`
    #[pyo3(signature = (at="overall".to_string(), confidence_level=0.95))]
    fn marginal_effects(
        &self,
        py: Python<'_>,
        at: String,
        confidence_level: f64,
    ) -> PyResult<CategoryMarginalEffectsResult> {
        guard(|| {
            let at = parse_marginal_effects_at(&at)?;
            // 推定量だけを使う純Rustの計算なので、GILを手放して走らせる。
            let effects = py
                .detach(|| self.fitted.marginal_effects(at, confidence_level))
                .map_err(mle_error_to_pyerr)?;
            Ok(CategoryMarginalEffectsResult::from_engine(&effects))
        })
    }

    /// Covariance matrix of the marginal effects (delta method, `J Sigma J'`) as
    /// `(param_names, categories, rows)`: one row and column per (column of `x`, category), in
    /// the order of `marginal_effects()`. The matrix is singular (the effects of a column sum
    /// to zero over the categories). It does not depend on `confidence_level`.
    ///
    /// # Errors
    /// - `at` is not one of `"overall"`, `"mean"`, `"median"` (case-insensitive):
    ///   `ValidationError`
    #[pyo3(signature = (at="overall".to_string()))]
    fn marginal_effects_cov(
        &self,
        py: Python<'_>,
        at: String,
    ) -> PyResult<CategoryMarginalEffectsCov> {
        guard(|| {
            let at = parse_marginal_effects_at(&at)?;
            let result = py
                .detach(|| self.fitted.marginal_effects(at, MARGINAL_EFFECTS_COV_LEVEL))
                .map_err(mle_error_to_pyerr)?;
            let effects = result.effects();
            Ok((
                effects.param_names().to_vec(),
                result.categories().to_vec(),
                mat_to_rows(effects.cov()),
            ))
        })
    }
}

/// Pythonから渡された `data` / `y` / `x` / `options` を検証し、
/// `engine::nonlinear::multinomial_logit::MultinomialLogitInput::from_columns`を呼び出すところまでを行う。
///
/// # Errors
/// - オプションの値・組合せ、ロール構造、列の抽出の問題は`extract_mle_columns`の順に`ValidationError`
/// - それ以外（次元不一致等）は`MleError`から`mle_error_to_pyerr`で変換。`y`の値（整数・カテゴリ数・欠番）と
///   `base_category`は、ここではなく`MultinomialLogitEstimator::fit`が検査する
pub(crate) fn build_multinomial_logit_input(
    df: &DataFrame,
    y: String,
    x: Vec<String>,
    options: &MultinomialLogitOptions,
) -> PyResult<BuiltMleInput<MultinomialLogitInput>> {
    let cols = extract_mle_columns(
        df,
        &y,
        &x,
        MleColumnSpec {
            cov_type: &options.cov_type,
            solver: &options.solver,
            cluster: options.cluster.as_deref(),
            include_intercept: options.include_intercept,
        },
        None,
    )?;

    let input = MultinomialLogitInput::from_columns(
        &cols.y,
        &cols.x,
        x,
        options.include_intercept,
        y,
        options.base_category,
    )
    .map_err(mle_error_to_pyerr)?;

    Ok(BuiltMleInput {
        input,
        cov_type: cols.cov_type,
        cov_type_name: cols.cov_name.to_string(),
        solver: cols.solver,
    })
}

/// `build_multinomial_logit_input`で構築した入力に対して`MultinomialLogitEstimator::fit`を呼び出し、
/// `MultinomialLogitResult`として返す。GILは`logit::fit`と同じく手放して走らせる。
///
/// # Errors
/// `build_multinomial_logit_input`のエラーと、`MultinomialLogitEstimator::fit`が返す`MleError`
/// （`mle_error_to_pyerr`で変換。一覧はそのdocコメント）。
pub(crate) fn fit(
    py: Python<'_>,
    data: SelectedData,
    y: String,
    x: Vec<String>,
    options: &MultinomialLogitOptions,
) -> PyResult<MultinomialLogitResult> {
    let SelectedData { source, frame } = data;
    py.detach(|| fit_frame(&frame, source, y, x, options))
}

/// [`fit`]の純Rust部分（GILを手放した状態で走る）。`source`は結果に載せるだけ。
fn fit_frame(
    df: &DataFrame,
    source: Py<PyAny>,
    y: String,
    x: Vec<String>,
    options: &MultinomialLogitOptions,
) -> PyResult<MultinomialLogitResult> {
    let BuiltMleInput {
        input,
        cov_type,
        cov_type_name,
        solver,
    } = build_multinomial_logit_input(df, y, x, options)?;

    let estimator = MultinomialLogitEstimator::fit(
        input,
        MleFitOptions {
            solver,
            max_iter: options.max_iter,
            tol: options.tol,
            raise_on_non_convergence: options.raise_on_non_convergence,
            cov_type,
            confidence_level: options.confidence_level,
        },
    )
    .map_err(mle_error_to_pyerr)?;

    Ok(MultinomialLogitResult {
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
        param_names: estimator.input().param_names().to_vec(),
        categories: estimator.categories().to_vec(),
        base_category: estimator.base_category(),
        dep_var_name: estimator.input().dep_var_name().to_string(),
        log_likelihood: estimator.log_likelihood(),
        log_likelihood_null: estimator.log_likelihood_null(),
        lr_statistic: estimator.lr_statistic(),
        lr_p_value: estimator.lr_p_value(),
        lr_df: estimator.lr_df(),
        pseudo_r_squared: estimator.pseudo_r_squared(),
        aic: estimator.aic(),
        bic: estimator.bic(),
        n_obs: estimator.n_obs(),
        df_model: estimator.df_model(),
        df_resid: estimator.df_resid(),
        converged: estimator.converged(),
        n_iter: estimator.n_iter(),
        cov_type: cov_type_name,
        solver: solver_name(solver).to_string(),
        fitted: estimator.into_fitted(),
        source_data: source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::nonlinear::common::{CovType as EngineCovType, SolverType as EngineSolverType};
    use polars::df;

    fn default_options() -> MultinomialLogitOptions {
        MultinomialLogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "newton".to_string(),
            35,
            None,
            true,
            None,
        )
    }

    fn well_formed_df() -> DataFrame {
        df!(
            "y" => [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "x1" => [10.0, 20.0, 30.0, 40.0, 50.0, 65.0],
            "x2" => [-5.0, 2.0, 8.0, -1.0, 3.0, 0.5],
        )
        .unwrap()
    }

    /// `tol=None`のとき、`solver`に応じた既定値（Logitと同じ）が解決されるはず。
    #[test]
    fn new_resolves_tol_default_based_on_solver() {
        assert_eq!(default_options().tol, 1e-6);
        let bfgs = MultinomialLogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "BFGS".to_string(),
            35,
            None,
            true,
            None,
        );
        assert_eq!(bfgs.tol, 1e-8);
    }

    /// 切片の指定と基準カテゴリはそのままengineの入力に渡る。
    #[test]
    fn build_input_passes_the_intercept_and_base_category_to_the_engine() {
        let mut options = default_options();
        options.base_category = Some(3);
        let Ok(BuiltMleInput {
            input,
            cov_type,
            cov_type_name,
            solver,
        }) = build_multinomial_logit_input(
            &well_formed_df(),
            "y".to_string(),
            vec!["x1".to_string(), "x2".to_string()],
            &options,
        )
        else {
            panic!("expected Ok");
        };

        assert_eq!(input.nobs(), 6);
        assert_eq!(input.param_names(), ["const", "x1", "x2"]);
        assert_eq!(input.base_category(), Some(3));
        assert_eq!(input.dep_var_name(), "y");
        assert!(matches!(cov_type, EngineCovType::Classical));
        assert_eq!(cov_type_name, "classical");
        assert!(matches!(solver, EngineSolverType::Newton));
    }

    /// `y`の値（整数・カテゴリ数・欠番）と`base_category`は、engineの`fit`が決まった順に調べる。
    /// 受け口では弾かないので、`build_multinomial_logit_input`はこれらを通すはず。
    #[test]
    fn build_input_leaves_outcome_and_base_category_checks_to_the_engine() {
        let df = df!(
            "y_fraction" => [1.0, 2.5, 3.0, 1.0],
            "y_two" => [0.0, 1.0, 0.0, 1.0],
            "y_gap" => [1.0, 2.0, 4.0, 1.0],
            "x1" => [0.5, -1.0, 2.0, 0.0],
        )
        .unwrap();
        let mut options = default_options();
        options.base_category = Some(9);
        for y in ["y_fraction", "y_two", "y_gap"] {
            let result =
                build_multinomial_logit_input(&df, y.to_string(), vec!["x1".to_string()], &options);
            assert!(result.is_ok(), "{y} should reach the engine");
        }
    }

    #[test]
    fn build_input_returns_error_for_unknown_cov_type() {
        let mut options = default_options();
        options.cov_type = "bogus".to_string();

        let result = build_multinomial_logit_input(
            &well_formed_df(),
            "y".to_string(),
            vec!["x2".to_string()],
            &options,
        );
        assert!(result.is_err());
    }
}
