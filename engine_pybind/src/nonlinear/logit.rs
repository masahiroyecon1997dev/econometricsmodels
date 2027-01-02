//! Logitの推定オプション・結果、およびPython（polars DataFrame + 列名 + オプション）から
//! `engine::nonlinear::logit`（Newton/BFGS/L-BFGSソルバー・標準誤差・適合度統計量）を
//! 呼び出し、結果をPython側に返すところまでの一連の処理。
//!
//! 【責務分離】`.claude/rules/engine-pybind-boundary.md`「Python境界でのデータ受け渡し」参照。
//! polars DataFrameから列ごとの`Vec<f64>`/`Vec<String>`への抽出はここ（`column_extraction`
//! 経由）の責務。`faer::Mat`の組み立て（切片列の自動追加を含む）は`engine::nonlinear::
//! logit::LogitInput`に委ねる。
//!
//! 【言語方針】`.claude/rules/rust-style.md`「言語方針」参照。
//! 公開API（`LogitOptions`/`LogitResult`）のdocコメントと、`ValidationError`のメッセージ
//! 文字列は英語。それ以外（このファイルの説明・非公開関数のdocコメント等）は日本語のまま。
//!
//! `build_logit_input`が`polars::DataFrame`（プレーンなpolars型）を受け取る設計にしているのは、
//! `column_extraction::extract_f64_column`等が既に同じシグネチャ（`&DataFrame`）を使っているため、
//! およびPythonインタプリタ（GIL）を起動せずに`cargo test`で直接ユニットテストできるようにするため。
//! `fit`（本ファイルの`pub(crate)`関数、`#[pyfunction] fit_logit`本体は`lib.rs`側にあり
//! これに委譲する）は、推定に使う列だけを取り込んだ`SelectedData`を受け取り、その`frame`から
//! `build_logit_input`を呼ぶ（`linear/ols/estimator.rs`の`fit`関数と同じパターン）。

use crate::shared::errors::guard;
use engine::nonlinear::common::MleFitOptions;
use engine::nonlinear::logit::{LogitEstimator, LogitFitted, LogitInput};
use engine::shared::cov_rank::CovRankBound;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::common::{
    BuiltMleInput, MARGINAL_EFFECTS_COV_LEVEL, MarginalEffectsResult, MleColumnSpec,
    extract_mle_columns, mle_error_to_pyerr, parse_marginal_effects_at, predict_out_of_sample,
    resolve_mle_tol_default, solver_name,
};
use crate::shared::augment::append_predicted_column;
use crate::shared::column_extraction::{SelectedData, x_column_names};
use crate::shared::mat_conversion::mat_to_rows;
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_int, extract_strict_opt_column,
    extract_strict_text,
};

/// Estimation options for Logit.
///
/// All arguments are keyword-only.
///
/// Options by purpose:
///
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`.
/// - Optimizer: `solver`, `max_iter`, `tol`, `raise_on_non_convergence`.
/// - Confidence intervals: `confidence_level`.
/// - Model: `include_intercept`.
// 各フィールドの意味・既定値の根拠は`docs/spec/nonlinear-common.md`。
// `start_params`（初期値の指定）は、engine（`LogitEstimator::fit`）が未対応のため
// 意図的に持たない（`docs/spec/logit-spec.md`「未実装・未対応」）。対応後に追加する。
// `fit_logit`がPython側から`LogitOptions`インスタンスを引数として受け取るため、
// `FromPyObject`実装を明示的に維持する（`OLSOptions`と同じ理由、pyo3 0.28以降、Cloneを
// 実装する#[pyclass]のFromPyObject自動導出はopt-inに変更されたため）。
// module: PyO3の#[pyclass]はデフォルトで__module__="builtins"になり、
// mkdocstrings（griffe）がPythonでの再エクスポートのalias解決に失敗する原因になる。
// 実際のインポート元(`econometricsmodels._lib`)を明示する。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct LogitOptions {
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
    /// by about `2e-7` in relative terms (about `2e-6` near separation). A
    /// smaller `tol` often brings them closer, but a run also stops when the
    /// log-likelihood no longer changes within floating-point precision, and
    /// then a smaller `tol` changes nothing.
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
}

crate::shared::pickle::impl_pickle_state!(LogitOptions {
    cov_type,
    include_intercept,
    confidence_level,
    cluster,
    solver,
    max_iter,
    tol,
    raise_on_non_convergence,
});

impl LogitOptions {
    /// このオプションが指名するデータの列（`cluster`）。使われるかどうか（`cov_type`等）には
    /// よらず、指名されたものを全て返す。`fit()`はこれらと`y`・`x`等だけをデータから取り込む。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.cluster.iter().cloned().collect()
    }
}

#[pymethods]
impl LogitOptions {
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

    fn __repr__(&self) -> String {
        format!(
            "LogitOptions(cov_type={}, include_intercept={}, confidence_level={}, \
             cluster={}, solver={}, max_iter={}, tol={}, raise_on_non_convergence={})",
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

/// Estimation results for Logit.
///
/// Structured data only (no `summary()`). All array-valued fields (`params`,
/// `std_errors`, etc.) share the same order as `param_names`.
///
/// `predict()` / `pred_table()` / `marginal_effects()` are separate methods, not fields.
// `LogitResult`はRust側で組み立ててPythonに返すだけの型で、Python側からの生成・引数として
// 受け取ることは想定していないため`skip_from_py_object`（`LogitOptions`の`from_py_object`とは
// 対照的。`OLSResult`と同じ理由）。
//
// `get_all`ではなく、フィールドごとに個別`#[pyo3(get)]`を付ける方式にしている
// （`OLSResult`と同じ設計。`predict`/`pred_table`/`marginal_effects`の呼び出しに必要な
// `fitted`フィールドを`#[pyo3(get)]`を付けずに済ませられるようにするため）。
//
// `Clone`を派生しない: `fitted`（`engine::nonlinear::logit::LogitFitted`）が
// `Clone`を実装していないため（`.claude/rules/rust-style.md`「推定量構造体の設計」の
// 通りprivateフィールドのみで、Cloneを要求する既存の呼び出し元も無い）。`OLSResult`との
// 差異はこの点のみ。
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct LogitResult {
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
    /// Degrees of freedom of the chi-squared likelihood-ratio test (`None` when there are no
    /// slope coefficients).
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
    /// Standard error type actually used (echoes `LogitOptions.cov_type`, normalized
    /// to lowercase; e.g. `"classical"`, `"opg"`, `"hc1"`, `"cluster"`).
    #[pyo3(get)]
    pub cov_type: String,
    /// Optimization solver actually used (echoes `LogitOptions.solver`, normalized
    /// to lowercase; one of `"newton"`, `"bfgs"`, `"lbfgs"`).
    #[pyo3(get)]
    pub solver: String,
    /// Not exposed to Python; only `predict`/`pred_table`/`marginal_effects` read it
    /// (`OLSResult`の`fitted_values`/`has_intercept`と同じ位置づけ、コメント参照)。
    fitted: LogitFitted,
    /// The `polars.DataFrame` kept by `fit()`: a shallow copy of the one passed in.
    /// `augment(new_data=None)` appends
    /// the predicted column to it, so every column is kept, including the ones the model
    /// does not read.
    source_data: Py<PyAny>,
}

// 入力データのうち`y`・`x`は状態に入れない（`source_data`の列から作り直せる）。入れるのは、`x`の列名・`y`の列名・
// 切片の有無・係数・分散共分散行列（元の尺度と標準化した座標）。復元は`from_columns`/`from_parts`を通して次元の整合を検査する
// （列が無い・不整合なら`PICKLE_FORMAT_MISMATCH`）。
impl crate::shared::pickle::PickleFieldFromSource for LogitFitted {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use crate::shared::pickle::{PickleField, to_tuple};
        let input = self.input();
        let x_names = x_column_names(input.param_names(), input.has_intercept()).to_vec();
        to_tuple(
            py,
            vec![
                x_names.to_py(py)?,
                input.dep_var_name().to_string().to_py(py)?,
                input.has_intercept().to_py(py)?,
                self.params().to_vec().to_py(py)?,
                self.cov_params().to_py(py)?,
                self.cov_standardized().to_py(py)?,
            ],
        )
    }

    fn from_py(obj: &Bound<'_, PyAny>, source: &Bound<'_, PyAny>) -> Option<Self> {
        use crate::nonlinear::common::rebuild_columns;
        use crate::shared::pickle::{PickleField, from_tuple};
        let items = from_tuple(obj, 6)?;
        let x_names: Vec<String> = PickleField::from_py(&items[0])?;
        let dep_var_name: String = PickleField::from_py(&items[1])?;
        let has_intercept: bool = PickleField::from_py(&items[2])?;
        let params: Vec<f64> = PickleField::from_py(&items[3])?;
        let (y, x) = rebuild_columns(source, &dep_var_name, &x_names, has_intercept, params.len())?;
        let input = LogitInput::from_columns(&y, &x, x_names, has_intercept, dep_var_name).ok()?;
        LogitFitted::from_parts(
            input,
            params,
            PickleField::from_py(&items[4])?,
            PickleField::from_py(&items[5])?,
        )
        .ok()
    }
}

crate::shared::pickle::impl_pickle_state!(LogitResult {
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

#[pymethods]
impl LogitResult {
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

    /// Predicted probabilities for the training data used in `fit()`, or for
    /// `new_data` when given.
    ///
    /// # Errors
    /// - A required `x` column is missing from `new_data`, cannot be cast to a
    ///   numeric type, or contains missing/NaN/infinite values: `ValidationError`
    ///   (the same checks as `fit()`, except that the magnitude of the values is not limited).
    #[pyo3(signature = (new_data=None))]
    fn predict(&self, new_data: Option<&Bound<'_, PyAny>>) -> PyResult<pyo3_polars::PySeries> {
        guard(|| {
            let Some(new_data) = new_data else {
                return Ok(crate::shared::series::float_series_owned(
                    "predicted_probability",
                    self.fitted.predict(),
                ));
            };

            let (_, predicted) = predict_out_of_sample(
                new_data,
                self.fitted.input().param_names(),
                self.fitted.input().has_intercept(),
                |x_columns| Ok(self.fitted.predict_new_data(x_columns)),
            )?;
            Ok(crate::shared::series::float_series_owned(
                "predicted_probability",
                predicted,
            ))
        })
    }

    /// The source data (training data, or `new_data` when given) with the predicted
    /// probabilities appended as a new `"predicted_probability"` column.
    ///
    /// Same `new_data`/`include_intercept` semantics as `predict()`, but returns a
    /// polars DataFrame (original columns plus `"predicted_probability"`, row order preserved)
    /// instead of a bare list of floats (same design as `OLSResult::augment()`).
    ///
    /// # Errors
    /// - Same as `predict()`: a required `x` column missing from `new_data`,
    ///   non-numeric, or containing missing/NaN/infinite values: `ValidationError`.
    /// - The source data already has a column named `"predicted_probability"`:
    ///   `ValidationError` (would otherwise silently overwrite it).
    #[pyo3(signature = (new_data=None))]
    fn augment(&self, py: Python<'_>, new_data: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        guard(|| {
            let (source, probability) = match new_data {
                Some(new_data) => predict_out_of_sample(
                    new_data,
                    self.fitted.input().param_names(),
                    self.fitted.input().has_intercept(),
                    |x_columns| Ok(self.fitted.predict_new_data(x_columns)),
                )?,
                None => (self.source_data.clone_ref(py), self.fitted.predict()),
            };

            append_predicted_column(source.bind(py), "predicted_probability", probability)
        })
    }

    /// 2x2 classification table as `[[row0], [row1]]`, where row/column index 0 is the
    /// negative class and 1 is the positive class: `table[actual][predicted]`.
    ///
    /// Counts the training observations by actual class (`y` is 0 or 1) and predicted
    /// class; the predicted class is 1 when the predicted probability exceeds
    /// `threshold`. This matches statsmodels' `BinaryResults.pred_table(threshold)`.
    /// There is no `new_data` argument: the table describes the training data only.
    #[pyo3(signature = (threshold=0.5))]
    fn pred_table(&self, threshold: f64) -> PyResult<Vec<Vec<f64>>> {
        guard(|| Ok(mat_to_rows(&self.fitted.pred_table(threshold))))
    }

    /// Marginal effects (`dy/dx`) with delta-method standard errors.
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
    ) -> PyResult<MarginalEffectsResult> {
        guard(|| {
            let at = parse_marginal_effects_at(&at)?;
            // 推定量だけを使う純Rustの計算なので、GILを手放して走らせる。
            let effects = py
                .detach(|| self.fitted.marginal_effects(at, confidence_level))
                .map_err(mle_error_to_pyerr)?;

            Ok(MarginalEffectsResult::from_engine(&effects))
        })
    }

    /// Covariance matrix of the marginal effects (delta method, `J Sigma J'`), as
    /// `(param_names, rows)`. The names are those of `marginal_effects()` (no intercept) and
    /// the matrix is `m x m` in that order. It does not depend on `confidence_level`, so
    /// `marginal_effects` is evaluated at a fixed level and only the matrix is kept.
    ///
    /// # Errors
    /// - `at` is not one of `"overall"`, `"mean"`, `"median"` (case-insensitive):
    ///   `ValidationError`
    #[pyo3(signature = (at="overall".to_string()))]
    fn marginal_effects_cov(
        &self,
        py: Python<'_>,
        at: String,
    ) -> PyResult<(Vec<String>, Vec<Vec<f64>>)> {
        guard(|| {
            let at = parse_marginal_effects_at(&at)?;
            let effects = py
                .detach(|| self.fitted.marginal_effects(at, MARGINAL_EFFECTS_COV_LEVEL))
                .map_err(mle_error_to_pyerr)?;
            Ok((effects.param_names().to_vec(), mat_to_rows(effects.cov())))
        })
    }
}

/// Pythonから渡された `data` / `y` / `x` / `options` を検証し、
/// `engine::nonlinear::logit::LogitInput::from_columns`を呼び出すところまでを行う。
/// `LogitEstimator::fit`の呼び出し・`LogitResult`の構築は`fit`（本ファイル）が行う。
///
/// # Errors
/// - 列の抽出時に発覚する問題（列が存在しない、数値/文字列型にキャストできない、
///   欠損値・NaN・無限大を含む等）は`column_extraction`の責務で`ValidationError`
/// - `y`・`x`の重複、`include_intercept=true`のときの`"const"`列との衝突は
///   ここ（受け口）の責務で`ValidationError`（OLSの`fit()`と同じ役割分担）
/// - `cov_type`/`solver`の文字列が不正な場合は`ValidationError`
/// - それ以外（次元不一致等）は`engine::nonlinear::common::MleError`から
///   `mle_error_to_pyerr`で変換
pub(crate) fn build_logit_input(
    df: &DataFrame,
    y: String,
    x: Vec<String>,
    options: &LogitOptions,
) -> PyResult<BuiltMleInput<LogitInput>> {
    // 検査と列の抽出は3手法共通の`extract_mle_columns`が担う。報告順は
    // `docs/guide/validation.md`「Order in which errors are reported」: オプションの値
    // （`cov_type` → `solver`）→ オプションの組合せ → ロール構造 → `y`/`x`の列 →
    // オプション列 → エンジン（この関数の`from_columns`）。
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

    let input = LogitInput::from_columns(&cols.y, &cols.x, x, options.include_intercept, y)
        .map_err(mle_error_to_pyerr)?;

    Ok(BuiltMleInput {
        input,
        cov_type: cols.cov_type,
        cov_type_name: cols.cov_name.to_string(),
        solver: cols.solver,
    })
}

/// Pythonから渡された `data` / `y` / `x` / `options` を検証し、
/// `build_logit_input`で構築した`LogitInput`に対して`engine::nonlinear::logit::
/// LogitEstimator::fit`を呼び出してLogitを推定し、`LogitResult`として返す。
///
/// # Errors
/// - `build_logit_input`が返すエラー（列抽出・y/xの重複・`"const"`列衝突・
///   `cov_type`/`solver`文字列の検証等）は`ValidationError`
/// - `LogitEstimator::fit`が返す`MleError`（`confidence_level`範囲外・`max_iter`が
///   0以下・観測数不足・未収束・特異Hessian・特異OPG行列・クラスターキー未指定・
///   クラスター数不足等）は`mle_error_to_pyerr`で変換（詳細は
///   `engine::nonlinear::logit::LogitEstimator::fit`のdocコメント参照）
pub(crate) fn fit(
    py: Python<'_>,
    data: SelectedData,
    y: String,
    x: Vec<String>,
    options: &LogitOptions,
) -> PyResult<LogitResult> {
    let SelectedData { source, frame } = data;
    // 取り込み済みの`frame`以降はPythonオブジェクトに触れないので、GILを手放して走らせる
    // （他のPythonスレッドを止めず、複数のfitをスレッドで並行できる）。結果の組み立てまで
    // 手放した側で行うため、`source`（`Py<PyAny>`は`Send`）もクロージャに渡す。
    py.detach(|| fit_frame(&frame, source, y, x, options))
}

/// [`fit`]の純Rust部分（GILを手放した状態で走る）。`PyErr`は遅延生成でGILを要求しない
/// ので、ここで`?`により返してよい。`source`は結果に載せるだけで、GILが要る操作はしない。
fn fit_frame(
    df: &DataFrame,
    source: Py<PyAny>,
    y: String,
    x: Vec<String>,
    options: &LogitOptions,
) -> PyResult<LogitResult> {
    let BuiltMleInput {
        input,
        cov_type,
        cov_type_name,
        solver,
    } = build_logit_input(df, y, x, options)?;

    let estimator = LogitEstimator::fit(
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

    Ok(LogitResult {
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

    /// `build_logit_input`のテスト全体で使う既定の`LogitOptions`（`cov_type="classical"`・
    /// `include_intercept=true`・`solver="newton"`）。フィールドごとに上書きして使う。
    fn default_options() -> LogitOptions {
        LogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "newton".to_string(),
            35,
            Some(1e-6),
            true,
        )
    }

    fn well_formed_df() -> DataFrame {
        df!(
            "y" => [0.0, 1.0, 0.0, 1.0],
            "x1" => [10.0, 20.0, 30.0, 40.0],
            "x2" => [-5.0, 2.0, 8.0, -1.0],
        )
        .unwrap()
    }

    /// `tol=None`のとき、`solver`に応じた既定値（`newton`は絶対閾値`1e-6`、
    /// `bfgs`/`lbfgs`は観測数正規化基準`1e-8`）が解決されるはず。
    #[test]
    fn new_resolves_tol_default_based_on_method_when_tol_is_none() {
        let newton = LogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "newton".to_string(),
            35,
            None,
            true,
        );
        assert_eq!(newton.tol, 1e-6);

        let bfgs = LogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "bfgs".to_string(),
            35,
            None,
            true,
        );
        assert_eq!(bfgs.tol, 1e-8);

        let lbfgs = LogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "lbfgs".to_string(),
            35,
            None,
            true,
        );
        assert_eq!(lbfgs.tol, 1e-8);
    }

    /// `solver`の大文字小文字判定は`fit()`側の`parse_solver_type`と同じく区別しないはず。
    #[test]
    fn new_resolves_newton_tol_default_case_insensitively() {
        let opts = LogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "NEWTON".to_string(),
            35,
            None,
            true,
        );
        assert_eq!(opts.tol, 1e-6);
    }

    /// `tol`を明示的に渡した場合は`solver`に関わらずその値がそのまま使われるはず
    /// （既定値解決ロジックを経由しない）。
    #[test]
    fn new_keeps_explicit_tol_regardless_of_method() {
        let opts = LogitOptions::new(
            "classical".to_string(),
            true,
            0.95,
            None,
            "newton".to_string(),
            35,
            Some(1e-3),
            true,
        );
        assert_eq!(opts.tol, 1e-3);
    }

    #[test]
    fn build_logit_input_succeeds_for_well_formed_data() {
        let df = well_formed_df();
        let options = default_options();

        let Ok(BuiltMleInput {
            input,
            cov_type,
            cov_type_name,
            solver,
        }) = build_logit_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string(), "x2".to_string()],
            &options,
        )
        else {
            panic!("expected Ok");
        };

        assert_eq!(input.nobs(), 4);
        assert_eq!(input.k(), 3); // const + x1 + x2
        assert_eq!(
            input.param_names(),
            ["const".to_string(), "x1".to_string(), "x2".to_string()]
        );
        assert_eq!(input.dep_var_name(), "y");
        assert!(matches!(cov_type, EngineCovType::Classical));
        assert_eq!(cov_type_name, "classical");
        assert!(matches!(solver, EngineSolverType::Newton));
    }

    #[test]
    fn build_logit_input_without_intercept_omits_const_column() {
        let df = well_formed_df();
        let mut options = default_options();
        options.include_intercept = false;

        let Ok(BuiltMleInput { input, .. }) =
            build_logit_input(&df, "y".to_string(), vec!["x1".to_string()], &options)
        else {
            panic!("expected Ok");
        };

        assert_eq!(input.k(), 1);
        assert_eq!(input.param_names(), ["x1".to_string()]);
    }

    #[test]
    fn build_logit_input_returns_validation_error_for_unknown_cov_type() {
        let df = well_formed_df();
        let mut options = default_options();
        options.cov_type = "bogus".to_string();

        let result = build_logit_input(&df, "y".to_string(), vec!["x1".to_string()], &options);
        assert!(result.is_err());
    }
}
