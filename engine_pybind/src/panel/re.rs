//! REの推定オプション・結果、およびPython（polars DataFrame + 列名 + オプション）から
//! `engine::panel::re`（Swamy-Arora分散成分推定・準偏差変換・`cov_type`対応・ハウスマン検定）
//! を呼び出すところまでの一連の処理（データ抽出・pyclass定義、`ReEstimator::fit`への配線）。
//!
//! 【責務分離】`.claude/rules/engine-pybind-boundary.md`「Python境界でのデータ受け渡し」参照。
//! polars DataFrameから列ごとの`Vec<f64>`/`Vec<String>`への抽出はここ（`column_extraction`
//! 経由）の責務。`faer::Mat`の組み立ては`engine`側に委ねる。
//!
//! 【言語方針】`.claude/rules/rust-style.md`「言語方針」参照。
//! 公開API（`REOptions`/`REResult`）のdocコメントと、`ValidationError`のメッセージ文字列は
//! 英語。それ以外（このファイルの説明・非公開関数のdocコメント等）は日本語のまま。
//!
//! RE自身に`fixed_effects`のような固定効果の公開は無い（ハウスマン検定は`fit()`内で自動
//! 計算し`REResult`のフィールドに直接含める、`panel-common.md`2.4節）。
//!
//! ## `effects`と`REOptions.dk_time`は別物（`FEOptions`と同じ規約）
//!
//! ランダム効果の次元は必須引数`effects`（`list[str]`、1〜2要素）で指定する。1要素が1-way、
//! 2要素が2-way（`effects[0]`が個体、`effects[1]`が時点。不均衡パネルも扱う）。2-wayは順序に
//! 意味がある（`sigma2_u`・`theta_entity`が個体、`sigma2_lambda`・`theta_time`が時点）。
//! 3要素以上は標準的な推定量ではないため`EFFECTS_TOO_MANY`の`ValidationError`にする。
//! `dk_time`はDriscoll-Kraay型パネルHAC（`cov_type="dk"`）専用の時点列で、`effects`とは独立に
//! 指定できる（`FEOptions.dk_time`と同じ名前・同じ意味）。**`cov_type="dk"`では`dk_time`が
//! 必須**で、`effects`の列にフォールバックしない（意図と違う列が選ばれても気づけない状況を
//! 避けるため）。`dk_time`は`ReCovType::Dk { time }`に渡り、RE自身の準偏差変換には影響しない。`cov_type`が
//! `"dk"`以外で`dk_time`を指定すると黙って無視されるため`ValidationError`にする
//! （`parse_panel_cov_kind`）。
//!
//! ハウスマン検定とパネル固有R²は1-way・2-wayとも計算される（`re-spec.md`3.6・3.7節）。
//!
//! ## `cov_type`の非対応値
//!
//! REも`hc0`を**サポートしない**（`ReCovType` enumから除外済み、FEと同じ理由・同じ
//! `hc0`専用エラーメッセージ）。
//!
//! ## `x`の空リストは`null_model=True`のときだけ
//!
//! `x=[]`は切片だけのモデル（分散成分と級内相関を推定するnullモデル）になる。組み立てた`x`が
//! 意図せず空になったときに黙って推定しないよう、`REOptions.null_model`を指定したときだけ受け付け、
//! 指定が無ければ`NULL_MODEL_REQUIRED`（指定の方法を案内するRE専用の`code`）。`null_model=True`で`x`が空でなければ指定が使われない
//! ので`OPTION_UNUSED`。

use crate::shared::hac_kernel::kernel_name;
use engine::shared::cov_rank::CovRankBound;
use std::collections::{BTreeMap, HashMap};

use crate::shared::errors::{guard, internal_error};
use engine::panel::fe::FeAbsorption;
use engine::panel::re::{ReCovType, ReEffects, ReEstimator, ReInput, VarianceMethod};
use engine::shared::kernel::HacKernel;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::common::{
    PanelCovKind, PanelModel, THETA_COLUMN, check_panel_cov_options, extract_effects,
    extract_time_keys, group_counts, groups_dict, level_frame, panel_error_to_pyerr,
    parse_dk_kernel, parse_panel_cov_kind, require_dk_time, validate_panel_roles,
};
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    SelectedData, extract_f64_column, extract_f64_columns, extract_optional_cluster_groups,
};
use crate::shared::mat_conversion::{mat_to_rows, mat_to_vec};
use crate::shared::option_repr::PyRepr;
use crate::shared::option_values::{
    extract_strict_bool, extract_strict_float, extract_strict_int, extract_strict_opt_column,
    extract_strict_opt_float, extract_strict_opt_text, extract_strict_text, parse_choice,
};
use crate::shared::validation::reject_unused_option;

/// Estimation options for RE (random effects panel regression).
///
/// All arguments are keyword-only.
///
/// Options by purpose:
///
/// - Standard errors: `cov_type`; with `"cluster"` also `cluster`; with
///   `"dk"` also `dk_time` (required), `dk_bandwidth` and `dk_kernel`.
/// - Variance components: `variance_method`.
/// - Two-way effects on an unbalanced panel: `tol` and `max_iter`.
/// - Model without regressors: `null_model`.
/// - Confidence intervals: `confidence_level`.
// 各フィールドの意味・既定値の根拠は`docs/spec/panel-common.md`・`docs/spec/re-spec.md`。
// module/from_py_objectの理由は`OLSOptions`と同じ（`engine_pybind/src/linear/ols/options.rs`参照）。
#[pyclass(from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct REOptions {
    /// Standard error type: one of "classical" (default), "hc1", "hc2", "hc3", "cluster",
    /// "dk". Case-insensitive. Unlike OLS/WLS/IV, "hc0" is **not** supported. The default
    /// assumes uncorrelated, homoskedastic errors. Panel errors are usually correlated
    /// within a group over time, and classical standard errors are then typically too
    /// small: consider `cov_type="cluster"` with `cluster` set to the column that
    /// identifies the groups.
    #[pyo3(get)]
    pub cov_type: String,

    /// Confidence level for confidence intervals, in the range (0, 1).
    /// Defaults to 0.95 (a 95% confidence interval).
    #[pyo3(get)]
    pub confidence_level: f64,

    /// Column name to use as the cluster group key. Required when `cov_type="cluster"`:
    /// leaving it unset raises `ValidationError`, and the columns of `effects` are not used
    /// instead (to cluster by the entity, pass its column, which may be the first column of
    /// `effects`). Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub cluster: Option<String>,

    /// Column name that defines the time periods of the Driscoll-Kraay HAC when
    /// `cov_type="dk"` (required there, as in `FEOptions.dk_time`). Specifying it with any other
    /// `cov_type` raises `ValidationError`. It may not be the same column as `y` or the
    /// first column of `effects` (`ValidationError`), but may be one of the regressors or
    /// the second column of `effects`. It is independent of `effects`: the columns of
    /// `effects` are never used as the Driscoll-Kraay periods. The periods are ordered by the values of the
    /// column: numerically for integers and floats, chronologically for `Date` and
    /// `Datetime`, in the order of the categories for `Enum`, and alphabetically for
    /// strings and `Categorical`.
    #[pyo3(get)]
    pub dk_time: Option<String>,

    /// Bandwidth for Driscoll-Kraay HAC when `cov_type="dk"`, from 0 to `t - 1` (`t` = number
    /// of unique time periods). It may be given as an `int` or a `float` and is stored as a
    /// `float`. "bartlett" and "parzen" take a whole number only (2 and 2.0 are accepted, 2.5
    /// raises `ValidationError`); "qs" takes any value in the range. When `None`, computed
    /// automatically via `floor(4*(t/100)^(2/9))`,
    /// whatever `dk_kernel` is. For `dk_kernel="qs"` it scales the weights instead of cutting
    /// off the lags, and 0 uses lag 0 only. A "qs" bandwidth must be below `1.2 * t / q`, where `q`
    /// is the number of slope coefficients of the auxiliary regression of the Hausman test (up
    /// to twice the number of regressors; without a Hausman test, those of the model), or
    /// `fit()` raises `ValidationError`; this can reject the default when `t` is small.
    /// Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub dk_bandwidth: Option<f64>,

    /// Kernel that weights the lags of the Driscoll-Kraay HAC when `cov_type="dk"`: one of
    /// "bartlett", "parzen" or "qs" (quadratic spectral), case-insensitive. `None` (default)
    /// means "bartlett". With bandwidth `L` and lag `j`, "bartlett" and "parzen" are functions
    /// of `j / (L + 1)` over lags 1 to `L`, and "qs" is a function of `j / L` over all lags.
    /// Specifying it with any other `cov_type` raises `ValidationError`.
    #[pyo3(get)]
    pub dk_kernel: Option<String>,

    /// Estimator of the variance components `σ_ε²`, `σ_u²` (and `σ_λ²`
    /// for two-way effects), one of "swamy_arora" (default), "wallace_hussain", "amemiya"
    /// (case-insensitive; `plm`'s `random.method` "swar", "walhus", "amemiya"). Applies to
    /// one-way and two-way effects alike. All three follow `plm`: "swamy_arora" uses one
    /// formula for balanced and unbalanced one-way panels (it equals `linearmodels`' estimator
    /// on a balanced panel, and on an unbalanced panel when `linearmodels` is fitted with
    /// `small_sample=True`); "wallace_hussain" and "amemiya" use closed forms on a balanced
    /// panel and the trace-term forms on an unbalanced one. `plm` uses the trace-term
    /// forms whenever the entities are not observed in the same periods, so on a one-way panel
    /// whose entities have the same number of observations but different periods these two
    /// methods give values different from `plm`'s. "amemiya" raises `ValidationError` when a
    /// regressor has no within variation (time-invariant; for two-way effects, varying in at
    /// most one dimension).
    #[pyo3(get)]
    pub variance_method: String,

    /// Convergence tolerance of the alternating projections that remove the effects of a
    /// two-way model on an **unbalanced** panel, in the within regression used by the
    /// variance components (one-way and balanced two-way models are computed in closed form
    /// and ignore it). Same meaning and default as `FEOptions.tol`: a pass stops when the
    /// largest group mean it subtracts is at most `tol` times the size of the column. A loose
    /// `tol` also coarsens the detection of regressors that are collinear with the effects
    /// (those that vary in at most one dimension). Every model checks that it is a positive
    /// finite number. Defaults to 1e-12.
    #[pyo3(get)]
    pub tol: f64,

    /// Maximum number of passes of the alternating projections (see `tol`), from 1 to
    /// 10,000. Defaults to `10000`. A panel whose groups are only thinly connected needs
    /// many passes; if the limit is reached, `ComputationError` is raised.
    #[pyo3(get)]
    pub max_iter: i64,

    /// Fit the model without regressors, `y = const + u + e` (plus a time effect with two-way
    /// effects): the "null" or "unconditional" model of multilevel analysis, used to decompose
    /// the variance of `y`. `null_model=True` and `x=[]` must be given together: either one
    /// without the other raises `ValidationError`, so that a list of regressors that ends up
    /// empty by mistake is reported. With one-way effects `REResults.icc` gives the intraclass
    /// correlation. The variance components are estimated by the `variance_method` moment
    /// estimators, not by REML or maximum likelihood, so they generally differ from those of
    /// mixed-model software. On balanced panels some of them coincide when the estimated effect
    /// variances are positive: "swamy_arora" is the ANOVA estimator and equals REML, and on a
    /// one-way panel "wallace_hussain" and "amemiya" equal maximum likelihood. Groups with a
    /// single observation are rejected as in any other RE model. Defaults to `False`.
    #[pyo3(get)]
    pub null_model: bool,
}

crate::shared::pickle::impl_pickle_state!(REOptions {
    cov_type,
    confidence_level,
    cluster,
    dk_time,
    dk_bandwidth,
    dk_kernel,
    variance_method,
    tol,
    max_iter,
    null_model,
});

impl REOptions {
    /// このオプションが指名するデータの列（`cluster`・`dk_time`）。使われるかどうか（`cov_type`等）には
    /// よらず、指名されたものを全て返す。`fit()`はこれらと`y`・`x`等だけをデータから取り込む。
    pub(crate) fn data_columns(&self) -> Vec<String> {
        self.cluster.iter().chain(&self.dk_time).cloned().collect()
    }
}

#[pymethods]
impl REOptions {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    #[new]
    #[pyo3(signature = (
        *,
        cov_type = "classical".to_string(),
        confidence_level = 0.95,
        cluster = None,
        dk_time = None,
        dk_bandwidth = None,
        dk_kernel = None,
        variance_method = "swamy_arora".to_string(),
        tol = None,
        max_iter = 10000,
        null_model = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        #[pyo3(from_py_with = crate::shared::option_values::cov_type_arg)] cov_type: String,
        #[pyo3(from_py_with = crate::shared::option_values::confidence_level_arg)] confidence_level: f64,
        #[pyo3(from_py_with = crate::shared::option_values::cluster_arg)] cluster: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::dk_time_arg)] dk_time: Option<String>,
        #[pyo3(from_py_with = crate::shared::option_values::dk_bandwidth_arg)] dk_bandwidth: Option<
            f64,
        >,
        #[pyo3(from_py_with = crate::shared::option_values::dk_kernel_arg)] dk_kernel: Option<
            String,
        >,
        #[pyo3(from_py_with = crate::shared::option_values::variance_method_arg)]
        variance_method: String,
        #[pyo3(from_py_with = crate::shared::option_values::tol_arg)] tol: Option<f64>,
        #[pyo3(from_py_with = crate::shared::option_values::max_iter_arg)] max_iter: i64,
        #[pyo3(from_py_with = crate::shared::option_values::null_model_arg)] null_model: bool,
    ) -> Self {
        Self {
            cov_type,
            confidence_level,
            cluster,
            dk_time,
            dk_bandwidth,
            dk_kernel,
            variance_method,
            tol: tol.unwrap_or_else(|| FeAbsorption::default().tol),
            max_iter,
            null_model,
        }
    }

    #[setter]
    fn set_tol(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.tol = extract_strict_float(value, "tol")?;
        Ok(())
    }

    #[setter]
    fn set_max_iter(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.max_iter = extract_strict_int(value, "max_iter")?;
        Ok(())
    }

    #[setter]
    fn set_null_model(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.null_model = extract_strict_bool(value, "null_model")?;
        Ok(())
    }

    #[setter]
    fn set_confidence_level(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.confidence_level = extract_strict_float(value, "confidence_level")?;
        Ok(())
    }

    #[setter]
    fn set_dk_bandwidth(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.dk_bandwidth = extract_strict_opt_float(value, "dk_bandwidth")?;
        Ok(())
    }

    #[setter]
    fn set_cov_type(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.cov_type = extract_strict_text(value, "cov_type")?;
        Ok(())
    }

    #[setter]
    fn set_variance_method(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.variance_method = extract_strict_text(value, "variance_method")?;
        Ok(())
    }

    #[setter]
    fn set_dk_kernel(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.dk_kernel = extract_strict_opt_text(value, "dk_kernel")?;
        Ok(())
    }

    #[setter]
    fn set_dk_time(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.dk_time = extract_strict_opt_column(value, "dk_time")?;
        Ok(())
    }

    #[setter]
    fn set_cluster(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.cluster = extract_strict_opt_column(value, "cluster")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "REOptions(cov_type={}, confidence_level={}, cluster={}, dk_time={}, \
             dk_bandwidth={}, dk_kernel={}, variance_method={}, tol={}, max_iter={}, \
             null_model={})",
            self.cov_type.py_repr(),
            self.confidence_level.py_repr(),
            self.cluster.py_repr(),
            self.dk_time.py_repr(),
            self.dk_bandwidth.py_repr(),
            self.dk_kernel.py_repr(),
            self.variance_method.py_repr(),
            self.tol.py_repr(),
            self.max_iter.py_repr(),
            self.null_model.py_repr()
        )
    }
}

/// Estimation results for RE.
///
/// Structured data only (no `summary()`). All array-valued fields (`params`,
/// `std_errors`, etc.) share the same order as `param_names` (`param_names[0]` is always
/// `"const"`, since RE — unlike FE — has an intercept).
///
/// The Hausman test (`hausman_statistic` / `hausman_p_value` / `hausman_df`) is computed
/// automatically inside `fit()` and included directly here (RE has no separate
/// diagnostic method). All three are `None` when there is no regressor left to test: there are
/// no regressors (`REOptions.null_model`), every regressor is time-invariant, or varies only over time on a balanced panel, or the
/// within-transformed copy of every time-varying regressor is aliased (its entity or time mean
/// is also a regressor, as in a correlated-random-effects specification); for two-way effects,
/// also when every regressor varies in at most one dimension. If the comparison cannot be
/// computed, `fit()` fails instead.
// `REResult`はRust側で組み立ててPythonに返すだけの型で、Python側からの生成・引数として
// 受け取ることは想定していないため`skip_from_py_object`（`OLSResult`/`FEResult`と同じ理由）。
//
// 全フィールドが即値（`Vec`/`String`/`f64`/`usize`/`Option<...>`）で、FEの
// FEの`fixed_effects`のように推定量から後で計算する値を持たないため、`estimator`のような
// 非公開フィールドは不要（`Clone`も問題なく派生できる）。
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct REResult {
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
    /// Distribution of `test_stats`; always `"t"` for RE.
    #[pyo3(get)]
    pub stat_dist: String,
    /// Degrees of freedom of the t distribution (always `Some`). May differ from
    /// `df_resid`: cluster-robust inference uses `G - 1`, where `G` is the number of
    /// clusters, and Driscoll-Kraay uses the number of `dk_time` periods minus 1.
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
    /// The data passed to `fit()`, kept for `augment()` (and pickled with the result).
    pub(crate) source_data: Option<crate::shared::retained_frame::RetainedFrame>,
    #[pyo3(get)]
    pub dep_var_name: String,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub df_resid: usize,
    #[pyo3(get)]
    pub df_model: usize,
    /// The columns of `effects`, in the order they were given.
    effects: Vec<String>,
    /// Number of groups (unique values) of each column of `effects`, in the same order.
    group_counts: Vec<usize>,
    /// Estimator of the variance components actually used (echoes `REOptions.variance_method`,
    /// normalized to lowercase): "swamy_arora", "wallace_hussain" or "amemiya". `sigma2_eps`,
    /// `sigma2_u`, `sigma2_lambda` and the weights `theta_entity` and `theta_time` are the values
    /// of this estimator.
    #[pyo3(get)]
    pub variance_method: String,
    /// Estimated variance of the idiosyncratic error, `σ_ε²`. Swamy-Arora: the residual
    /// variance of the internal fixed-effects regression with the same effect structure as the
    /// model (entity for one-way, entity and time for two-way), whose degrees of freedom exclude
    /// the regressors without within variation, as in `plm`. Wallace-Hussain and Amemiya:
    /// from the within-transformed first-stage residuals.
    #[pyo3(get)]
    pub sigma2_eps: f64,
    /// Estimated variance of the entity effect, `σ_u²` (a negative estimate is raised to
    /// 0). The three `variance_method` estimators follow `plm` (with one exception for
    /// Wallace-Hussain and Amemiya, described under `REOptions.variance_method`). Swamy-Arora on
    /// an unbalanced one-way panel weights the between regression by the number of observations
    /// per entity, as `linearmodels` does only with `small_sample=True`.
    #[pyo3(get)]
    pub sigma2_u: f64,
    /// Estimated variance of the time effect, `σ_λ²`, for two-way effects (a negative
    /// estimate is raised to 0); `None` for one-way.
    #[pyo3(get)]
    pub sigma2_lambda: Option<f64>,
    /// Intraclass correlation, `σ_u² / (σ_u² + σ_ε²)`: the share of the variance of `y` that
    /// is between entities. Defined only for a one-way model without regressors
    /// (`REOptions.null_model` with one column in `effects`), and computed from the
    /// `variance_method` estimates (0 when `σ_u²` is 0). `None` for two-way effects and for
    /// models with regressors.
    #[pyo3(get)]
    pub icc: Option<f64>,
    /// 個体（`effects`の1つ目の列の水準の文字列表現）→quasi-demeaningの重み。`theta_entity`が表にする。
    theta_entity: BTreeMap<String, f64>,
    /// 2-wayの時点→重み（時間順）。1-wayは`None`。`theta_time`が表にする。
    theta_time: Option<Vec<(String, f64)>>,
    /// Standard error type actually used (echoes `REOptions.cov_type`, normalized to
    /// lowercase; e.g. "classical", "hc1", "cluster", "dk").
    #[pyo3(get)]
    pub cov_type: String,
    /// Driscoll-Kraay bandwidth actually used: the explicit `dk_bandwidth` if given, otherwise
    /// the value chosen automatically, `floor(4 * (t / 100) ^ (2 / 9))` where `t` is the number
    /// of unique time periods in `dk_time`. It is a `float` even when the value is a whole
    /// number, whatever the kernel. `None` unless `cov_type="dk"`.
    #[pyo3(get)]
    pub dk_bandwidth_used: Option<f64>,
    /// Number of clusters `G` used by the cluster-robust covariance (the p-values and
    /// confidence intervals use `G - 1` degrees of freedom). `None` unless
    /// `cov_type="cluster"`.
    #[pyo3(get)]
    pub n_clusters: Option<i64>,
    /// Name of the cluster column actually used (echoes `REOptions.cluster`). `None` unless
    /// `cov_type="cluster"`.
    #[pyo3(get)]
    pub cluster_used: Option<String>,
    /// Driscoll-Kraay kernel actually used: "bartlett" (also when `dk_kernel` was not given),
    /// "parzen" or "qs". `None` unless `cov_type="dk"`.
    #[pyo3(get)]
    pub dk_kernel_used: Option<String>,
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
    /// not `None`: the number of clusters minus 1 for `"cluster"`, the number of `dk_time`
    /// periods minus 1 for `"dk"`, and `df_resid` otherwise. Use it to recompute the p-value
    /// from `f_statistic`.
    #[pyo3(get)]
    pub f_df_denom: Option<usize>,
    #[pyo3(get)]
    pub log_likelihood: f64,
    #[pyo3(get)]
    pub aic: f64,
    #[pyo3(get)]
    pub bic: f64,
    /// Within R² (entity-demeaned, or demeaned by entity and time for two-way effects);
    /// `0.0` when no regressor varies after demeaning (including a model without
    /// regressors).
    #[pyo3(get)]
    pub r_squared_within: f64,
    /// Between R² (entity means, with the intercept, each entity weighted by its number of
    /// observations; the total sum of squares is taken around the mean of all observations).
    /// `0.0` in a model without regressors.
    #[pyo3(get)]
    pub r_squared_between: f64,
    /// Overall R² (untransformed variables, with the intercept); `0.0` in a model without
    /// regressors.
    #[pyo3(get)]
    pub r_squared_overall: f64,
    /// Regression-based Hausman test statistic (chi-squared version, Wald test that the
    /// within-transformed regressors are jointly zero in the auxiliary regression). The comparison is against FE with the same
    /// structure as the RE model (entity for one-way, entity and time for two-way). The Wald
    /// test's covariance follows `cov_type`. Always non-negative. `None` when no slope
    /// coefficient can be tested: a regressor that does not vary after the within
    /// transformation (time-invariant; for two-way effects, varying in only one dimension) or
    /// whose within-transformed copy is not identified (for example a regressor that varies
    /// only over time on a balanced panel, or an interaction with zero entity and time means)
    /// is left out of the comparison. If the auxiliary regression cannot be computed (e.g.
    /// too few clusters or periods for the robust covariance) `fit()` fails.
    #[pyo3(get)]
    pub hausman_statistic: Option<f64>,
    /// p-value of `hausman_statistic` (upper-tail chi-squared probability).
    #[pyo3(get)]
    pub hausman_p_value: Option<f64>,
    /// Degrees of freedom of the Hausman test (number of tested slope coefficients: the
    /// regressors that still vary after the within transformation and can be identified,
    /// which is `df_model - 1` when every regressor does). A within-transformed copy is not
    /// counted when it is aliased, for example when the regressor's entity (or time) mean is
    /// also a regressor (correlated random effects).
    #[pyo3(get)]
    pub hausman_df: Option<usize>,
}

crate::shared::pickle::impl_pickle_state!(REResult {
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
    source_data,
    dep_var_name,
    n_obs,
    df_resid,
    df_model,
    effects,
    group_counts,
    variance_method,
    sigma2_eps,
    sigma2_u,
    sigma2_lambda,
    icc,
    theta_entity,
    theta_time,
    cov_type,
    dk_bandwidth_used,
    n_clusters,
    cluster_used,
    dk_kernel_used,
    f_statistic,
    f_p_value,
    f_df_num,
    f_df_denom,
    log_likelihood,
    aic,
    bic,
    r_squared_within,
    r_squared_between,
    r_squared_overall,
    hausman_statistic,
    hausman_p_value,
    hausman_df,
});

impl REResult {
    /// `effects`の`dimension`番目の列の水準ごとの重みの表。
    fn theta_frame<'py>(
        &self,
        py: Python<'py>,
        dimension: usize,
        weights: HashMap<&str, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let source = crate::shared::retained_frame::retained_source(
            self.source_data.as_ref().map(|source| &source.0),
            py,
            "an REResult",
        )?;
        let column = self
            .effects
            .get(dimension)
            .ok_or_else(|| internal_error("the effects columns are missing"))?;
        level_frame(&source, column, THETA_COLUMN, weights)
    }
}

#[pymethods]
impl REResult {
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
            let source = crate::shared::retained_frame::retained_source(
                self.source_data.as_ref().map(|source| &source.0),
                py,
                "an REResult",
            )?;
            crate::shared::augment::append_residuals(&source, &self.residuals)
        })
    }

    /// Number of groups (unique values) of each column of `effects`, as a `dict[str, int]`
    /// keyed by column name, in the order the columns were given. One entry for a one-way
    /// model, two for a two-way model.
    #[getter]
    fn n_groups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        groups_dict(py, &self.effects, &self.group_counts)
    }

    /// Quasi-demeaning weight of each entity (each level of the first `effects` column),
    /// `θ_i = 1 - sqrt(σ_ε² / (T_i * σ_u² + σ_ε²))` with `T_i` the number of observations of
    /// the entity (0 when `σ_u²` is 0), as a `polars.DataFrame` with two columns: the first
    /// column of `effects`, with its name and dtype, and `"theta"` (Float64). One row per
    /// entity, in ascending order of the values. In a one-way model the data are transformed
    /// as `x - θ_i * mean_i(x)`. The weights differ across entities only on an unbalanced
    /// panel. In a two-way model on an unbalanced panel the transformation is not a set of
    /// weights, so these values describe the size of each entity's effect and cannot be used
    /// to rebuild the transformed data.
    #[getter]
    fn theta_entity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        guard(|| {
            let weights = self
                .theta_entity
                .iter()
                .map(|(label, &weight)| (label.as_str(), weight))
                .collect();
            self.theta_frame(py, 0, weights)
        })
    }

    /// Weight of each time period (each level of the second `effects` column) for two-way
    /// effects, `1 - sqrt(σ_ε² / (N_t * σ_λ² + σ_ε²))` with `N_t` the number of observations
    /// of the period (0 when `σ_λ²` is 0), as a `polars.DataFrame` shaped like
    /// `theta_entity`, in time order. `None` for one-way. Descriptive on an unbalanced
    /// panel, like `theta_entity`.
    #[getter]
    fn theta_time<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        guard(|| {
            self.theta_time
                .as_ref()
                .map(|weights| {
                    let weights = weights
                        .iter()
                        .map(|(label, weight)| (label.as_str(), *weight))
                        .collect();
                    self.theta_frame(py, 1, weights)
                })
                .transpose()
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }
}

/// [`PanelCovKind`]に対応する列（`cluster`・`dk_time`）をDataFrameから抽出して
/// `engine::panel::re::ReCovType`を組み立てる。
///
/// `cov_type="dk"`では`dk_time`（必須）の列から`TimeKeys`を抽出して`ReCovType::Dk`に渡す
/// （`FeCovType::Dk`と同じ。2-wayの時点（`effects`の2つ目）とは独立、モジュールdoc参照）。使われない
/// オプションの検査は`check_panel_cov_options`の責務。
///
/// # Errors
/// 列の抽出時に発覚する問題は`column_extraction`の責務で`ValidationError`。`Dk`で
/// `dk_time`が未指定の場合も`ValidationError`（`check_panel_cov_options`を通していれば
/// 起きない）。
fn resolve_re_cov_type(
    df: &DataFrame,
    kind: PanelCovKind,
    dk_kernel: HacKernel,
    options: &REOptions,
) -> PyResult<ReCovType> {
    Ok(match kind {
        PanelCovKind::Classical => ReCovType::Classical,
        PanelCovKind::Hc1 => ReCovType::Hc1,
        PanelCovKind::Hc2 => ReCovType::Hc2,
        PanelCovKind::Hc3 => ReCovType::Hc3,
        PanelCovKind::Cluster => ReCovType::Cluster {
            groups: extract_optional_cluster_groups(
                df,
                options.cluster.as_deref(),
                ColumnSource::new("cluster", "data"),
            )?,
        },
        PanelCovKind::Dk => {
            let dk_time = require_dk_time(options.dk_time.as_deref())?;
            ReCovType::Dk {
                kernel: dk_kernel,
                bandwidth: options.dk_bandwidth,
                time: extract_time_keys(df, dk_time, ColumnSource::new("dk_time", "data"))?,
            }
        }
    })
}

/// `REOptions.variance_method`（大文字小文字を区別しない）を`VarianceMethod`にする。
///
/// # Errors
/// 未知の値は`ValidationError`。
fn parse_variance_method(value: &str) -> PyResult<VarianceMethod> {
    parse_choice(
        "variance_method",
        value,
        &[
            ("swamy_arora", VarianceMethod::SwamyArora),
            ("wallace_hussain", VarianceMethod::WallaceHussain),
            ("amemiya", VarianceMethod::Amemiya),
        ],
    )
}

/// [`build_re_input`]の戻り値。
#[derive(Debug)]
pub(crate) struct BuiltReInput {
    pub(crate) input: ReInput,
    pub(crate) effects: ReEffects,
    /// エンジンに渡す`cov_type`（`cluster`のグループや`dk`の時点を持つ）。
    pub(crate) cov_type: ReCovType,
    /// `REResult.cov_type`に格納する正規形（小文字）の名前。
    pub(crate) cov_type_name: String,
    pub(crate) variance_method: VarianceMethod,
}

/// Pythonから渡された `data` / `y` / `x` / `effects` / `options` を検証し、
/// `engine::panel::re::ReInput::from_group_codes`を呼び出すところまでを行う。
/// 戻り値の[`BuiltReInput`]を`fit`関数が受け取り、`ReEstimator::fit`を呼んで
/// `REResult`を組み立てる。
///
/// `effects`の1つ目を個体、2つ目（あれば）を時間次元として`ReInput`に渡し、2要素なら
/// `ReEffects::TwoWay`、1要素なら`OneWay`を選ぶ。`options.dk_time`は`resolve_re_cov_type`が`ReCovType::Dk`に渡す
/// （`"dk"`以外で指定された場合は`ValidationError`）。
///
/// # Errors
/// - `x`が空リストで`null_model`でない場合、`null_model`なのに`x`が空でない場合は
///   `ValidationError`（モジュールdoc「`x`の空リストは`null_model=True`のときだけ」参照）。`y`/`effects`/`dk_time`/`x`間の重複・`x`・`effects`内部の重複も同じく`validation.rs`の
///   責務で`ValidationError`
/// - 列の抽出時に発覚する問題（列が存在しない、数値/文字列型にキャストできない、
///   欠損値・NaN・無限大を含む等）は`column_extraction`の責務で`ValidationError`
/// - `cov_type`の文字列が不正な場合は`ValidationError`（`parse_panel_cov_kind`参照）
/// - それ以外（`y`/`effects`/`dk_time`間の行数不一致等）は`engine::panel::common::PanelError`
///   から`panel_error_to_pyerr`で変換
pub(crate) fn build_re_input(
    df: &DataFrame,
    y: String,
    x: Vec<String>,
    effects: Vec<String>,
    options: &REOptions,
) -> PyResult<BuiltReInput> {
    // DataFrameを見ない検査を先に行う。報告順は`docs/guide/validation.md`
    // 「Order in which errors are reported」: オプションの値（`cov_type` →
    // `variance_method`）→ オプションの組合せ → ロール構造 → `y`/`x`の列 →
    // オプション列 → エンジン。
    let cov_kind = parse_panel_cov_kind(&options.cov_type, PanelModel::Re)?;
    let variance_method = parse_variance_method(&options.variance_method)?;
    let dk_kernel = parse_dk_kernel(options.dk_kernel.as_deref())?;
    reject_unused_option("null_model", options.null_model, x.is_empty(), "x=[]")?;
    check_panel_cov_options(
        cov_kind,
        options.cluster.as_deref(),
        options.dk_time.as_deref(),
        options.dk_bandwidth,
        options.dk_kernel.as_deref(),
        &effects,
    )?;

    // `effects`の列数・`x`が空（モジュールdoc参照）・列の役割の重複・`dk_time`の役割を検査する。
    validate_panel_roles(
        PanelModel::Re,
        &y,
        &x,
        &effects,
        options.dk_time.as_deref(),
        options.null_model,
    )?;

    // ── y/x/effects列の抽出 ─────────────────────────────────────────────
    let y_slice = extract_f64_column(df, &y, ColumnSource::new("y", "data"))?;

    let x_slices = extract_f64_columns(df, &x, ColumnSource::new("x", "data"))?;

    // ── `effects`の列の抽出（1つ目が個体、2つ目があれば時点）──────────────
    let (entity_groups, time_keys) = extract_effects(df, &effects)?;
    let re_effects = if time_keys.is_some() {
        ReEffects::TwoWay
    } else {
        ReEffects::OneWay
    };

    // ── cov_type固有の追加列の抽出（該当するcov_typeのときのみ）─────────────
    let cov_type = resolve_re_cov_type(df, cov_kind, dk_kernel, options)?;

    let input = ReInput::from_group_codes(&y_slice, &x_slices, x, entity_groups, time_keys, y)
        .map_err(panel_error_to_pyerr)?
        .with_effect_names(effects[0].clone(), effects.get(1).cloned());

    Ok(BuiltReInput {
        input,
        effects: re_effects,
        cov_type,
        cov_type_name: cov_kind.name().to_string(),
        variance_method,
    })
}

/// Pythonから渡された `data` / `y` / `x` / `effects` / `options` を検証し、
/// `build_re_input`で構築した`ReInput`に対して`engine::panel::re::ReEstimator::fit`を
/// 呼び出し、`REResult`として返す。
///
/// `n_groups`の元になる`group_counts`は、`ReEstimator::input().n_entities()`（`ReInput`が構築時に
/// 一度だけ作ったエンティティコードのユニーク数）と`n_periods()`（2-wayのみ）から作る。
///
/// `params`/`param_names`/`residuals`/`dep_var_name`/`n_obs`/`log_likelihood`/`aic`/`bic`は
/// `ReEstimator::estimator()`（内部で委譲した`OlsEstimator`）から取得する。FEと異なり
/// `aic`/`bic`もそのまま`estimator()`委譲でよい——REの`df_model`が`OlsInput::k()`と自動的に
/// 一致する設計のため、`OlsEstimator`委譲時点で既に正しい値になっている
/// （`docs/spec/re-spec.md`3.3節参照。FEの
/// `aic`/`bic`のようなRE独自の再計算は不要）。`std_errors`/`test_stats`/`p_values`/
/// `conf_lower`/`conf_upper`/`df_resid`/`df_model`/`f_statistic`/`f_p_value`/
/// `r_squared_within`/`r_squared_between`/`r_squared_overall`/`hausman_statistic`/
/// `hausman_p_value`/`hausman_df`は`ReEstimator`自身のgetterから取得する（`cov_type`・
/// REの切片除外等を反映して独自に計算し直した値のため、`estimator()`委譲では取り違えに
/// なる、`FeEstimator`と同じ理由）。
///
/// # Errors
/// - `build_re_input`が返すエラー（列抽出・y/x/effects/dk_timeの重複・`cov_type`文字列の
///   検証等）は`ValidationError`
/// - `ReEstimator::fit`が返す`engine::panel::common::PanelError`（効果の水準数の不足、Swamy-Arora分散成分
///   推定の失敗——内部FE推定のsingleton検出・自由度不足、between回帰の失敗——、
///   準偏差変換済みデータへの委譲失敗、クラスター数不足、HAC関連のバリデーション等）は
///   `panel_error_to_pyerr`で変換
pub(crate) fn fit(
    py: Python<'_>,
    data: SelectedData,
    y: String,
    x: Vec<String>,
    effects: Vec<String>,
    options: &REOptions,
) -> PyResult<REResult> {
    // 取り込み済みの`frame`以降はPythonオブジェクトに触れないので、GILを手放して走らせる
    // （他のPythonスレッドを止めず、複数のfitをスレッドで並行できる）。`source`は`augment()`のために
    // 結果に持たせる（GILを持って付ける）。
    let SelectedData { source, frame } = data;
    let mut result = py.detach(|| fit_frame(&frame, y, x, effects, options))?;
    result.source_data = Some(crate::shared::retained_frame::RetainedFrame(source));
    Ok(result)
}

/// [`fit`]の純Rust部分（GILを手放した状態で走る）。`PyErr`は遅延生成でGILを要求しない
/// ので、ここで`?`により返してよい。
fn fit_frame(
    df: &DataFrame,
    y: String,
    x: Vec<String>,
    effects: Vec<String>,
    options: &REOptions,
) -> PyResult<REResult> {
    let BuiltReInput {
        input,
        effects: re_effects,
        cov_type,
        cov_type_name,
        variance_method,
    } = build_re_input(df, y, x, effects.clone(), options)?;

    let absorption = FeAbsorption {
        tol: options.tol,
        max_iter: options.max_iter,
    };
    let estimator = ReEstimator::fit_with_absorption(
        input,
        re_effects,
        cov_type,
        variance_method,
        options.confidence_level,
        &absorption,
    )
    .map_err(panel_error_to_pyerr)?;
    let ols = estimator.estimator();
    let group_counts = group_counts(estimator.input().n_entities(), estimator.n_periods());

    Ok(REResult {
        cov_rank_bound: estimator.cov_rank_bound(),
        params: mat_to_vec(ols.params()),
        std_errors: mat_to_vec(estimator.std_errors()),
        cov_params: mat_to_rows(estimator.cov_params()),
        test_stats: mat_to_vec(estimator.test_stats()),
        stat_dist: estimator.stat_dist().name().to_string(),
        stat_df: estimator.stat_dist().df().map(|df| df as i64),
        p_values: mat_to_vec(estimator.p_values()),
        conf_lower: mat_to_vec(estimator.conf_lower()),
        conf_upper: mat_to_vec(estimator.conf_upper()),
        param_names: ols.input().param_names().to_vec(),
        residuals: mat_to_vec(ols.residuals()),
        source_data: None,
        dep_var_name: ols.input().dep_var_name().to_string(),
        n_obs: ols.input().nobs(),
        df_resid: estimator.df_resid(),
        df_model: estimator.df_model(),
        effects,
        group_counts,
        variance_method: variance_method.as_str().to_string(),
        sigma2_eps: estimator.sigma2_eps(),
        sigma2_u: estimator.sigma2_u(),
        sigma2_lambda: estimator.sigma2_lambda(),
        icc: estimator.icc(),
        theta_entity: estimator
            .input()
            .entity_labels()
            .iter()
            .cloned()
            .zip(estimator.theta_by_entity().iter().copied())
            .collect(),
        // `theta_by_time`は2-wayのときだけ`Some`で、そのとき`time_keys`もある。
        theta_time: estimator
            .theta_by_time()
            .zip(estimator.input().time_keys())
            .map(|(theta, time)| {
                time.periods()
                    .iter()
                    .cloned()
                    .zip(theta.iter().copied())
                    .collect()
            }),
        cov_type: cov_type_name,
        dk_bandwidth_used: estimator.dk_bandwidth_used(),
        n_clusters: estimator.n_clusters().map(|g| g as i64),
        cluster_used: estimator.n_clusters().and_then(|_| options.cluster.clone()),
        dk_kernel_used: estimator
            .dk_kernel_used()
            .map(|kernel| kernel_name(kernel).to_string()),
        f_statistic: estimator.f_statistic(),
        f_p_value: estimator.f_p_value(),
        f_df_num: estimator.f_df().map(|(num, _)| num),
        f_df_denom: estimator.f_df().map(|(_, denom)| denom),
        log_likelihood: ols.log_likelihood(),
        aic: ols.aic(),
        bic: ols.bic(),
        r_squared_within: estimator.r_squared_within(),
        r_squared_between: estimator.r_squared_between(),
        r_squared_overall: estimator.r_squared_overall(),
        hausman_statistic: estimator.hausman_statistic(),
        hausman_p_value: estimator.hausman_p_value(),
        hausman_df: estimator.hausman_df(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::common::well_formed_df;
    use engine::shared::group_codes::GroupCodes;
    use polars::df;

    /// `build_re_input`のテスト全体で使う基準の`REOptions`（`cov_type="classical"`・
    /// `dk_time=None`）。フィールドごとに上書きして使う。
    fn default_options() -> REOptions {
        REOptions::new(
            "classical".to_string(),
            0.95,
            None,
            None,
            None,
            None,
            "swamy_arora".to_string(),
            None,
            10000,
            false,
        )
    }

    #[test]
    fn build_re_input_succeeds_for_well_formed_data() {
        let df = well_formed_df();
        let options = default_options();

        let BuiltReInput {
            input,
            effects,
            cov_type,
            cov_type_name,
            ..
        } = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string()],
            &options,
        )
        .unwrap();

        assert_eq!(input.nobs(), 6);
        assert_eq!(input.x_names(), &["x1".to_string()]);
        assert_eq!(input.time_keys(), None);
        assert_eq!(effects, ReEffects::OneWay);
        assert_eq!(cov_type, ReCovType::Classical);
        assert_eq!(cov_type_name, "classical");
    }

    #[test]
    fn build_re_input_passes_dk_time_to_the_cov_type_not_to_the_input() {
        // `dk_time`は`ReCovType::Dk.time`に渡り（HACの時系列順序）、`ReInput`の`time`
        // （2-wayの時間次元）にはならない。
        let df = well_formed_df();
        let mut options = default_options();
        options.cov_type = "dk".to_string();
        options.dk_time = Some("t".to_string());

        let BuiltReInput {
            input,
            effects,
            cov_type,
            ..
        } = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string()],
            &options,
        )
        .unwrap();

        assert_eq!(input.time_keys(), None);
        assert_eq!(effects, ReEffects::OneWay);
        let ReCovType::Dk { time, .. } = cov_type else {
            panic!("expected ReCovType::Dk");
        };
        assert_eq!(time.len(), 6);
        assert_eq!(time.periods(), ["1", "2"]);
    }

    #[test]
    fn build_re_input_selects_two_way_effects_for_two_columns() {
        let df = well_formed_df();
        let options = default_options();

        let BuiltReInput { input, effects, .. } = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string(), "t".to_string()],
            &options,
        )
        .unwrap();

        assert_eq!(effects, ReEffects::TwoWay);
        assert_eq!(
            input.time_keys().map(|t| t.periods().to_vec()),
            Some(vec!["1".to_string(), "2".to_string()])
        );
    }

    #[test]
    fn build_re_input_rejects_dk_time_when_cov_type_is_not_dk() {
        // `dk_time`はDK HACの時系列順序専用（ハウスマン検定の比較相手には影響しない）。`cov_type`が"dk"以外だと
        // 黙って無視されるため`ValidationError`にする。
        let df = well_formed_df();
        let mut options = default_options();
        options.cov_type = "classical".to_string();
        options.dk_time = Some("t".to_string());

        let result = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string()],
            &options,
        );

        assert!(result.is_err());
    }

    #[test]
    fn build_re_input_rejects_empty_x() {
        // 列の役割の検査が`validate_panel_roles`経由で配線されていることの確認
        // （検査の中身は`panel/common.rs`のテストが持つ）。
        let df = well_formed_df();
        let options = default_options();

        let result = build_re_input(
            &df,
            "y".to_string(),
            vec![],
            vec!["id".to_string()],
            &options,
        );

        assert!(result.is_err());
    }

    #[test]
    fn build_re_input_accepts_empty_x_only_with_null_model() {
        let df = well_formed_df();
        let mut options = default_options();
        options.null_model = true;
        let build = |x: Vec<String>, options: &REOptions| {
            build_re_input(&df, "y".to_string(), x, vec!["id".to_string()], options)
        };

        let BuiltReInput { input, .. } = build(vec![], &options).unwrap();
        assert!(input.x_names().is_empty());
        assert_eq!(input.nobs(), 6);
        assert!(build(vec!["x1".to_string()], &options).is_err());
    }

    #[test]
    fn build_re_input_returns_error_for_unknown_cov_type() {
        let df = well_formed_df();
        let mut options = default_options();
        options.cov_type = "unknown".to_string();

        let result = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string()],
            &options,
        );
        assert!(result.is_err());
    }

    #[test]
    fn build_re_input_returns_error_for_hc0_cov_type() {
        let df = well_formed_df();
        let mut options = default_options();
        options.cov_type = "hc0".to_string();

        let result = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string()],
            &options,
        );
        assert!(result.is_err());
    }

    #[test]
    fn build_re_input_extracts_cluster_groups_when_cov_type_is_cluster_and_cluster_set() {
        let df = df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "x1" => [2.0, 4.0, 1.0, 5.0],
            "id" => ["a", "a", "b", "b"],
            "state" => ["x", "y", "x", "y"],
        )
        .unwrap();
        let mut options = default_options();
        options.cov_type = "cluster".to_string();
        options.cluster = Some("state".to_string());

        let BuiltReInput { cov_type, .. } = build_re_input(
            &df,
            "y".to_string(),
            vec!["x1".to_string()],
            vec!["id".to_string()],
            &options,
        )
        .unwrap();

        assert_eq!(
            cov_type,
            ReCovType::Cluster {
                groups: Some(GroupCodes::from_labels_without_keys(&[
                    "x".to_string(),
                    "y".to_string(),
                    "x".to_string(),
                    "y".to_string(),
                ]))
            }
        );
    }

    #[test]
    fn build_re_input_dk_requires_dk_time_and_uses_bandwidth() {
        // `cov_type="dk"`は`dk_time`が必須で、`effects`の列にはフォールバックしない。
        let df = well_formed_df();
        let mut options = default_options();
        options.cov_type = "dk".to_string();
        options.dk_bandwidth = Some(2.0);
        let build = |options: &REOptions| {
            build_re_input(
                &df,
                "y".to_string(),
                vec!["x1".to_string()],
                vec!["id".to_string(), "t".to_string()],
                options,
            )
        };

        assert!(build(&options).is_err(), "dk_time unset must be rejected");

        options.dk_time = Some("t".to_string());
        let BuiltReInput { cov_type, .. } = build(&options).unwrap();
        let ReCovType::Dk {
            kernel, bandwidth, ..
        } = cov_type
        else {
            panic!("expected ReCovType::Dk");
        };
        assert_eq!(kernel, HacKernel::Bartlett);
        assert_eq!(bandwidth, Some(2.0));

        options.dk_kernel = Some("QS".to_string());
        let BuiltReInput { cov_type, .. } = build(&options).unwrap();
        let ReCovType::Dk { kernel, .. } = cov_type else {
            panic!("expected ReCovType::Dk");
        };
        assert_eq!(kernel, HacKernel::QuadraticSpectral);
    }

    #[test]
    fn parse_variance_method_is_case_insensitive_and_returns_the_canonical_name() {
        for (input, expected) in [
            ("swamy_arora", "swamy_arora"),
            ("Swamy_Arora", "swamy_arora"),
            ("WALLACE_HUSSAIN", "wallace_hussain"),
            ("Amemiya", "amemiya"),
        ] {
            let Ok(method) = parse_variance_method(input) else {
                panic!("expected Ok for input={input}");
            };
            assert_eq!(method.as_str(), expected, "input={input}");
        }
    }

    #[test]
    fn parse_variance_method_rejects_aliases_and_unknown_values() {
        for value in ["swamy-arora", "swamyarora", "walhus", "bogus", ""] {
            assert!(parse_variance_method(value).is_err(), "{value}");
        }
    }
}
