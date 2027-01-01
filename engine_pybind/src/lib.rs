mod causal;
mod iv;
mod linear;
mod nonlinear;
mod panel;
mod shared;

use pyo3::prelude::*;

use causal::did::{DIDOptions, DIDResult, DidColumns, PreTrendTestOutput};
use iv::common::{IVOptions, IVResult};
use linear::ols::{
    BreuschGodfreyTestOutput, BreuschPaganTestOutput, DurbinWatsonTestOutput, JarqueBeraTestOutput,
    OLSOptions, OLSResult, ResetTestOutput, WhiteTestOutput,
};
use linear::wls::{WLSOptions, WLSResult};
use nonlinear::common::{CategoryMarginalEffectsResult, MarginalEffectsResult};
use nonlinear::heckman::{HeckmanOptions, HeckmanResult};
use nonlinear::logit::{LogitOptions, LogitResult};
use nonlinear::multinomial_logit::{MultinomialLogitOptions, MultinomialLogitResult};
use nonlinear::ordered_logit::{OrderedLogitOptions, OrderedLogitResult};
use nonlinear::ordered_probit::{OrderedProbitOptions, OrderedProbitResult};
use nonlinear::probit::{ProbitOptions, ProbitResult};
use nonlinear::tobit::{
    CensoringFitCategoryResult, CensoringFitCheckResult, TobitOptions, TobitResult,
};
use panel::fe::{FEOptions, FEResult};
use panel::fe_iv::{FEIVOptions, FEIVResult};
use panel::re::{REOptions, REResult};
use shared::catalog_export::error_catalog;
#[cfg(debug_assertions)]
use shared::catalog_export::{panic_for_test, raise_error_for_test};
use shared::column_extraction::{
    check_dataframe, extract_column_list, extract_column_name, select_columns,
};
use shared::errors::{ComputationError, ValidationError, guard};
use shared::option_values::extract_options;

/// Entry point for DID (difference-in-differences) estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `treated`, `treatment_time`, `time`, and (if
///     specified) `entity`, covariate and cluster columns.
/// y : str
///     Column name of the outcome.
/// treated : str
///     Column name of the 0/1 indicator of the treated group.
/// treatment_time : str
///     Column name of the time at which the treatment starts, with the same dtype as `time`.
///     It must be null on the rows that are not treated.
/// entity : str or None
///     Column name of the entity, or `None` for repeated cross sections (together with
///     `repeated_cross_section=True`).
/// time : str
///     Column name of the time period.
/// options : DIDOptions
///     Estimation options.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fit_did(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    treated: &Bound<'_, PyAny>,
    treatment_time: &Bound<'_, PyAny>,
    entity: &Bound<'_, PyAny>,
    time: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<DIDResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let columns = DidColumns {
            y: extract_column_name(y, "y")?,
            treated: extract_column_name(treated, "treated")?,
            treatment_time: extract_column_name(treatment_time, "treatment_time")?,
            entity: if entity.is_none() {
                None
            } else {
                Some(extract_column_name(entity, "entity")?)
            },
            time: extract_column_name(time, "time")?,
        };
        let options: DIDOptions = extract_options(options, "options")?;
        let mut names = vec![
            columns.y.clone(),
            columns.treated.clone(),
            columns.treatment_time.clone(),
            columns.time.clone(),
        ];
        names.extend(columns.entity.clone());
        names.extend(options.data_columns());
        let data = select_columns(data, "data", &names)?;
        causal::did::fit(py, data, columns, &options)
    })
}

/// Entry point for OLS estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster/time columns.
/// y : str
///     Column name of the dependent variable.
/// x : list[str]
///     Column names of the independent variables.
/// options : OLSOptions
///     Estimation options.
#[pyfunction]
fn fit_ols(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<OLSResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: OLSOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        linear::ols::fit(py, data, y, x, &options)
    })
}

/// Entry point for WLS estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, `weight`, and (if specified)
///     cluster/time columns.
/// y : str
///     Column name of the dependent variable.
/// x : list[str]
///     Column names of the independent variables.
/// weight : str
///     Column name of the analytic weight (must be positive; not a frequency weight).
/// options : WLSOptions
///     Estimation options.
#[pyfunction]
fn fit_wls(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weight: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<WLSResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let weight = extract_column_name(weight, "weight")?;
        let options: WLSOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone(), weight.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        linear::wls::fit(py, data, y, x, weight, &options)
    })
}

/// Entry point for Heckman sample selection model estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, `selected`, `x_select`, and (if
///     specified) cluster columns.
/// y : str
///     Column name of the outcome. It must be null on the rows that are not selected.
/// x : list[str]
///     Column names of the outcome equation's regressors. May be null on the rows
///     that are not selected.
/// selected : str
///     Column name of the selection indicator: a Boolean column, or 0 and 1.
/// x_select : list[str]
///     Column names of all the regressors of the selection equation. At least one
///     must not appear in `x`.
/// options : HeckmanOptions
///     Estimation options.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn fit_heckman(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    selected: &Bound<'_, PyAny>,
    x_select: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<HeckmanResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let selected = extract_column_name(selected, "selected")?;
        let x_select = extract_column_list(x_select, "x_select")?;
        let options: HeckmanOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone(), selected.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(x_select.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::heckman::fit(py, data, y, x, selected, x_select, &options)
    })
}

/// Entry point for Logit estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster columns.
/// y : str
///     Column name of the dependent variable. Must be coded as 0.0 or 1.0
///     (binary outcome); any other value raises `ValidationError`.
/// x : list[str]
///     Column names of the independent variables.
/// options : LogitOptions
///     Estimation options.
#[pyfunction]
fn fit_logit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<LogitResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: LogitOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::logit::fit(py, data, y, x, &options)
    })
}

/// Entry point for MultinomialLogit estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster columns.
/// y : str
///     Column name of the dependent variable. Its values must be whole numbers that
///     code from 3 to 10 unordered categories as consecutive integers; anything else
///     raises `ValidationError`.
/// x : list[str]
///     Column names of the independent variables.
/// options : MultinomialLogitOptions
///     Estimation options.
#[pyfunction]
fn fit_multinomial_logit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<MultinomialLogitResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: MultinomialLogitOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::multinomial_logit::fit(py, data, y, x, &options)
    })
}

/// Entry point for OrderedLogit estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster columns.
/// y : str
///     Column name of the dependent variable. Its values must be whole numbers that
///     code from 3 to 30 ordered categories as consecutive integers; anything else
///     raises `ValidationError`.
/// x : list[str]
///     Column names of the independent variables.
/// options : OrderedLogitOptions
///     Estimation options.
#[pyfunction]
fn fit_ordered_logit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<OrderedLogitResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: OrderedLogitOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::ordered_logit::fit(py, data, y, x, &options)
    })
}

/// Entry point for OrderedProbit estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster columns.
/// y : str
///     Column name of the dependent variable. Its values must be whole numbers that
///     code from 3 to 30 ordered categories as consecutive integers; anything else
///     raises `ValidationError`.
/// x : list[str]
///     Column names of the independent variables.
/// options : OrderedProbitOptions
///     Estimation options.
#[pyfunction]
fn fit_ordered_probit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<OrderedProbitResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: OrderedProbitOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::ordered_probit::fit(py, data, y, x, &options)
    })
}

/// Entry point for Probit estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster columns.
/// y : str
///     Column name of the dependent variable. Must be coded as 0.0 or 1.0
///     (binary outcome); any other value raises `ValidationError`.
/// x : list[str]
///     Column names of the independent variables.
/// options : ProbitOptions
///     Estimation options.
#[pyfunction]
fn fit_probit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<ProbitResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: ProbitOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::probit::fit(py, data, y, x, &options)
    })
}

/// Entry point for Tobit estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, and (if specified) cluster columns.
/// y : str
///     Column name of the dependent variable. May be censored at `options.lower`/
///     `options.upper` (values outside those bounds raise `ValidationError`).
/// x : list[str]
///     Column names of the independent variables.
/// options : TobitOptions
///     Estimation options.
#[pyfunction]
fn fit_tobit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<TobitResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let options: TobitOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        nonlinear::tobit::fit(py, data, y, x, &options)
    })
}

/// Entry point for IV estimation (2SLS/GMM).
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x_exog`, `x_endog`, `instruments`, and
///     (if specified) cluster/time columns.
/// y : str
///     Column name of the dependent variable.
/// x_exog : list[str]
///     Column names of the exogenous independent variables.
/// x_endog : list[str]
///     Column names of the endogenous independent variables.
/// instruments : list[str]
///     Column names of the excluded instruments (must not overlap with `x_exog`).
/// options : IVOptions
///     Estimation options. `options.estimator` selects "2sls" (default), "gmm",
///     "liml" or "kclass".
#[pyfunction]
fn fit_iv(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_exog: &Bound<'_, PyAny>,
    x_endog: &Bound<'_, PyAny>,
    instruments: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<IVResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x_exog = extract_column_list(x_exog, "x_exog")?;
        let x_endog = extract_column_list(x_endog, "x_endog")?;
        let instruments = extract_column_list(instruments, "instruments")?;
        let options: IVOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(x_exog.iter().cloned());
        columns.extend(x_endog.iter().cloned());
        columns.extend(instruments.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        iv::common::fit(py, data, y, x_exog, x_endog, instruments, &options)
    })
}

/// Entry point for FE (fixed effects panel regression) estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, `effects`, and (if specified)
///     cluster/dk_time columns.
/// y : str
///     Column name of the dependent variable.
/// x : list[str]
///     Column names of the independent variables. Must contain at least one
///     column name.
/// effects : list[str]
///     Column names that define the fixed effects: one column for one-way
///     effects, two columns (entity, then time) for two-way effects, and
///     three to five columns for higher-dimensional effects.
/// options : FEOptions
///     Estimation options.
#[pyfunction]
fn fit_fe(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    effects: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<FEResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let effects = extract_column_list(effects, "effects")?;
        let options: FEOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(effects.iter().cloned());
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        panel::fe::fit(py, data, y, x, effects, &options)
    })
}

/// Entry point for FEIV (fixed effects instrumental variables, with two-stage least squares or
/// GMM) estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x_exog`, `x_endog`, `instruments`, `effects`,
///     and (if specified) cluster/dk_time columns.
/// y : str
///     Column name of the dependent variable.
/// x_exog : list[str]
///     Column names of the exogenous independent variables. May be empty (the fixed effects
///     absorb the intercept).
/// x_endog : list[str]
///     Column names of the endogenous independent variables. Must contain at least one
///     column name.
/// instruments : list[str]
///     Column names of the excluded instruments. Must contain at least as many columns as
///     `x_endog`.
/// effects : list[str]
///     Column names that define the fixed effects: one column for one-way effects, two columns
///     (entity, then time) for two-way effects, and three to five columns for
///     higher-dimensional effects.
/// options : FEIVOptions
///     Estimation options.
// Pythonの公開引数（`data`・`y`・`x_exog`・`x_endog`・`instruments`・`effects`・`options`）の数を変えられない。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn fit_fe_iv(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_exog: &Bound<'_, PyAny>,
    x_endog: &Bound<'_, PyAny>,
    instruments: &Bound<'_, PyAny>,
    effects: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<FEIVResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x_exog = extract_column_list(x_exog, "x_exog")?;
        let x_endog = extract_column_list(x_endog, "x_endog")?;
        let instruments = extract_column_list(instruments, "instruments")?;
        let effects = extract_column_list(effects, "effects")?;
        let options: FEIVOptions = extract_options(options, "options")?;
        let columns = panel::fe_iv::FeIvColumns {
            y,
            x_exog,
            x_endog,
            instruments,
            effects,
        };
        let data = select_columns(data, "data", &columns.data_columns(&options))?;
        panel::fe_iv::fit(py, data, columns, &options)
    })
}

/// Entry point for RE (random effects panel regression) estimation.
///
/// Parameters
/// ----------
/// data : polars.DataFrame
///     The input data. Must contain the `y`, `x`, `effects`, and (if specified)
///     cluster/dk_time columns.
/// y : str
///     Column name of the dependent variable.
/// x : list[str]
///     Column names of the independent variables. Must contain at least one
///     column name.
/// effects : list[str]
///     Column names that define the random effects: one column for one-way
///     effects, two columns (entity, then time) for two-way effects.
/// options : REOptions
///     Estimation options.
#[pyfunction]
fn fit_re(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    effects: &Bound<'_, PyAny>,
    options: &Bound<'_, PyAny>,
) -> PyResult<REResult> {
    guard(|| {
        check_dataframe(data, "data")?;
        let y = extract_column_name(y, "y")?;
        let x = extract_column_list(x, "x")?;
        let effects = extract_column_list(effects, "effects")?;
        let options: REOptions = extract_options(options, "options")?;
        let mut columns: Vec<String> = vec![y.clone()];
        columns.extend(effects.iter().cloned());
        columns.extend(x.iter().cloned());
        columns.extend(options.data_columns());
        let data = select_columns(data, "data", &columns)?;
        panel::re::fit(py, data, y, x, effects, &options)
    })
}

/// `_restore_pickled`の種別ごとの分岐。種別名は各型の`PickleState::KIND`と照合するので、
/// 綴りを別に書く必要がない（型を足してここに足し忘れても、`tests/cross_method/test_pickle.py`が検出する）。
macro_rules! restore_by_kind {
    ($kind:expr, $py:expr, $state:expr, $unknown:expr; $($ty:ty),+ $(,)?) => {
        match $kind {
            $( kind if kind == <$ty as shared::pickle::PickleState>::KIND => {
                shared::pickle::restore::<$ty>($py, $state)
            } )+
            _ => Err($unknown),
        }
    };
}

/// Restore function returned by `__reduce__` of the options and result classes.
///
/// Internal entry point called by `pickle` and `copy`; not meant to be called directly.
/// Raises `ValidationError` (`PICKLE_FORMAT_MISMATCH`) when `kind` is unknown, `version` differs
/// from the current format, or `state` does not have the fields and types of that class.
#[pyfunction]
fn _restore_pickled(
    py: Python<'_>,
    kind: &Bound<'_, PyAny>,
    version: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    guard(|| {
        // 引数の型が違うときも`PICKLE_FORMAT_MISMATCH`にする（壊れたpickleの報告を1つの`code`にそろえる）。
        let kind_name = kind
            .extract::<String>()
            .unwrap_or_else(|_| "(unknown)".to_string());
        let mismatch = || shared::pickle::format_mismatch(&kind_name);
        if version.extract::<u32>().ok() != Some(shared::pickle::FORMAT_VERSION) {
            return Err(mismatch());
        }
        let state = state
            .cast::<pyo3::types::PyDict>()
            .map_err(|_| mismatch())?;
        restore_by_kind!(
            kind_name.as_str(), py, state, mismatch();
            OLSOptions, OLSResult, WLSOptions, WLSResult, LogitOptions, LogitResult, MarginalEffectsResult,
            OrderedLogitOptions, OrderedLogitResult, OrderedProbitOptions, OrderedProbitResult,
            CategoryMarginalEffectsResult, MultinomialLogitOptions, MultinomialLogitResult, ProbitOptions, ProbitResult, TobitOptions, TobitResult, CensoringFitCategoryResult, CensoringFitCheckResult,
            IVOptions, IVResult, FEOptions, FEResult, FEIVOptions, FEIVResult, REOptions, REResult,
            HeckmanOptions, HeckmanResult, DIDOptions, DIDResult,
        )
    })
}

#[pymodule]
fn _lib(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // `import econometricsmodels` の時点で faer のグローバル並列度を Par::Seq に
    // 固定する。各 `Estimator::fit()` 冒頭でも呼ぶが（`cargo test`
    // との経路統一のため）、ここで一度呼んでおくことで将来 `fit()` 以外の Python
    // 入口が増えても確実に適用される。
    engine::shared::parallelism::ensure_serial();

    m.add_function(wrap_pyfunction!(fit_did, m)?)?;
    m.add_class::<DIDOptions>()?;
    m.add_class::<DIDResult>()?;
    m.add_class::<PreTrendTestOutput>()?;
    m.add_function(wrap_pyfunction!(fit_ols, m)?)?;
    m.add_class::<OLSOptions>()?;
    m.add_class::<OLSResult>()?;
    m.add_class::<WhiteTestOutput>()?;
    m.add_class::<BreuschPaganTestOutput>()?;
    m.add_class::<BreuschGodfreyTestOutput>()?;
    m.add_class::<JarqueBeraTestOutput>()?;
    m.add_class::<ResetTestOutput>()?;
    m.add_class::<DurbinWatsonTestOutput>()?;
    m.add_function(wrap_pyfunction!(fit_wls, m)?)?;
    m.add_class::<WLSOptions>()?;
    m.add_class::<WLSResult>()?;
    m.add_function(wrap_pyfunction!(fit_heckman, m)?)?;
    m.add_class::<HeckmanOptions>()?;
    m.add_class::<HeckmanResult>()?;
    m.add_function(wrap_pyfunction!(fit_logit, m)?)?;
    m.add_class::<LogitOptions>()?;
    m.add_class::<LogitResult>()?;
    m.add_class::<MarginalEffectsResult>()?;
    m.add_class::<CategoryMarginalEffectsResult>()?;
    m.add_function(wrap_pyfunction!(fit_multinomial_logit, m)?)?;
    m.add_class::<MultinomialLogitOptions>()?;
    m.add_class::<MultinomialLogitResult>()?;
    m.add_function(wrap_pyfunction!(fit_ordered_logit, m)?)?;
    m.add_class::<OrderedLogitOptions>()?;
    m.add_class::<OrderedLogitResult>()?;
    m.add_function(wrap_pyfunction!(fit_ordered_probit, m)?)?;
    m.add_class::<OrderedProbitOptions>()?;
    m.add_class::<OrderedProbitResult>()?;
    m.add_function(wrap_pyfunction!(fit_probit, m)?)?;
    m.add_class::<ProbitOptions>()?;
    m.add_class::<ProbitResult>()?;
    m.add_function(wrap_pyfunction!(fit_tobit, m)?)?;
    m.add_class::<TobitOptions>()?;
    m.add_class::<TobitResult>()?;
    m.add_class::<CensoringFitCategoryResult>()?;
    m.add_class::<CensoringFitCheckResult>()?;
    m.add_function(wrap_pyfunction!(fit_iv, m)?)?;
    m.add_class::<IVOptions>()?;
    m.add_class::<IVResult>()?;
    m.add_class::<iv::common::CraggDonaldOutput>()?;
    m.add_class::<iv::common::KleibergenPaapOutput>()?;
    m.add_class::<iv::common::CStatisticOutput>()?;
    m.add_class::<iv::common::EffectiveFOutput>()?;
    m.add_function(wrap_pyfunction!(fit_fe, m)?)?;
    m.add_class::<FEOptions>()?;
    m.add_class::<FEResult>()?;
    m.add_function(wrap_pyfunction!(fit_fe_iv, m)?)?;
    m.add_class::<FEIVOptions>()?;
    m.add_class::<FEIVResult>()?;
    m.add_function(wrap_pyfunction!(fit_re, m)?)?;
    m.add_class::<REOptions>()?;
    m.add_class::<REResult>()?;
    m.add_function(wrap_pyfunction!(error_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(_restore_pickled, m)?)?;
    // テスト専用の入口はデバッグビルドにだけ含める（配布するreleaseビルドには入れない）。
    #[cfg(debug_assertions)]
    {
        m.add_function(wrap_pyfunction!(raise_error_for_test, m)?)?;
        m.add_function(wrap_pyfunction!(panic_for_test, m)?)?;
    }
    m.add("ValidationError", m.py().get_type::<ValidationError>())?;
    m.add("ComputationError", m.py().get_type::<ComputationError>())?;
    Ok(())
}
