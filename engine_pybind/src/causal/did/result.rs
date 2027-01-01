//! DIDの結果と、事前トレンド検定の結果。
//!
//! 表（`group_time_effects`等）は列ごとの`Vec`で持ち、読むたびに行の`dict`を作る。時点の値は、
//! `data`の時点の列から時点ごとに1行を取った`periods`（1列の`DataFrame`）を、時点の添字で引く。
//! 推定量は持たず、事前トレンド検定に要る値だけを持つ（pickleのため）。

use engine::causal::did::{
    DidEstimator, EffectInference, PreTrendCoefficient, PreTrendData, PreTrendExclusionReason,
    PreTrendTest,
};
use faer::Mat;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::input::{Settings, control_group_name, relative_time_name};
use crate::causal::common::causal_error_to_pyerr;
use crate::shared::errors::{guard, internal_error};
use crate::shared::pickle::{PickleField, from_tuple, to_tuple};

/// 表の、推定値と推論の列。基準期・推定できない行・標準誤差が丸め誤差の範囲で0の行は`None`。
#[derive(Debug, Clone, Default)]
pub(crate) struct EffectColumns {
    effect: Vec<Option<f64>>,
    std_error: Vec<Option<f64>>,
    test_stat: Vec<Option<f64>>,
    p_value: Vec<Option<f64>>,
    conf_lower: Vec<Option<f64>>,
    conf_upper: Vec<Option<f64>>,
}

/// `group_time_effects`の列。`cohort`・`time`は時点の添字。
#[derive(Debug, Clone, Default)]
pub(crate) struct GroupTimeTable {
    cohort: Vec<usize>,
    time: Vec<usize>,
    relative_time: Vec<i64>,
    n_treated: Vec<usize>,
    n_control: Vec<usize>,
    n_trimmed: Vec<usize>,
    values: EffectColumns,
}

/// `event_study`の列。
#[derive(Debug, Clone, Default)]
pub(crate) struct EventStudyTable {
    relative_time: Vec<i64>,
    n_cohorts: Vec<usize>,
    values: EffectColumns,
}

/// `cohort_effects`の列。`cohort`は時点の添字。
#[derive(Debug, Clone, Default)]
pub(crate) struct CohortTable {
    cohort: Vec<usize>,
    n_treated: Vec<usize>,
    weight: Vec<Option<f64>>,
    n_periods: Vec<usize>,
    values: EffectColumns,
}

/// `calendar_effects`の列。`time`は時点の添字。
#[derive(Debug, Clone, Default)]
pub(crate) struct CalendarTable {
    time: Vec<usize>,
    n_cohorts: Vec<usize>,
    values: EffectColumns,
}

/// 構造体を、フィールドを並べたtupleとしてpickleする。
macro_rules! tuple_pickle_field {
    ($ty:ident { $($field:ident),+ $(,)? }) => {
        impl PickleField for $ty {
            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                let $ty { $($field),+ } = self;
                to_tuple(py, vec![$( PickleField::to_py($field, py)? ),+])
            }

            fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
                let items = from_tuple(obj, [$( stringify!($field) ),+].len())?;
                let mut items = items.iter();
                Some($ty { $( $field: PickleField::from_py(items.next()?)? ),+ })
            }
        }
    };
}

tuple_pickle_field!(EffectColumns {
    effect,
    std_error,
    test_stat,
    p_value,
    conf_lower,
    conf_upper,
});
tuple_pickle_field!(GroupTimeTable {
    cohort,
    time,
    relative_time,
    n_treated,
    n_control,
    n_trimmed,
    values,
});
tuple_pickle_field!(EventStudyTable {
    relative_time,
    n_cohorts,
    values,
});
tuple_pickle_field!(CohortTable {
    cohort,
    n_treated,
    weight,
    n_periods,
    values,
});
tuple_pickle_field!(CalendarTable {
    time,
    n_cohorts,
    values,
});

impl EffectColumns {
    fn push(&mut self, effect: Option<f64>, inference: Option<EffectInference>) {
        self.effect.push(effect);
        self.std_error.push(inference.map(|i| i.std_error));
        self.test_stat.push(inference.map(|i| i.stat.stat));
        self.p_value.push(inference.map(|i| i.stat.p_value));
        self.conf_lower.push(inference.map(|i| i.stat.conf_low));
        self.conf_upper.push(inference.map(|i| i.stat.conf_high));
    }

    /// 行`row`の列を`dict`に足す。
    fn add_to(&self, dict: &Bound<'_, PyDict>, row: usize) -> PyResult<()> {
        for (name, column) in [
            ("effect", &self.effect),
            ("std_error", &self.std_error),
            ("test_stat", &self.test_stat),
            ("p_value", &self.p_value),
            ("conf_lower", &self.conf_lower),
            ("conf_upper", &self.conf_upper),
        ] {
            dict.set_item(name, at(column, row)?)?;
        }
        Ok(())
    }
}

/// `values[row]`。列の長さが食い違う場合（壊れたpickle）は`INTERNAL_ERROR`。
fn at<T: Copy>(values: &[T], row: usize) -> PyResult<T> {
    values
        .get(row)
        .copied()
        .ok_or_else(|| internal_error("the columns of a result table differ in length"))
}

/// Raw result of `DIDResult.pre_trend_test()`.
///
/// `statistic`/`p_value`/`df`/`df_denom`/`distribution` describe the chi-squared Wald test,
/// and `relative_times` lists the tested coefficients of the event study.
/// `excluded` lists the relative times that have a pre-treatment comparison but were left out
/// of the test, as dicts with the keys `relative_time` and `reason`
/// (`"mixed_with_anticipation"` or `"zero_std_error"`).
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct PreTrendTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    /// Number of tested coefficients.
    #[pyo3(get)]
    pub df: usize,
    /// Always `None` (the reference distribution is chi-squared).
    #[pyo3(get)]
    pub df_denom: Option<usize>,
    /// Always `"chi2"`.
    #[pyo3(get)]
    pub distribution: String,
    /// Relative times of the tested coefficients.
    #[pyo3(get)]
    pub relative_times: Vec<i64>,
    excluded: Vec<(i64, &'static str)>,
}

impl From<PreTrendTest> for PreTrendTestOutput {
    fn from(test: PreTrendTest) -> Self {
        Self {
            statistic: test.statistic,
            p_value: test.p_value,
            df: test.df,
            df_denom: None,
            distribution: "chi2".to_string(),
            relative_times: test.relative_times,
            excluded: test
                .excluded
                .iter()
                .map(|e| {
                    let reason = match e.reason {
                        PreTrendExclusionReason::MixedWithAnticipation => "mixed_with_anticipation",
                        PreTrendExclusionReason::ZeroStdError => "zero_std_error",
                    };
                    (e.relative_time, reason)
                })
                .collect(),
        }
    }
}

#[pymethods]
impl PreTrendTestOutput {
    #[getter]
    fn excluded<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = PyList::empty(py);
        for &(relative_time, reason) in &self.excluded {
            let row = PyDict::new(py);
            row.set_item("relative_time", relative_time)?;
            row.set_item("reason", reason)?;
            rows.append(row)?;
        }
        Ok(rows)
    }
}

/// Raw result of `fit_did()`.
///
/// `params` holds the overall ATT only (`param_names` is `["att"]`). When its standard error is
/// zero up to rounding, the values of its inference are `None`.
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug)]
pub struct DIDResult {
    att: f64,
    att_std_error: Option<f64>,
    att_test_stat: Option<f64>,
    att_p_value: Option<f64>,
    att_conf_lower: Option<f64>,
    att_conf_upper: Option<f64>,
    #[pyo3(get)]
    pub dep_var_name: String,
    #[pyo3(get)]
    pub n_obs: usize,
    /// `None` for repeated cross sections.
    #[pyo3(get)]
    pub n_entities: Option<usize>,
    #[pyo3(get)]
    pub n_clusters: Option<usize>,
    #[pyo3(get)]
    pub cluster_used: Option<String>,
    /// The `covariates` option.
    #[pyo3(get)]
    pub covariates: Vec<String>,
    #[pyo3(get)]
    pub cov_type: String,
    #[pyo3(get)]
    pub confidence_level: f64,
    #[pyo3(get)]
    pub control_group: String,
    #[pyo3(get)]
    pub anticipation: usize,
    #[pyo3(get)]
    pub relative_time: String,
    /// 時点ごと（時間順）の値を持つ1列の`polars.DataFrame`。
    periods: Py<PyAny>,
    group_time: GroupTimeTable,
    event_study: EventStudyTable,
    cohorts: CohortTable,
    calendar: CalendarTable,
    /// `event_study_cov`の行と列に対応する相対時点。
    cov_times: Vec<i64>,
    cov: Mat<f64>,
    /// `cov_times`の順の、事前トレンド検定に要る係数の値。
    coefficient_effects: Vec<f64>,
    coefficient_has_inference: Vec<bool>,
    coefficient_pre_treatment: Vec<bool>,
    coefficient_anticipation: Vec<bool>,
    /// 抽出の単位（クラスター、個体、反復クロスセクションの行）の数。
    n_units: usize,
}

crate::shared::pickle::impl_pickle_state!(DIDResult {
    att,
    att_std_error,
    att_test_stat,
    att_p_value,
    att_conf_lower,
    att_conf_upper,
    dep_var_name,
    n_obs,
    n_entities,
    n_clusters,
    cluster_used,
    covariates,
    cov_type,
    confidence_level,
    control_group,
    anticipation,
    relative_time,
    periods,
    group_time,
    event_study,
    cohorts,
    calendar,
    cov_times,
    cov,
    coefficient_effects,
    coefficient_has_inference,
    coefficient_pre_treatment,
    coefficient_anticipation,
    n_units,
});

impl DIDResult {
    /// `estimator`の値を写す。`periods`は時点ごと（時間順）の値を持つ1列の`DataFrame`。
    pub(super) fn new(
        estimator: DidEstimator,
        periods: Py<PyAny>,
        settings: Settings,
        cluster: Option<String>,
        covariates: Vec<String>,
    ) -> PyResult<Self> {
        let overall = estimator.overall_att();
        let inference = overall.inference;
        let pre_trend = estimator.pre_trend_data().map_err(causal_error_to_pyerr)?;

        let mut group_time = GroupTimeTable::default();
        for row in estimator.group_time_effects() {
            group_time.cohort.push(row.cohort);
            group_time.time.push(row.time);
            group_time.relative_time.push(row.relative_time);
            group_time.n_treated.push(row.n_treated);
            group_time.n_control.push(row.n_control);
            group_time.n_trimmed.push(row.n_trimmed);
            group_time.values.push(row.effect, row.inference);
        }
        let mut event_study = EventStudyTable::default();
        for row in estimator.event_study() {
            event_study.relative_time.push(row.relative_time);
            event_study.n_cohorts.push(row.n_cohorts);
            event_study.values.push(Some(row.effect), row.inference);
        }
        let mut cohorts = CohortTable::default();
        for row in estimator.cohort_effects() {
            cohorts.cohort.push(row.cohort);
            cohorts.n_treated.push(row.n_treated);
            cohorts.weight.push(Some(row.weight));
            cohorts.n_periods.push(row.n_periods);
            cohorts.values.push(Some(row.effect), row.inference);
        }
        let mut calendar = CalendarTable::default();
        for row in estimator.calendar_effects() {
            calendar.time.push(row.time);
            calendar.n_cohorts.push(row.n_cohorts);
            calendar.values.push(Some(row.effect), row.inference);
        }
        let coefficients = pre_trend.coefficients();

        Ok(Self {
            att: overall.effect,
            att_std_error: inference.map(|i| i.std_error),
            att_test_stat: inference.map(|i| i.stat.stat),
            att_p_value: inference.map(|i| i.stat.p_value),
            att_conf_lower: inference.map(|i| i.stat.conf_low),
            att_conf_upper: inference.map(|i| i.stat.conf_high),
            dep_var_name: estimator.dep_var_name().to_string(),
            n_obs: estimator.n_obs(),
            n_entities: estimator.n_entities(),
            n_clusters: estimator.n_clusters(),
            cov_type: settings.cov_type_name.to_string(),
            cluster_used: cluster,
            covariates,
            confidence_level: estimator.confidence_level(),
            control_group: control_group_name(settings.control_group).to_string(),
            anticipation: settings.anticipation,
            relative_time: relative_time_name(settings.relative_time).to_string(),
            periods,
            group_time,
            event_study,
            cohorts,
            calendar,
            cov_times: estimator.event_study_cov_times().to_vec(),
            cov: pre_trend.cov().clone(),
            coefficient_effects: coefficients.iter().map(|c| c.effect).collect(),
            coefficient_has_inference: coefficients.iter().map(|c| c.has_inference).collect(),
            coefficient_pre_treatment: coefficients
                .iter()
                .map(|c| c.averages_pre_treatment)
                .collect(),
            coefficient_anticipation: coefficients
                .iter()
                .map(|c| c.averages_anticipation)
                .collect(),
            n_units: pre_trend.n_units(),
        })
    }

    /// 保持している値から、事前トレンド検定の入力を作り直す。
    fn pre_trend_data(&self) -> PyResult<PreTrendData> {
        let coefficients = self
            .cov_times
            .iter()
            .enumerate()
            .map(|(row, &relative_time)| {
                Ok(PreTrendCoefficient {
                    relative_time,
                    effect: at(&self.coefficient_effects, row)?,
                    has_inference: at(&self.coefficient_has_inference, row)?,
                    averages_pre_treatment: at(&self.coefficient_pre_treatment, row)?,
                    averages_anticipation: at(&self.coefficient_anticipation, row)?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        PreTrendData::from_parts(coefficients, self.cov.clone(), self.n_units)
            .map_err(causal_error_to_pyerr)
    }

    /// 時点の添字順の値（`data`の時点の列の値）。
    fn period_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = self
            .periods
            .bind(py)
            .call_method1("to_series", (0,))?
            .call_method0("to_list")?;
        Ok(list.cast_into::<PyList>()?)
    }
}

#[pymethods]
impl DIDResult {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        crate::shared::pickle::reduce(slf)
    }

    #[getter]
    fn param_names(&self) -> Vec<&'static str> {
        vec!["att"]
    }

    #[getter]
    fn params(&self) -> Vec<f64> {
        vec![self.att]
    }

    #[getter]
    fn std_errors(&self) -> Vec<Option<f64>> {
        vec![self.att_std_error]
    }

    #[getter]
    fn test_stats(&self) -> Vec<Option<f64>> {
        vec![self.att_test_stat]
    }

    #[getter]
    fn p_values(&self) -> Vec<Option<f64>> {
        vec![self.att_p_value]
    }

    #[getter]
    fn conf_lower(&self) -> Vec<Option<f64>> {
        vec![self.att_conf_lower]
    }

    #[getter]
    fn conf_upper(&self) -> Vec<Option<f64>> {
        vec![self.att_conf_upper]
    }

    #[getter]
    fn cov_params(&self) -> Vec<Vec<Option<f64>>> {
        vec![vec![self.att_std_error.map(|se| se * se)]]
    }

    /// Read by `repr()` of every method. Always `None`: `params` holds one coefficient, whose
    /// variance can be zero only when its inference is already `None`.
    #[getter(_cov_rank_bound)]
    fn cov_rank_bound(&self) -> Option<(usize, usize)> {
        None
    }

    #[getter]
    fn stat_dist(&self) -> &'static str {
        "normal"
    }

    #[getter]
    fn stat_df(&self) -> Option<i64> {
        None
    }

    #[getter]
    fn group_time_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        guard(|| {
            let periods = self.period_values(py)?;
            let table = &self.group_time;
            let rows = PyList::empty(py);
            for row in 0..table.cohort.len() {
                let dict = PyDict::new(py);
                dict.set_item("cohort", periods.get_item(at(&table.cohort, row)?)?)?;
                dict.set_item("time", periods.get_item(at(&table.time, row)?)?)?;
                dict.set_item("relative_time", at(&table.relative_time, row)?)?;
                dict.set_item("n_treated", at(&table.n_treated, row)?)?;
                dict.set_item("n_control", at(&table.n_control, row)?)?;
                dict.set_item("n_trimmed", at(&table.n_trimmed, row)?)?;
                table.values.add_to(&dict, row)?;
                rows.append(dict)?;
            }
            Ok(rows)
        })
    }

    #[getter]
    fn event_study<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        guard(|| {
            let table = &self.event_study;
            let rows = PyList::empty(py);
            for row in 0..table.relative_time.len() {
                let dict = PyDict::new(py);
                dict.set_item("relative_time", at(&table.relative_time, row)?)?;
                dict.set_item("n_cohorts", at(&table.n_cohorts, row)?)?;
                table.values.add_to(&dict, row)?;
                rows.append(dict)?;
            }
            Ok(rows)
        })
    }

    #[getter]
    fn cohort_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        guard(|| {
            let periods = self.period_values(py)?;
            let table = &self.cohorts;
            let rows = PyList::empty(py);
            for row in 0..table.cohort.len() {
                let dict = PyDict::new(py);
                dict.set_item("cohort", periods.get_item(at(&table.cohort, row)?)?)?;
                dict.set_item("n_treated", at(&table.n_treated, row)?)?;
                dict.set_item("weight", at(&table.weight, row)?)?;
                dict.set_item("n_periods", at(&table.n_periods, row)?)?;
                table.values.add_to(&dict, row)?;
                rows.append(dict)?;
            }
            Ok(rows)
        })
    }

    #[getter]
    fn calendar_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        guard(|| {
            let periods = self.period_values(py)?;
            let table = &self.calendar;
            let rows = PyList::empty(py);
            for row in 0..table.time.len() {
                let dict = PyDict::new(py);
                dict.set_item("time", periods.get_item(at(&table.time, row)?)?)?;
                dict.set_item("n_cohorts", at(&table.n_cohorts, row)?)?;
                table.values.add_to(&dict, row)?;
                rows.append(dict)?;
            }
            Ok(rows)
        })
    }

    #[getter]
    fn event_study_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        guard(|| {
            let n = self.cov_times.len();
            if self.cov.nrows() != n || self.cov.ncols() != n {
                return Err(internal_error(
                    "the event study covariance does not match its relative times",
                ));
            }
            let keys: Vec<String> = self.cov_times.iter().map(i64::to_string).collect();
            let matrix = PyDict::new(py);
            for (i, row_key) in keys.iter().enumerate() {
                let row = PyDict::new(py);
                for (j, column_key) in keys.iter().enumerate() {
                    row.set_item(column_key, *self.cov.get(i, j))?;
                }
                matrix.set_item(row_key, row)?;
            }
            Ok(matrix)
        })
    }

    /// Wald test that the pre-treatment coefficients of the event study are all zero.
    // 保持した値だけを使う`O(k^3)`（`k`は係数の数で、時点の数で決まる）で、行ごとの`O(n)`の
    // 再計算をしないので、GILは手放さない。
    fn pre_trend_test(&self) -> PyResult<PreTrendTestOutput> {
        guard(|| {
            let test = self
                .pre_trend_data()?
                .test()
                .map_err(causal_error_to_pyerr)?;
            Ok(PreTrendTestOutput::from(test))
        })
    }
}
