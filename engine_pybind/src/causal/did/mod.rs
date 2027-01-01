//! DID（Callaway–Sant'Anna）のオプション・結果と、`engine::causal::did`を呼ぶまでの処理。
//!
//! 引数の組み合わせの検査と列の取り込みは`input`、`*Options`は`options`、結果と事前トレンド検定は
//! `result`。

mod input;
mod options;
mod result;

use engine::causal::common::CausalError;
use engine::causal::did::DidEstimator;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

pub(crate) use options::DIDOptions;
pub(crate) use result::{DIDResult, PreTrendTestOutput};

use crate::shared::column_extraction::SelectedData;
use crate::shared::errors::report_to_pyerr;

/// `fit_did`の列の引数。
pub(crate) struct DidColumns {
    pub(crate) y: String,
    pub(crate) treated: String,
    pub(crate) treatment_time: String,
    pub(crate) entity: Option<String>,
    pub(crate) time: String,
}

/// DIDを推定する。
pub(crate) fn fit(
    py: Python<'_>,
    data: SelectedData,
    columns: DidColumns,
    options: &DIDOptions,
) -> PyResult<DIDResult> {
    let SelectedData { source, frame } = data;
    // 時点の値は、元の列から取る（dtypeを変えないため）。
    let time_values = |rows: Vec<usize>| {
        source
            .bind(py)
            .call_method1("get_column", (columns.time.as_str(),))?
            .call_method1("gather", (rows,))
    };
    let (fitted, label_rows, settings) = match py.detach(|| fit_frame(&frame, &columns, options))? {
        Ok(fitted) => fitted,
        Err(failure) => {
            let labels = time_values(failure.label_rows.clone())?
                .call_method0("to_list")?
                .try_iter()?
                .map(|value| Ok(value?.str()?.to_string()))
                .collect::<PyResult<Vec<_>>>()?;
            return Err(failure.into_pyerr(&labels));
        }
    };
    let periods = time_values(label_rows)?.call_method0("to_frame")?.unbind();
    let cluster = options
        .cluster
        .clone()
        .filter(|_| settings.cov_type_name == "cluster");
    DIDResult::new(
        fitted,
        periods,
        settings,
        cluster,
        options.covariates.clone(),
    )
}

/// 推定の結果。
type Fitted = (DidEstimator, Vec<usize>, input::Settings);

/// `engine`の推定の失敗。群と時点を利用者の値で示すための情報を持つ。
struct FitFailure {
    error: CausalError,
    /// 時点ごと（時間順）の、その時点を持つ最初の行。
    label_rows: Vec<usize>,
    /// `label_rows`の行の、`engine`に渡した時点の値（昇順）。
    periods: Vec<i64>,
}

impl FitFailure {
    /// `labels`は`label_rows`の行の、`time`列の値の表記。
    fn into_pyerr(self, labels: &[String]) -> PyErr {
        report_to_pyerr(&self.error.report_with_period_labels(|period| {
            self.periods
                .binary_search(&period)
                .ok()
                .and_then(|index| labels.get(index).cloned())
                .unwrap_or_else(|| period.to_string())
        }))
    }
}

/// 取り込んだ`DataFrame`から推定する（Pythonのオブジェクトに触れない部分）。
fn fit_frame(
    frame: &DataFrame,
    columns: &DidColumns,
    options: &DIDOptions,
) -> PyResult<Result<Fitted, FitFailure>> {
    let built = input::build_did_input(frame, columns, options)?;
    Ok(DidEstimator::fit(
        &built.input,
        built.settings.control_group,
        built.settings.anticipation,
        built.settings.relative_time,
        &built.cov_type,
        options.confidence_level,
    )
    .map(|fitted| (fitted, built.label_rows.clone(), built.settings))
    .map_err(|error| FitFailure {
        error,
        label_rows: built.label_rows,
        periods: built.periods,
    }))
}
