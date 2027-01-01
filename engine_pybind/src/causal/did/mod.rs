//! DID（Callaway–Sant'Anna）のオプション・結果と、`engine::causal::did`を呼ぶまでの処理。
//!
//! 引数の組み合わせの検査と列の取り込みは`input`、`*Options`は`options`、結果と事前トレンド検定は
//! `result`。

mod input;
mod options;
mod result;

use engine::causal::did::DidEstimator;
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use crate::causal::common::causal_error_to_pyerr;
pub(crate) use options::DIDOptions;
pub(crate) use result::{DIDResult, PreTrendTestOutput};

use crate::shared::column_extraction::SelectedData;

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
    let (fitted, label_rows, settings) = py.detach(|| fit_frame(&frame, &columns, options))?;
    // 結果に出す時点の値は、元の列から取る（dtypeを変えないため）。
    let periods = source
        .bind(py)
        .call_method1("get_column", (columns.time.as_str(),))?
        .call_method1("gather", (label_rows,))?
        .call_method0("to_frame")?
        .unbind();
    let cluster = options
        .cluster
        .clone()
        .filter(|_| settings.cov_type_name == "cluster");
    DIDResult::new(fitted, periods, settings, cluster)
}

/// 取り込んだ`DataFrame`から推定する（Pythonのオブジェクトに触れない部分）。
fn fit_frame(
    frame: &DataFrame,
    columns: &DidColumns,
    options: &DIDOptions,
) -> PyResult<(DidEstimator, Vec<usize>, input::Settings)> {
    let built = input::build_did_input(frame, columns, options)?;
    let fitted = DidEstimator::fit(
        &built.input,
        built.settings.control_group,
        built.settings.anticipation,
        built.settings.relative_time,
        &built.cov_type,
        options.confidence_level,
    )
    .map_err(causal_error_to_pyerr)?;
    Ok((fitted, built.label_rows, built.settings))
}
