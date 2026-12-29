//! `augment()`（ソースデータに予測値の列を付加したDataFrameを返す）の共通処理。
//!
//! OLS/WLS/Logit/Probit/Tobit/MultinomialLogit/OrderedLogit/OrderedProbit/Heckmanの`augment()`に共通する、列名衝突の検査→列の付加→
//! `DataFrame`化の手順をここに置く。順序モデル・多項ロジットはカテゴリごとの列を一度に足す。

use engine::shared::error_catalog::{ErrorCode, ParamValue};
use polars::prelude::{NamedFrom, Series};
use pyo3::prelude::*;
use pyo3_polars::PySeries;

use super::errors::{internal_error, user_error};

/// `augment()`が足す残差の列の名前。
pub const RESIDUALS_COLUMN: &str = "residuals";

/// `source`に残差を`"residuals"`列として付加した`polars.DataFrame`を返す（IV・FE・FEIV・REの`augment()`）。
///
/// # Errors
/// [`append_predicted_columns`]と同じ（`source`が既に`"residuals"`列を持つと`ValidationError`）。
pub fn append_residuals(source: &Bound<'_, PyAny>, residuals: &[f64]) -> PyResult<Py<PyAny>> {
    append_predicted_column(source, RESIDUALS_COLUMN, residuals.to_vec())
}

/// `source`（Pythonの`polars.DataFrame`）に`values`を`column_name`という名前の新しい列として
/// 付加した、新しい`polars.DataFrame`を返す。元の列と行の順序は保たれる。
///
/// [`append_predicted_columns`]の1列の場合。
///
/// # Errors
/// [`append_predicted_columns`]と同じ。
pub fn append_predicted_column(
    source: &Bound<'_, PyAny>,
    column_name: &str,
    values: Vec<f64>,
) -> PyResult<Py<PyAny>> {
    append_predicted_columns(source, vec![(column_name.to_string(), values)])
}

/// `source`（Pythonの`polars.DataFrame`）に、`columns`の各`(名前, 値)`を新しい列として与えた順に
/// 付加した、新しい`polars.DataFrame`を返す。元の列と行の順序は保たれる。
///
/// `source`はユーザーが渡したデータの浅いコピー（`SelectedData::source`か、結果が保持する
/// `source_data`）で、推定に使わない列（取り込めないdtypeの列を含む）もそのまま残る。利用者の
/// オブジェクトそのものを渡さない（値を計算してから足すまでの間に他のスレッドがその場で書き換えると、
/// 行の対応が崩れる）。呼び出し側は、値を`source`自身から計算した値（`new_data`指定時）か、
/// `source`と同じ`fit()`呼び出しの同じ観測数に由来するペア（学習データと適合値・予測値、
/// `new_data=None`時）として渡す。どちらも長さが一致することが構築上保証されるため、長さの
/// 不一致は呼び出し側の不具合を意味し、入力の誤りではない。
///
/// 列名の衝突は、どの列も足す前に全て調べる（一部の列だけを足した状態を作らない）。
///
/// # Errors
/// - `source`が既に`columns`のどれかと同じ名前の列を持つ場合は`ValidationError`
///   （`AUGMENT_COLUMN_EXISTS`。`column`は`columns`の順で最初に衝突した名前。黙って上書きしない）。
/// - 値の長さが`source.height`と異なる場合は`ComputationError`（上記の通り通常は到達しない。
///   Pythonの`PanicException`にせず通常の例外として返すため`Result`にしている）。
pub fn append_predicted_columns(
    source: &Bound<'_, PyAny>,
    columns: Vec<(String, Vec<f64>)>,
) -> PyResult<Py<PyAny>> {
    let columns = columns
        .into_iter()
        .map(|(name, values)| {
            let series = Series::new(name.as_str().into(), values);
            (name, series)
        })
        .collect();
    append_columns(source, columns)
}

/// [`append_predicted_column`]の、値の無い行（`None`）がnullになる版。
///
/// # Errors
/// [`append_predicted_columns`]と同じ。
pub fn append_optional_predicted_column(
    source: &Bound<'_, PyAny>,
    column_name: &str,
    values: Vec<Option<f64>>,
) -> PyResult<Py<PyAny>> {
    let series = Series::new(column_name.into(), values);
    append_columns(source, vec![(column_name.to_string(), series)])
}

/// [`append_predicted_columns`]の本体。`columns`は（列名, その名前の`Series`）。
fn append_columns(
    source: &Bound<'_, PyAny>,
    columns: Vec<(String, Series)>,
) -> PyResult<Py<PyAny>> {
    let existing: Vec<String> = source.getattr("columns")?.extract()?;
    if let Some((name, _)) = columns
        .iter()
        .find(|(name, _)| existing.iter().any(|e| e == name))
    {
        return Err(user_error(
            ErrorCode::AugmentColumnExists,
            vec![("column", ParamValue::from(name.as_str()))],
        ));
    }
    let height: usize = source.getattr("height")?.extract()?;
    if let Some((name, values)) = columns.iter().find(|(_, values)| values.len() != height) {
        return Err(internal_error(format!(
            "cannot append column '{name}' with {} values to data with {height} rows",
            values.len(),
        )));
    }
    let series: Vec<PySeries> = columns
        .into_iter()
        .map(|(_, series)| PySeries(series))
        .collect();
    Ok(source.call_method1("with_columns", (series,))?.unbind())
}
