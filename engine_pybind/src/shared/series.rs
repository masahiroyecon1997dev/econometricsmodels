//! 観測ごとの値を`polars.Series`としてPythonに返す。
//!
//! `residuals`と`predict()`が`list[float]`ではなく`polars.Series`を返すため、Rustの`Vec<f64>`を
//! Pythonのリストを経由せずに`Series`にする入口をここに置く。名前は`augment()`が付ける列名と
//! 同じにする（`residuals`・`predicted`・`predicted_probability_<code>`）。

use polars::prelude::{NamedFrom, Series};
use pyo3_polars::PySeries;

use super::augment::RESIDUALS_COLUMN;

/// `values`を`name`という名前の`Float64`の`Series`にする（値は複製する）。結果が持ち続ける値
/// （`residuals`・`fitted_values`）を返すときに使う。呼び出し側が所有する`Vec`は[`float_series_owned`]。
pub fn float_series(name: &str, values: &[f64]) -> PySeries {
    PySeries(Series::new(name.into(), values))
}

/// `values`を複製せずに`name`という名前の`Float64`の`Series`にする（`Vec`を渡す）。
pub fn float_series_owned(name: &str, values: Vec<f64>) -> PySeries {
    PySeries(Series::new(name.into(), values))
}

/// `None`をnullにして、`name`という名前の`Float64`の`Series`にする（一部の行の値が無い予測値用）。
pub fn optional_float_series(name: &str, values: Vec<Option<f64>>) -> PySeries {
    PySeries(Series::new(name.into(), values))
}

/// 結果が持つ残差を、`augment()`の列名と同じ名前（`residuals`）の`Series`にする。
pub fn residuals_series(residuals: &[f64]) -> PySeries {
    float_series(RESIDUALS_COLUMN, residuals)
}
