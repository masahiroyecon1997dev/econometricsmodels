//! 観測ごとの値を`polars.Series`としてPythonに返す。
//!
//! `residuals`と`predict()`が`list[float]`ではなく`polars.Series`を返すため、Rustの`Vec<f64>`を
//! Pythonのリストを経由せずに`Series`にする入口をここに置く。名前は`augment()`が付ける列名と
//! 同じにする（`residuals`・`predicted`・`predicted_probability_<code>`）。

use polars::prelude::{NamedFrom, Series};
use pyo3_polars::PySeries;

/// `values`を`name`という名前の`Float64`の`Series`にする（値は複製する）。
pub fn float_series(name: &str, values: &[f64]) -> PySeries {
    PySeries(Series::new(name.into(), values))
}
