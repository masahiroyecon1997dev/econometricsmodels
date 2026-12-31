//! Heckmanの標本選択モデル（two-step推定と最尤推定）のPython境界。
//!
//! `engine::nonlinear::heckman`を呼ぶ。`predict()`・`marginal_effects()`等の計算は`engine`の
//! `HeckmanFitted`にあり、ここでは列の抽出と結果の組み立てだけを行う。

mod fit;
mod input;
mod options;
mod result;

pub(crate) use fit::fit;
pub use options::HeckmanOptions;
pub use result::HeckmanResult;
