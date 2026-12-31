//! 複数の系統（`linear`/`nonlinear`/`iv`/`panel`）が共有するコード。
//!
//! 「何をするコードか」（DataFrameからの列抽出・入力検証・オプション値の取り出し・例外クラス・結果DataFrameの構築・
//! `faer::Mat`から`Vec`への変換）で分け、どの系統が使うかでは分けない（`engine/src/shared/`と同じ方針）。

pub(crate) mod augment;
pub(crate) mod catalog_export;
pub(crate) mod column_error;
pub(crate) mod column_extraction;
pub(crate) mod errors;
pub(crate) mod hac_kernel;
pub(crate) mod mat_conversion;
pub(crate) mod option_repr;
pub(crate) mod option_values;
pub(crate) mod pickle;
pub(crate) mod retained_frame;
pub(crate) mod series;
pub(crate) mod validation;
