//! `iv`系統（2SLS/GMM）で共有するエラー型・入力データ構造・第一段階回帰・入力の検証。
//!
//! `nonlinear/common.rs`（`MleError`に加え`CovType`/`run_solver`等の共有ロジックも
//! 保持する）と同じ位置づけで、`iv`系統でも「エラー型のみのファイル」にせず、
//! 2SLS/GMMの両方が使う共有ロジックをここに集約する。
//!
//! このファイルは公開パス（`crate::iv::common::*`）を保つ再エクスポートだけを持ち、中身は
//! `common/`の子モジュールに役割別に置く: `error.rs`（`IvError`）・`input.rs`（`IvInput`と
//! 列変換ヘルパー）・`validation.rs`（`fit()`冒頭の入力検証）・`first_stage.rs`（第一段階回帰と
//! 部分F統計量）・`weak_instruments.rs`（Cragg-Donald・Kleibergen-Paap・有効F）・
//! `wu_hausman.rs`（Wu-Hausman内生性検定。2SLSとGMMが共有）・`estimate.rs`（`IvEstimate`）・`proptest_support.rs`（`#[cfg(test)]`の
//! property-basedテスト用ケース生成器）。

mod error;
mod estimate;
mod first_stage;
mod input;
mod k_class_spec;
#[cfg(test)]
pub(crate) mod proptest_support;
mod second_stage;
mod validation;
mod weak_instruments;
mod wu_hausman;

pub use crate::shared::effective_f::{EffectiveF, PatnaikCriticalValue};
pub use crate::shared::kleibergen_paap::RankTest;
pub use error::IvError;
pub use estimate::IvEstimate;
pub use first_stage::{
    FirstStageOutput, FirstStageResult, compute_first_stage, compute_first_stage_with,
};
pub use input::IvInput;
#[cfg(test)]
pub(crate) use input::mat_to_columns;
pub(crate) use input::{
    hcat, mat_column_slices, mat_column_to_vec, ols_input_from_iv_columns,
    without_baked_in_intercept,
};
pub use k_class_spec::KClassSpec;
pub(crate) use second_stage::{
    SecondStageData, overall_slope_test, residuals_on_original_scale, second_stage_data,
    structural_total_sum_of_squares,
};
pub use validation::validate_iv_fit_inputs;
pub use weak_instruments::{
    CraggDonald, KleibergenPaap, StockYogoCriticalValues, compute_cragg_donald,
    compute_effective_f, compute_kleibergen_paap,
};
pub(crate) use wu_hausman::wu_hausman_test;
