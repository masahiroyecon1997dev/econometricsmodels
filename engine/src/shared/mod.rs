//! 複数の系統（`linear`/`panel`/`iv`/`nonlinear`）が共有するコード。
//!
//! 「何をするコードか」（共分散行列・検定・最小二乗・入力検証・推論統計量等）で分け、どの系統が
//! 使うかでは分けない（利用側は手法の追加で変わるため）。各系統の`common.rs`（系統内で共有する
//! ロジック）とは別。
//!
//! `engine_pybind`から使うモジュール（`cov_rank`・`error`・`error_catalog`・`group_codes`・`kernel`・`parallelism`）のみ`pub`、
//! engine内部だけで使うものは`pub(crate)`。

pub mod cov_rank;
pub mod error;
pub mod error_catalog;
pub mod group_codes;
pub mod kernel;
pub mod overid_kind;
pub mod parallelism;

pub(crate) mod alternating_projections;
pub(crate) mod avx_state;
pub(crate) mod covariance;
pub(crate) mod design_matrix;
pub(crate) mod effective_f;
pub(crate) mod gmm;
pub(crate) mod gmm_c_statistic;
pub(crate) mod gmm_cue;
pub(crate) mod gmm_iteration;
pub(crate) mod gmm_overid;
pub(crate) mod gmm_weight;
pub(crate) mod gmm_windmeijer;
pub(crate) mod goodness_of_fit;
pub(crate) mod inference;
pub(crate) mod instrumental_variables;
pub(crate) mod kleibergen_paap;
pub(crate) mod large_df;
pub(crate) mod least_squares;
pub(crate) mod linear_algebra;
pub(crate) mod linear_program;
pub(crate) mod noncentral_chi_squared;
pub(crate) mod normal;
pub(crate) mod orthonormal;
pub(crate) mod score_covariance;
pub(crate) mod stock_yogo;
#[cfg(test)]
pub(crate) mod test_timeout;
pub(crate) mod validation;
pub(crate) mod wald;
pub(crate) mod weak_instruments;
