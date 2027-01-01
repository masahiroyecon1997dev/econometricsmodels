//! `panel`系統（FE/RE/FEIV）で共有する部品（エラー型・パネル索引・時点・変換・検証・共分散行列）の入口。
//!
//! # エラー型`PanelError`の方針
//!
//! `LeastSquaresError`（`engine::linear::common`）・`MleError`（`engine::nonlinear::common`）・
//! `IvError`（`engine::iv::common`）の前例に倣い、手法ごとに`FeError`/`ReError`等を作らず
//! `PanelError`を共有する（`docs/spec/panel-common.md`4.4節）。各バリアントの意味は`error.rs`の
//! docコメントが正本。
//!
//! - 系統をまたいで共通のもの（`DimensionMismatch`・`InsufficientObservations`等）は
//!   `engine::shared::error::CommonError`にあり、`Common`バリアント経由で保持する。
//! - 最小二乗・Wald検定の失敗を包むバリアント（`WithinRegressionFailed`・`FTestFailed`・
//!   `BetweenRegressionFailed`・`QuasiDemeanedRegressionFailed`等）は、包むエラーの型が同じでも、
//!   対象の計算が違えば別バリアントにする（`#[from]`ではなく変換箇所で`.map_err`する。
//!   `IvError::FirstStageFailed`と同じ判断）。
//!
//! # ファイル構成
//!
//! このファイルは公開する面（再エクスポート）だけを持つ。ロジックは子モジュールに置き、テストは
//! 各ファイルの`mod tests`に置く。
//!
//! - `error.rs`: `PanelError`・`PanelDimension`・`BetweenMeans`
//! - `index.rs`: `PanelIndex`・`EffectNames`
//! - `input.rs`: `PanelInput`（FE・REの入力データ。`FeInput`・`ReInput`はその別名）
//! - `time_keys.rs`: `TimeKeys`
//! - `validation.rs`: 入力の次元検証と、singleton・分散ゼロ・バランス・時間変化の検査
//! - `transform.rs`: 準偏差変換・within変換
//! - `cov_type.rs`: `PanelEffects`・`PanelCovType`
//! - `dummy_leverage.rs`: 密な行列で解く固定効果ダミーのレバレッジ（不均衡な2-way・3次元以上）
//! - `moment_cov.rs`: 固定効果つきGMMのモーメント条件の分散`Ω̂`
//! - `overall_wald.rs`: 直交座標の全体F検定（FEとFE-2SLSが共有）
//! - `cov_params.rs`: cov_type別の共分散行列（Classical・HC・Cluster・Driscoll-Kraay）
//! - `fe_adjustment.rs`: FE固有の補正（フルレバレッジ・fixest流のK・2グループ退化）
//! - `panel_cov.rs`: `panel_cov_params`（cov_typeの振り分け）と`PanelStructure`
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

mod cov_params;
mod cov_type;
mod dummy_leverage;
mod error;
mod fe_adjustment;
mod index;
mod input;
mod moment_cov;
mod overall_wald;
mod panel_cov;
#[cfg(test)]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::cluster_on_entity;
mod time_keys;
mod transform;
mod validation;

pub(crate) use cov_params::{
    panel_classical_cov_params, panel_cluster_cov_params, panel_driscoll_kraay_cov_params,
    resolve_dk_bandwidth, validate_dk_rank, xtx_inverse,
};
pub use cov_type::{PanelCovType, PanelEffects};
pub(crate) use dummy_leverage::check_leverage_dimension;
pub use error::{BetweenMeans, ColumnRole, PanelDimension, PanelError};
pub(crate) use fe_adjustment::{
    DummyLeverageCache, absorbed_parameters, fe_cluster_k_correction, leverage_full,
};
#[cfg(test)]
pub(crate) use index::EffectNames;
pub use index::PanelIndex;
pub use input::PanelInput;
pub(crate) use moment_cov::{
    PanelMoment, PanelMomentInput, panel_moment_covariance, panel_moment_factor,
};
pub(crate) use overall_wald::overall_f_test;
pub(crate) use panel_cov::{
    CovRequirements, PanelCov, PanelCovInput, PanelStructure, check_cov_requirements,
    panel_cov_params,
};
pub use time_keys::TimeKeys;
pub(crate) use transform::{
    TwoWayTheta, WithinTransform, quasi_demean_column, quasi_demean_two_way,
};
pub(crate) use validation::{
    covers_every_combination, ensure_no_constant_columns, ensure_no_singleton_groups,
    ensure_no_zero_variance_columns, time_varying_regressor_indices,
    two_way_time_varying_regressor_indices, validate_column_lengths, validate_confidence_level,
};
