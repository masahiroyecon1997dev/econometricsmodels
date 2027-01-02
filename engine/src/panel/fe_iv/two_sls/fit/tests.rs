//! `fit`のテスト。テーマ別に子モジュールへ分ける。
//!
//! - `reference.rs`: fixestの`feols(y ~ x1 | 固定効果 | x2 ~ z1 + z2)`との照合（`data.rs`のデータ）
//! - `cov_type.rs`: Driscoll-Kraay（時点でクラスタリングした共分散との恒等式、自由度の境界）
//! - `lsdv.rs`: ダミー変数を明示した2SLS（LSDV）との照合（FWLにより、within変換した2SLSと係数・
//!   共分散が一致する）。不均衡な2-wayと3次元もここで確かめる
//! - `overid.rs`: `cov_type`に追従する過剰識別検定（ダミー変数を明示した2SLSのscore検定、同じ重みの固定効果つきGMM、`None`になる条件）
//! - `sargan.rs`: そのうちのSargan（`cov_type=Classical`。ダミー変数を明示した2SLSでの再計算、`σ̂²`の分母、帰無仮説下のサイズ）
//! - `structure.rs`: 構造残差・R²・固定効果・第一段階・不変性
//! - `weak_instruments.rs`: 弱操作変数診断（ダミーを回帰子に入れたIV本体の診断との照合、`cov_type`別の吸収したパラメータ数、DK）
//! - `wu_hausman.rs`: Wu-Hausman（fixestの補助回帰との照合、ダミー込みの補助回帰での再計算、`None`になる条件）
//! - `validation.rs`: 入力検証・エラー返却・検証順序
//! - `proptests.rs`: 固定効果・行の順序・`y`の尺度についての不変性、ダミー変数を明示した2SLSとの一致

use crate::panel::common::PanelError;
use crate::panel::common::cluster_on_entity;
use crate::panel::fe::{FeCovType, FeEffects, FeEstimator};
use crate::panel::fe_iv::common::FeIvInput;
use crate::panel::fe_iv::two_sls::FeTwoSlsEstimator;

mod cov_type;
mod lsdv;
mod overid;
mod proptests;
mod reference;
mod sargan;
mod structure;
mod validation;
mod weak_instruments;
mod wu_hausman;

pub(super) use crate::panel::fe_iv::common::test_support::{
    N_ENTITIES, all_rows, dummies, entity_labels, input_spec, input_with, one_way_input,
    third_labels, time_labels, two_way_input,
};

// ── 複数のテーマが使うヘルパー ──────────────────────────────────────

pub(super) fn fit(
    input: FeIvInput,
    effects: FeEffects,
    cov_type: FeCovType,
) -> Result<FeTwoSlsEstimator, PanelError> {
    let cov_type = cluster_on_entity(cov_type, &input.index().effect_codes()[0]);
    FeTwoSlsEstimator::fit(input, effects, cov_type, 0.95)
}

/// [`fit`]と同じ推定を、内生変数ごとの第一段階の`FeEstimator`も一緒に返す形で行う。
/// `FeTwoSlsEstimator`は第一段階の推定量を保持しない（`fit_with_first_stages`が呼び出し側へ渡して
/// 手放す）ので、第一段階を確かめるテストはここから受け取る。
pub(super) fn fit_with_stages(
    input: FeIvInput,
    effects: FeEffects,
    cov_type: FeCovType,
) -> Result<(FeTwoSlsEstimator, Vec<FeEstimator>), PanelError> {
    let cov_type = cluster_on_entity(cov_type, &input.index().effect_codes()[0]);
    FeTwoSlsEstimator::fit_with_first_stages(
        input,
        effects,
        cov_type,
        0.95,
        &Default::default(),
        |_, stage| stage,
    )
}

pub(super) fn entity_cluster() -> FeCovType {
    FeCovType::Cluster { groups: None }
}
