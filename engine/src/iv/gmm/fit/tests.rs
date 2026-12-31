//! `fit`のテスト。テーマ別に子モジュールへ分ける。
//!
//! - `basic.rs`: 基本挙動（既知の係数の復元・適合度・getter・成功する完全適合や定数のyなど）
//! - `validation.rs`: 入力検証・エラー返却（完全適合・定数のyをエラーとして返すものを含む）・検証順序
//! - `cue.rs`: 連続更新GMM（`GmmType::Cue`。Hansen J・収束・丁度識別・検証・Windmeijerとの排他）
//! - `iteration.rs`: 反復GMM（`gmm_type`・`gmm_max_iter`・`gmm_tol`・収束・非収束）
//! - `weight_validation.rs`: 重み行列の入力検証・エラー返却・クラスター数の境界（受理する側を含む）
//! - `weight_robust_hac.rs`: ロバスト重み・HAC重み（ラグの解決・時間順序・手計算との照合）
//! - `weight_cluster.rs`: クラスター重み（クラスター数と操作変数の数・モーメント共分散）
//! - `wu_hausman.rs`: Wu-Hausman内生性検定（2SLSとの一致・第一段階の残差の受け渡し・補助回帰だけの失敗）
//! - `windmeijer.rs`: Windmeijer補正（`fit`への配線・丁度識別で補正が0・`cov_type`との対応・適用できない組み合わせの拒否）
//! - `proptests.rs`: property-basedテスト

use crate::iv::common::IvError;
use crate::iv::common::IvInput;
use crate::iv::gmm::GmmEstimator;
use crate::iv::gmm::GmmType;
use crate::iv::gmm::WeightType;
use crate::iv::gmm::test_support::*;
use crate::linear::ols::CovType;
use crate::shared::group_codes::GroupCodes;

mod basic;
mod cue;
mod iteration;
mod proptests;
mod validation;
mod weight_cluster;
mod weight_robust_hac;
mod weight_validation;
mod windmeijer;
mod wu_hausman;

// ── 複数のテーマが使うヘルパー ──────────────────────────────────────

/// `weight_type=Cluster`の重み行列`S`（l×l）のクラスター数`g`と全操作変数数`l`の
/// テスト用ヘルパー。`n_instruments`本の操作変数（`z1`のみ／`z1,z2`）で、
/// `g`個のクラスターに`i % g`で割り当てて`fit`し結果を返す。
pub(super) fn fit_cluster_weighted(
    n_instruments: usize,
    g: usize,
) -> Result<GmmEstimator, IvError> {
    fit_cluster_weighted_with(n_instruments, g, |weight| GmmType::TwoStep { weight })
}

/// [`fit_cluster_weighted`]を、重みから作る任意の`gmm_type`で行う。
pub(super) fn fit_cluster_weighted_with(
    n_instruments: usize,
    g: usize,
    gmm_type: impl FnOnce(WeightType) -> GmmType,
) -> Result<GmmEstimator, IvError> {
    let (y, x_endog, z1, z2) = heteroskedastic_test_columns();
    let n = y.len();
    let groups: Vec<String> = (0..n).map(|i| format!("g{}", i % g)).collect();
    let (instruments, names) = if n_instruments == 1 {
        (vec![z1], vec!["z1".to_string()])
    } else {
        (vec![z1, z2], vec!["z1".to_string(), "z2".to_string()])
    };
    let input = IvInput::from_columns(
        &y,
        &[],
        vec![],
        std::slice::from_ref(&x_endog),
        vec!["endog1".to_string()],
        &instruments,
        names,
        true,
        "y".to_string(),
    )
    .unwrap();
    GmmEstimator::fit(
        input,
        gmm_type(WeightType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&groups)),
        }),
        true,
        CovType::Classical,
        0.95,
    )
}
