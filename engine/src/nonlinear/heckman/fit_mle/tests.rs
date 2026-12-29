//! `fit_mle`のテスト。テーマ別に子モジュールへ分ける。
//!
//! - `basic.rs`: 係数の並び・尤度の統計量・選択バイアスの検定・予測と限界効果
//! - `reference.rs`: `sampleSelection`の値との照合
//! - `validation.rs`: 入力検証・エラー返却
//! - `convergence.rs`: ソルバー・非収束・分離

mod basic;
mod convergence;
mod reference;
mod validation;

use crate::nonlinear::common::{CovType, MleFitOptions, SolverType};
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::test_support::{Data, generate, input};

/// 参照値の比較に使うオプション（既定より厳しく収束させる）。
pub(super) fn options() -> MleFitOptions {
    MleFitOptions {
        solver: SolverType::Newton,
        max_iter: 100,
        tol: 1e-9,
        raise_on_non_convergence: true,
        cov_type: CovType::Classical,
        confidence_level: 0.95,
    }
}

pub(super) fn data() -> Data {
    generate(1, 200, 0.6, true)
}

pub(super) fn fit(data: &Data) -> HeckmanEstimator {
    HeckmanEstimator::fit_mle(input(data, true), options()).unwrap()
}
