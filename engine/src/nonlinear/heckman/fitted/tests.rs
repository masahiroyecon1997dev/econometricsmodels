//! `HeckmanFitted`（予測・的中表・限界効果）のテスト。機能別に子モジュールへ分ける。
//!
//! - `predict.rs`: `predict`・`predict_new_data`・`pred_table`
//! - `marginal_effects.rs`: 限界効果と、そのデルタ法の共分散
//! - `proptests.rs`: property-basedテスト
//!
//! 既定のモデルは`x = [x1, x2]`・`x_select = [x1, z1]`で、`x1`は両方の式、`x2`はアウトカム式だけ、
//! `z1`は選択式だけにある。

mod marginal_effects;
mod predict;
mod proptests;

use crate::nonlinear::heckman::test_support::{Data, generate, input, input_from, options};
use crate::nonlinear::heckman::{
    HeckmanCovType, HeckmanEstimator, HeckmanFitOptions, HeckmanTarget,
};

const TARGETS: [HeckmanTarget; 3] = [
    HeckmanTarget::ExpectedLatent,
    HeckmanTarget::ExpectedSelected,
    HeckmanTarget::ProbSelected,
];

fn data() -> Data {
    generate(1, 200, 0.6, true)
}

fn fit_with(data: &Data, cov_type: HeckmanCovType) -> HeckmanEstimator {
    let fit_options = HeckmanFitOptions {
        cov_type,
        ..options()
    };
    HeckmanEstimator::fit(input(data, true), fit_options).unwrap()
}

/// アウトカム式が切片だけのモデル（`x = []`・`x_select = [x1, z1]`）。
fn fit_intercept_only_outcome(data: &Data) -> HeckmanEstimator {
    let x_select: [(&str, &[f64]); 2] = [("x1", &data.x1), ("z1", &data.z1)];
    HeckmanEstimator::fit(
        input_from(data.y.clone(), &[], data.s.clone(), &x_select, true),
        options(),
    )
    .unwrap()
}
