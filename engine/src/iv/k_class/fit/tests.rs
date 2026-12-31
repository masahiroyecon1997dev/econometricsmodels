//! `fit`のテスト。テーマ別に子モジュールへ分ける。
//!
//! - `basic.rs`: 基本挙動（κの値・getter・丁度識別・重み）
//! - `reference.rs`: 閉形式・独立再計算・他の推定量（2SLS・OLS・CUE）との照合
//! - `validation.rs`: 入力検証・エラー返却・検証順序
//! - `proptests.rs`: property-basedテスト

use super::*;
use crate::iv::common::IvEstimate;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;
use faer::Mat;

mod basic;
mod proptests;
mod reference;
mod validation;

/// テストの生データ。過剰識別（内生変数2個・除外操作変数3個）で、誤差は内生変数と相関する。
pub(super) struct Columns {
    pub(super) y: Vec<f64>,
    pub(super) x1: Vec<f64>,
    pub(super) endog: Vec<Vec<f64>>,
    pub(super) z: Vec<Vec<f64>>,
}

pub(super) const N: usize = 40;

pub(super) fn columns() -> Columns {
    // 周期の異なる三角関数で、乱数に似た決定的な列を作る。
    let wave = |step: f64, phase: f64| -> Vec<f64> {
        (0..N)
            .map(|i| 3.0 * (step * (i as f64) + phase).sin())
            .collect()
    };
    let (x1, u) = (wave(0.71, 0.3), wave(2.13, 1.1));
    let z = vec![wave(1.37, 0.2), wave(2.91, 2.0), wave(0.53, 4.0)];
    let (v1, v2) = (wave(1.91, 0.7), wave(2.47, 3.1));
    let e1: Vec<f64> = (0..N)
        .map(|i| 0.8 * z[0][i] + 0.4 * z[1][i] + 0.5 * u[i] + 0.6 * v1[i])
        .collect();
    let e2: Vec<f64> = (0..N)
        .map(|i| 0.7 * z[2][i] + 0.3 * z[1][i] + 0.3 * u[i] + 0.5 * v2[i])
        .collect();
    let y = (0..N).map(|i| 1.0 + x1[i] + e1[i] - e2[i] + u[i]).collect();
    Columns {
        y,
        x1,
        endog: vec![e1, e2],
        z,
    }
}

/// `columns()`の`IvInput`（切片あり）。`n_instruments`で除外操作変数を先頭から絞る。
/// `IvInput`は`Clone`を持たないので、`fit`のたびに呼ぶ。
pub(super) fn input_with(n_instruments: usize, weights: Option<&[f64]>) -> IvInput {
    let c = columns();
    input_from(&c, n_instruments, weights)
}

pub(super) fn input_from(c: &Columns, n_instruments: usize, weights: Option<&[f64]>) -> IvInput {
    let names = |prefix: &str, m: usize| (1..=m).map(|j| format!("{prefix}{j}")).collect();
    let z = &c.z[..n_instruments];
    match weights {
        None => IvInput::from_columns(
            &c.y,
            std::slice::from_ref(&c.x1),
            vec!["x1".to_string()],
            &c.endog,
            names("e", c.endog.len()),
            z,
            names("z", n_instruments),
            true,
            "y".to_string(),
        ),
        Some(weights) => IvInput::from_columns_weighted(
            &c.y,
            std::slice::from_ref(&c.x1),
            vec!["x1".to_string()],
            &c.endog,
            names("e", c.endog.len()),
            z,
            names("z", n_instruments),
            true,
            "y".to_string(),
            weights,
            "w".to_string(),
        ),
    }
    .unwrap()
}

pub(super) fn input() -> IvInput {
    input_with(3, None)
}

pub(super) fn fit(input: IvInput, spec: KClassSpec, cov_type: CovType) -> KClassEstimator {
    KClassEstimator::fit(input, spec, cov_type, 0.95).unwrap()
}

/// `columns()`のクラスター列（8群）と時系列順（逆順）を使う`cov_type`の一覧。
pub(super) fn all_cov_types() -> Vec<CovType> {
    let groups = (0..N).map(|i| (i % 8).to_string()).collect::<Vec<_>>();
    vec![
        CovType::Classical,
        CovType::Hc0,
        CovType::Hc1,
        CovType::Hc2,
        CovType::Hc3,
        CovType::Hac {
            kernel: HacKernel::Bartlett,
            bandwidth: Some(3.0),
            time_order: (0..N).rev().map(|i| i as f64).collect(),
        },
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&groups)),
        },
    ]
}

pub(super) fn assert_close(actual: f64, expected: f64, rtol: f64, label: &str) {
    let tol = rtol * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual}, expected={expected}"
    );
}

pub(super) fn assert_columns_close(actual: &Mat<f64>, expected: &Mat<f64>, rtol: f64, label: &str) {
    assert_eq!(
        (actual.nrows(), actual.ncols()),
        (expected.nrows(), expected.ncols()),
        "{label}"
    );
    for i in 0..actual.nrows() {
        for j in 0..actual.ncols() {
            assert_close(*actual.get(i, j), *expected.get(i, j), rtol, label);
        }
    }
}
