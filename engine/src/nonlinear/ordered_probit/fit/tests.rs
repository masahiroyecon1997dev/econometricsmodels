//! `fit`を通すテスト（テーマ別）と、複数のテーマが使うヘルパー。

mod basic;
mod convergence;
mod cov_type;
mod proptests;
mod reference;
mod validation;

use super::super::OrderedProbitEstimator;
use super::super::OrderedProbitInput;
use super::super::test_support::simulated_input;
use crate::nonlinear::common::{CovType, MleError, MleFitOptions, SolverType};

/// 既定の設定（`solver`の既定の`tol`、`raise_on_non_convergence=true`、信頼水準0.95）。
pub(super) fn options(solver: SolverType, cov_type: CovType) -> MleFitOptions {
    MleFitOptions {
        solver,
        max_iter: 35,
        tol: if solver == SolverType::Newton {
            1e-6
        } else {
            1e-8
        },
        raise_on_non_convergence: true,
        cov_type,
        confidence_level: 0.95,
    }
}

pub(super) fn fit(
    input: OrderedProbitInput,
    solver: SolverType,
    cov_type: CovType,
) -> Result<OrderedProbitEstimator, MleError> {
    OrderedProbitEstimator::fit(input, options(solver, cov_type))
}

/// n=800・k=3・K=4の正規潜在変数のデータ（`x2`は平均3で中心化の効果が出る）。傾き・列の平均・seedは
/// OrderedLogitの`baseline_input`と同じで、閾値だけ、誤差の分散が小さい正規分布でもカテゴリの度数が
/// 偏らない値（222・223・205・150）にしてある。参照値（statsmodels）は`reference.rs`。
pub(super) fn baseline_input() -> OrderedProbitInput {
    simulated_input(
        800,
        &[0.8, -0.5, 1.2],
        &[0.0, 3.0, -1.0],
        &[-3.5, -2.5, -1.5],
        1,
        7,
    )
}

/// `y`・`x`を列で渡して入力を作る（列名は`x1`, `x2`, …）。
pub(super) fn input_from(y: &[f64], x_columns: Vec<Vec<f64>>) -> OrderedProbitInput {
    let names = (1..=x_columns.len()).map(|j| format!("x{j}")).collect();
    OrderedProbitInput::from_columns(y, &x_columns, names, "y".to_string()).unwrap()
}
