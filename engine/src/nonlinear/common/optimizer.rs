//! MLEの数値最適化: ソルバーの共通入口`run_solver`と、自前のNewton・BFGS・L-BFGS。
//!
//! # ファイル構成
//!
//! - `solver.rs`: `run_solver`と`BudgetedProblem`
//! - `newton.rs`: `FaerNewton`
//! - `bfgs.rs`: `FaerBfgs`
//! - `lbfgs.rs`: `FaerLbfgs`
//! - `line_search.rs`: line searchの定数と停滞の判定、`FeasibleRegion`
//! - `linalg.rs`: ソルバーが使う小さな密行列演算
//! - `test_support.rs`: ソルバーのテストが共有する目的関数（`#[cfg(test)]`）

mod bfgs;
mod lbfgs;
mod linalg;
mod line_search;
mod newton;
mod solver;
#[cfg(test)]
mod test_support;

pub(crate) use line_search::FeasibleRegion;
pub use solver::{MAX_DISTANCE_TO_MAXIMUM, SolverOutput, run_solver, run_solver_keeping_problem};
pub(crate) use solver::{
    run_solver_keeping_problem_avoiding_saddles, run_solver_keeping_problem_in_region,
};
