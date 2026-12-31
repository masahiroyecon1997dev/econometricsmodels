//! `fit`を通すテスト（テーマ別）と、複数のテーマが使うヘルパー。

mod basic;
mod convergence;
mod cov_type;
mod proptests;
mod reference;
mod validation;

use super::super::test_support::{baseline_columns, input_from};
use super::super::{MultinomialLogitEstimator, MultinomialLogitInput};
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
    input: MultinomialLogitInput,
    solver: SolverType,
    cov_type: CovType,
) -> Result<MultinomialLogitEstimator, MleError> {
    MultinomialLogitEstimator::fit(input, options(solver, cov_type))
}

pub(super) fn baseline_input() -> MultinomialLogitInput {
    let (y, x) = baseline_columns();
    input_from(&y, &x, true, None)
}

pub(super) fn assert_close(actual: &[f64], expected: &[f64], rtol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= rtol * e.abs().max(1e-12),
            "{what}[{j}]: {a} vs {e} (rel {})",
            (a - e).abs() / e.abs()
        );
    }
}
