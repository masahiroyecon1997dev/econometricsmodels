//! `fit`を通すテスト。

mod basic;
mod proptests;
mod reference;
mod validation;

use super::*;
use crate::causal::did::test_support::Columns;

/// 個体を独立とみなし、never-treatedを対照にして95%で推定する。
pub(super) fn fit_default(columns: &Columns) -> Result<DidEstimator, CausalError> {
    DidEstimator::fit(
        &columns.input()?,
        ControlGroup::NeverTreated,
        0,
        &CovType::Robust,
        0.95,
    )
}
