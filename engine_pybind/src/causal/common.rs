//! 因果推論の系統で共有するロジック。

use engine::causal::common::CausalError;
use pyo3::PyErr;

use crate::shared::errors::to_pyerr;

/// `engine`の`CausalError`を`PyErr`にする。
pub(crate) fn causal_error_to_pyerr(err: CausalError) -> PyErr {
    to_pyerr(&err)
}
