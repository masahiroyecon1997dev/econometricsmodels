//! 結果が保持する、`fit()`に渡された`polars.DataFrame`（`source_data`）。
//!
//! `Py<PyAny>`は`Clone`を実装しない（参照カウントの増加にGILが要る）ので、`#[derive(Clone)]`を持つ
//! 結果（FE・RE。FEIVの`first_stage()`が`FEResult`を複製する）が`source_data`を持てるように包む。
//! 複製はDataFrameのコピーではなく参照の追加で、`Python::attach`はGILを既に持つ呼び出し元では何もしない。

use pyo3::prelude::*;

use super::pickle::PickleField;

/// `fit()`に渡された`polars.DataFrame`への参照。
#[derive(Debug)]
pub struct RetainedFrame(pub Py<PyAny>);

impl Clone for RetainedFrame {
    fn clone(&self) -> Self {
        Self(Python::attach(|py| self.0.clone_ref(py)))
    }
}

impl RetainedFrame {
    pub fn bind<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.0.bind(py).clone()
    }
}

impl PickleField for RetainedFrame {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.to_py(py)
    }

    fn from_py(obj: &Bound<'_, PyAny>) -> Option<Self> {
        Py::<PyAny>::from_py(obj).map(Self)
    }
}
