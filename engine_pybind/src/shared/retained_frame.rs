//! 結果が保持する、`fit()`に渡された`polars.DataFrame`（`source_data`）。
//!
//! `Py<PyAny>`は`Clone`を実装しない（参照カウントの増加にGILが要る）ので、`#[derive(Clone)]`を持つ
//! 結果（OLS・WLS・FE・RE。IV・FEIVの`first_stage()`が第一段階の結果を複製する）が`source_data`を
//! 持てるように包む。
//! 複製はDataFrameのコピーではなく参照の追加で、`Python::attach`はGILを既に持つ呼び出し元では何もしない。
//!
//! **`Clone`はGILを持つ側でだけ使う**（`first_stage()`・pickleの`to_py`/`from_py`）。`py.detach`の
//! クロージャの中や、インタプリタが無い単体テストでこの型（またはこれを持つ結果）を複製しない:
//! `Python::attach`が再びGILを取りに行き、デッドロックやpanicになりうる。コンパイラはこれを止めない。

use pyo3::prelude::*;

use super::errors::internal_error;
use super::pickle::PickleField;

/// `fit()`に渡された`polars.DataFrame`への参照。
#[derive(Debug)]
pub struct RetainedFrame(pub Py<PyAny>);

impl Clone for RetainedFrame {
    fn clone(&self) -> Self {
        Self(Python::attach(|py| self.0.clone_ref(py)))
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

/// 結果が保持する元のデータ（`fit()`に渡された`polars.DataFrame`）を取り出す。`fit`が必ず付けるので、
/// `None`なら到達不能な状態として`INTERNAL_ERROR`（`owner`は結果の型名で、メッセージに入る）。
/// OLS・WLS・IV・FE・FEIV・REの`augment()`と、OLS・WLS・IV・FEIVの診断が共有する。
pub fn retained_source<'py>(
    source: Option<&Py<PyAny>>,
    py: Python<'py>,
    owner: &str,
) -> PyResult<Bound<'py, PyAny>> {
    source
        .map(|source| source.bind(py).clone())
        .ok_or_else(|| internal_error(format!("{owner} without its training data")))
}
