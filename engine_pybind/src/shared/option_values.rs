//! 推定オプション（`#[pyclass]`の`*Options`）の数値・文字列・真偽値フィールドを厳密に取り出すユーティリティ。
//!
//! PyO3の標準の`i64`/`f64`抽出には2つの問題がある。
//! - `bool`が整数・実数として通る（`max_iter=True`が1、`tol=True`が1.0になる）。`bool`を
//!   数値として渡す意図はないため、型の誤りとして`TypeError`にする。
//! - `i64`に収まらない巨大な整数が`OverflowError`になる。値の誤りは`ValidationError`で
//!   報告したいため、符号に応じて`i64::MIN`/`i64::MAX`に飽和させ、各手法の範囲検査
//!   （`base_category`はデータの値、`max_iter`は`1..=10000`等）に到達させる。この変換自体は固定の
//!   上限を持たない。実数も同様に`±inf`に飽和させる。
//!
//! 真偽値のオプションは、受け付ける値をPyO3の標準の`bool`抽出と同じにしたまま、型の誤りの
//! メッセージに引数名を含めるためにここを通す。
//!
//! 文字列のオプションを種類（enum）にする`parse_choice`もここに置く（受け付ける名前と`allowed`を
//! 1つの表から作る）。
//!
//! 型の誤り（`bool`・文字列・`None`等）は`TypeError`、値の誤り（範囲外・NaN・巨大な値・未知の
//! 選択肢）は`ValidationError`（`fit()`時の検査）という分担にしている。文字列のオプション
//! （`cov_type`・`cluster`等）も、型の誤りのメッセージを`fit()`の列名引数と同じ形式にする。
//!
//! コンストラクタの引数は`#[pyo3(from_py_with = ...)]`、属性の代入は手書きの
//! `#[setter]`でこのモジュールの関数を通す（`#[pyo3(get, set)]`の自動生成の
//! setterは標準の抽出を使うため）。メッセージに引数名を含めるため、フィールドごとの
//! 名前付きラッパー（`*_arg`）を`arg_extractors!`で生成している。

use pyo3::PyClass;
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use super::column_extraction::{extract_column_list, extract_column_name, type_name_of};
use super::errors::unknown_option_value;

/// 文字列のオプションを、大文字小文字を区別せず`choices`の名前と照合して対応する値にする。
///
/// `choices`の名前は正規形（小文字）で、別名は受け付けない。エラーに載せる`allowed`も
/// `choices`から作るので、受け付ける値と表示する値が食い違わない。
///
/// # Errors
/// どの名前にも一致しない場合は`ValidationError`（`UNKNOWN_OPTION_VALUE`）。
pub(crate) fn parse_choice<T: Copy>(
    option: &'static str,
    value: &str,
    choices: &[(&'static str, T)],
) -> PyResult<T> {
    debug_assert!(
        choices
            .iter()
            .enumerate()
            .all(|(i, (name, _))| *name == name.to_lowercase()
                && choices[..i].iter().all(|(earlier, _)| earlier != name)),
        "choice names must be unique and lowercase: {:?}",
        allowed_names(choices)
    );
    let lowered = value.to_lowercase();
    choices
        .iter()
        .find(|(name, _)| *name == lowered)
        .map(|&(_, choice)| choice)
        .ok_or_else(|| unknown_option_value(option, value, &allowed_names(choices)))
}

/// `choices`の名前を、表の並びのまま返す（エラーの`allowed`に載せる値）。
pub(crate) fn allowed_names<T>(choices: &[(&'static str, T)]) -> Vec<&'static str> {
    choices.iter().map(|&(name, _)| name).collect()
}

/// 手法の`*Options`オブジェクト（`OLSOptions`等）を取り出す。
///
/// 別の手法の`*Options`や`int`等を渡す誤りは、PyO3の自動の抽出に任せると引数名を含まない
/// メッセージになるため、他の引数と同じ形式の`TypeError`にする（`#[pyfunction]`の引数型を
/// `&Bound<PyAny>`にしてこの関数で取り出す。`check_dataframe`と同じ構成）。
///
/// # Errors
/// `T`のインスタンスでなければ`TypeError`（引数名・期待するクラス・実際の型を含む）。
pub fn extract_options<T>(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<T>
where
    T: PyClass + Clone,
{
    match ob.cast::<T>() {
        Ok(options) => Ok(options.borrow().clone()),
        Err(_) => Err(PyTypeError::new_err(format!(
            "{name} must be an instance of {}, got {}.",
            <T as PyClass>::NAME,
            type_name_of(ob)
        ))),
    }
}

/// `ob`が真偽値（Pythonの`bool`、またはNumPyの`numpy.bool_`）なら`TypeError`にする。
///
/// `bool`は`int`のサブクラスで標準の抽出を通ってしまう。`numpy.bool_`は`bool`のサブクラス
/// ではなく、整数としては`__index__`が無いため拒否されるが、実数としては`__float__`経由で
/// 通ってしまう（`tol=np.True_`が`1.0`になる）ため、型名で明示的に拒否する。NumPyを
/// importせずに済むよう、型の完全修飾名（NumPy 2は`numpy.bool`、1系は`numpy.bool_`）で判定する。
fn reject_bool(ob: &Bound<'_, PyAny>, name: &str, expected: &str) -> PyResult<()> {
    let type_name = type_name_of(ob);
    if ob.is_instance_of::<PyBool>() || matches!(type_name.as_str(), "numpy.bool" | "numpy.bool_") {
        return Err(PyTypeError::new_err(format!(
            "{name} must be {expected}, got {type_name}."
        )));
    }
    Ok(())
}

/// 整数のオプション値を`i64`として取り出す。
///
/// # Errors
/// - `bool`・整数でない値（`float`・`str`・`None`等）は`TypeError`
/// - `i64`に収まらない巨大な整数は、エラーにせず`i64::MIN`/`i64::MAX`に飽和させる
pub fn extract_strict_int(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<i64> {
    reject_bool(ob, name, "an int")?;
    match ob.extract::<i64>() {
        Ok(value) => Ok(value),
        Err(err) if err.is_instance_of::<PyOverflowError>(ob.py()) => {
            // `PyOverflowError`は整数が`i64`に収まらないときだけ送出される。符号で飽和させる。
            if ob.lt(0)? {
                Ok(i64::MIN)
            } else {
                Ok(i64::MAX)
            }
        }
        Err(_) => Err(PyTypeError::new_err(format!(
            "{name} must be an int, got {}.",
            type_name_of(ob)
        ))),
    }
}

/// 実数のオプション値を`f64`として取り出す（整数も受け付ける）。
///
/// # Errors
/// - `bool`・数値でない値（`str`・`None`等）は`TypeError`
/// - `f64`で表せない巨大な整数は`±inf`に飽和させる（範囲検査が拒否する）
pub fn extract_strict_float(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    reject_bool(ob, name, "a real number")?;
    match ob.extract::<f64>() {
        Ok(value) => Ok(value),
        Err(err) if err.is_instance_of::<PyOverflowError>(ob.py()) => {
            if ob.lt(0)? {
                Ok(f64::NEG_INFINITY)
            } else {
                Ok(f64::INFINITY)
            }
        }
        Err(_) => Err(PyTypeError::new_err(format!(
            "{name} must be a real number, got {}.",
            type_name_of(ob)
        ))),
    }
}

/// 真偽値のオプション値を`bool`として取り出す。受け付ける値はPyO3の`bool`の抽出と同じで、
/// Pythonの`bool`とNumPyの`numpy.bool_`だけ（`1`・`0`等の真偽値として評価できる値は拒否する）。
///
/// # Errors
/// 真偽値でなければ`TypeError`（引数名・実際の型を含む）。
pub fn extract_strict_bool(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    ob.extract::<bool>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a bool, got {}.", type_name_of(ob)))
    })
}

/// `None`を許す真偽値のオプション値。`None`は`None`のまま返す。
pub fn extract_strict_opt_bool(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<bool>> {
    if ob.is_none() {
        return Ok(None);
    }
    extract_strict_bool(ob, name).map(Some)
}

/// `None`を許す整数のオプション値。`None`は`None`のまま返す。
pub fn extract_strict_opt_int(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<i64>> {
    if ob.is_none() {
        return Ok(None);
    }
    extract_strict_int(ob, name).map(Some)
}

/// `None`を許す実数のオプション値。`None`は`None`のまま返す。
pub fn extract_strict_opt_float(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<f64>> {
    if ob.is_none() {
        return Ok(None);
    }
    extract_strict_float(ob, name).map(Some)
}

/// 文字列のオプション値（`cov_type`・`solver`等の選択肢を表す文字列）を取り出す。
///
/// 値の検証（未知の選択肢）は`fit()`で行い`ValidationError`にする。ここでは型だけを見る。
///
/// # Errors
/// `str`でなければ`TypeError`（引数名・実際の型を含む）。
pub fn extract_strict_text(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    ob.extract::<String>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a str, got {}.", type_name_of(ob)))
    })
}

/// `None`を許す、列名を表す文字列のオプション値（`cluster`・`hac_time`・`dk_time`）。
/// `fit()`の列名引数（`extract_column_name`）と同じ形式のメッセージにする。
///
/// # Errors
/// `None`でも`str`でもなければ`TypeError`。
pub fn extract_strict_opt_column(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<String>> {
    if ob.is_none() {
        return Ok(None);
    }
    extract_column_name(ob, name).map(Some)
}

/// `None`を許す文字列のオプション値（`gmm_type`・`gmm_weight_type`・`hac_kernel`・`dk_kernel`）。
pub fn extract_strict_opt_text(ob: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<String>> {
    if ob.is_none() {
        return Ok(None);
    }
    extract_strict_text(ob, name).map(Some)
}

/// `#[pyo3(from_py_with = ...)]`に渡す、フィールド名入りの抽出関数を生成する。
macro_rules! arg_extractors {
    ($($fn_name:ident => $extract:ident($label:literal) -> $ty:ty;)*) => {
        $(
            pub fn $fn_name(ob: &Bound<'_, PyAny>) -> PyResult<$ty> {
                $extract(ob, $label)
            }
        )*
    };
}

arg_extractors! {
    confidence_level_arg => extract_strict_float("confidence_level") -> f64;
    hac_bandwidth_arg => extract_strict_opt_float("hac_bandwidth") -> Option<f64>;
    hac_kernel_arg => extract_strict_opt_text("hac_kernel") -> Option<String>;
    max_iter_arg => extract_strict_int("max_iter") -> i64;
    tol_arg => extract_strict_opt_float("tol") -> Option<f64>;
    lower_arg => extract_strict_opt_float("lower") -> Option<f64>;
    upper_arg => extract_strict_opt_float("upper") -> Option<f64>;
    gmm_max_iter_arg => extract_strict_opt_int("gmm_max_iter") -> Option<i64>;
    gmm_tol_arg => extract_strict_opt_float("gmm_tol") -> Option<f64>;
    kappa_arg => extract_strict_opt_float("kappa") -> Option<f64>;
    fuller_alpha_arg => extract_strict_opt_float("fuller_alpha") -> Option<f64>;
    dk_bandwidth_arg => extract_strict_opt_float("dk_bandwidth") -> Option<f64>;
    dk_kernel_arg => extract_strict_opt_text("dk_kernel") -> Option<String>;
    cov_type_arg => extract_strict_text("cov_type") -> String;
    variance_method_arg => extract_strict_text("variance_method") -> String;
    solver_arg => extract_strict_text("solver") -> String;
    estimator_arg => extract_strict_text("estimator") -> String;
    gmm_weight_type_arg => extract_strict_opt_text("gmm_weight_type") -> Option<String>;
    gmm_type_arg => extract_strict_opt_text("gmm_type") -> Option<String>;
    cluster_arg => extract_strict_opt_column("cluster") -> Option<String>;
    covariates_arg => extract_column_list("covariates") -> Vec<String>;
    hac_time_arg => extract_strict_opt_column("hac_time") -> Option<String>;
    weight_arg => extract_strict_opt_column("weight") -> Option<String>;
    dk_time_arg => extract_strict_opt_column("dk_time") -> Option<String>;
    include_intercept_arg => extract_strict_bool("include_intercept") -> bool;
    base_category_arg => extract_strict_opt_int("base_category") -> Option<i64>;
    raise_on_non_convergence_arg => extract_strict_bool("raise_on_non_convergence") -> bool;
    windmeijer_arg => extract_strict_bool("windmeijer") -> bool;
    null_model_arg => extract_strict_bool("null_model") -> bool;
    control_group_arg => extract_strict_text("control_group") -> String;
    anticipation_arg => extract_strict_int("anticipation") -> i64;
    relative_time_arg => extract_strict_text("relative_time") -> String;
    repeated_cross_section_arg => extract_strict_bool("repeated_cross_section") -> bool;
    opt_raise_on_non_convergence_arg =>
        extract_strict_opt_bool("raise_on_non_convergence") -> Option<bool>;
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHOICES: &[(&str, u8)] = &[("alpha", 1), ("beta", 2)];

    /// `unwrap()`/`expect()`は使わない：`PyErr`の`Debug`実装はGIL取得を要求し、GIL未初期化の
    /// この環境では二重パニックを起こす（`docs/spec/nonlinear-common.md`10章「テストの制約」参照）。
    #[test]
    fn parse_choice_is_case_insensitive_and_returns_the_matching_value() {
        assert!(matches!(parse_choice("opt", "alpha", CHOICES), Ok(1)));
        assert!(matches!(parse_choice("opt", "BeTa", CHOICES), Ok(2)));
    }

    #[test]
    fn allowed_names_keeps_the_order_of_the_table() {
        assert_eq!(allowed_names(CHOICES), vec!["alpha", "beta"]);
    }

    #[test]
    fn parse_choice_rejects_unknown_values_and_partial_names() {
        for value in ["", "gamma", "alph", "alpha ", "al-pha"] {
            assert!(parse_choice("opt", value, CHOICES).is_err(), "{value:?}");
        }
    }
}
