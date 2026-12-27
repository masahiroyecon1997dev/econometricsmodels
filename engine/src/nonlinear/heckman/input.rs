//! `HeckmanInput`（アウトカム式と選択式の入力データ）。

use crate::nonlinear::common::MleError;
use crate::shared::error::CommonError;

/// Heckmanの入力データ。列ごとの`Vec`で持ち、行列は`fit`が作る。
///
/// `y`と`x`は全行の長さで、値が無い（null）行は`None`。選択された行は全て`Some`でなければならず、
/// 呼び出し側（`engine_pybind`）が検査する。選択されない行の`y`は使わない。選択されない行の`x`は
/// 推定には使わないが、予測のために保持する。
#[derive(Debug)]
pub struct HeckmanInput {
    pub(super) y: Vec<Option<f64>>,
    pub(super) x_columns: Vec<Vec<Option<f64>>>,
    pub(super) x_names: Vec<String>,
    pub(super) selected: Vec<f64>,
    pub(super) x_select_columns: Vec<Vec<f64>>,
    pub(super) x_select_names: Vec<String>,
    pub(super) include_intercept: bool,
    pub(super) dep_var_name: String,
    pub(super) selected_name: String,
}

impl HeckmanInput {
    /// 列からHeckmanの入力を組み立てる。`include_intercept`は両方の式に効き、切片の列は`fit`が足すので
    /// `x_columns`・`x_select_columns`には含めない。`selected`の値（0/1）の検査は`fit`が行う。
    ///
    /// # Errors
    /// いずれかの列の長さが`selected`と異なる場合は`CommonError::DimensionMismatch`。
    ///
    /// # パニックについて
    /// 列名の数と列の数が一致しない場合は`debug_assert!`でパニックする（呼び出し側の実装バグでしか
    /// 起こらない内部契約）。
    #[allow(clippy::too_many_arguments)]
    pub fn from_columns(
        y: Vec<Option<f64>>,
        x_columns: Vec<Vec<Option<f64>>>,
        x_names: Vec<String>,
        selected: Vec<f64>,
        x_select_columns: Vec<Vec<f64>>,
        x_select_names: Vec<String>,
        include_intercept: bool,
        dep_var_name: String,
        selected_name: String,
    ) -> Result<Self, MleError> {
        debug_assert_eq!(x_columns.len(), x_names.len());
        debug_assert_eq!(x_select_columns.len(), x_select_names.len());

        let n = selected.len();
        let lengths = std::iter::once(y.len())
            .chain(x_columns.iter().map(Vec::len))
            .chain(x_select_columns.iter().map(Vec::len));
        for len in lengths {
            if len != n {
                return Err(CommonError::DimensionMismatch {
                    y_rows: n,
                    x_rows: len,
                }
                .into());
            }
        }

        Ok(Self {
            y,
            x_columns,
            x_names,
            selected,
            x_select_columns,
            x_select_names,
            include_intercept,
            dep_var_name,
            selected_name,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(y: usize, x: usize, z: usize) -> Result<HeckmanInput, MleError> {
        HeckmanInput::from_columns(
            vec![None; y],
            vec![vec![Some(1.0); x]],
            vec!["x1".to_string()],
            vec![0.0; 3],
            vec![vec![1.0; z]],
            vec!["z1".to_string()],
            true,
            "y".to_string(),
            "s".to_string(),
        )
    }

    #[test]
    fn from_columns_rejects_columns_of_a_different_length() {
        assert!(input(3, 3, 3).is_ok());
        for (y, x, z, other) in [(2, 3, 3, 2), (3, 4, 3, 4), (3, 3, 1, 1)] {
            assert_eq!(
                input(y, x, z).unwrap_err(),
                MleError::Common(CommonError::DimensionMismatch {
                    y_rows: 3,
                    x_rows: other
                })
            );
        }
    }
}
