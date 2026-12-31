//! `OrderedProbitInput`（被説明変数のコードと説明変数の行列。切片の列は持たない）。

use crate::nonlinear::common::MleError;
use crate::shared::error::CommonError;
use faer::Mat;

/// 順序プロビットの入力データ。`y`は順序カテゴリのコード（`f64`で受け取り、整数性・カテゴリ数・
/// 欠番は`fit`が検査する）、`x`は説明変数（`n×k`）。閾値が切片の役割をするので、切片の列は
/// 足さない（`include_intercept`は無い）。
#[derive(Debug)]
pub struct OrderedProbitInput {
    /// 被説明変数（n×1）。カテゴリのコード
    y: Mat<f64>,
    /// 説明変数（n×k、切片の列なし）
    x: Mat<f64>,
    /// 説明変数の列名（k個）。`params`の先頭`k`個の名前
    x_names: Vec<String>,
    /// 被説明変数の列名（エラーの報告に使う）
    dep_var_name: String,
}

impl OrderedProbitInput {
    /// 抽出済みの列から組み立てる。検査するのは次元（`x`の各列の長さが`y`と同じこと）だけで、
    /// `y`の値は`fit`が検査する（`OrderedLogitInput::from_columns`と同じ分担）。
    ///
    /// # Errors
    /// `x`の列の長さが`y`と異なる: `CommonError::DimensionMismatch`
    pub fn from_columns(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: Vec<String>,
        dep_var_name: String,
    ) -> Result<Self, MleError> {
        debug_assert_eq!(
            x_columns.len(),
            x_names.len(),
            "x_columns and x_names must have the same length"
        );
        let n = y.len();
        if let Some(column) = x_columns.iter().find(|column| column.len() != n) {
            return Err(CommonError::DimensionMismatch {
                y_rows: n,
                x_rows: column.len(),
            }
            .into());
        }
        Ok(Self {
            y: Mat::from_fn(n, 1, |i, _| y[i]),
            x: Mat::from_fn(n, x_columns.len(), |i, j| x_columns[j][i]),
            x_names,
            dep_var_name,
        })
    }

    pub fn y(&self) -> &Mat<f64> {
        &self.y
    }

    pub fn x(&self) -> &Mat<f64> {
        &self.x
    }

    /// 説明変数の列名（閾値の名前は含まない。全パラメータの名前は推定量の`param_names`）
    pub fn x_names(&self) -> &[String] {
        &self.x_names
    }

    pub fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }

    pub fn nobs(&self) -> usize {
        self.y.nrows()
    }

    /// 説明変数の数（傾きの数）
    pub fn k(&self) -> usize {
        self.x.ncols()
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn from_columns_builds_the_matrices_without_an_intercept_column() {
        let input = OrderedProbitInput::from_columns(
            &[1.0, 2.0, 3.0],
            &[vec![0.5, 1.5, 2.5], vec![1.0, 0.0, 1.0]],
            vec!["a".to_string(), "b".to_string()],
            "y".to_string(),
        )
        .unwrap();
        assert_eq!((input.nobs(), input.k()), (3, 2));
        assert_eq!(*input.x().get(1, 0), 1.5);
        assert_eq!(*input.x().get(2, 1), 1.0);
        assert_eq!(*input.y().get(2, 0), 3.0);
        assert_eq!(input.x_names(), ["a", "b"]);
        assert_eq!(input.dep_var_name(), "y");
    }

    #[test]
    fn from_columns_rejects_a_column_of_a_different_length() {
        let err = OrderedProbitInput::from_columns(
            &[1.0, 2.0, 3.0],
            &[vec![0.5, 1.5]],
            vec!["a".to_string()],
            "y".to_string(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            CommonError::DimensionMismatch {
                y_rows: 3,
                x_rows: 2
            }
            .into()
        );
    }
}
