//! `MultinomialLogitInput`（被説明変数のコード・設計行列・基準カテゴリの指定）と、`y`のカテゴリの検査。

use faer::Mat;

use crate::nonlinear::common::{MleError, validate_categorical_y, validate_consecutive_categories};
use crate::shared::design_matrix::design_matrix_element;
use crate::shared::error::CommonError;

/// カテゴリ数の下限（2カテゴリはLogit・Probit）。
const MIN_CATEGORIES: usize = 3;
/// カテゴリ数の上限。
const MAX_CATEGORIES: usize = 10;

/// 多項ロジットの入力データ。`y`はカテゴリのコード（`f64`で受け取り、整数性・カテゴリ数・欠番と
/// 基準カテゴリは`fit`が検査する）、`x`は設計行列。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」参照）。
#[derive(Debug)]
pub struct MultinomialLogitInput {
    /// 被説明変数（n×1）。カテゴリのコード
    y: Mat<f64>,
    /// 設計行列（n×k）。`include_intercept=true`の場合、先頭列が定数項（すべて1.0）
    x: Mat<f64>,
    /// 1つの方程式の係数名（k個。全方程式で共通。`include_intercept=true`なら先頭が"const"）
    param_names: Vec<String>,
    /// 被説明変数の列名（エラーの報告に使う）
    dep_var_name: String,
    /// 定数項を含むか
    has_intercept: bool,
    /// 利用者が指定した基準カテゴリのコード。`None`なら最小のコードを使う
    base_category: Option<i64>,
}

impl MultinomialLogitInput {
    /// 抽出済みの列から組み立てる。`include_intercept=true`の場合、設計行列の先頭列に定数項を足す。
    /// 検査するのは次元（`x`の各列の長さが`y`と同じこと）だけで、`y`の値と`base_category`は
    /// `fit`が検査する（`LogitInput::from_columns`と同じ分担）。
    ///
    /// # Errors
    /// `x`の列の長さが`y`と異なる: `CommonError::DimensionMismatch`
    pub fn from_columns(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: Vec<String>,
        include_intercept: bool,
        dep_var_name: String,
        base_category: Option<i64>,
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

        let k = x_columns.len() + usize::from(include_intercept);
        let mut param_names = Vec::with_capacity(k);
        if include_intercept {
            param_names.push("const".to_string());
        }
        param_names.extend(x_names);

        Ok(Self {
            y: Mat::from_fn(n, 1, |i, _| y[i]),
            x: Mat::from_fn(n, k, |i, j| {
                design_matrix_element(include_intercept, x_columns, i, j)
            }),
            param_names,
            dep_var_name,
            has_intercept: include_intercept,
            base_category,
        })
    }

    /// `y`のカテゴリを検査し、昇順のコード（`J`個）と、その中の基準カテゴリの位置を返す。
    /// 整数 → カテゴリ数（3〜10）→ 欠番 → 基準カテゴリの順に調べる。
    ///
    /// `y`の値が1種類のときは数の検査をしないので、定数の`y`と空の`y`は呼び出し側が別に弾く
    /// （[`validate_categorical_y`]参照）。空の`y`では返る位置は0で、指す先が無い。
    ///
    /// # Errors
    /// - `MleError::OutcomeNotInteger`・`OutcomeCategoryCountOutOfRange`・
    ///   `OutcomeCategoriesNotConsecutive`
    /// - 指定した`base_category`が`y`のコードに無い: `MleError::BaseCategoryNotInOutcome`
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "多項ロジットのfitが呼ぶまで未使用")
    )]
    pub(super) fn categories_and_base(&self) -> Result<(Vec<i64>, usize), MleError> {
        let categories =
            validate_categorical_y(&self.y, &self.dep_var_name, MIN_CATEGORIES, MAX_CATEGORIES)?;
        validate_consecutive_categories(&categories, &self.dep_var_name)?;
        let base_index = match (self.base_category, categories.first(), categories.last()) {
            (Some(base_category), Some(&lowest), Some(&highest)) => categories
                .iter()
                .position(|&code| code == base_category)
                .ok_or_else(|| MleError::BaseCategoryNotInOutcome {
                    column: self.dep_var_name.clone(),
                    base_category,
                    lowest,
                    highest,
                })?,
            // 指定が無ければ最小のコード。空の`y`は指定があっても観測数の検査に任せる。
            _ => 0,
        };
        Ok((categories, base_index))
    }

    pub fn y(&self) -> &Mat<f64> {
        &self.y
    }

    pub fn x(&self) -> &Mat<f64> {
        &self.x
    }

    /// 1つの方程式の係数名（全方程式で共通）
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }

    /// 定数項を含むか
    pub fn has_intercept(&self) -> bool {
        self.has_intercept
    }

    /// 利用者が指定した基準カテゴリのコード（指定が無ければ`None`）
    pub fn base_category(&self) -> Option<i64> {
        self.base_category
    }

    /// 観測数 n
    pub fn nobs(&self) -> usize {
        self.y.nrows()
    }

    /// 1つの方程式の係数の数 k（定数項を含む）
    pub fn k(&self) -> usize {
        self.x.ncols()
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    /// `x`を持たない（切片だけの）入力。`y`の検査だけを調べる。
    fn input_with_outcome(y: &[f64], base_category: Option<i64>) -> MultinomialLogitInput {
        MultinomialLogitInput::from_columns(y, &[], vec![], true, "y".to_string(), base_category)
            .unwrap()
    }

    #[test]
    fn from_columns_prepends_the_intercept_column() {
        let input = MultinomialLogitInput::from_columns(
            &[1.0, 2.0, 3.0],
            &[vec![0.5, 1.5, 2.5]],
            vec!["x1".to_string()],
            true,
            "y".to_string(),
            Some(2),
        )
        .unwrap();

        assert_eq!((input.nobs(), input.k()), (3, 2));
        assert_eq!(input.param_names(), ["const", "x1"]);
        assert!(input.has_intercept());
        assert_eq!(input.base_category(), Some(2));
        assert_eq!(input.dep_var_name(), "y");
        for i in 0..3 {
            assert_eq!(*input.x().get(i, 0), 1.0);
        }
        assert_eq!(*input.x().get(1, 1), 1.5);
        assert_eq!(*input.y().get(2, 0), 3.0);
    }

    #[test]
    fn from_columns_without_intercept_keeps_the_columns_as_given() {
        let input = MultinomialLogitInput::from_columns(
            &[1.0, 2.0, 3.0],
            &[vec![0.5, 1.5, 2.5], vec![1.0, 0.0, 1.0]],
            vec!["a".to_string(), "b".to_string()],
            false,
            "y".to_string(),
            None,
        )
        .unwrap();

        assert_eq!(input.k(), 2);
        assert_eq!(input.param_names(), ["a", "b"]);
        assert!(!input.has_intercept());
        assert_eq!(*input.x().get(0, 0), 0.5);
        assert_eq!(*input.x().get(2, 1), 1.0);
    }

    #[test]
    fn from_columns_rejects_a_column_of_a_different_length() {
        let err = MultinomialLogitInput::from_columns(
            &[1.0, 2.0, 3.0],
            &[vec![0.5, 1.5]],
            vec!["a".to_string()],
            true,
            "y".to_string(),
            None,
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

    /// 基準カテゴリの指定が無ければ、行の順によらず最小のコードになる。
    #[test]
    fn base_category_defaults_to_the_smallest_code() {
        let input = input_with_outcome(&[5.0, 3.0, 4.0, 3.0], None);
        assert_eq!(input.categories_and_base().unwrap(), (vec![3, 4, 5], 0));
    }

    #[test]
    fn base_category_selects_the_position_of_the_given_code() {
        let y = [0.0, -1.0, 1.0, 0.0];
        for (code, position) in [(-1, 0), (0, 1), (1, 2)] {
            let input = input_with_outcome(&y, Some(code));
            assert_eq!(
                input.categories_and_base().unwrap(),
                (vec![-1, 0, 1], position)
            );
        }
    }

    #[test]
    fn a_base_category_that_does_not_occur_is_rejected() {
        for base_category in [0, 4] {
            let input = input_with_outcome(&[1.0, 2.0, 3.0], Some(base_category));
            assert_eq!(
                input.categories_and_base().unwrap_err(),
                MleError::BaseCategoryNotInOutcome {
                    column: "y".to_string(),
                    base_category,
                    lowest: 1,
                    highest: 3,
                }
            );
        }
    }

    #[test]
    fn category_counts_from_3_to_10_are_accepted() {
        for n_categories in [MIN_CATEGORIES, MAX_CATEGORIES] {
            let y: Vec<f64> = (0..n_categories).map(|code| code as f64).collect();
            let (categories, _) = input_with_outcome(&y, None).categories_and_base().unwrap();
            assert_eq!(categories.len(), n_categories);
        }
    }

    #[test]
    fn category_counts_outside_3_to_10_are_rejected() {
        for n_categories in [2, 11] {
            let y: Vec<f64> = (0..n_categories).map(|code| code as f64).collect();
            assert_eq!(
                input_with_outcome(&y, None)
                    .categories_and_base()
                    .unwrap_err(),
                MleError::OutcomeCategoryCountOutOfRange {
                    column: "y".to_string(),
                    n_categories,
                    min_categories: 3,
                    max_categories: 10,
                }
            );
        }
    }

    /// `y`の検査（整数・欠番）は基準カテゴリより先。
    #[test]
    fn outcome_problems_are_reported_before_the_base_category() {
        let fraction = input_with_outcome(&[1.0, 2.5, 3.0], Some(9));
        assert!(matches!(
            fraction.categories_and_base(),
            Err(MleError::OutcomeNotInteger { row: 1, .. })
        ));
        let gap = input_with_outcome(&[1.0, 2.0, 4.0], Some(9));
        assert!(matches!(
            gap.categories_and_base(),
            Err(MleError::OutcomeCategoriesNotConsecutive { missing: 3, .. })
        ));
    }

    /// 定数の`y`と空の`y`は、それを理由にはここで弾かない（後の検査の`code`で報告するため）。
    /// ただし定数の`y`でも、指定した`base_category`がその値と違えば弾く。
    #[test]
    fn constant_and_empty_outcomes_are_left_to_later_checks() {
        let constant = input_with_outcome(&[2.0, 2.0], None);
        assert_eq!(constant.categories_and_base().unwrap(), (vec![2], 0));
        assert!(matches!(
            input_with_outcome(&[2.0, 2.0], Some(9)).categories_and_base(),
            Err(MleError::BaseCategoryNotInOutcome {
                lowest: 2,
                highest: 2,
                ..
            })
        ));
        let empty = input_with_outcome(&[], Some(1));
        assert_eq!(empty.categories_and_base().unwrap(), (vec![], 0));
    }
}
