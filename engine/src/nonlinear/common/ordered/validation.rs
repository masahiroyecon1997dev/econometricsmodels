//! 順序モデルの`fit()`冒頭の検査: カテゴリ数の範囲、閾値の名前、定数列、
//! 暗黙の切片を加えた設計行列のランク。

use faer::Mat;

use super::scale::CenteredScale;
use crate::nonlinear::common::MleError;
use crate::shared::linear_algebra::{col_piv_qr_in_place_lstsq, collinear_columns, column_names};
use crate::shared::validation::has_no_variation;

/// 順序モデル（順序ロジット・順序プロビット）のカテゴリ数の下限（2カテゴリはLogit・Probit）。
pub(crate) const ORDERED_MIN_CATEGORIES: usize = 3;

/// 順序モデルのカテゴリ数の上限。
pub(crate) const ORDERED_MAX_CATEGORIES: usize = 30;

/// 順序モデルの閾値の名前。隣り合う2つのコードを`|`でつなぐ（`"1|2"`。`MASS::polr`と同じ形）。
pub(crate) fn cutpoint_names(categories: &[i64]) -> Vec<String> {
    categories
        .windows(2)
        .map(|pair| format!("{}|{}", pair[0], pair[1]))
        .collect()
}

/// `x`の列名が閾値の名前（[`cutpoint_names`]）と同じなら、`x`の並びで最初の列を
/// `MleError::CutpointNameCollision`で返す（結果の`params`のキーが衝突するため）。
pub(crate) fn validate_no_cutpoint_name_collision(
    x_names: &[String],
    cutpoint_names: &[String],
) -> Result<(), MleError> {
    match x_names.iter().find(|name| cutpoint_names.contains(name)) {
        Some(name) => Err(MleError::CutpointNameCollision {
            column: name.clone(),
        }),
        None => Ok(()),
    }
}

/// `x`に（丸め誤差の範囲で）定数の列があれば、該当する列を全て`x`の並び順で
/// `MleError::RegressorConstantWithCutpoints`で返す（順序モデル。閾値が常に切片の役割をするので、
/// 定数列は推定できない）。判定は定数の`y`・FEの定数列と同じ[`has_no_variation`]。
///
/// ランクチェック（中心化した`x`の列ピボットQR）の前に呼ぶ。中心化すると定数列はゼロ列になり、
/// `DESIGN_MATRIX_SINGULAR`の報告では原因（閾値と共線）が分からないため。
pub(crate) fn validate_no_constant_regressors(
    x: &Mat<f64>,
    x_names: &[String],
) -> Result<(), MleError> {
    assert_eq!(
        x_names.len(),
        x.ncols(),
        "x_names must have one entry per column of x"
    );
    let columns: Vec<String> = x_names
        .iter()
        .enumerate()
        .filter(|&(j, _)| match x.col(j).try_as_col_major() {
            Some(column) => has_no_variation(column.as_slice()),
            None => {
                let column: Vec<f64> = (0..x.nrows()).map(|i| *x.get(i, j)).collect();
                has_no_variation(&column)
            }
        })
        .map(|(_, name)| name.clone())
        .collect();
    if columns.is_empty() {
        Ok(())
    } else {
        Err(MleError::RegressorConstantWithCutpoints { columns })
    }
}

/// 切片の無い順序モデル（閾値が切片の役割をする）の設計行列のランクチェック。標準化した`x`に
/// 暗黙の切片の列を加えた`[1 | x̃]`を列ピボットQRで分解し、ランク落ちなら`SingularDesignMatrix`を返す。
///
/// 判定は切片ありのLogit/Probitの[`ols_based_initial_params`](crate::nonlinear::common::ols_based_initial_params)と同じ行列（切片ありの標準化は
/// `[1 | x̃]`そのもの）・同じ閾値で行う。閾値は切片と同じく定数方向を吸収するので、`x`の列の
/// 線形結合が定数になる（ダミー変数の罠`d1+d2=1`等）と識別できない。
///
/// **共線な列の報告**: 標準化前の`[1 | x]`で共線な列を求め、暗黙の切片を除いた`x`の列名を返す
/// （ダミー変数の罠は`[d1, d2]`。定数列は呼び出し側が先に`RegressorConstantWithCutpoints`で弾く）。
///
/// **メモリ**: `[1 | x̃]`は`x`と`scale`からその場で作って分解し、すぐ手放す（最適化に使う標準化した
/// 行列と同時に持たない）。報告用の`[1 | x]`はランク落ちのときだけ作る。
///
/// # Errors
/// `[1 | x̃]`がランク落ち: `MleError::SingularDesignMatrix`（`names`は`x`の列名）
pub(crate) fn validate_full_rank_with_cutpoints(
    x: &Mat<f64>,
    scale: &CenteredScale,
    names: &[String],
) -> Result<(), MleError> {
    let (n, k) = (x.nrows(), x.ncols());
    let (means, stds) = (scale.means(), scale.stds());
    let with_intercept = Mat::from_fn(n, k + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            (*x.get(i, j - 1) - means[j - 1]) / stds[j - 1]
        }
    });
    if col_piv_qr_in_place_lstsq(with_intercept, &Mat::zeros(n, 1)).is_ok() {
        return Ok(());
    }
    let raw_with_intercept =
        Mat::from_fn(n, k + 1, |i, j| if j == 0 { 1.0 } else { *x.get(i, j - 1) });
    let columns: Vec<usize> = collinear_columns(&raw_with_intercept)
        .into_iter()
        .filter_map(|j| j.checked_sub(1))
        .collect();
    Err(MleError::SingularDesignMatrix {
        columns: column_names(&columns, names),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    #[test]
    fn cutpoint_names_join_adjacent_codes_and_collisions_report_the_first_x_column() {
        let cutpoints = cutpoint_names(&[-1, 0, 1]);
        assert_eq!(cutpoints, names(&["-1|0", "0|1"]));
        assert_eq!(
            validate_no_cutpoint_name_collision(&names(&["x1", "1|2"]), &cutpoints),
            Ok(())
        );
        assert_eq!(
            validate_no_cutpoint_name_collision(&names(&["x1", "0|1", "-1|0"]), &cutpoints),
            Err(MleError::CutpointNameCollision {
                column: "0|1".to_string()
            })
        );
    }

    #[test]
    fn validate_no_constant_regressors_reports_every_constant_column_in_order() {
        // 0.1+0.2と0.3（1 ulp違い）は定数とみなす（定数の`y`と同じ相対閾値）。
        let values = [
            [1.0, 5.0, 0.1 + 0.2, 0.0],
            [2.0, 5.0, 0.3, 1e-12],
            [3.0, 5.0, 0.3, 2e-12],
        ];
        let x = Mat::from_fn(3, 4, |i, j| values[i][j]);
        assert_eq!(
            validate_no_constant_regressors(&x, &names(&["a", "b", "c", "d"])),
            Err(MleError::RegressorConstantWithCutpoints {
                columns: names(&["b", "c"])
            })
        );
        let x = Mat::from_fn(3, 2, |i, j| values[i][[0, 3][j]]);
        assert_eq!(
            validate_no_constant_regressors(&x, &names(&["a", "d"])),
            Ok(())
        );
    }

    #[test]
    #[should_panic(expected = "x_names must have one entry per column of x")]
    fn validate_no_constant_regressors_panics_when_names_and_columns_disagree() {
        let x = Mat::from_fn(3, 2, |i, j| (i + j) as f64);
        let _ = validate_no_constant_regressors(&x, &names(&["a"]));
    }

    /// 閾値の代わりの暗黙の切片と共線な`x`（ダミー変数の罠`d1+d2=1`）は、切片を除いた
    /// `[d1, d2]`として報告する。フルランクなら通す。
    #[test]
    fn validate_full_rank_with_cutpoints_reports_the_dummy_trap_without_the_intercept() {
        let x = Mat::from_fn(6, 3, |i, j| match j {
            0 => [0.3, 1.2, -0.7, 2.0, 0.1, 0.9][i],
            1 => [1.0, 0.0, 1.0, 0.0, 1.0, 0.0][i],
            _ => [0.0, 1.0, 0.0, 1.0, 0.0, 1.0][i],
        });
        let scale = CenteredScale::fit(&x);
        assert_eq!(
            validate_full_rank_with_cutpoints(&x, &scale, &names(&["x1", "d1", "d2"])),
            Err(MleError::SingularDesignMatrix {
                columns: names(&["d1", "d2"])
            })
        );

        let x = Mat::from_fn(6, 2, |i, j| match j {
            0 => [0.3, 1.2, -0.7, 2.0, 0.1, 0.9][i],
            _ => [1.0, 0.0, 1.0, 0.0, 0.0, 0.0][i],
        });
        let scale = CenteredScale::fit(&x);
        assert_eq!(
            validate_full_rank_with_cutpoints(&x, &scale, &names(&["x1", "d1"])),
            Ok(())
        );
    }

    /// 切片の無い列どうしの共線（`x2 = 2·x1`）もそのまま報告する。
    #[test]
    fn validate_full_rank_with_cutpoints_reports_collinear_regressors() {
        let x = Mat::from_fn(5, 2, |i, j| {
            let v = [1.0, 2.0, 4.0, 3.0, 7.0][i];
            if j == 0 { v } else { 2.0 * v }
        });
        let scale = CenteredScale::fit(&x);
        assert_eq!(
            validate_full_rank_with_cutpoints(&x, &scale, &names(&["x1", "x2"])),
            Err(MleError::SingularDesignMatrix {
                columns: names(&["x1", "x2"])
            })
        );
    }
}
