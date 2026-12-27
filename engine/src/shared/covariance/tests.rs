//! `covariance.rs`（係数の共分散の部品）のテスト。機能別に子モジュールへ分ける。
//!
//! - `cluster.rs`: クラスターのmeat・小標本補正・共分散のテスト。
//! - `gram.rs`: `(X'X)⁻¹`とレバレッジのテスト。
//! - `hac.rs`: HAC（時間順・ラグの解決・カーネル和・共分散）のテスト。
//! - `hc.rs`: HC（不均一分散頑健）の行スケール・meat・共分散のテスト。

mod cluster;
mod gram;
mod hac;
mod hc;

use crate::shared::covariance::xtx_inverse;
use faer::Mat;

pub(super) fn matrix(rows: &[&[f64]]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

pub(super) fn assert_matrix_close(actual: &Mat<f64>, expected: &Mat<f64>, tol: f64) {
    assert_eq!(actual.nrows(), expected.nrows());
    assert_eq!(actual.ncols(), expected.ncols());
    for i in 0..actual.nrows() {
        for j in 0..actual.ncols() {
            let (a, e) = (*actual.get(i, j), *expected.get(i, j));
            assert!(
                (a - e).abs() <= tol * e.abs().max(1.0),
                "[{i},{j}]: {a} vs {e}"
            );
        }
    }
}

/// 切片なし・1説明変数の最小例。`x = [1, 2, 3]`、残差 `e = [1, -1, 2]`。
pub(super) fn single_regressor_case() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let x = matrix(&[&[1.0], &[2.0], &[3.0]]);
    let residuals = matrix(&[&[1.0], &[-1.0], &[2.0]]);
    let xtx_inv = xtx_inverse(&x).unwrap();
    (x, residuals, xtx_inv)
}
