//! `(X'X)⁻¹`とレバレッジのテスト。

use super::{assert_matrix_close, matrix};
use crate::shared::covariance::{leverages, xtx_inverse};
use crate::shared::linear_algebra::RankDeficient;
use faer::Mat;

#[test]
fn xtx_inverse_returns_the_inverse_gram_matrix() {
    let x = matrix(&[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 3.0], &[1.0, 4.0]]);
    let inv = xtx_inverse(&x).unwrap();

    let identity = &(x.transpose() * &x) * &inv;
    assert_matrix_close(&identity, &Mat::<f64>::identity(2, 2), 1e-12);
}

#[test]
fn leverages_match_the_simple_regression_closed_form() {
    // 単回帰（切片＋1変数）では h_i = 1/n + (x_i - x̄)² / Sxx。x̄=2, Sxx=10, n=4。
    let x = matrix(&[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 3.0], &[1.0, 4.0]]);
    let h = leverages(&x, &xtx_inverse(&x).unwrap());

    let expected = [0.65, 0.35, 0.35, 0.65];
    for (a, e) in h.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "{a} vs {e}");
    }
    assert!(
        (h.iter().sum::<f64>() - 2.0).abs() < 1e-12,
        "trace of the hat matrix is k"
    );
}

#[test]
fn xtx_inverse_rejects_a_zero_matrix() {
    assert_eq!(
        xtx_inverse(&Mat::<f64>::zeros(3, 2)).unwrap_err(),
        RankDeficient::GramMatrix
    );
}
