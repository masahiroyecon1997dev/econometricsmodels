//! ソルバーが使う小さな密行列演算: ノルム・内積・単位行列・行列積・正定値なら逆行列を返す関数。

use faer::Mat;
use faer::prelude::SolveLstsq;

use crate::nonlinear::common::cost_hessian_is_positive_definite;
use crate::shared::linear_algebra::checked_col_piv_qr;

pub(super) fn identity_matrix(k: usize) -> Vec<Vec<f64>> {
    (0..k)
        .map(|i| (0..k).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// L2ノルム（勾配ベクトルの収束判定`FaerNewton::terminate`等で使う）。
pub(super) fn l2_norm(g: &[f64]) -> f64 {
    g.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// コスト関数のHessian`H`が正定値かつ可逆なとき、その逆行列`H⁻¹`（対称化済み）を返す。
/// そうでない（正定値でない・特異・非有限値を含む）場合は`None`。
///
/// `FaerBfgs::init`・`FaerLbfgs::init`が初期逆Hessian近似に使う。`H`が正定値でない場合の`H⁻¹`は
/// 降下方向を作らない（line searchが`Search direction must be a descent direction`で
/// 失敗する）ため、呼び出し側は`None`のとき従来の初期化（`FaerBfgs`は単位行列＋self-scaling、
/// `FaerLbfgs`は`γI`）へ戻す。
///
/// 列ピボットQRは1回だけ行い（特異性判定は`newton_step`と同じ`checked_col_piv_qr`）、単位行列を
/// 右辺にまとめて解く（`k`本の右辺ごとにQRをやり直すと`O(k⁴)`になる）。
pub(super) fn inverse_if_positive_definite(hessian: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    if !cost_hessian_is_positive_definite(hessian) {
        return None;
    }
    let k = hessian.len();
    let h = Mat::from_fn(k, k, |i, j| hessian[i][j]);
    let qr = checked_col_piv_qr(&h).ok()?;
    let identity = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    let solved = qr.solve_lstsq(&identity);
    let inv: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| *solved.get(i, j)).collect())
        .collect();
    let symmetrized: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| 0.5 * (inv[i][j] + inv[j][i])).collect())
        .collect();
    symmetrized
        .iter()
        .all(|row| row.iter().all(|v| v.is_finite()))
        .then_some(symmetrized)
}

/// 対角成分が`scale`の`k×k`対角行列。`identity_matrix`の一般化（`scale=1.0`で
/// 一致する）だが、`FaerBfgs`のself-scaling初期化専用に使うため、意味が伝わる
/// 別名の関数として分離する。
pub(super) fn scaled_identity(scale: f64, k: usize) -> Vec<Vec<f64>> {
    (0..k)
        .map(|i| (0..k).map(|j| if i == j { scale } else { 0.0 }).collect())
        .collect()
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub(super) fn mat_vec(mat: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    mat.iter().map(|row| dot(row, v)).collect()
}

pub(super) fn mat_mat(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b.len();
    let p = b[0].len();
    (0..n)
        .map(|i| {
            (0..p)
                .map(|j| (0..m).map(|t| a[i][t] * b[t][j]).sum())
                .collect()
        })
        .collect()
}

pub(super) fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = a[0].len();
    (0..m).map(|j| (0..n).map(|i| a[i][j]).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_identity_returns_diagonal_matrix_with_given_scale() {
        let m = scaled_identity(2.5, 3);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 2.5 } else { 0.0 };
                assert_eq!(m[i][j], expected, "i={i}, j={j}, m={m:?}");
            }
        }
    }

    #[test]
    fn inverse_if_positive_definite_returns_symmetric_inverse_for_positive_definite_hessian() {
        // [[4,1],[1,3]]の逆行列は(1/11)·[[3,-1],[-1,4]]。
        let inv = inverse_if_positive_definite(&[vec![4.0, 1.0], vec![1.0, 3.0]]).unwrap();
        let expected = [[3.0 / 11.0, -1.0 / 11.0], [-1.0 / 11.0, 4.0 / 11.0]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((inv[i][j] - expected[i][j]).abs() < 1e-12, "{inv:?}");
            }
        }
    }

    #[test]
    fn inverse_if_positive_definite_returns_none_for_indefinite_or_singular_hessian() {
        // 不定符号（固有値 +3, -1）: 逆行列は降下方向を作らないため弾く。
        assert!(inverse_if_positive_definite(&[vec![1.0, 2.0], vec![2.0, 1.0]]).is_none());
        // 特異（ランク1）。
        assert!(inverse_if_positive_definite(&[vec![1.0, 1.0], vec![1.0, 1.0]]).is_none());
        // 非有限値を含む。
        assert!(inverse_if_positive_definite(&[vec![f64::NAN, 0.0], vec![0.0, 1.0]]).is_none());
    }
}
