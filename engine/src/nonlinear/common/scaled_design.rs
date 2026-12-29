//! 標準化した設計行列の直交座標`s·Q`（`X̃ = (sQ)(R/s)`）。Tobit・HeckmanのMLEが、最適化と共分散を
//! この座標で行う。

use faer::Mat;

use super::error::MleError;
use crate::shared::error::{CommonError, MatrixKind};
use crate::shared::linear_algebra::{RankDeficient, collinear_columns, column_names};
use crate::shared::orthonormal::OrthonormalDesign;

/// [`scaled_orthonormal_design`]の結果。
#[derive(Debug)]
pub(crate) struct ScaledDesign {
    /// `s·Q`（n×k）
    pub(crate) q: Mat<f64>,
    /// `R/s`（上三角のk×k）。座標は`b = (R/s)β̃`
    pub(crate) r: Mat<f64>,
    /// `Q`に掛けた倍率`s`（2の冪）
    pub(crate) scale: f64,
}

/// 標準化した設計行列`x_std`（n×k、切片ありなら先頭が切片列）を`QR`に分解し、`s·Q`と`R/s`を返す。
/// `s`は`√n`に近い2の冪。`x_std`は呼び出し側が先に標準化したもので、ランク判定・条件数のガードも
/// この行列に対して行う。
///
/// **`Q`を2の冪（約`√n`）倍する理由**: 標準化した列のノルムは`√n`で、`Q`の列は単位ノルムなので、
/// そのままだと勾配が`√n`分小さくなり、`tol`（勾配のノルムとの比較。`bfgs`・`lbfgs`は`tol·n`）が
/// `X̃`の座標より`√n`倍ゆるむ。`√n`に近い2の冪を掛けて、勾配の大きさを`X̃`の座標に合わせる。
/// 2の冪は丸めなしで掛かる。
///
/// **`x_std`は受け取って、複製せずその場で分解する**（`OrthonormalDesign::new_checked_owned`。
/// `x_std`・QRの格納・`Q`の3つが同時に生きる`3·n·k`が`2·n·k`で済む）。
///
/// **共線な列は標準化前の`x`で特定する**: 切片ありの標準化は非切片列の平均を引くので、標準化後の
/// 行列ではダミー変数の罠・定数列が切片を含まない形に見える。報告する列名は元の設計の列。
///
/// # Errors
/// - ランク落ち（完全な多重共線性、列を揃えた条件数が`1e12`超）: `MleError::SingularDesignMatrix`
/// - 列を揃えた条件数が`5e7`超: `NearSingularMatrix`（`DESIGN_GRAM`。`CommonError`）
pub(crate) fn scaled_orthonormal_design(
    x_std: Mat<f64>,
    x: &Mat<f64>,
    names: &[String],
) -> Result<ScaledDesign, MleError> {
    let (n, k) = (x_std.nrows(), x_std.ncols());
    let design = OrthonormalDesign::new_checked_owned(x_std).map_err(|err| match err.kind {
        RankDeficient::Columns => MleError::SingularDesignMatrix {
            columns: column_names(&collinear_columns(x), names),
        },
        RankDeficient::GramMatrix => MleError::Common(CommonError::NearSingularMatrix {
            matrix: MatrixKind::DesignGram,
        }),
    })?;
    let (mut q, r) = design.into_parts();
    // `√n`に近い2の冪（`n ≥ 1`なので指数は0以上）。
    let exponent = (n as f64).sqrt().log2().round() as i32;
    let scale = 2.0_f64.powi(exponent);
    for j in 0..k {
        for i in 0..n {
            *q.get_mut(i, j) *= scale;
        }
    }
    let r = Mat::from_fn(k, k, |i, j| *r.get(i, j) / scale);
    Ok(ScaledDesign { q, r, scale })
}
