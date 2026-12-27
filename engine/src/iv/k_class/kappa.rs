//! LIMLのκ: `W = [y, x_endog]`について、`det(W'M_X1 W − κ W'M_Z W) = 0`の最小の根。

use crate::iv::common::{IvError, IvInput, hcat};
use crate::shared::error::{CommonError, MatrixKind};
use crate::shared::goodness_of_fit::{
    is_perfect_fit, scaled_total_sum_of_squares, total_sum_of_squares,
};
use crate::shared::linear_algebra::{RankDeficient, column_norm, forward_substitute};
use crate::shared::orthonormal::OrthonormalDesign;
use faer::Mat;

/// LIMLのκ（`≥ 1`）。`(y − x_endog·b)'M_X1(y − x_endog·b) / (y − x_endog·b)'M_Z(y − x_endog·b)`の
/// `b`についての最小値。
///
/// `W'M_X1 W = W'M_Z W + D'D`（`D = M_X1 W − M_Z W`。除外操作変数が`x_exog`の上に加える射影）
/// なので、`M_X1 W = QR`とすれば`D R⁻¹`の最小特異値の2乗`ν`から`κ = 1/(1 − ν)`になる。`κ`そのものの
/// 固有値を求めて1を引くより、1に近いときの桁落ちが無い。
///
/// **分解するのは`M_X1 W`で、`M_Z W`ではない**: 内生変数と操作変数の間に厳密な一次関係があるデータ
/// （`exper = age − educ − 6`で`age`が操作変数など）では`M_Z W`が特異になるが、最小値は定義できる
/// （分母が0の方向は比が無限大で、最小にならない）。観測数が少なく`M_Z W`の階数が足りないときも同じ。
///
/// 丁度識別は`D`の階数が内生変数の数（`W`の列数より1少ない）なので`κ = 1`が厳密に決まる。
/// 丸め誤差を持ち込まず2SLSと一致させるため、計算せず`1`を返す。
///
/// `first_stage_residuals`は内生変数ごとの第一段階のOLS残差（`x_endog`の順。`M_Z x_endog`の列）。
///
/// # Errors
/// - `y`が`x_exog`と`x_endog`で完全に説明される（`M_X1 W`が特異）: `CommonError::PerfectFit`
/// - `M_X1 W`の列を揃えた条件数が上限を超える、または`ν`が1（`κ`が有限でない）:
///   `CommonError::NearSingularMatrix`
pub(super) fn liml_kappa(
    input: &IvInput,
    first_stage_residuals: &[Vec<f64>],
) -> Result<f64, IvError> {
    let (n, m) = (input.nobs(), input.k_endog());
    if input.k_instruments() == m {
        return Ok(1.0);
    }
    let singular = || CommonError::NearSingularMatrix {
        matrix: MatrixKind::KClassMoment,
    };
    // `x_exog`・`Z`は第一段階でフルランクを検証済みなので、ここの分解は失敗しない。
    let residualize = |x: &Mat<f64>, y: &Mat<f64>| -> Result<Mat<f64>, IvError> {
        let design = OrthonormalDesign::new(x).map_err(|_| {
            CommonError::internal("the instrument matrix of the LIML kappa is rank deficient")
        })?;
        Ok(design.residuals(y, &design.coordinates(y)))
    };

    let y_residual = residualize(&hcat(input.x_exog(), input.instruments()), input.y())?;
    let mz_w = Mat::from_fn(n, m + 1, |i, j| {
        if j == 0 {
            *y_residual.get(i, 0)
        } else {
            first_stage_residuals[j - 1][i]
        }
    });
    let w = hcat(input.y(), input.x_endog());
    let mx_w = if input.k_exog() == 0 {
        w.clone()
    } else {
        residualize(input.x_exog(), &w)?
    };

    // 列が丸め誤差の範囲で0なら、列を揃えた条件数では検出できない（ノイズの列は良条件に見える）。
    // 分母は構造残差の完全フィットの判定と同じく、切片があれば平均まわりの平方和にする（生の平方和だと、
    // 平均が標準偏差に比べて大きい`y`を誤って弾く）。
    for j in 0..=m {
        let ssr = column_norm(&mx_w, j).powi(2);
        let column = w.col_as_slice(j);
        let sst = match input.sqrt_weights() {
            Some(sqrt_weights) => {
                scaled_total_sum_of_squares(column, sqrt_weights, input.has_intercept())
            }
            None => total_sum_of_squares(column, None, input.has_intercept()),
        };
        if is_perfect_fit(ssr, sst, input.k_exog().max(1)) {
            return Err(CommonError::PerfectFit.into());
        }
    }
    let r = OrthonormalDesign::checked_r_factor(&mx_w).map_err(|err| match err {
        RankDeficient::Columns => CommonError::PerfectFit,
        RankDeficient::GramMatrix => singular(),
    })?;

    let difference = &mx_w - &mz_w;
    // `(D R⁻¹)' = R⁻ᵀ D'`。`R'`は下三角。
    let scaled = forward_substitute(r.transpose(), &difference.transpose().to_owned());
    let singular_values = scaled.singular_values().map_err(|_| singular())?;
    let smallest = singular_values.into_iter().fold(f64::INFINITY, f64::min);
    let nu = smallest * smallest;
    // NaNは比較が常に偽になるので、明示的に弾く。
    if nu.is_nan() || nu >= 1.0 {
        return Err(singular().into());
    }
    Ok(1.0 / (1.0 - nu))
}
