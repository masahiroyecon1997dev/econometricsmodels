//! 2SLSとk-classが共有する、構造方程式の推定の前後の部品（第一段階の列の取り出し・`X̂`の
//! 組み立て・総平方和・残差の尺度の変換）。

use super::error::IvError;
use super::first_stage::compute_first_stage_with;
use super::input::{IvInput, mat_column_to_vec};
use crate::linear::ols::CovType;
use crate::shared::goodness_of_fit::{scaled_total_sum_of_squares, total_sum_of_squares};
use faer::Mat;

/// [`second_stage_data`]の戻り値。
pub(crate) struct SecondStageData {
    /// `X̂ = [x_exog, x̂_endog]`（n×k。`x_exog`は定数項込み）。
    pub(crate) x_hat: Mat<f64>,
    /// 内生変数ごとの第一段階のOLS残差（`x_endog`の順）。`M_Z X`の内生変数の列。
    pub(crate) first_stage_residuals: Vec<Vec<f64>>,
    /// 内生変数ごとの弱操作変数診断（部分F統計量）。
    pub(crate) weak_instrument_f_statistics: Vec<(String, f64)>,
    /// 係数名（`x_exog_names ++ x_endog_names`）。
    pub(crate) param_names: Vec<String>,
}

/// 第一段階回帰を回し、当てはめ値と残差の列だけを取り出して`X̂`を組み立てる。
///
/// 第一段階の`OlsEstimator`（設計行列を持つ）は内生変数ごとに手放す（保持するとピークメモリが
/// 内生変数の数だけ増える）。
///
/// # Errors
/// [`compute_first_stage_with`]と同じ。
pub(crate) fn second_stage_data(
    input: &IvInput,
    cov_type: &CovType,
    confidence_level: f64,
) -> Result<SecondStageData, IvError> {
    let (first_stage, weak_instrument_f_statistics) =
        compute_first_stage_with(input, cov_type, confidence_level, |_, estimator| {
            (
                estimator.fitted_values(),
                mat_column_to_vec(estimator.residuals(), 0),
            )
        })?;
    let (fitted_columns, first_stage_residuals): (Vec<Mat<f64>>, Vec<Vec<f64>>) =
        first_stage.into_iter().map(|(_, columns)| columns).unzip();

    // `fitted_values()`は呼ぶたびに`n×1`を計算するので、列ごとに1回だけ呼ぶ（上のクロージャ）。
    let k_exog = input.x_exog().ncols();
    let x_hat = Mat::from_fn(input.nobs(), k_exog + input.k_endog(), |i, j| {
        if j < k_exog {
            *input.x_exog().get(i, j)
        } else {
            *fitted_columns[j - k_exog].get(i, 0)
        }
    });
    let mut param_names: Vec<String> = input.x_exog_names().to_vec();
    param_names.extend(input.x_endog_names().iter().cloned());

    Ok(SecondStageData {
        x_hat,
        first_stage_residuals,
        weak_instrument_f_statistics,
        param_names,
    })
}

/// 傾き係数の全体検定の`(統計量, p値)`。傾きが無い（`df_model == 0`。説明変数が定数項だけの）モデルは
/// 検定対象が無いので、`test`を呼ばずに`(None, None)`を返す（バインディングは`x_endog`の空を拒否するので、
/// Pythonからは届かない）。F検定（2SLS・k-class）かWald χ²検定（GMM）かは`test`が決める。
///
/// # Errors
/// `test`のエラー。
pub(crate) fn overall_slope_test<E>(
    df_model: usize,
    test: impl FnOnce() -> Result<(f64, f64), E>,
) -> Result<(Option<f64>, Option<f64>), E> {
    if df_model == 0 {
        return Ok((None, None));
    }
    let (statistic, p_value) = test()?;
    Ok((Some(statistic), Some(p_value)))
}

/// 構造方程式の被説明変数の総平方和。重みありの`y`は`sqrt(w)`倍済みなので、元の`y`の重み付き平均で
/// 中心化した`Σw(y−ȳ_w)²`（構造残差の二乗和`Σwe²`と同じ尺度）。
pub(crate) fn structural_total_sum_of_squares(input: &IvInput) -> f64 {
    let y = input.y().col_as_slice(0);
    match input.sqrt_weights() {
        Some(sqrt_weights) => scaled_total_sum_of_squares(y, sqrt_weights, input.has_intercept()),
        None => total_sum_of_squares(y, None, input.has_intercept()),
    }
}

/// 公開する残差は元の尺度（`ε = ε̃/√w`。WLSの`residuals`と同じ。重みなしはそのまま）。
/// 共分散・Wald・過剰識別がスケール後の残差を使い終えた後に呼ぶ。
pub(crate) fn residuals_on_original_scale(input: &IvInput, residuals: Mat<f64>) -> Mat<f64> {
    if input.sqrt_weights().is_none() {
        return residuals;
    }
    let original = input.to_original_scale(residuals.col_as_slice(0));
    Mat::from_fn(residuals.nrows(), 1, |i, _| original[i])
}
