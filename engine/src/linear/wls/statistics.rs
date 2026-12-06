//! 元スケールの予測値・残差と、重み付きのR²・調整済みR²・対数尤度・AIC・BICの計算。
//! 統計量ごとの理由は`wls.rs`のモジュールdoc参照。

use crate::linear::ols::OlsEstimator;
use crate::shared::goodness_of_fit::{
    GaussianGoodnessOfFit, gaussian_goodness_of_fit_from_sums, total_sum_of_squares,
};

/// R²・調整済みR²・対数尤度・AIC・BICを、元の（変換前の）`y`・`weights`から計算し直す。
///
/// 統計量ごとの理由はモジュール冒頭のdocコメント参照。式は共有の
/// `gaussian_goodness_of_fit_from_sums`に集め、WLS固有の2点だけをここで明示する:
/// 重み付き平均の総平方和（`total_sum_of_squares`）と、対数尤度への
/// ヤコビアン補正`+0.5*Σlog(w_i)`（statsmodels `WLS.loglike`と同じ導出）。
/// SSRは元スケールの残差と`weights`から`Σ w_i (y_i - ŷ_i)²`として計算し直す。`estimator`が
/// 変換後データに対して計算したSSRと数学的に同一の値になる（`sqrt(w_i)(y_i-ŷ_i)`の二乗が
/// `w_i(y_i-ŷ_i)²`のため）が、`OlsEstimator`はSSRを公開していないため、O(n)の再計算で得ている。
pub(super) fn weighted_fit_statistics(
    y: &[f64],
    weights: &[f64],
    residuals: &[f64],
    estimator: &OlsEstimator,
) -> GaussianGoodnessOfFit {
    let n = estimator.input().nobs();
    let k = estimator.input().k();
    let has_intercept = estimator.input().has_intercept();

    let ssr: f64 = residuals.iter().zip(weights).map(|(r, w)| w * r * r).sum();
    let sst = total_sum_of_squares(y, Some(weights), has_intercept);
    let sum_log_weights: f64 = weights.iter().map(|w| w.ln()).sum();

    gaussian_goodness_of_fit_from_sums(n, ssr, sst, k, has_intercept).with_log_likelihood_shift(
        0.5 * sum_log_weights,
        n,
        k,
    )
}

/// 元の（重み変換前の）`y`・`x_columns`と推定済みの係数から、元スケールの予測値
/// `ŷ_i = x_i'β̂`と残差`y_i - ŷ_i`を計算する。`estimator.residuals()`（重み付き残差）を
/// そのまま使わない理由は`WlsEstimator`のdocコメントを参照。
pub(super) fn original_scale_fitted_and_residuals(
    y: &[f64],
    x_columns: &[Vec<f64>],
    include_intercept: bool,
    estimator: &OlsEstimator,
) -> (Vec<f64>, Vec<f64>) {
    let params = estimator.params();
    (0..y.len())
        .map(|i| {
            let mut fitted = 0.0;
            let mut col = 0;
            if include_intercept {
                fitted += *params.get(0, 0);
                col = 1;
            }
            for (j, x_col) in x_columns.iter().enumerate() {
                fitted += x_col[i] * *params.get(col + j, 0);
            }
            (fitted, y[i] - fitted)
        })
        .unzip()
}
