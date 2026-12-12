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

/// すでに`sqrt(w)`倍された列で推定した`OlsEstimator`（IVの第一段階。`OlsInput::from_scaled_column_slices`で
/// 組んだもの）から、WLSと同じ元スケールの当てはめ値・残差と重み付きの適合度統計量を得る。
///
/// [`weighted_fit_statistics`]と同じ式だが、元の`y`・`weights`を持たないので、`SSR`は変換後の
/// 残差の二乗和（`Σ(√w·ε)² = Σwε²`）、`SST`は`OlsInput`が持つ重み付き`SST`、`Σln w`は
/// `2Σln√w`で求める。元スケールの当てはめ値・残差は変換後の値を`√w`で割る。
pub(super) fn weighted_fit_from_scaled(
    estimator: &OlsEstimator,
    sqrt_weights: &[f64],
) -> ScaledWeightedFit {
    let n = estimator.input().nobs();
    let k = estimator.input().k();
    let has_intercept = estimator.input().has_intercept();
    debug_assert_eq!(sqrt_weights.len(), n);

    let scaled_residuals = estimator.residuals();
    let ssr: f64 = (0..n).map(|i| scaled_residuals.get(i, 0).powi(2)).sum();
    let sst = estimator.input().outcome_sst();
    let sum_log_weights: f64 = sqrt_weights.iter().map(|sw| 2.0 * sw.ln()).sum();
    let stats = gaussian_goodness_of_fit_from_sums(n, ssr, sst, k, has_intercept)
        .with_log_likelihood_shift(0.5 * sum_log_weights, n, k);

    let scaled_fitted = estimator.fitted_values();
    ScaledWeightedFit {
        fitted_values: (0..n)
            .map(|i| scaled_fitted.get(i, 0) / sqrt_weights[i])
            .collect(),
        residuals: (0..n)
            .map(|i| scaled_residuals.get(i, 0) / sqrt_weights[i])
            .collect(),
        r_squared: stats.r_squared,
        adj_r_squared: stats.adj_r_squared,
        log_likelihood: stats.log_likelihood,
        aic: stats.aic,
        bic: stats.bic,
    }
}

/// [`weighted_fit_from_scaled`]の結果（元スケールの当てはめ値・残差と重み付きの適合度統計量）。
#[derive(Debug, Clone)]
pub struct ScaledWeightedFit {
    pub fitted_values: Vec<f64>,
    pub residuals: Vec<f64>,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    pub log_likelihood: f64,
    pub aic: f64,
    pub bic: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::ols::{CovType, OlsInput};
    use crate::linear::wls::{WlsEstimator, WlsInput};

    /// 変換後の列から作った推定量の元スケールの値・適合度が、元の列から`WlsEstimator`が作る値と
    /// 一致する（IVの第一段階が`WLSResult`を作る経路の検証）。
    #[test]
    fn weighted_fit_from_scaled_matches_wls_estimator() {
        let y = [1.0, 4.0, 2.5, 7.0, 3.0, 5.5];
        let x1 = vec![0.3, -1.0, 2.0, 0.5, 1.5, 2.2];
        let w = [0.5, 2.0, 1.5, 0.25, 3.0, 1.2];
        let sqrt_w: Vec<f64> = w.iter().map(|wi| f64::sqrt(*wi)).collect();
        let scale = |v: &[f64]| -> Vec<f64> { v.iter().zip(&sqrt_w).map(|(a, s)| a * s).collect() };

        for include_intercept in [true, false] {
            let wls = WlsEstimator::fit(
                WlsInput {
                    y: &y,
                    x_columns: std::slice::from_ref(&x1),
                    x_names: vec!["x1".to_string()],
                    include_intercept,
                    dep_var_name: "y".to_string(),
                    weights: &w,
                    weight_name: "w".to_string(),
                },
                CovType::Classical,
                0.95,
            )
            .unwrap();

            let (y_s, x_s) = (scale(&y), scale(&x1));
            let input = OlsInput::from_scaled_column_slices(
                &y_s,
                &[x_s.as_slice()],
                vec!["x1".to_string()],
                include_intercept,
                "y".to_string(),
                &sqrt_w,
            )
            .unwrap();
            let estimator =
                OlsEstimator::fit_with_optional_f_test(input, CovType::Classical, 0.95).unwrap();
            let fit = weighted_fit_from_scaled(&estimator, &sqrt_w);

            let close = |a: f64, b: f64| (a - b).abs() <= 1e-11 * b.abs().max(1.0);
            assert!(close(fit.r_squared, wls.r_squared()), "r_squared");
            assert!(
                close(fit.adj_r_squared, wls.adj_r_squared()),
                "adj_r_squared"
            );
            assert!(
                close(fit.log_likelihood, wls.log_likelihood()),
                "log_likelihood"
            );
            assert!(close(fit.aic, wls.aic()), "aic");
            assert!(close(fit.bic, wls.bic()), "bic");
            for i in 0..y.len() {
                assert!(
                    close(fit.fitted_values[i], wls.fitted_values()[i]),
                    "fitted"
                );
                assert!(close(fit.residuals[i], wls.residuals()[i]), "residuals");
            }
        }
    }
}
