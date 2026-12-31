use crate::shared::design_matrix::{design_matrix_element, new_data_linear_predictor};
use crate::shared::error::CommonError;
use crate::shared::inference;
use crate::shared::large_df::StudentT;

/// 予測値の標準誤差に足す、新規観測の誤差分散（`docs/spec/ols-spec.md`「区間（`interval`）」）。
///
/// 平均の信頼区間は足さない（`Zero`）。OLSの予測区間は全行で`σ̂²`（`Constant`）、WLSの予測区間は
/// 新規観測の重み`w0`に反比例する行ごとの`σ̂²/w0`（`PerRow`）。値は0以上（`+inf`は許す。
/// 重みが極端に小さい行は分散が表せず、区間が無限大になる）。NaN・負は呼び出し側の誤りで`Internal`。
#[derive(Debug, Clone, Copy)]
pub enum ExtraVariance<'a> {
    Zero,
    Constant(f64),
    PerRow(&'a [f64]),
}

impl ExtraVariance<'_> {
    fn is_valid(&self) -> bool {
        // `!(v >= 0.0)`はNaNも弾く
        match self {
            Self::Zero => true,
            Self::Constant(variance) => *variance >= 0.0,
            Self::PerRow(variances) => variances.iter().all(|v| *v >= 0.0),
        }
    }

    fn at(&self, i: usize) -> f64 {
        match self {
            Self::Zero => 0.0,
            Self::Constant(variance) => *variance,
            Self::PerRow(variances) => variances[i],
        }
    }
}

/// 新規データの予測値と、その区間の下限・上限（観測順）。
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionIntervals {
    pub predicted: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

/// 区間の分散`x0'V x0`を求めるための、直交座標の係数の共分散（`V = R⁻¹ M̃ R⁻ᵀ`。
/// `shared::orthonormal`）。`R`と`M̃`はどちらもk×kで、`params`の順。
///
/// `V`そのものを使わないのは、平均が標準偏差より桁違いに大きい説明変数があると`V`の切片の分散が
/// 平均の2乗で大きくなり、`x0'V x0`が桁落ちするため。`z = R⁻ᵀ x0`は切片が先頭の列なら説明変数を
/// 平均まわりに中心化したものになり、`z' M̃ z`は打ち消し合いを含まない。
#[derive(Debug, Clone, Copy)]
pub struct OrthogonalCovariance<'a> {
    /// 設計行列のQR分解`X = QR`の上三角の因子`R`（対角は非零）。
    pub r_factor: &'a [Vec<f64>],
    /// 直交座標のミート`M̃`（対称、小標本補正込み）。
    pub meat: &'a [Vec<f64>],
}

/// 学習済み係数`params`と係数の共分散（`covariance`）から、新規データ（`new_x_columns`）の
/// 予測値`ŷ0 = x0'β̂`と、`ŷ0 ± t·sqrt(x0'V x0 + extra)`の区間を計算する
/// （`docs/spec/ols-spec.md`「区間（`interval`）」。`docs/methods/ols.md`「Prediction intervals」）。
///
/// `df`はt分布の自由度（信頼区間は`cov_type`の推論の自由度、`classical`限定の予測区間は`n-k`）。
/// `extra_variance`が`Zero`なら平均の信頼区間、それ以外なら新規観測の予測区間になる。
/// `new_x_columns`の意味・並びは[`predict_new_data`](super::predict_new_data)と同じ。
/// 予測値は`predict_new_data`と同じ値を返す。
///
/// `x0'V x0`は`z' M̃ z`（`R' z = x0`）として求める。丸めで微小に負になりうるので、負のときだけ0に
/// してから`extra_variance`を足す（`extra_variance`が負の分を吸収しない）。`M̃`のNaNは0にせず区間の
/// NaNとして返す。分散が大きすぎて表せないとき（`z`が有限に収まらないときを含む）は区間が`±inf`に
/// なる。
///
/// # Errors
/// - `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
/// - `df`が0、または`extra_variance`にNaN・負がある: `CommonError::Internal`
///   （`fit`が通った結果の自由度は正で、重みは呼び出し側が正の有限値に検証するので、呼び出し側の誤り）
///
/// # パニックについて
/// `new_x_columns`の本数・`covariance`の大きさ・`extra_variance`の長さが合わないときは
/// `debug_assert_eq!`でパニックする（`predict_new_data`と同じ、呼び出し側の実装契約）。
pub fn predict_intervals(
    params: &[f64],
    has_intercept: bool,
    new_x_columns: &[Vec<f64>],
    covariance: OrthogonalCovariance<'_>,
    df: usize,
    confidence_level: f64,
    extra_variance: ExtraVariance<'_>,
) -> Result<PredictionIntervals, CommonError> {
    let k = params.len();
    debug_assert_eq!(
        new_x_columns.len(),
        k - usize::from(has_intercept),
        "new_x_columns length must match the number of x columns used at fit time"
    );
    let OrthogonalCovariance { r_factor, meat } = covariance;
    debug_assert_eq!(r_factor.len(), k, "r_factor must be k x k");
    debug_assert!(r_factor.iter().all(|row| row.len() == k));
    debug_assert_eq!(meat.len(), k, "meat must be k x k");
    debug_assert!(meat.iter().all(|row| row.len() == k));

    if !(confidence_level > 0.0 && confidence_level < 1.0) {
        return Err(CommonError::InvalidConfidenceLevel { confidence_level });
    }
    if !extra_variance.is_valid() {
        return Err(CommonError::internal(
            "extra variance of a new observation must be non-negative and not NaN",
        ));
    }
    let t_dist = StudentT::new(df as f64).map_err(|e| CommonError::internal(e.to_string()))?;
    let t_crit = inference::critical_value(&t_dist, confidence_level);

    let n = new_x_columns.first().map_or(0, |col| col.len());
    if let ExtraVariance::PerRow(variances) = extra_variance {
        debug_assert_eq!(variances.len(), n);
    }

    let mut predicted = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let mut x0 = vec![0.0; k];
    let mut z = vec![0.0; k];
    for i in 0..n {
        let y0 = new_data_linear_predictor(has_intercept, new_x_columns, i, params);
        for (j, slot) in x0.iter_mut().enumerate() {
            *slot = design_matrix_element(has_intercept, new_x_columns, i, j);
        }
        let mean_variance = mean_variance(&x0, r_factor, meat, &mut z);
        let half_width = t_crit * (mean_variance + extra_variance.at(i)).sqrt();
        predicted.push(y0);
        lower.push(y0 - half_width);
        upper.push(y0 + half_width);
    }

    Ok(PredictionIntervals {
        predicted,
        lower,
        upper,
    })
}

/// `x0' V x0 = z' M̃ z`（`R' z = x0`を前進代入で解く）。`z`は作業領域。
///
/// `x0`は有限なので、`z`が有限でないのはオーバーフローだけ。そのまま2次形式に入れると`0 * inf`で
/// NaNになるので、`+inf`にする。`z`が有限でも大きいと2次形式の途中が`inf - inf`でNaNになるので、
/// 最大の成分で割ってから2次形式を取り、後で`s²`を掛ける（`s²`は作らない。2次形式が0のとき
/// `0 * inf`になる）。
fn mean_variance(x0: &[f64], r: &[Vec<f64>], meat: &[Vec<f64>], z: &mut [f64]) -> f64 {
    for j in 0..x0.len() {
        let known: f64 = (0..j).map(|i| r[i][j] * z[i]).sum();
        z[j] = (x0[j] - known) / r[j][j];
    }
    if z.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = z.iter().fold(1.0_f64, |largest, v| largest.max(v.abs()));
    for v in z.iter_mut() {
        *v /= scale;
    }
    clamp_rounding_negative(quadratic_form(z, meat)) * scale * scale
}

/// 負のときだけ0にする。`f64::max(NaN, 0.0)`は0.0を返してNaNを隠すので使わない。
fn clamp_rounding_negative(variance: f64) -> f64 {
    if variance < 0.0 { 0.0 } else { variance }
}

/// `x'V x`。
fn quadratic_form(x: &[f64], v: &[Vec<f64>]) -> f64 {
    x.iter()
        .zip(v)
        .map(|(&xj, row)| xj * row.iter().zip(x).map(|(&vjl, &xl)| vjl * xl).sum::<f64>())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::ols::{CovType, OlsEstimator, OlsInput, predict_new_data};

    // scipy.stats.t.ppf(0.975, 10)
    const T_975_DF10: f64 = 2.228138851986274;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "actual {actual}, expected {expected}"
        );
    }

    fn cov() -> Vec<Vec<f64>> {
        vec![vec![0.5, 0.1], vec![0.1, 0.2]]
    }

    fn identity(k: usize) -> Vec<Vec<f64>> {
        (0..k)
            .map(|i| (0..k).map(|j| f64::from(u8::from(i == j))).collect())
            .collect()
    }

    /// `R`が単位行列なら`z = x0`で、`M̃`がそのまま係数の共分散`V`になる。
    fn covariance<'a>(r: &'a [Vec<f64>], v: &'a [Vec<f64>]) -> OrthogonalCovariance<'a> {
        OrthogonalCovariance {
            r_factor: r,
            meat: v,
        }
    }

    fn rows(m: &faer::Mat<f64>) -> Vec<Vec<f64>> {
        (0..m.nrows())
            .map(|r| (0..m.ncols()).map(|c| *m.get(r, c)).collect())
            .collect()
    }

    #[test]
    fn confidence_interval_matches_hand_computation() {
        // x0 = (1, 10): x0'Vx0 = 0.5 + 2*0.1*10 + 0.2*100 = 22.5、ŷ0 = 1 + 2*10 = 21
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(2), &cov()),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();
        let half = T_975_DF10 * 22.5_f64.sqrt();

        assert_eq!(out.predicted, vec![21.0]);
        assert_close(out.lower[0], 21.0 - half);
        assert_close(out.upper[0], 21.0 + half);
    }

    #[test]
    fn prediction_interval_adds_the_error_variance_and_is_wider() {
        let confidence = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(2), &cov()),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();
        let prediction = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(2), &cov()),
            10,
            0.95,
            ExtraVariance::Constant(4.0),
        )
        .unwrap();
        let half = T_975_DF10 * (22.5_f64 + 4.0).sqrt();

        assert_close(prediction.upper[0] - 21.0, half);
        assert_close(21.0 - prediction.lower[0], half);
        assert!(prediction.lower[0] < confidence.lower[0]);
        assert!(prediction.upper[0] > confidence.upper[0]);
    }

    #[test]
    fn per_row_extra_variance_is_applied_row_by_row() {
        // 同じx0で、行ごとに足す分散が違う。1行目は0（信頼区間と同じ）、2行目は9。
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0, 10.0]],
            covariance(&identity(2), &cov()),
            10,
            0.95,
            ExtraVariance::PerRow(&[0.0, 9.0]),
        )
        .unwrap();

        assert_close(out.upper[0] - 21.0, T_975_DF10 * 22.5_f64.sqrt());
        assert_close(out.upper[1] - 21.0, T_975_DF10 * 31.5_f64.sqrt());
    }

    #[test]
    fn works_without_intercept() {
        // 切片なし: x0 = (10, 1)、V = [[1, 0], [0, 4]]、x0'Vx0 = 100 + 4 = 104、ŷ0 = 2*10 + 3*1 = 23
        let v = vec![vec![1.0, 0.0], vec![0.0, 4.0]];
        let out = predict_intervals(
            &[2.0, 3.0],
            false,
            &[vec![10.0], vec![1.0]],
            covariance(&identity(v.len()), &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!(out.predicted, vec![23.0]);
        assert_close(out.upper[0] - 23.0, T_975_DF10 * 104.0_f64.sqrt());
    }

    #[test]
    fn predicted_equals_predict_new_data() {
        let columns = vec![vec![0.5, -3.0, 1e3], vec![2.0, 0.0, -7.5]];
        let params = [1.5, -2.0, 0.25];
        let v = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let r = identity(3);
        let out = predict_intervals(
            &params,
            true,
            &columns,
            covariance(&r, &v),
            7,
            0.9,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!(out.predicted, predict_new_data(&params, true, &columns));
    }

    #[test]
    fn zero_covariance_gives_a_degenerate_interval() {
        let v = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(v.len()), &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!((out.lower[0], out.upper[0]), (21.0, 21.0));
    }

    #[test]
    fn slightly_negative_variance_from_rounding_is_clamped_to_zero() {
        let v = vec![vec![-1e-20, 0.0], vec![0.0, 0.0]];
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![0.0]],
            covariance(&identity(v.len()), &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!((out.lower[0], out.upper[0]), (1.0, 1.0));
    }

    #[test]
    fn negative_mean_variance_is_not_absorbed_by_the_extra_variance() {
        // x0'Vx0 = -1（丸めでは説明できない負）は0に切り、extraの4を足すので幅は t*sqrt(4)。
        // 合計（-1 + 4 = 3）で切る実装なら t*sqrt(3)になる。
        let v = vec![vec![-1.0, 0.0], vec![0.0, 0.0]];
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![0.0]],
            covariance(&identity(v.len()), &v),
            10,
            0.95,
            ExtraVariance::Constant(4.0),
        )
        .unwrap();

        assert_close(out.upper[0] - 1.0, T_975_DF10 * 2.0);
    }

    #[test]
    fn nan_covariance_gives_a_nan_interval_not_a_collapsed_one() {
        let v = vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]];
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(v.len()), &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!(out.predicted, vec![21.0]);
        assert!(out.lower[0].is_nan() && out.upper[0].is_nan());
    }

    #[test]
    fn overflowing_variance_gives_an_infinite_interval() {
        // x0 = (1, 1e200): x0'Vx0 = 1e400 は表せず inf。予測値は有限のまま。
        let v = vec![vec![0.0, 0.0], vec![0.0, 1.0]];
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![1e200]],
            covariance(&identity(v.len()), &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert!(out.predicted[0].is_finite());
        assert_eq!(
            (out.lower[0], out.upper[0]),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
    }

    #[test]
    fn unrepresentable_triangular_solution_gives_an_infinite_interval() {
        // `z = R⁻ᵀx0`の第2成分は1e250/1e-70で表せない。そのまま2次形式に入れると`0 * inf`でNaNになる。
        let r = vec![vec![1.0, 0.0], vec![0.0, 1e-70]];
        let v = identity(2);
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![1e250]],
            covariance(&r, &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!(
            (out.lower[0], out.upper[0]),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
    }

    /// `x`の列を`x1 + offset`にして推定し、学習データの位置にある4点の区間の半幅を返す。
    /// `has_intercept`が偽のときは、切片の代わりに定数1の列を`x`に入れる。
    fn half_widths(offset: f64, has_intercept: bool, cov_type: CovType) -> Vec<f64> {
        // `x1`は1/8の倍数なので、整数の`offset`を足しても丸めが入らない
        let x1 = [-1.5, -0.875, -0.25, 0.125, 0.5, 1.0, 1.625, 2.25];
        let y = [-0.7, 0.1, 0.9, 1.0, 1.9, 2.2, 3.4, 3.9];
        let mut columns = vec![x1.iter().map(|x| x + offset).collect::<Vec<f64>>()];
        let mut names = vec!["x1".to_string()];
        if !has_intercept {
            columns.push(vec![1.0; x1.len()]);
            names.push("one".to_string());
        }
        let input =
            OlsInput::from_columns(&y, &columns, names, has_intercept, "y".to_string()).unwrap();
        let fit = OlsEstimator::fit(input, cov_type, 0.95).unwrap();
        let params: Vec<f64> = (0..2).map(|j| *fit.params().get(j, 0)).collect();
        let (r, meat) = (rows(fit.r_factor()), rows(fit.orthogonal_meat()));
        let new_columns: Vec<Vec<f64>> = columns.iter().map(|c| c[..4].to_vec()).collect();
        let out = predict_intervals(
            &params,
            has_intercept,
            &new_columns,
            covariance(&r, &meat),
            fit.df_inference(),
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();
        out.upper
            .iter()
            .zip(&out.lower)
            .map(|(upper, lower)| 0.5 * (upper - lower))
            .collect()
    }

    #[test]
    fn interval_width_does_not_depend_on_the_offset_of_a_regressor() {
        // `x0'Vx0`を元の尺度の`V`から作ると、`offset = 2^20`で半幅が1e-5〜1e-4ずれる。
        for has_intercept in [true, false] {
            for cov_type in [CovType::Classical, CovType::Hc1] {
                let reference = half_widths(0.0, has_intercept, cov_type.clone());
                let shifted = half_widths(1_048_576.0, has_intercept, cov_type.clone());
                for (actual, expected) in shifted.iter().zip(&reference) {
                    assert!(
                        (actual - expected).abs() <= 1e-8 * expected,
                        "has_intercept={has_intercept} {cov_type:?}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn huge_regressors_with_a_correlated_covariance_give_an_infinite_interval() {
        // `z = (1e200, -5e199)`は有限だが、`z' M̃ z`の項は`+inf`と`-inf`に溢れる（和はNaN）。
        let v = vec![vec![1.0, 0.9], vec![0.9, 1.0]];
        let out = predict_intervals(
            &[1.0, 2.0],
            false,
            &[vec![1e200], vec![-5e199]],
            covariance(&identity(2), &v),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_eq!(
            (out.lower[0], out.upper[0]),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
    }

    #[test]
    fn infinite_extra_variance_gives_an_infinite_interval() {
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(2), &cov()),
            10,
            0.95,
            ExtraVariance::PerRow(&[f64::INFINITY]),
        )
        .unwrap();

        assert_eq!(
            (out.lower[0], out.upper[0]),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
    }

    #[test]
    fn rejects_negative_or_nan_extra_variance() {
        for extra in [
            ExtraVariance::Constant(-1.0),
            ExtraVariance::Constant(f64::NAN),
            ExtraVariance::PerRow(&[1.0, -1e-9]),
            ExtraVariance::PerRow(&[f64::NAN, 1.0]),
        ] {
            let err = predict_intervals(
                &[1.0, 2.0],
                true,
                &[vec![10.0, 10.0]],
                covariance(&identity(2), &cov()),
                10,
                0.95,
                extra,
            )
            .unwrap_err();
            assert!(
                matches!(err, CommonError::Internal { .. }),
                "{extra:?}: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_confidence_level_outside_open_unit_interval() {
        for level in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
            let err = predict_intervals(
                &[1.0, 2.0],
                true,
                &[vec![10.0]],
                covariance(&identity(2), &cov()),
                10,
                level,
                ExtraVariance::Zero,
            )
            .unwrap_err();
            assert!(
                matches!(err, CommonError::InvalidConfidenceLevel { .. }),
                "level {level}: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_zero_degrees_of_freedom() {
        let err = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![10.0]],
            covariance(&identity(2), &cov()),
            0,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap_err();

        assert!(matches!(err, CommonError::Internal { .. }), "{err:?}");
    }

    #[test]
    fn empty_new_data_gives_empty_columns() {
        let out = predict_intervals(
            &[1.0, 2.0],
            true,
            &[vec![]],
            covariance(&identity(2), &cov()),
            10,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert!(out.predicted.is_empty() && out.lower.is_empty() && out.upper.is_empty());
    }

    #[test]
    fn interval_at_zero_regressors_equals_the_intercept_confidence_interval_of_fit() {
        // x = 0 の予測値は切片そのもの。信頼区間は係数の信頼区間（`conf_lower`/`conf_upper`）と一致する。
        let y = vec![1.1, 2.9, 5.2, 6.8, 9.3, 10.7];
        let x_columns = vec![vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]];
        let input = OlsInput::from_columns(
            &y,
            &x_columns,
            vec!["x1".to_string()],
            true,
            "y".to_string(),
        )
        .unwrap();
        let fit = OlsEstimator::fit(input, CovType::Classical, 0.9).unwrap();
        let params: Vec<f64> = (0..2).map(|j| *fit.params().get(j, 0)).collect();
        let (r, meat) = (rows(fit.r_factor()), rows(fit.orthogonal_meat()));

        let out = predict_intervals(
            &params,
            true,
            &[vec![0.0]],
            covariance(&r, &meat),
            fit.df_inference(),
            0.9,
            ExtraVariance::Zero,
        )
        .unwrap();

        assert_close(out.predicted[0], params[0]);
        assert_close(out.lower[0], *fit.conf_lower().get(0, 0));
        assert_close(out.upper[0], *fit.conf_upper().get(0, 0));
    }

    #[test]
    fn intervals_at_the_regressor_mean_match_the_closed_forms_of_a_fitted_model() {
        // 単回帰（切片あり）の閉形式: x0 = x̄ のとき、平均の分散は σ̂²/n、新規観測の分散は σ̂²(1 + 1/n)。
        // 傾きと非対角の共分散を通る検証（x=0 の切片だけでは見えない）。
        let y = vec![1.1, 2.9, 5.2, 6.8, 9.3, 10.7, 13.4];
        let x = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let n = y.len();
        let x_bar = x.iter().sum::<f64>() / n as f64;
        let input = OlsInput::from_columns(
            &y,
            std::slice::from_ref(&x),
            vec!["x1".to_string()],
            true,
            "y".to_string(),
        )
        .unwrap();
        let fit = OlsEstimator::fit(input, CovType::Classical, 0.95).unwrap();
        let params: Vec<f64> = (0..2).map(|j| *fit.params().get(j, 0)).collect();
        let (r, meat) = (rows(fit.r_factor()), rows(fit.orthogonal_meat()));
        let df = fit.df_resid();
        let sigma2 = (0..n)
            .map(|i| fit.residuals().get(i, 0).powi(2))
            .sum::<f64>()
            / df as f64;
        let t = crate::shared::inference::critical_value(
            &crate::shared::large_df::StudentT::new(df as f64).unwrap(),
            0.95,
        );

        let mean = predict_intervals(
            &params,
            true,
            &[vec![x_bar]],
            covariance(&r, &meat),
            df,
            0.95,
            ExtraVariance::Zero,
        )
        .unwrap();
        let new = predict_intervals(
            &params,
            true,
            &[vec![x_bar]],
            covariance(&r, &meat),
            df,
            0.95,
            ExtraVariance::Constant(sigma2),
        )
        .unwrap();

        assert_close(
            mean.upper[0] - mean.predicted[0],
            t * (sigma2 / n as f64).sqrt(),
        );
        assert_close(
            new.upper[0] - new.predicted[0],
            t * (sigma2 * (1.0 + 1.0 / n as f64)).sqrt(),
        );
        // ŷ(x̄) = ȳ
        assert_close(mean.predicted[0], y.iter().sum::<f64>() / n as f64);
    }
}
