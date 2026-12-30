//! 多項ロジットの限界効果`∂P(y = j)/∂x_m`と、そのデルタ法。
//!
//! ## 式
//!
//! カテゴリ`j`の確率`P_j`を`x_m`で微分すると`P_j·d_jm`、`d_jm = β_jm - Σ_l P_l β_lm`（基準カテゴリは
//! `β = 0`）。2値・順序モデルの`w·β_m`の形にならないので、ヤコビアンはここで作る。方程式`q`の係数
//! `β_qr`についての微分は
//!
//! `x_r·P_j[(1[j=q] - P_q) d_jm - P_q d_qm] + 1[r=m]·P_j(1[j=q] - P_q)`
//!
//! `at="overall"`は観測ごとの効果とヤコビアンの平均、`"mean"`・`"median"`は代表点（`x`の列ごとの平均・
//! 中央値。切片の列は1）での値。全カテゴリの確率の和は1なので、説明変数ごとに効果の和は0。
//!
//! `d_jm`は`Σ_{l≠j} P_l (β_jm - β_lm)`、`1 - P_j`は他のカテゴリの和で作る（`P_j`が1に近いときに桁落ち
//! しない）。

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};

use super::model::{blocks, equation_of, visit_rows};
use crate::nonlinear::common::{
    CategoryMarginalEffects, MarginalEffectsAt, MleError, column_means, column_medians,
    marginal_effects_from_jacobian, validate_confidence_level,
};
use crate::shared::avx_state::clear_upper_avx_state;

/// 限界効果の計算に要る、推定結果の一部（`clippy::too_many_arguments`を避けるため）。
pub(super) struct FittedForMarginalEffects<'a> {
    /// 設計行列（`params`と同じ座標。限界効果は標準化した座標で呼ぶ。切片ありは先頭列が定数項）
    pub(super) x: &'a Mat<f64>,
    /// 1つの方程式の係数名（`x`の列の順）
    pub(super) param_names: &'a [String],
    pub(super) has_intercept: bool,
    /// カテゴリのコード（基準を含む`J`個、昇順）
    pub(super) categories: &'a [i64],
    /// `categories`の中の基準カテゴリの位置
    pub(super) base_index: usize,
    /// 基準以外の方程式を外側にした`(J-1)k`個
    pub(super) params: &'a [f64],
    /// `params`の分散共分散行列
    pub(super) cov_params: &'a Mat<f64>,
}

/// 効果とヤコビアン。行は（説明変数, カテゴリ）で、`x`の列の順、同じ説明変数の中ではカテゴリの昇順。
struct EffectsAndJacobian {
    effect: Vec<f64>,
    /// 行ごとの、`params`についての勾配
    jacobian: Vec<Vec<f64>>,
}

/// `points`の行（観測、または代表点1行）について平均した効果とヤコビアン。`first_column`は効果を
/// 持つ最初の列（切片ありは1）。
fn effects_and_jacobian(
    points: &Mat<f64>,
    params: &[f64],
    base_index: usize,
    first_column: usize,
) -> EffectsAndJacobian {
    let (n, k) = (points.nrows(), points.ncols());
    let m = params.len() / k;
    let n_categories = m + 1;
    let n_columns = k - first_column;
    // 方程式の番号（基準は`m`）で引く係数。
    let coefficient = |equation: usize, c: usize| {
        if equation < m {
            params[equation * k + c]
        } else {
            0.0
        }
    };
    let weight = 1.0 / n as f64;

    // すべて方程式の番号で引く。
    let mut effect = vec![0.0; n_categories * n_columns];
    // `1[r=m]`の項: `P_j(1[j=q] - P_q)`の平均。添字は`j·m + q`。
    let mut same_column = vec![0.0; n_categories * m];
    // `x_r`の項: ブロック`(j, q)`は`k × n_columns`。
    let mut cross: Vec<Mat<f64>> = (0..n_categories * m)
        .map(|_| Mat::zeros(k, n_columns))
        .collect();

    for (start, n_rows) in blocks(n) {
        let mut probabilities = Mat::<f64>::zeros(n_rows, n_categories);
        // `δ_jq - P_q`の`j = q`の場合（`1 - P_q`）。
        let mut complements = Mat::<f64>::zeros(n_rows, m);
        visit_rows(points, params, start, n_rows, |row| {
            let r = row.row - start;
            for j in 0..n_categories {
                *probabilities.get_mut(r, j) = row.probability(j);
            }
            for q in 0..m {
                *complements.get_mut(r, q) = row.complement(q);
            }
        });
        // `d_jm`。列は`j·n_columns + c`。
        let mut d = Mat::<f64>::zeros(n_rows, n_categories * n_columns);
        for j in 0..n_categories {
            for c in 0..n_columns {
                let column = first_column + c;
                for l in (0..n_categories).filter(|&l| l != j) {
                    let difference = coefficient(j, column) - coefficient(l, column);
                    for r in 0..n_rows {
                        *d.get_mut(r, j * n_columns + c) += *probabilities.get(r, l) * difference;
                    }
                }
                for r in 0..n_rows {
                    effect[j * n_columns + c] +=
                        weight * *probabilities.get(r, j) * *d.get(r, j * n_columns + c);
                }
            }
        }
        let x = points.as_ref().subrows(start, n_rows);
        let mut factor = Mat::<f64>::zeros(n_rows, n_columns);
        let mut delta = vec![0.0; n_rows];
        for j in 0..n_categories {
            for q in 0..m {
                for (r, value) in delta.iter_mut().enumerate() {
                    *value = if j == q {
                        *complements.get(r, q)
                    } else {
                        -*probabilities.get(r, q)
                    };
                    same_column[j * m + q] += weight * *probabilities.get(r, j) * *value;
                }
                for c in 0..n_columns {
                    for (r, &delta_r) in delta.iter().enumerate() {
                        *factor.get_mut(r, c) = *probabilities.get(r, j)
                            * (delta_r * *d.get(r, j * n_columns + c)
                                - *probabilities.get(r, q) * *d.get(r, q * n_columns + c));
                    }
                }
                matmul(
                    cross[j * m + q].as_mut(),
                    Accum::Add,
                    x.transpose(),
                    factor.as_ref(),
                    weight,
                    Par::Seq,
                );
                // 次の`(j, q)`は要素ごとのループで作る（`shared::avx_state`）。
                clear_upper_avx_state();
            }
        }
    }

    // （説明変数, カテゴリの昇順）の行に並べる。
    let rows = (0..n_columns).flat_map(|c| (0..n_categories).map(move |position| (c, position)));
    let (effect, jacobian) = rows
        .map(|(c, position)| {
            let j = equation_of(position, base_index, m);
            let mut gradient = vec![0.0; m * k];
            for (q, block) in gradient.chunks_mut(k).enumerate() {
                for (r, value) in block.iter_mut().enumerate() {
                    *value = *cross[j * m + q].get(r, c);
                }
                block[first_column + c] += same_column[j * m + q];
            }
            (effect[j * n_columns + c], gradient)
        })
        .unzip();
    EffectsAndJacobian { effect, jacobian }
}

/// 多項ロジットの限界効果とデルタ法の標準誤差・z統計量・p値・信頼区間。
///
/// # Errors
/// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
pub(super) fn multinomial_marginal_effects(
    model: FittedForMarginalEffects,
    at: MarginalEffectsAt,
    confidence_level: f64,
) -> Result<CategoryMarginalEffects, MleError> {
    let FittedForMarginalEffects {
        x,
        param_names,
        has_intercept,
        categories,
        base_index,
        params,
        cov_params,
    } = model;
    // ヤコビアンは`n`に比例して重いので、先に弾く。
    validate_confidence_level(confidence_level)?;
    let first_column = usize::from(has_intercept);
    let point = |values: Vec<f64>| Mat::from_fn(1, x.ncols(), |_, j| values[j]);
    let EffectsAndJacobian { effect, jacobian } = match at {
        MarginalEffectsAt::Overall => effects_and_jacobian(x, params, base_index, first_column),
        MarginalEffectsAt::Mean => {
            effects_and_jacobian(&point(column_means(x)), params, base_index, first_column)
        }
        MarginalEffectsAt::Median => {
            effects_and_jacobian(&point(column_medians(x)), params, base_index, first_column)
        }
    };

    let regressors = &param_names[first_column..];
    let row_names: Vec<String> = regressors
        .iter()
        .flat_map(|name| std::iter::repeat_n(name.clone(), categories.len()))
        .collect();
    let row_categories: Vec<i64> = regressors
        .iter()
        .flat_map(|_| categories.iter().copied())
        .collect();
    let effects =
        marginal_effects_from_jacobian(row_names, effect, &jacobian, cov_params, confidence_level)?;
    Ok(CategoryMarginalEffects::new(effects, row_categories))
}

#[cfg(test)]
mod tests {

    use super::super::model::{BLOCK_ROWS, softmax};
    use super::*;
    use crate::shared::error::CommonError;

    /// 切片+2変数。
    fn design(n: usize) -> Mat<f64> {
        Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => ((i * 37 % 11) as f64) / 5.0 - 1.0,
            _ => ((i * 13 % 7) as f64) / 3.0 - 0.5,
        })
    }

    /// 4カテゴリ（方程式3個）。
    const PARAMS: [f64; 9] = [0.3, -0.2, 0.5, -0.4, 0.7, 0.1, 0.2, 0.4, -0.6];

    /// 方程式の順（最後が基準）の確率の、観測の平均。効果を独立に作り直すための直接の計算。
    fn mean_probabilities(points: &Mat<f64>, params: &[f64]) -> Vec<f64> {
        let k = points.ncols();
        let m = params.len() / k;
        let mut mean = vec![0.0; m + 1];
        for i in 0..points.nrows() {
            let eta: Vec<f64> = params
                .chunks(k)
                .map(|b| (0..k).map(|c| *points.get(i, c) * b[c]).sum())
                .collect();
            let mut p = vec![0.0; m + 1];
            softmax(&eta, &mut p);
            for (total, p) in mean.iter_mut().zip(p) {
                *total += p / points.nrows() as f64;
            }
        }
        mean
    }

    /// 効果は、列を同じ幅だけずらした確率の平均の中心差分（基準の位置ごと）。
    #[test]
    fn effects_are_the_derivatives_of_the_mean_probabilities() {
        let x = design(25);
        let h = 1e-5;
        for base_index in 0..4 {
            let result = effects_and_jacobian(&x, &PARAMS, base_index, 1);
            for c in 0..2 {
                let shifted = |step: f64| {
                    Mat::from_fn(x.nrows(), 3, |i, j| {
                        *x.get(i, j) + if j == c + 1 { step } else { 0.0 }
                    })
                };
                let up = mean_probabilities(&shifted(h), &PARAMS);
                let down = mean_probabilities(&shifted(-h), &PARAMS);
                for position in 0..4 {
                    let j = equation_of(position, base_index, 3);
                    let numeric = (up[j] - down[j]) / (2.0 * h);
                    let analytic = result.effect[c * 4 + position];
                    assert!(
                        (numeric - analytic).abs() < 1e-9,
                        "base={base_index} c={c} position={position}: {analytic} vs {numeric}"
                    );
                }
            }
        }
    }

    /// ヤコビアンは、効果を各パラメータで中心差分したもの（切片の有無の両方）。
    #[test]
    fn jacobian_matches_numerical_differentiation_of_the_effects() {
        let x = design(25);
        let h = 1e-6;
        for first_column in [0, 1] {
            let result = effects_and_jacobian(&x, &PARAMS, 2, first_column);
            assert_eq!(result.effect.len(), (3 - first_column) * 4);
            for p in 0..PARAMS.len() {
                let (mut up, mut down) = (PARAMS, PARAMS);
                up[p] += h;
                down[p] -= h;
                let up = effects_and_jacobian(&x, &up, 2, first_column).effect;
                let down = effects_and_jacobian(&x, &down, 2, first_column).effect;
                for (row, gradient) in result.jacobian.iter().enumerate() {
                    let numeric = (up[row] - down[row]) / (2.0 * h);
                    assert!(
                        (numeric - gradient[p]).abs() < 1e-8,
                        "row={row} p={p}: {} vs {numeric}",
                        gradient[p]
                    );
                }
            }
        }
    }

    /// 行ブロックに分けても、観測を何度か繰り返したデータの平均は元のデータの平均と同じ。
    #[test]
    fn averages_cover_every_row_across_blocks() {
        let n = 25;
        let x = design(n);
        let repeats = BLOCK_ROWS / n + 2;
        let repeated = Mat::from_fn(n * repeats, 3, |i, j| *x.get(i % n, j));
        let once = effects_and_jacobian(&x, &PARAMS, 0, 1);
        let many = effects_and_jacobian(&repeated, &PARAMS, 0, 1);
        for (a, b) in once.effect.iter().zip(&many.effect) {
            assert!((a - b).abs() < 1e-13, "{a} vs {b}");
        }
        for (a, b) in once.jacobian.iter().zip(&many.jacobian) {
            for (p, q) in a.iter().zip(b) {
                assert!((p - q).abs() < 1e-13, "{p} vs {q}");
            }
        }
    }

    /// あるカテゴリの確率が1に丸まる点でも、効果は他のカテゴリの確率の大きさを保つ。
    #[test]
    fn effects_keep_precision_when_one_probability_rounds_to_one() {
        // 切片なし・1変数。方程式の係数は40と0、基準は0。`x = 1`で`P_0`は1に丸まる。
        let x = Mat::from_fn(1, 1, |_, _| 1.0);
        let result = effects_and_jacobian(&x, &[40.0, 0.0], 2, 0);
        let small = (-40.0_f64).exp();
        // `P_0 d_0 ≈ 40·(P_1 + P_2)`、`P_1 d_1 ≈ -40·P_1`。
        let expected = [80.0 * small, -40.0 * small, -40.0 * small];
        for (actual, expected) in result.effect.iter().zip(expected) {
            assert!(
                (actual / expected - 1.0).abs() < 1e-12,
                "{actual} vs {expected}"
            );
        }
    }

    fn marginal_effects(
        x: &Mat<f64>,
        at: MarginalEffectsAt,
        confidence_level: f64,
    ) -> Result<CategoryMarginalEffects, MleError> {
        let names = ["const", "x1", "x2"].map(String::from);
        let cov_params = Mat::from_fn(9, 9, |i, j| if i == j { 0.04 } else { 0.001 });
        multinomial_marginal_effects(
            FittedForMarginalEffects {
                x,
                param_names: &names,
                has_intercept: true,
                categories: &[2, 3, 4, 5],
                base_index: 1,
                params: &PARAMS,
                cov_params: &cov_params,
            },
            at,
            confidence_level,
        )
    }

    #[test]
    fn rows_are_ordered_by_regressor_then_category_and_effects_sum_to_zero() {
        let x = design(25);
        for at in [
            MarginalEffectsAt::Overall,
            MarginalEffectsAt::Mean,
            MarginalEffectsAt::Median,
        ] {
            let result = marginal_effects(&x, at, 0.95).unwrap();
            let effects = result.effects();
            assert_eq!(
                effects.param_names(),
                ["x1", "x1", "x1", "x1", "x2", "x2", "x2", "x2"]
            );
            assert_eq!(result.categories(), [2, 3, 4, 5, 2, 3, 4, 5]);
            for c in 0..2 {
                let total: f64 = effects.effect()[c * 4..(c + 1) * 4].iter().sum();
                assert!(total.abs() < 1e-15, "{at:?}: {total}");
            }
            // 共分散は行の順の`8×8`で、対角の平方根が標準誤差。カテゴリで足すと0。
            let cov = effects.cov();
            assert_eq!((cov.nrows(), cov.ncols()), (8, 8));
            for i in 0..8 {
                assert_eq!(effects.std_errors()[i], cov.get(i, i).sqrt());
                for c in 0..2 {
                    let total: f64 = (c * 4..(c + 1) * 4).map(|j| *cov.get(j, i)).sum();
                    assert!(total.abs() < 1e-15, "{at:?} row {i}: {total}");
                }
            }
        }
    }

    /// `"mean"`・`"median"`は、その代表点1行での値と同じ。
    #[test]
    fn representative_points_use_the_column_means_and_medians() {
        let x = design(25);
        for (at, values) in [
            (MarginalEffectsAt::Mean, column_means(&x)),
            (MarginalEffectsAt::Median, column_medians(&x)),
        ] {
            let result = marginal_effects(&x, at, 0.95).unwrap();
            let point = Mat::from_fn(1, 3, |_, j| values[j]);
            let expected = effects_and_jacobian(&point, &PARAMS, 1, 1);
            assert_eq!(result.effects().effect(), expected.effect);
        }
    }

    #[test]
    fn invalid_confidence_level_is_rejected() {
        let error = marginal_effects(&design(10), MarginalEffectsAt::Overall, 1.0).unwrap_err();
        assert_eq!(
            error,
            MleError::Common(CommonError::InvalidConfidenceLevel {
                confidence_level: 1.0
            })
        );
    }
}
