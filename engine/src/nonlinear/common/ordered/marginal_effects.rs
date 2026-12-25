//! 順序モデルの限界効果（リンク非依存）: カテゴリごとの`w_j`とその勾配`s_j`、（説明変数, カテゴリ）
//! ごとの行に並べた結果[`OrderedMarginalEffects`]。
//!
//! ## 式
//!
//! カテゴリ番号`j`（`0..K`）の確率`P_j = F(τ_j - η) - F(τ_{j-1} - η)`（端は`τ_{-1} = -∞`・
//! `τ_{K-1} = +∞`）を`x_m`で微分すると`∂P_j/∂x_m = w_j·β_m`、
//! `w_j = f(τ_{j-1} - η) - f(τ_j - η)`（端では`f = 0`）。2値モデルと同じ`g = w·β_m`の形なので、
//! デルタ法は`marginal_effects_from_w_s`をカテゴリごとに呼んで共有する（ヤコビアンは`k×p`、
//! `p = k + K - 1`）。`w_j`の全パラメータ`θ = (β, τ)`についての勾配`s_j`は、`a = τ_j - η`・
//! `b = τ_{j-1} - η`として
//!
//! - `∂w_j/∂β_l = (f'(a) - f'(b))·x_l`
//! - `∂w_j/∂τ_j = -f'(a)`、`∂w_j/∂τ_{j-1} = f'(b)`（他の閾値は0）
//!
//! `f`は`exp(ln f)`、`f' = f·g`（`g = f'/f`）で作る。`g`は有限の引数でしか呼ばない（端の`±∞`では
//! `f = f' = 0`として項を落とす）。`at="overall"`は観測ごとの`w_j`・`s_j`の平均、`"mean"`・`"median"`は
//! 代表点での値。全カテゴリの確率の和は1なので、`Σ_j w_j = 0`・`Σ_j s_j = 0`（効果の和も0）。

use faer::Mat;

use super::link::OrderedLink;
use crate::nonlinear::common::{
    FittedModelForMarginalEffects, MarginalEffects, MarginalEffectsAt, MleError, column_means,
    column_medians, delta_method_cov, dydx_and_jacobian, linear_predictor,
    marginal_effects_from_w_s,
};

/// 順序モデルの限界効果。行は（説明変数, カテゴリ）ごとで、`x`の列の順、同じ説明変数の中では
/// カテゴリの昇順に並ぶ（`n_rows = k·K`）。`effects`の`param_names`は行ごとの説明変数名（同じ名前が
/// `K`回続く）で、`categories`は行ごとのカテゴリのコード。
#[derive(Debug)]
pub struct OrderedMarginalEffects {
    effects: MarginalEffects,
    categories: Vec<i64>,
}

impl OrderedMarginalEffects {
    /// 行ごとの効果・標準誤差・統計量（`param_names`は行ごとの説明変数名）
    pub fn effects(&self) -> &MarginalEffects {
        &self.effects
    }

    /// 行ごとのカテゴリのコード
    pub fn categories(&self) -> &[i64] {
        &self.categories
    }
}

/// 閾値の位置`t = τ - η`での`(f(t), f'(t))`。`t`は`η`が有限なら有限（端のカテゴリには閾値が無く、
/// 呼び出し側が`(0, 0)`にする）。
#[inline]
fn pdf_and_slope<L: OrderedLink>(t: f64) -> (f64, f64) {
    let f = L::ln_pdf(t).exp();
    (f, f * L::pdf_log_slope(t))
}

/// 全カテゴリの`w_j`（長さ`K`）・`s_j`（`K`本、長さ`p = k + K - 1`）の和と、観測ごとに使い回す
/// 閾値ごとの`(f, f')`の作業領域。
struct Accumulator {
    k: usize,
    w: Vec<f64>,
    s: Vec<Vec<f64>>,
    at_cut: Vec<(f64, f64)>,
}

impl Accumulator {
    fn new(k: usize, n_cut: usize) -> Self {
        Self {
            k,
            w: vec![0.0; n_cut + 1],
            s: vec![vec![0.0; k + n_cut]; n_cut + 1],
            at_cut: vec![(0.0, 0.0); n_cut],
        }
    }

    /// 1点（線形予測子`eta`、説明変数の値`x_at(l)`）の全カテゴリの`w_j`・`s_j`に`weight`を掛けて足す。
    fn add_point<L: OrderedLink>(
        &mut self,
        eta: f64,
        x_at: impl Fn(usize) -> f64,
        cutpoints: &[f64],
        weight: f64,
    ) {
        let Self { k, w, s, at_cut } = self;
        let k = *k;
        let n_cut = cutpoints.len();
        // 閾値ごとの`(f, f')`。カテゴリ`j`の上端は閾値`j`、下端は閾値`j-1`。
        for (slot, &tau) in at_cut.iter_mut().zip(cutpoints) {
            *slot = pdf_and_slope::<L>(tau - eta);
        }
        for (j, (w_j, s_j)) in w.iter_mut().zip(s.iter_mut()).enumerate() {
            let (f_upper, d_upper) = at_cut.get(j).copied().unwrap_or((0.0, 0.0));
            let (f_lower, d_lower) = j
                .checked_sub(1)
                .and_then(|r| at_cut.get(r).copied())
                .unwrap_or((0.0, 0.0));
            *w_j += weight * (f_lower - f_upper);
            let slope_coef = weight * (d_upper - d_lower);
            for (l, s_jl) in s_j[..k].iter_mut().enumerate() {
                *s_jl += slope_coef * x_at(l);
            }
            if j < n_cut {
                s_j[k + j] -= weight * d_upper;
            }
            if j > 0 {
                s_j[k + j - 1] += weight * d_lower;
            }
        }
    }
}

/// 全カテゴリの`w_j`（長さ`K`）と、その全パラメータについての勾配`s_j`（`K`本、長さ`p`）。
/// `x`は切片列を持たない説明変数（元のスケール）、`params`は傾き`k`個の後に閾値`K-1`個。
pub(super) fn ordered_w_and_s<L: OrderedLink>(
    x: &Mat<f64>,
    params: &[f64],
    at: MarginalEffectsAt,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let k = x.ncols();
    let (slopes, cutpoints) = params.split_at(k);
    let mut acc = Accumulator::new(k, cutpoints.len());
    match at {
        MarginalEffectsAt::Overall => {
            let n = x.nrows();
            let weight = 1.0 / n as f64;
            for i in 0..n {
                let eta = linear_predictor(x, i, slopes);
                acc.add_point::<L>(eta, |l| *x.get(i, l), cutpoints, weight);
            }
        }
        MarginalEffectsAt::Mean | MarginalEffectsAt::Median => {
            let point = if at == MarginalEffectsAt::Mean {
                column_means(x)
            } else {
                column_medians(x)
            };
            let eta: f64 = point.iter().zip(slopes).map(|(v, b)| v * b).sum();
            acc.add_point::<L>(eta, |l| point[l], cutpoints, 1.0);
        }
    }
    (acc.w, acc.s)
}

/// 順序モデルの推定結果のうち、限界効果の計算に要るもの（`clippy::too_many_arguments`を避けるため）。
pub(crate) struct OrderedFittedForMarginalEffects<'a> {
    /// 説明変数（切片列なし、元のスケール）
    pub(crate) x: &'a Mat<f64>,
    /// 説明変数名（`x`の列の順）
    pub(crate) x_names: &'a [String],
    /// カテゴリのコード（昇順、`K`個）
    pub(crate) categories: &'a [i64],
    /// 傾き`k`個の後に閾値`K-1`個
    pub(crate) params: &'a [f64],
    /// `params`の分散共分散行列（`p×p`）
    pub(crate) cov_params: &'a Mat<f64>,
}

/// 順序モデルの限界効果とデルタ法の標準誤差・z統計量・p値・信頼区間。
///
/// # Errors
/// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
pub(crate) fn ordered_marginal_effects<L: OrderedLink>(
    model: OrderedFittedForMarginalEffects,
    at: MarginalEffectsAt,
    confidence_level: f64,
) -> Result<OrderedMarginalEffects, MleError> {
    let OrderedFittedForMarginalEffects {
        x,
        x_names,
        categories,
        params,
        cov_params,
    } = model;
    let k = x.ncols();
    let (w, s) = ordered_w_and_s::<L>(x, params, at);
    let per_category = w
        .iter()
        .zip(&s)
        .map(|(&w_j, s_j)| {
            marginal_effects_from_w_s(
                FittedModelForMarginalEffects {
                    param_names: x_names,
                    has_intercept: false,
                    k,
                    params,
                    cov_params,
                },
                w_j,
                s_j,
                confidence_level,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    // カテゴリごとの結果（各`k`行）を、説明変数ごと・カテゴリの昇順の行に並べ替える。
    let n_rows = k * categories.len();
    let column = |get: fn(&MarginalEffects) -> &[f64]| -> Vec<f64> {
        (0..k)
            .flat_map(|l| per_category.iter().map(move |e| get(e)[l]))
            .collect()
    };
    let param_names: Vec<String> = x_names
        .iter()
        .flat_map(|name| std::iter::repeat_n(name.clone(), categories.len()))
        .collect();
    let row_categories: Vec<i64> = (0..k).flat_map(|_| categories.iter().copied()).collect();
    debug_assert_eq!(param_names.len(), n_rows);
    // 行ごとのヤコビアンを（説明変数, カテゴリ）の順に並べ、カテゴリをまたぐ共分散も含む
    // `kK×kK`の`J Σ Jᵀ`を作る。変数ごとに効果の和が0なので、行列は構造的に特異
    // （階数は高々`k+K-2`。効果が`β_m·w_j`の形で、`β`を定数倍して`w`を逆数倍しても効果が変わらないため）。逆行列を取る利用は呼び出し側の責任。
    let jacobians: Vec<Mat<f64>> = w
        .iter()
        .zip(&s)
        .map(|(&w_j, s_j)| dydx_and_jacobian(k, params, w_j, s_j).1)
        .collect();
    let jac_rows: Vec<Vec<f64>> = (0..k)
        .flat_map(|l| {
            jacobians
                .iter()
                .map(move |jac| (0..params.len()).map(|m| *jac.get(l, m)).collect())
        })
        .collect();
    let cov = delta_method_cov(&jac_rows, cov_params);
    let effects = MarginalEffects::from_parts(
        param_names,
        column(MarginalEffects::effect),
        column(MarginalEffects::std_errors),
        column(MarginalEffects::test_stats),
        column(MarginalEffects::p_values),
        column(MarginalEffects::conf_lower),
        column(MarginalEffects::conf_upper),
        cov,
    );

    Ok(OrderedMarginalEffects {
        effects,
        categories: row_categories,
    })
}

#[cfg(test)]
mod tests {

    use super::super::link::{LogisticLink, NormalLink};
    use super::super::model::category_probabilities;
    use super::*;
    use crate::shared::error::CommonError;

    /// `n=7`・`k=2`の固定の説明変数（中央値が平均と異なるよう非対称）。
    fn design() -> Mat<f64> {
        let rows = [
            [0.3, -1.2],
            [1.5, 0.4],
            [-0.7, 2.1],
            [2.4, -0.3],
            [0.1, 0.9],
            [-1.8, -0.6],
            [0.9, 3.0],
        ];
        Mat::from_fn(rows.len(), 2, |i, j| rows[i][j])
    }

    /// 傾き2個の後に閾値3個（`K=4`）。
    const PARAMS: [f64; 5] = [0.6, -0.45, -0.8, 0.2, 1.4];

    const AT_ALL: [MarginalEffectsAt; 3] = [
        MarginalEffectsAt::Overall,
        MarginalEffectsAt::Mean,
        MarginalEffectsAt::Median,
    ];

    /// `w_j`は確率`P_j`の`η`についての微分（`∂P_j/∂x_m = w_j·β_m`）。代表点で
    /// `category_probabilities`の中心差分と照合する（`w`の式と符号の独立な確認）。
    fn check_w_is_the_derivative_of_the_probabilities<L: OrderedLink>() {
        let x = design();
        let (slopes, cutpoints) = PARAMS.split_at(2);
        let h = 1e-6;
        for at in [MarginalEffectsAt::Mean, MarginalEffectsAt::Median] {
            let point = if at == MarginalEffectsAt::Mean {
                column_means(&x)
            } else {
                column_medians(&x)
            };
            let eta: f64 = point.iter().zip(slopes).map(|(v, b)| v * b).sum();
            let up = category_probabilities::<L>(eta + h, cutpoints);
            let down = category_probabilities::<L>(eta - h, cutpoints);
            let (w, _) = ordered_w_and_s::<L>(&x, &PARAMS, at);
            for j in 0..w.len() {
                let numeric = (up[j] - down[j]) / (2.0 * h);
                assert!((w[j] - numeric).abs() < 1e-9, "{at:?} category {j}");
            }
        }
    }

    #[test]
    fn w_is_the_derivative_of_the_probabilities_logit() {
        check_w_is_the_derivative_of_the_probabilities::<LogisticLink>();
    }

    #[test]
    fn w_is_the_derivative_of_the_probabilities_probit() {
        check_w_is_the_derivative_of_the_probabilities::<NormalLink>();
    }

    /// `s_j`は`w_j(θ)`の全パラメータ（傾き・閾値）についての勾配。`at`ごとに中心差分と照合する
    /// （`overall`は平均を取った`w_j`の、`mean`・`median`は固定の代表点での`w_j`の勾配）。
    fn check_s_is_the_gradient_of_w<L: OrderedLink>() {
        let x = design();
        let h = 1e-6;
        for at in AT_ALL {
            let (_, s) = ordered_w_and_s::<L>(&x, &PARAMS, at);
            for m in 0..PARAMS.len() {
                let mut plus = PARAMS;
                let mut minus = PARAMS;
                plus[m] += h;
                minus[m] -= h;
                let (w_plus, _) = ordered_w_and_s::<L>(&x, &plus, at);
                let (w_minus, _) = ordered_w_and_s::<L>(&x, &minus, at);
                for j in 0..s.len() {
                    let numeric = (w_plus[j] - w_minus[j]) / (2.0 * h);
                    assert!(
                        (s[j][m] - numeric).abs() < 1e-8,
                        "{at:?} category {j} parameter {m}: {} vs {numeric}",
                        s[j][m]
                    );
                }
            }
        }
    }

    #[test]
    fn s_is_the_gradient_of_w_logit() {
        check_s_is_the_gradient_of_w::<LogisticLink>();
    }

    #[test]
    fn s_is_the_gradient_of_w_probit() {
        check_s_is_the_gradient_of_w::<NormalLink>();
    }

    /// 全カテゴリの確率の和は1なので、`w_j`・`s_j`のカテゴリ方向の和は0。
    fn check_w_and_s_sum_to_zero_over_categories<L: OrderedLink>() {
        let x = design();
        for at in AT_ALL {
            let (w, s) = ordered_w_and_s::<L>(&x, &PARAMS, at);
            assert!(w.iter().sum::<f64>().abs() < 1e-14, "{at:?}");
            for m in 0..PARAMS.len() {
                let total: f64 = s.iter().map(|s_j| s_j[m]).sum();
                assert!(total.abs() < 1e-14, "{at:?} parameter {m}");
            }
        }
    }

    #[test]
    fn w_and_s_sum_to_zero_over_categories_logit() {
        check_w_and_s_sum_to_zero_over_categories::<LogisticLink>();
    }

    #[test]
    fn w_and_s_sum_to_zero_over_categories_probit() {
        check_w_and_s_sum_to_zero_over_categories::<NormalLink>();
    }

    /// 線形予測子が閾値から遠い深い裾でも`w`・`s`は有限（`f`が0にアンダーフローしても`NaN`にならない）。
    #[test]
    fn w_and_s_stay_finite_in_the_far_tail() {
        let x = Mat::from_fn(3, 1, |i, _| [-1e3, 0.0, 1e3][i]);
        let params = [50.0, -1.0, 1.0];
        for at in AT_ALL {
            let (w, s) = ordered_w_and_s::<NormalLink>(&x, &params, at);
            let (wl, sl) = ordered_w_and_s::<LogisticLink>(&x, &params, at);
            for v in w
                .iter()
                .chain(s.iter().flatten())
                .chain(&wl)
                .chain(sl.iter().flatten())
            {
                assert!(v.is_finite(), "{at:?}");
            }
        }
    }

    fn names() -> Vec<String> {
        vec!["x1".to_string(), "x2".to_string()]
    }

    /// 係数と閾値の共分散が非零の、正定値な共分散行列（`p=5`）。
    fn cov() -> Mat<f64> {
        Mat::from_fn(5, 5, |i, j| {
            if i == j {
                0.02 + 0.01 * i as f64
            } else {
                0.003 / (1.0 + (i + j) as f64)
            }
        })
    }

    /// 行は説明変数ごと・カテゴリの昇順で、各行は`marginal_effects_from_w_s`をそのカテゴリの`(w_j, s_j)`で
    /// 呼んだ結果のその説明変数の行と一致する。効果はカテゴリ方向の和が0。
    #[test]
    fn rows_are_ordered_by_regressor_then_category_and_effects_sum_to_zero() {
        let x = design();
        let x_names = names();
        let categories = [3, 4, 5, 6];
        let cov_params = cov();
        let result = ordered_marginal_effects::<LogisticLink>(
            OrderedFittedForMarginalEffects {
                x: &x,
                x_names: &x_names,
                categories: &categories,
                params: &PARAMS,
                cov_params: &cov_params,
            },
            MarginalEffectsAt::Overall,
            0.9,
        )
        .unwrap();
        let effects = result.effects();
        assert_eq!(
            effects.param_names(),
            ["x1", "x1", "x1", "x1", "x2", "x2", "x2", "x2"]
        );
        assert_eq!(result.categories(), [3, 4, 5, 6, 3, 4, 5, 6]);

        let (w, s) = ordered_w_and_s::<LogisticLink>(&x, &PARAMS, MarginalEffectsAt::Overall);
        for (j, (&w_j, s_j)) in w.iter().zip(&s).enumerate() {
            let single = marginal_effects_from_w_s(
                FittedModelForMarginalEffects {
                    param_names: &x_names,
                    has_intercept: false,
                    k: 2,
                    params: &PARAMS,
                    cov_params: &cov_params,
                },
                w_j,
                s_j,
                0.9,
            )
            .unwrap();
            for l in 0..2 {
                let row = 4 * l + j;
                assert_eq!(effects.effect()[row], single.effect()[l]);
                assert_eq!(effects.std_errors()[row], single.std_errors()[l]);
                assert_eq!(effects.test_stats()[row], single.test_stats()[l]);
                assert_eq!(effects.p_values()[row], single.p_values()[l]);
                assert_eq!(effects.conf_lower()[row], single.conf_lower()[l]);
                assert_eq!(effects.conf_upper()[row], single.conf_upper()[l]);
            }
            // 同じカテゴリの`k×k`ブロックは、カテゴリごとの共分散と一致する（行の並び
            // `4 * 変数 + カテゴリ`の取り違えも検出する）
            for l in 0..2 {
                for m in 0..2 {
                    assert!(
                        (*effects.cov().get(4 * l + j, 4 * m + j) - *single.cov().get(l, m)).abs()
                            < 1e-14
                    );
                }
            }
        }
        for l in 0..2 {
            let total: f64 = effects.effect()[4 * l..4 * (l + 1)].iter().sum();
            assert!(total.abs() < 1e-14, "regressor {l}");
        }

        // `kK×kK`の共分散: 対角の平方根が標準誤差、変数ごとにカテゴリで足すと0（構造的な特異性）、
        // 同じカテゴリの`k×k`ブロックはカテゴリごとの`marginal_effects_from_w_s`の共分散と一致する。
        let cov = effects.cov();
        assert_eq!((cov.nrows(), cov.ncols()), (8, 8));
        for row in 0..8 {
            assert!((cov.get(row, row).sqrt() - effects.std_errors()[row]).abs() < 1e-12);
            for l in 0..2 {
                let total: f64 = (0..4).map(|j| *cov.get(4 * l + j, row)).sum();
                assert!(total.abs() < 1e-14, "row {row} regressor {l}");
            }
        }
    }

    #[test]
    fn invalid_confidence_level_is_rejected() {
        let x = design();
        let x_names = names();
        let cov_params = cov();
        let result = ordered_marginal_effects::<NormalLink>(
            OrderedFittedForMarginalEffects {
                x: &x,
                x_names: &x_names,
                categories: &[1, 2, 3, 4],
                params: &PARAMS,
                cov_params: &cov_params,
            },
            MarginalEffectsAt::Mean,
            0.0,
        );
        assert_eq!(
            result.unwrap_err(),
            MleError::Common(CommonError::InvalidConfidenceLevel {
                confidence_level: 0.0
            })
        );
    }
}
