//! `MultinomialLogitFitted`（予測・的中表・限界効果に必要な最小の状態）と、カテゴリの確率・的中表、
//! 復元用の`from_parts`。

use super::input::MultinomialLogitInput;
use super::marginal_effects::{FittedForMarginalEffects, multinomial_marginal_effects};
use super::model::{equation_of, softmax};
use crate::nonlinear::common::{
    CategoryMarginalEffects, ColumnScale, MarginalEffectsAt, MleError, category_pred_table,
    linear_predictor,
};
use crate::shared::design_matrix::new_data_linear_predictor;
use crate::shared::error::CommonError;
use faer::Mat;

/// 多項ロジットの推定結果のうち、予測・的中表・限界効果に必要な最小の状態（入力データ・カテゴリの
/// コード・基準カテゴリ・パラメータ・分散共分散行列）。
///
/// [`super::MultinomialLogitEstimator::into_fitted`]で取り出す。`engine_pybind`の結果オブジェクトはこれを
/// 保持し、pickleでは[`MultinomialLogitFitted::from_parts`]で復元する。構築経路は`fit`と`from_parts`だけ。
#[derive(Debug)]
pub struct MultinomialLogitFitted {
    input: MultinomialLogitInput,
    /// `y`のカテゴリのコード（基準を含む。連続、昇順、`J`個）
    categories: Vec<i64>,
    /// `categories`の中の基準カテゴリの位置
    base_index: usize,
    /// パラメータ（元のスケール）。基準以外のカテゴリ（昇順）を外側、係数を内側にした`(J-1)k`個
    params: Vec<f64>,
    /// パラメータの分散共分散行列（元のスケール、`(J-1)k×(J-1)k`。順は`params`と同じ）
    cov_params: Mat<f64>,
    /// 標準化した設計行列（`ColumnScale`）のパラメータの分散共分散行列（`cov_params`と同じ形）。
    /// 限界効果（デルタ法）で使う
    cov_standardized: Mat<f64>,
}

impl MultinomialLogitFitted {
    /// `fit`と`from_parts`が共有する組み立て。
    pub(super) fn new_unchecked(
        input: MultinomialLogitInput,
        categories: Vec<i64>,
        base_index: usize,
        params: Vec<f64>,
        cov_params: Mat<f64>,
        cov_standardized: Mat<f64>,
    ) -> Self {
        Self {
            input,
            categories,
            base_index,
            params,
            cov_params,
            cov_standardized,
        }
    }

    /// 入力データ・カテゴリのコード・パラメータ・分散共分散行列から組み立てる。基準カテゴリは
    /// `input`の指定から決める。
    ///
    /// 最適性は検証できない（`fit`が収束した結果であることは呼び出し側が保証する）。後続のメソッドが
    /// panicや添字の範囲外にならないことだけを検査する: `input`の`y`と基準カテゴリが`fit`の検査を通り、
    /// そのカテゴリが`categories`（3個以上）と一致し、係数が1個以上で、パラメータの長さと共分散の形が
    /// `(J-1)k`であること。
    ///
    /// 壊れた・改ざんされたpickleだけが到達する入力エラーで、`engine_pybind`が`PICKLE_FORMAT_MISMATCH`へ変換する。
    ///
    /// # Errors
    /// 上の検査のどれかに反する: `CommonError::Internal`
    pub fn from_parts(
        input: MultinomialLogitInput,
        categories: Vec<i64>,
        params: Vec<f64>,
        cov_params: Mat<f64>,
        cov_standardized: Mat<f64>,
    ) -> Result<Self, MleError> {
        let inconsistent = || CommonError::internal("inconsistent fitted model parts");
        let (found, base_index) = input.categories_and_base().map_err(|_| inconsistent())?;
        let p = found.len().saturating_sub(1) * input.k();
        let is_p_by_p = |m: &Mat<f64>| m.nrows() == p && m.ncols() == p;
        if found != categories
            || found.len() < 3
            || input.k() == 0
            || params.len() != p
            || !is_p_by_p(&cov_params)
            || !is_p_by_p(&cov_standardized)
        {
            return Err(inconsistent().into());
        }
        Ok(Self::new_unchecked(
            input,
            categories,
            base_index,
            params,
            cov_params,
            cov_standardized,
        ))
    }

    pub fn input(&self) -> &MultinomialLogitInput {
        &self.input
    }

    /// `y`のカテゴリのコード（基準を含む`J`個、昇順）
    pub fn categories(&self) -> &[i64] {
        &self.categories
    }

    /// 基準カテゴリのコード
    pub fn base_category(&self) -> i64 {
        self.categories[self.base_index]
    }

    /// パラメータ（元のスケール、`(J-1)k`個。基準以外のカテゴリが外側）
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// 標準化した設計行列のパラメータの分散共分散行列（pickleの状態に入れる）。
    pub fn cov_standardized(&self) -> &Mat<f64> {
        &self.cov_standardized
    }

    /// 学習データの各観測の、全カテゴリの確率。返り値は`J`本の列（[`Self::categories`]の順。基準を
    /// 含む）で、各列は観測順の確率（長さ`n`）。各観測の`J`個の確率の和は1。
    pub fn predict(&self) -> Vec<Vec<f64>> {
        let x = self.input.x();
        self.probability_columns(x.nrows(), |i, coefficients| {
            linear_predictor(x, i, coefficients)
        })
    }

    /// 新しいデータの各観測の、全カテゴリの確率（[`Self::predict`]と同じ形）。`new_x_columns`は`fit`の
    /// `x`と同じ本数・同じ順序の列（切片の列は含めない。呼び出し側が列名で対応づける）。
    pub fn predict_new_data(&self, new_x_columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let has_intercept = self.input.has_intercept();
        debug_assert_eq!(
            new_x_columns.len(),
            self.input.k() - usize::from(has_intercept),
            "new_x_columns must have one column per regressor (caller contract)"
        );
        let n = new_x_columns.first().map_or(0, Vec::len);
        // 和が有限なら`linear_predictor`と同じ順序（列の昇順の逐次加算）の値。
        self.probability_columns(n, |i, coefficients| {
            new_data_linear_predictor(has_intercept, new_x_columns, i, coefficients)
        })
    }

    /// 限界効果`∂P(y = j)/∂x_m`とデルタ法の標準誤差。行は（切片を除く説明変数, カテゴリ）ごとで、
    /// `x`の列の順、同じ説明変数の中ではカテゴリの昇順（基準を含む）。`at`は学習データでの平均
    /// （`Overall`）か、列ごとの平均・中央値からなる代表点。式は`marginal_effects.rs`のモジュールdoc。
    ///
    /// # Errors
    /// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
    pub fn marginal_effects(
        &self,
        at: MarginalEffectsAt,
        confidence_level: f64,
    ) -> Result<CategoryMarginalEffects, MleError> {
        // 標準化した座標のモデルとして求める（`MarginalEffects::per_original_unit`）。
        let scale = ColumnScale::fit(self.input.x(), self.input.has_intercept());
        let x = scale.standardize(self.input.x());
        let params: Vec<f64> = self
            .params
            .chunks(self.input.k())
            .flat_map(|equation| scale.standardize_params(equation))
            .collect();
        let effects = multinomial_marginal_effects(
            FittedForMarginalEffects {
                x: &x,
                param_names: self.input.param_names(),
                has_intercept: self.input.has_intercept(),
                categories: &self.categories,
                base_index: self.base_index,
                params: &params,
                cov_params: &self.cov_standardized,
            },
            at,
            confidence_level,
        )?;
        Ok(effects.per_original_unit(scale.regressor_stds()))
    }

    /// 的中表（`J×J`、`table[actual][predicted]`の観測数）。予測カテゴリは最大確率のカテゴリ
    /// （同点は小さいコード）。行・列とも[`Self::categories`]の順で、予測されないカテゴリの列も残る。
    pub fn pred_table(&self) -> Mat<f64> {
        // `y`は`fit`または`from_parts`がカテゴリのコードのどれかであることを検査済み。
        category_pred_table(&self.predict(), self.input.y(), self.categories[0])
    }

    /// `n`観測の確率の列（`J`本）を作る。`linear(i, β)`は`i`番目の観測の線形予測子`x_i'β`。
    ///
    /// 線形予測子が`f64`の範囲を超える観測（新しいデータの極端な値）は、softmaxに`±∞`を渡すと`NaN`に
    /// なるので、カテゴリ間の差`x'(β_j - β_a)`（`a`は線形予測子が最大のカテゴリ）から確率を作る。
    fn probability_columns(
        &self,
        n: usize,
        linear: impl Fn(usize, &[f64]) -> f64,
    ) -> Vec<Vec<f64>> {
        let k = self.input.k();
        let m = self.categories.len() - 1;
        let mut columns = vec![Vec::with_capacity(n); m + 1];
        let mut eta = vec![0.0; m];
        // 方程式の順の確率（最後が基準）。
        let mut probabilities = vec![0.0; m + 1];
        for i in 0..n {
            for (value, coefficients) in eta.iter_mut().zip(self.params.chunks(k)) {
                *value = linear(i, coefficients);
            }
            if eta.iter().all(|v| v.is_finite()) {
                softmax(&eta, &mut probabilities);
            } else {
                self.probabilities_from_differences(&mut probabilities, |c| linear(i, c));
            }
            for (position, column) in columns.iter_mut().enumerate() {
                column.push(probabilities[equation_of(position, self.base_index, m)]);
            }
        }
        columns
    }

    /// 1観測の確率を、カテゴリ間の線形予測子の差から作る（`probabilities`は方程式の順、最後が基準）。
    fn probabilities_from_differences(
        &self,
        probabilities: &mut [f64],
        linear: impl Fn(&[f64]) -> f64,
    ) {
        let k = self.input.k();
        let m = self.categories.len() - 1;
        // `x'(β_j - β_a)`。基準（番号`m`）の係数は0。
        let difference = |j: usize, a: usize| {
            let coefficient = |equation: usize, c: usize| {
                if equation < m {
                    self.params[equation * k + c]
                } else {
                    0.0
                }
            };
            let difference: Vec<f64> = (0..k)
                .map(|c| coefficient(j, c) - coefficient(a, c))
                .collect();
            linear(&difference)
        };
        let largest = (0..m).fold(m, |a, j| if difference(j, a) > 0.0 { j } else { a });
        for (j, p) in probabilities.iter_mut().enumerate() {
            *p = difference(j, largest).exp();
        }
        let total: f64 = probabilities.iter().sum();
        for p in probabilities.iter_mut() {
            *p /= total;
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    /// n=6・切片+1変数・3カテゴリ（`(J-1)k = 4`）。
    fn input(base_category: Option<i64>) -> MultinomialLogitInput {
        MultinomialLogitInput::from_columns(
            &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            &[vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]],
            vec!["x1".to_string()],
            true,
            "y".to_string(),
            base_category,
        )
        .unwrap()
    }

    #[test]
    fn from_parts_restores_the_base_category_from_the_input() {
        for (given, base) in [(None, 1), (Some(3), 3)] {
            let fitted = MultinomialLogitFitted::from_parts(
                input(given),
                vec![1, 2, 3],
                vec![0.0; 4],
                Mat::zeros(4, 4),
                Mat::zeros(4, 4),
            )
            .unwrap();
            assert_eq!(fitted.base_category(), base);
            assert_eq!(fitted.categories(), [1, 2, 3]);
        }
    }

    #[test]
    fn from_parts_rejects_parts_that_do_not_fit_together() {
        let cases = [
            (None, vec![1, 2, 4], 4, 4, 4),
            (None, vec![1, 2, 3], 3, 4, 4),
            (None, vec![1, 2, 3], 4, 3, 4),
            (None, vec![1, 2, 3], 4, 4, 3),
            (Some(9), vec![1, 2, 3], 4, 4, 4),
        ];
        for (base, categories, n_params, n_cov, n_std) in cases {
            let err = MultinomialLogitFitted::from_parts(
                input(base),
                categories,
                vec![0.0; n_params],
                Mat::zeros(n_cov, n_cov),
                Mat::zeros(n_std, n_std),
            )
            .unwrap_err();
            assert!(matches!(
                err,
                MleError::Common(CommonError::Internal { .. })
            ));
        }
    }

    /// 係数が無い入力（`k = 0`）は、長さの整合が取れていても拒否する（予測の行分割がpanicする）。
    #[test]
    fn from_parts_rejects_a_model_without_coefficients() {
        let input = MultinomialLogitInput::from_columns(
            &[1.0, 2.0, 3.0],
            &[],
            vec![],
            false,
            "y".to_string(),
            None,
        )
        .unwrap();
        let err = MultinomialLogitFitted::from_parts(
            input,
            vec![1, 2, 3],
            vec![],
            Mat::zeros(0, 0),
            Mat::zeros(0, 0),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            MleError::Common(CommonError::Internal { .. })
        ));
    }

    /// 切片+1変数・コード1, 2, 3・基準はコード2（位置1）。係数はコード1とコード3の順。
    fn fitted_with(params: [f64; 4]) -> MultinomialLogitFitted {
        MultinomialLogitFitted::from_parts(
            input(Some(2)),
            vec![1, 2, 3],
            params.to_vec(),
            Mat::identity(4, 4),
            Mat::identity(4, 4),
        )
        .unwrap()
    }

    /// 列はコードの昇順（基準を含む）で、学習データと同じ値を新しいデータとして渡すとビット単位で同じ。
    #[test]
    fn probabilities_are_ordered_by_code_and_sum_to_one() {
        let fitted = fitted_with([0.2, -0.3, -0.1, 0.4]);
        let probabilities = fitted.predict();
        assert_eq!(probabilities.len(), 3);
        for i in 0..6 {
            let x = i as f64;
            let weights = [(0.2 - 0.3 * x).exp(), 1.0, (-0.1 + 0.4 * x).exp()];
            let total: f64 = weights.iter().sum();
            for (column, w) in probabilities.iter().zip(weights) {
                assert!((column[i] - w / total).abs() < 1e-15, "row {i}");
            }
        }
        let again = fitted.predict_new_data(&[(0..6).map(f64::from).collect()]);
        for (a, b) in probabilities.iter().zip(&again) {
            for (p, q) in a.iter().zip(b) {
                assert_eq!(p.to_bits(), q.to_bits());
            }
        }
    }

    /// 線形予測子が`f64`の範囲を超えても、確率は`NaN`にならず、最も大きいカテゴリが1になる。
    #[test]
    fn linear_predictors_beyond_the_float_range_give_limit_probabilities() {
        // コード1が`2x`、基準（コード2）が0、コード3が`3x`。`x = 1e308`で2つとも`+∞`になるが、
        // 大きいのはコード3。`x = -1e308`で2つとも`-∞`になり、基準が最大。
        let fitted = fitted_with([0.0, 2.0, 0.0, 3.0]);
        let probabilities = fitted.predict_new_data(&[vec![1e308, -1e308]]);
        let row = |i: usize| {
            [
                probabilities[0][i],
                probabilities[1][i],
                probabilities[2][i],
            ]
        };
        assert_eq!(row(0), [0.0, 0.0, 1.0]);
        assert_eq!(row(1), [0.0, 1.0, 0.0]);

        // 1つが`-∞`でも、残りのカテゴリの確率の比はsoftmaxのまま（コード3の線形予測子は0.5）。
        let fitted = fitted_with([0.0, -3.0, 0.5, 0.0]);
        let probabilities = fitted.predict_new_data(&[vec![1e308]]);
        let weight = 0.5_f64.exp();
        assert_eq!(probabilities[0][0], 0.0);
        assert!((probabilities[1][0] - 1.0 / (1.0 + weight)).abs() < 1e-15);
        assert!((probabilities[2][0] - weight / (1.0 + weight)).abs() < 1e-15);

        // 最大の2カテゴリの係数が同じなら、確率を分け合う。
        let fitted = fitted_with([0.0, 3.0, 0.0, 3.0]);
        let probabilities = fitted.predict_new_data(&[vec![1e308]]);
        let row: Vec<f64> = probabilities.iter().map(|column| column[0]).collect();
        assert_eq!(row, [0.5, 0.0, 0.5]);
    }
}
