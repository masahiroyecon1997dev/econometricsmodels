//! `OrderedProbitFitted`（予測・的中表・限界効果に必要な最小の状態）と、その復元用の`from_parts`。

use super::input::OrderedProbitInput;
use crate::nonlinear::common::{
    CategoryMarginalEffects, CenteredScale, MarginalEffectsAt, MleError, NormalLink,
    ORDERED_MAX_CATEGORIES, ORDERED_MIN_CATEGORIES, OrderedFittedForMarginalEffects,
    category_pred_table, category_probabilities, cutpoint_names, cutpoints_increasing,
    linear_predictor, linear_predictor_range, ordered_marginal_effects,
};
use crate::shared::design_matrix::new_data_linear_predictor;
use crate::shared::error::CommonError;
use faer::Mat;

/// 順序プロビットの推定結果のうち、予測・的中表に必要な最小の状態（入力データ・カテゴリのコード・
/// パラメータの名前・パラメータ・分散共分散行列）。
///
/// [`super::OrderedProbitEstimator::into_fitted`]で取り出す。`engine_pybind`の結果オブジェクトはこれを保持し、
/// pickleでは[`OrderedProbitFitted::from_parts`]で復元する。構築経路は`fit`と`from_parts`だけ。
#[derive(Debug)]
pub struct OrderedProbitFitted {
    input: OrderedProbitInput,
    /// `y`のカテゴリのコード（連続、昇順、`K`個）
    categories: Vec<i64>,
    /// パラメータの名前（`x`の列名の後に閾値の名前`"lo|hi"`）。`categories`から作るので復元でも同じ
    param_names: Vec<String>,
    /// パラメータ（元のスケール）。傾き`k`個の後に閾値`K-1`個
    params: Vec<f64>,
    /// パラメータの分散共分散行列（元のスケール、`(k+K-1)×(k+K-1)`）
    cov_params: Mat<f64>,
    /// 説明変数を標準化した座標（`CenteredScale`）の分散共分散行列（`cov_params`と同じ形）。
    /// 限界効果（デルタ法）で使う
    cov_standardized: Mat<f64>,
}

impl OrderedProbitFitted {
    /// `fit`と`from_parts`が共有する組み立て（パラメータの名前を`categories`から作る）。
    pub(super) fn new_unchecked(
        input: OrderedProbitInput,
        categories: Vec<i64>,
        params: Vec<f64>,
        cov_params: Mat<f64>,
        cov_standardized: Mat<f64>,
    ) -> Self {
        let param_names = input
            .x_names()
            .iter()
            .cloned()
            .chain(cutpoint_names(&categories))
            .collect();
        Self {
            input,
            categories,
            param_names,
            params,
            cov_params,
            cov_standardized,
        }
    }

    /// 入力データ・カテゴリのコード・パラメータ・分散共分散行列から組み立てる。
    ///
    /// 最適性は検証できない（`fit`が収束した結果であることは呼び出し側が保証する）。後続のメソッドが
    /// 添字の範囲外にならず、確率が定義される状態かだけを検査する: カテゴリが`fit`と同じ範囲の個数（3〜30）の
    /// 連続した整数、パラメータの長さと共分散の形が`k + K - 1`、閾値が狭義単調増加、`y`の各値が
    /// カテゴリのコードのどれか（`pred_table`が添字に使う）。
    ///
    /// 壊れた・改ざんされたpickleだけが到達する入力エラーで、`engine_pybind`が`PICKLE_FORMAT_MISMATCH`へ変換する。
    ///
    /// # Errors
    /// 上の検査のどれかに反する: `CommonError::Internal`
    pub fn from_parts(
        input: OrderedProbitInput,
        categories: Vec<i64>,
        params: Vec<f64>,
        cov_params: Mat<f64>,
        cov_standardized: Mat<f64>,
    ) -> Result<Self, MleError> {
        let consecutive = (ORDERED_MIN_CATEGORIES..=ORDERED_MAX_CATEGORIES)
            .contains(&categories.len())
            && categories
                .windows(2)
                .all(|w| w[0].checked_add(1) == Some(w[1]));
        let n_params = input.k() + categories.len().saturating_sub(1);
        let is_square = |m: &Mat<f64>| m.nrows() == n_params && m.ncols() == n_params;
        let shapes_match =
            params.len() == n_params && is_square(&cov_params) && is_square(&cov_standardized);
        if !consecutive || !shapes_match || !cutpoints_increasing(&params[input.k()..]) {
            return Err(CommonError::internal("inconsistent fitted model parts").into());
        }
        let (lowest, highest) = (
            categories[0] as f64,
            categories[categories.len() - 1] as f64,
        );
        let y = input.y();
        let y_is_coded = (0..y.nrows()).all(|i| {
            let v = *y.get(i, 0);
            v.fract() == 0.0 && (lowest..=highest).contains(&v)
        });
        if !y_is_coded {
            return Err(
                CommonError::internal("outcome values outside the fitted categories").into(),
            );
        }
        Ok(Self::new_unchecked(
            input,
            categories,
            params,
            cov_params,
            cov_standardized,
        ))
    }

    pub fn input(&self) -> &OrderedProbitInput {
        &self.input
    }

    /// `y`のカテゴリのコード（昇順）
    pub fn categories(&self) -> &[i64] {
        &self.categories
    }

    /// 全パラメータの名前（`x`の列名の後に閾値の名前）
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// 閾値の名前（`param_names`の末尾`K-1`個）
    pub fn cutpoint_names(&self) -> &[String] {
        &self.param_names[self.input.k()..]
    }

    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// 閾値（`params`の末尾`K-1`個。`cutpoints()[j]`は`categories()[j]`と`categories()[j+1]`の間）
    pub fn cutpoints(&self) -> &[f64] {
        &self.params[self.input.k()..]
    }

    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// 説明変数を標準化した座標の分散共分散行列（pickleの状態に入れる）。
    pub fn cov_standardized(&self) -> &Mat<f64> {
        &self.cov_standardized
    }

    /// 学習データの各観測の、全カテゴリの確率。返り値は`K`本の列（`categories`の順）で、各列は観測順の
    /// 確率（長さ`n`）。各観測の`K`個の確率の和は1。
    pub fn predict(&self) -> Vec<Vec<f64>> {
        let x = self.input.x();
        let (slopes, cutpoints) = self.params.split_at(x.ncols());
        self.probability_columns(x.nrows(), |i| linear_predictor(x, i, slopes), cutpoints)
    }

    /// 学習データの線形予測子`x_i'β`の最小値と最大値`(min, max)`。閾値の標準誤差がこの幅より大きいとき、
    /// 閾値はデータから識別できていない（尤度が閾値の方向でほぼ平らな）とみなす診断が使う。
    pub fn linear_index_range(&self) -> (f64, f64) {
        let x = self.input.x();
        linear_predictor_range(x, &self.params[..x.ncols()])
    }

    /// 新しいデータの各観測の、全カテゴリの確率（[`Self::predict`]と同じ形）。`new_x_columns`は`fit`の
    /// `x`と同じ本数・同じ順序の列（呼び出し側が列名で対応づける）。
    pub fn predict_new_data(&self, new_x_columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let k = self.input.k();
        debug_assert_eq!(
            new_x_columns.len(),
            k,
            "new_x_columns must have one column per regressor (caller contract)"
        );
        let n = new_x_columns.first().map_or(0, Vec::len);
        let (slopes, cutpoints) = self.params.split_at(k);
        // 和が有限なら`linear_predictor`と同じ順序（列の昇順の逐次加算）の値。
        let eta = |i: usize| new_data_linear_predictor(false, new_x_columns, i, slopes);
        self.probability_columns(n, eta, cutpoints)
    }

    /// 限界効果`∂P(y = j)/∂x_m`とデルタ法の標準誤差（`β`と閾値の両方について）。行は（説明変数, カテゴリ）
    /// ごとで、`x`の列の順、同じ説明変数の中ではカテゴリの昇順。`at`は学習データでの平均（`Overall`）か、
    /// 列ごとの平均・中央値からなる代表点。式は`nonlinear/common/ordered/marginal_effects.rs`のモジュールdoc。
    ///
    /// # Errors
    /// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
    pub fn marginal_effects(
        &self,
        at: MarginalEffectsAt,
        confidence_level: f64,
    ) -> Result<CategoryMarginalEffects, MleError> {
        // 標準化した座標のモデルとして求める（`MarginalEffects::per_original_unit`）。
        let scale = CenteredScale::fit(self.input.x());
        let x = scale.standardize(self.input.x());
        let params = scale.standardize_params(&self.params);
        let effects = ordered_marginal_effects::<NormalLink>(
            OrderedFittedForMarginalEffects {
                x: &x,
                x_names: self.input.x_names(),
                categories: &self.categories,
                params: &params,
                cov_params: &self.cov_standardized,
            },
            at,
            confidence_level,
        )?;
        Ok(effects.per_original_unit(scale.stds()))
    }

    /// 的中表（`K×K`、`table[actual][predicted]`の観測数）。予測カテゴリは最大確率のカテゴリ
    /// （同点は小さいコード）。行・列とも`categories`の順。
    pub fn pred_table(&self) -> Mat<f64> {
        // `y`は`fit`または`from_parts`がカテゴリのコードのどれかであることを検査済み。
        category_pred_table(&self.predict(), self.input.y(), self.categories[0])
    }

    /// `n`観測の線形予測子`eta(i)`から、カテゴリごとの確率の列（`K`本）を作る。
    fn probability_columns(
        &self,
        n: usize,
        eta: impl Fn(usize) -> f64,
        cutpoints: &[f64],
    ) -> Vec<Vec<f64>> {
        let mut columns = vec![Vec::with_capacity(n); self.categories.len()];
        for i in 0..n {
            for (column, p) in columns
                .iter_mut()
                .zip(category_probabilities::<NormalLink>(eta(i), cutpoints))
            {
                column.push(p);
            }
        }
        columns
    }
}

#[cfg(test)]
mod tests {

    use super::super::test_support::three_category_input;
    use super::*;

    fn fitted() -> OrderedProbitFitted {
        let input = three_category_input();
        OrderedProbitFitted::from_parts(
            input,
            vec![1, 2, 3],
            vec![0.8, -0.5, 0.7],
            Mat::identity(3, 3),
            Mat::identity(3, 3),
        )
        .unwrap()
    }

    #[test]
    fn names_and_cutpoints_follow_the_categories() {
        let fitted = fitted();
        assert_eq!(fitted.param_names(), ["x1", "1|2", "2|3"]);
        assert_eq!(fitted.cutpoint_names(), ["1|2", "2|3"]);
        assert_eq!(fitted.cutpoints(), [-0.5, 0.7]);
        assert_eq!(fitted.categories(), [1, 2, 3]);
    }

    /// 予測確率は各観測で和が1で、新しいデータに学習データと同じ値を渡すと同じ結果（ビット単位）。
    #[test]
    fn predict_sums_to_one_and_matches_predict_new_data_on_the_training_rows() {
        let fitted = fitted();
        let probabilities = fitted.predict();
        assert_eq!(probabilities.len(), 3);
        let n = fitted.input().nobs();
        for i in 0..n {
            let total: f64 = probabilities.iter().map(|column| column[i]).sum();
            assert!((total - 1.0).abs() < 1e-14, "row {i}");
        }
        let x = fitted.input().x();
        let columns = vec![(0..n).map(|i| *x.get(i, 0)).collect::<Vec<_>>()];
        let again = fitted.predict_new_data(&columns);
        for (a, b) in probabilities.iter().zip(&again) {
            for (p, q) in a.iter().zip(b) {
                assert_eq!(p.to_bits(), q.to_bits());
            }
        }
    }

    /// 線形予測子の範囲は、`predict`が使う`x`と傾きから手で求めた最小・最大と一致する（閾値は使わない）。
    #[test]
    fn linear_index_range_is_the_min_and_max_of_x_times_slopes() {
        let fitted = fitted();
        let x = fitted.input().x();
        let etas: Vec<f64> = (0..x.nrows())
            .map(|i| *x.get(i, 0) * fitted.params()[0])
            .collect();
        let (lo, hi) = fitted.linear_index_range();
        assert_eq!(lo, etas.iter().cloned().fold(f64::INFINITY, f64::min));
        assert_eq!(hi, etas.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    }

    /// 的中表は最大確率のカテゴリで数え、合計は観測数。手計算の`argmax`と一致する。
    #[test]
    fn pred_table_counts_the_argmax_category() {
        let fitted = fitted();
        let probabilities = fitted.predict();
        let table = fitted.pred_table();
        let y = fitted.input().y();
        let mut expected = [[0.0; 3]; 3];
        for i in 0..y.nrows() {
            let argmax = (0..3)
                .max_by(|&a, &b| {
                    probabilities[a][i]
                        .partial_cmp(&probabilities[b][i])
                        .unwrap()
                        .then(b.cmp(&a))
                })
                .unwrap();
            expected[*y.get(i, 0) as usize - 1][argmax] += 1.0;
        }
        for (a, row) in expected.iter().enumerate() {
            for (p, count) in row.iter().enumerate() {
                assert_eq!(*table.get(a, p), *count, "({a},{p})");
            }
        }
        let total: f64 = expected.iter().flatten().sum();
        assert_eq!(total, y.nrows() as f64);
    }

    /// 同点は小さいコードへ分類する（確率が等しい2カテゴリ）。
    #[test]
    fn pred_table_breaks_ties_toward_the_lower_category() {
        // 閾値±0.01・η=0で、P(1)=P(3)（反転で同じ式になりビット単位で等しい）> P(2) → 小さいコード。
        let input = OrderedProbitInput::from_columns(
            &[3.0, 1.0, 2.0],
            &[vec![0.0, 0.0, 0.0]],
            vec!["x1".to_string()],
            "y".to_string(),
        )
        .unwrap();
        let fitted = OrderedProbitFitted::from_parts(
            input,
            vec![1, 2, 3],
            vec![0.0, -0.01, 0.01],
            Mat::identity(3, 3),
            Mat::identity(3, 3),
        )
        .unwrap();
        let probabilities = fitted.predict();
        assert_eq!(probabilities[0][0].to_bits(), probabilities[2][0].to_bits());
        let table = fitted.pred_table();
        for a in 0..3 {
            assert_eq!(*table.get(a, 0), 1.0, "row {a}");
        }
    }

    /// 壊れた部品（カテゴリの欠番・長さの不一致・閾値の順序・範囲外の`y`）は`Internal`で拒否する。
    #[test]
    fn from_parts_rejects_inconsistent_parts() {
        let cases: Vec<(Vec<i64>, Vec<f64>, usize)> = vec![
            (vec![1, 3], vec![0.8, -0.5], 2),
            (vec![1, 2], vec![0.8, -0.5], 2),
            (vec![1], vec![0.8], 1),
            (vec![1, 2, 3], vec![0.8, -0.5], 2),
            (vec![1, 2, 3], vec![0.8, -0.5, 0.7], 2),
            (vec![1, 2, 3], vec![0.8, 0.7, -0.5], 3),
            (vec![2, 3, 4], vec![0.8, -0.5, 0.7], 3),
        ];
        for (categories, params, dim) in cases {
            let result = OrderedProbitFitted::from_parts(
                three_category_input(),
                categories.clone(),
                params.clone(),
                Mat::identity(dim, dim),
                Mat::identity(dim, dim),
            );
            assert!(
                matches!(result, Err(MleError::Common(CommonError::Internal { .. }))),
                "{categories:?} {params:?} {dim}: {result:?}"
            );
        }
        // 標準化した座標の共分散だけが壊れている場合。
        let result = OrderedProbitFitted::from_parts(
            three_category_input(),
            vec![1, 2, 3],
            vec![0.8, -0.5, 0.7],
            Mat::identity(3, 3),
            Mat::identity(2, 2),
        );
        assert!(result.is_err());
    }

    /// 平均限界効果（`Overall`）は、学習データの`x1`を`±h`ずらした予測確率の差分の平均と一致する
    /// （リンクと行の並びの配線の確認）。行は`x1`のカテゴリ1〜3で、効果の和は0。
    #[test]
    fn overall_marginal_effects_match_the_finite_difference_of_predict() {
        let fitted = fitted();
        let effects = fitted
            .marginal_effects(MarginalEffectsAt::Overall, 0.95)
            .unwrap();
        assert_eq!(effects.categories(), [1, 2, 3]);
        assert_eq!(effects.effects().param_names(), ["x1", "x1", "x1"]);

        let x = fitted.input().x();
        let n = fitted.input().nobs();
        let h = 1e-6;
        let shifted = |d: f64| vec![(0..n).map(|i| *x.get(i, 0) + d).collect::<Vec<_>>()];
        let up = fitted.predict_new_data(&shifted(h));
        let down = fitted.predict_new_data(&shifted(-h));
        for j in 0..3 {
            let numeric = (0..n)
                .map(|i| (up[j][i] - down[j][i]) / (2.0 * h))
                .sum::<f64>()
                / n as f64;
            assert!(
                (effects.effects().effect()[j] - numeric).abs() < 1e-9,
                "category {j}"
            );
        }
        assert!(effects.effects().effect().iter().sum::<f64>().abs() < 1e-14);
    }
}
