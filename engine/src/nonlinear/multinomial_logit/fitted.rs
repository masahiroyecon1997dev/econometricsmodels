//! `MultinomialLogitFitted`（予測・的中表・限界効果に必要な最小の状態）と、その復元用の`from_parts`。

use super::input::MultinomialLogitInput;
use crate::nonlinear::common::MleError;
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
}

impl MultinomialLogitFitted {
    /// `fit`と`from_parts`が共有する組み立て。
    pub(super) fn new_unchecked(
        input: MultinomialLogitInput,
        categories: Vec<i64>,
        base_index: usize,
        params: Vec<f64>,
        cov_params: Mat<f64>,
    ) -> Self {
        Self {
            input,
            categories,
            base_index,
            params,
            cov_params,
        }
    }

    /// 入力データ・カテゴリのコード・パラメータ・分散共分散行列から組み立てる。基準カテゴリは
    /// `input`の指定から決める。
    ///
    /// 最適性は検証できない（`fit`が収束した結果であることは呼び出し側が保証する）。後続のメソッドが
    /// 添字の範囲外にならないことだけを検査する: `input`の`y`と基準カテゴリが`fit`の検査を通り、その
    /// カテゴリが`categories`（3個以上）と一致し、パラメータの長さと共分散の形が`(J-1)k`であること。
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
    ) -> Result<Self, MleError> {
        let inconsistent = || CommonError::internal("inconsistent fitted model parts");
        let (found, base_index) = input.categories_and_base().map_err(|_| inconsistent())?;
        let p = found.len().saturating_sub(1) * input.k();
        if found != categories
            || found.len() < 3
            || params.len() != p
            || cov_params.nrows() != p
            || cov_params.ncols() != p
        {
            return Err(inconsistent().into());
        }
        Ok(Self::new_unchecked(
            input, categories, base_index, params, cov_params,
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
            )
            .unwrap();
            assert_eq!(fitted.base_category(), base);
            assert_eq!(fitted.categories(), [1, 2, 3]);
        }
    }

    #[test]
    fn from_parts_rejects_parts_that_do_not_fit_together() {
        let cases = [
            (None, vec![1, 2, 4], 4, 4),
            (None, vec![1, 2, 3], 3, 4),
            (None, vec![1, 2, 3], 4, 3),
            (Some(9), vec![1, 2, 3], 4, 4),
        ];
        for (base, categories, n_params, n_cov) in cases {
            let err = MultinomialLogitFitted::from_parts(
                input(base),
                categories,
                vec![0.0; n_params],
                Mat::zeros(n_cov, n_cov),
            )
            .unwrap_err();
            assert!(matches!(
                err,
                MleError::Common(CommonError::Internal { .. })
            ));
        }
    }
}
