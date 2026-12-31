//! `HeckmanFitted`（係数・共分散と、予測・的中表・限界効果に必要な最小の状態）。
//!
//! テストは`fitted/tests.rs`と`fitted/tests/`にテーマ別で置く。

use faer::Mat;
use statrs::distribution::Normal;

use super::marginal_effects::heckman_marginal_effects;
use crate::nonlinear::common::{
    MarginalEffects, MarginalEffectsAt, MleError, inverse_mills_ratio_and_gap, linear_predictor,
};
use crate::nonlinear::probit::{ProbitFitted, ProbitInput};
use crate::shared::design_matrix::new_data_linear_predictor;
use crate::shared::error::CommonError;
use crate::shared::normal::normal_cdf;

/// 予測・限界効果の対象。`x`はアウトカム式の説明変数、`z`は選択式の説明変数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeckmanTarget {
    /// 母集団全体のアウトカムの期待値`E[y|x] = x'β`
    ExpectedLatent,
    /// 選択された場合のアウトカムの期待値`E[y|x,z,s=1] = x'β + β_λ λ(z'γ)`（`β_λ = ρσ`、
    /// `λ = φ/Φ`）
    ExpectedSelected,
    /// 選択される確率`P(s=1|z) = Φ(z'γ)`
    ProbSelected,
}

/// 推定量の種類。係数の並びの末尾（補助パラメータ）が違う。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeckmanEstimatorKind {
    /// Heckmanのtwo-step推定量。補助パラメータは逆ミルズ比の係数`β_λ = ρσ`
    TwoStep,
    /// 同時尤度の最尤推定量。補助パラメータは`ρ`・`σ`
    Mle,
}

impl HeckmanEstimatorKind {
    /// 補助パラメータの数。
    pub fn n_auxiliary(self) -> usize {
        match self {
            Self::TwoStep => 1,
            Self::Mle => 2,
        }
    }
}

/// 推定済みのHeckmanモデルのうち、予測・的中表・限界効果に必要な状態。
#[derive(Debug)]
pub struct HeckmanFitted {
    /// 推定量の種類
    pub(super) kind: HeckmanEstimatorKind,
    /// 選択式のProbitの形の状態。全行の`z`・`selected`と`γ̂`・`γ̂`の共分散を持つ。共分散は、two-stepでは
    /// `cov_type`に依らない1段目の観測情報行列の逆行列、MLEでは`cov_params`の`γ`のブロックで意味が
    /// 違うので、`γ̂`の標準誤差には使わず`cov_params`を使う。
    /// `γ̂`は`params`にもあり、`fit`では同じ値（予測・限界効果は`params`、的中表はこちらを読む）
    pub(super) selection: ProbitFitted,
    /// アウトカム式の説明変数（全行。切片の列は含まない）
    pub(super) x_columns: Vec<Vec<Option<f64>>>,
    /// アウトカム式の係数名（切片ありなら先頭が"const"）
    pub(super) outcome_param_names: Vec<String>,
    /// 係数`[β, γ, β_λ]`（two-step）または`[β, γ, ρ, σ]`（MLE）
    pub(super) params: Vec<f64>,
    /// `params`と同じ並びの分散共分散行列
    pub(super) cov_params: Mat<f64>,
    /// `cov_params`のうち`γ`を、標準化した選択式の説明変数（`ColumnScale`）の係数で表したもの
    /// （他のパラメータは元の尺度）。限界効果（デルタ法）で使う
    pub(super) cov_standardized: Mat<f64>,
    /// 両方の式に切片があるか
    pub(super) include_intercept: bool,
}

impl HeckmanFitted {
    /// 保存した部分から組み立てる（pickleの復元用）。`selection_input`は選択式の入力データ、
    /// `selection_cov`・`selection_cov_standardized`は`selection`が持つ`γ̂`の共分散（[`Self::selection`]の
    /// `cov_params`・`cov_standardized`）、`x_columns`はアウトカム式の説明変数（全行）。
    /// 切片の有無は`selection_input`に合わせ、選択式の係数`γ`は`params`のブロックから取る。
    ///
    /// 最適性は検証できない。ここで検査するのは、後続のメソッドが添字の範囲外にならないための次元の整合
    /// だけ。
    ///
    /// # Errors
    /// 列の本数・行数、または`params`・共分散の行列の形が合わない:
    /// `CommonError::Internal`
    #[allow(clippy::too_many_arguments)] // pickleの状態の項目と1対1に対応する
    pub fn from_parts(
        kind: HeckmanEstimatorKind,
        selection_input: ProbitInput,
        selection_cov: Mat<f64>,
        selection_cov_standardized: Mat<f64>,
        x_columns: Vec<Vec<Option<f64>>>,
        outcome_param_names: Vec<String>,
        params: Vec<f64>,
        cov_params: Mat<f64>,
        cov_standardized: Mat<f64>,
    ) -> Result<Self, MleError> {
        let include_intercept = selection_input.has_intercept();
        let (n, k_z) = (selection_input.nobs(), selection_input.k());
        let k_x = outcome_param_names.len();
        let p = k_x + k_z + kind.n_auxiliary();
        let consistent = x_columns.len() + usize::from(include_intercept) == k_x
            && x_columns.iter().all(|column| column.len() == n)
            && params.len() == p
            && [&cov_params, &cov_standardized]
                .iter()
                .all(|m| m.nrows() == p && m.ncols() == p);
        if !consistent {
            return Err(CommonError::internal("inconsistent fitted model parts").into());
        }
        let gamma = params[k_x..k_x + k_z].to_vec();
        let selection = ProbitFitted::from_parts(
            selection_input,
            gamma,
            selection_cov,
            selection_cov_standardized,
        )?;
        Ok(Self {
            kind,
            selection,
            x_columns,
            outcome_param_names,
            params,
            cov_params,
            cov_standardized,
            include_intercept,
        })
    }

    pub fn kind(&self) -> HeckmanEstimatorKind {
        self.kind
    }

    pub fn selection(&self) -> &ProbitFitted {
        &self.selection
    }

    pub fn x_columns(&self) -> &[Vec<Option<f64>>] {
        &self.x_columns
    }

    pub fn outcome_param_names(&self) -> &[String] {
        &self.outcome_param_names
    }

    pub fn selection_param_names(&self) -> &[String] {
        self.selection.input().param_names()
    }

    pub fn params(&self) -> &[f64] {
        &self.params
    }

    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// `γ`を標準化した座標で表した分散共分散行列（pickleの状態に入れる）。
    pub fn cov_standardized(&self) -> &Mat<f64> {
        &self.cov_standardized
    }

    pub fn include_intercept(&self) -> bool {
        self.include_intercept
    }

    /// アウトカム式の係数`β`
    pub(super) fn beta(&self) -> &[f64] {
        &self.params[..self.outcome_param_names.len()]
    }

    /// 選択式の係数`γ`
    pub(super) fn gamma(&self) -> &[f64] {
        &self.params[self.outcome_param_names.len()..self.params.len() - self.kind.n_auxiliary()]
    }

    /// 逆ミルズ比の係数`β_λ = ρσ`。MLEは`ρ`・`σ`の積。
    pub(super) fn mills_coefficient(&self) -> f64 {
        let last = self.params.len() - 1;
        match self.kind {
            HeckmanEstimatorKind::TwoStep => self.params[last],
            HeckmanEstimatorKind::Mle => self.params[last - 1] * self.params[last],
        }
    }

    /// 学習データの行`i`の`x_i'β`。`x`に欠損があれば`None`。
    fn outcome_index(&self, i: usize) -> Option<f64> {
        let beta = self.beta();
        let k_constant = usize::from(self.include_intercept);
        let constant = if self.include_intercept { beta[0] } else { 0.0 };
        self.x_columns
            .iter()
            .zip(&beta[k_constant..])
            .try_fold(constant, |sum, (column, &b)| Some(sum + column[i]? * b))
    }

    /// 学習データの各行（選択の有無に依らない全行）の予測値。`target`が使う列に欠損がある行は`None`
    /// （`ProbSelected`は`x`を使わないので全行で値がある）。
    pub fn predict(&self, target: HeckmanTarget) -> Vec<Option<f64>> {
        let z = self.selection.input().x();
        let gamma = self.gamma();
        let mills_coefficient = self.mills_coefficient();
        let normal = Normal::standard();
        (0..z.nrows())
            .map(|i| match target {
                HeckmanTarget::ExpectedLatent => self.outcome_index(i),
                HeckmanTarget::ExpectedSelected => {
                    let (lambda, _) =
                        inverse_mills_ratio_and_gap(&normal, -linear_predictor(z, i, gamma));
                    self.outcome_index(i)
                        .map(|index| index + mills_coefficient * lambda)
                }
                HeckmanTarget::ProbSelected => Some(normal_cdf(linear_predictor(z, i, gamma))),
            })
            .collect()
    }

    /// 新規データ（`n_rows`行）の予測値。
    ///
    /// `new_x_columns`・`new_x_select_columns`は、`fit`の`x`・`x_select`と同じ本数・順序の列で、
    /// 切片の列は含まない。`target`が使わない方（`ExpectedLatent`の`new_x_select_columns`、
    /// `ProbSelected`の`new_x_columns`）は読まないので、空でよい。欠損の検査は呼び出し側が行う。
    ///
    /// # パニックについて
    /// `target`が使う側の列の本数が合わない場合は`debug_assert!`で、列が`n_rows`より短い場合は
    /// 添字の範囲外でパニックする（呼び出し側の実装バグでしか起こらない内部契約）。
    pub fn predict_new_data(
        &self,
        target: HeckmanTarget,
        n_rows: usize,
        new_x_columns: &[Vec<f64>],
        new_x_select_columns: &[Vec<f64>],
    ) -> Vec<f64> {
        let k_constant = usize::from(self.include_intercept);
        let latent = |i: usize| {
            debug_assert_eq!(new_x_columns.len(), self.beta().len() - k_constant);
            new_data_linear_predictor(self.include_intercept, new_x_columns, i, self.beta())
        };
        let eta = |i: usize| {
            debug_assert_eq!(new_x_select_columns.len(), self.gamma().len() - k_constant);
            new_data_linear_predictor(
                self.include_intercept,
                new_x_select_columns,
                i,
                self.gamma(),
            )
        };
        let mills_coefficient = self.mills_coefficient();
        let normal = Normal::standard();
        (0..n_rows)
            .map(|i| match target {
                HeckmanTarget::ExpectedLatent => latent(i),
                HeckmanTarget::ExpectedSelected => {
                    let (lambda, _) = inverse_mills_ratio_and_gap(&normal, -eta(i));
                    latent(i) + mills_coefficient * lambda
                }
                HeckmanTarget::ProbSelected => normal_cdf(eta(i)),
            })
            .collect()
    }

    /// 選択式の的中表（学習データの全行。`table[actual][predicted]`）。`ProbitFitted::pred_table`と同じ。
    pub fn pred_table(&self, threshold: f64) -> Mat<f64> {
        self.selection.pred_table(threshold)
    }

    /// `target`の限界効果と、デルタ法の共分散。共分散は`fit`の`cov_type`のもの（方程式をまたぐ
    /// ブロックを含む。`γ`を標準化した座標の`cov_standardized`）から作る。
    ///
    /// 行は切片を除く説明変数で、`ExpectedLatent`は`x`の順、`ProbSelected`は`x_select`の順、
    /// `ExpectedSelected`は`x`の順の後に`x_select`だけにある変数が続く。両方の式にある変数は、直接の
    /// 効果と選択を通じた効果を合わせた1行になる。離散変数（0/1ダミー）も連続変数として扱う。
    ///
    /// `at`は限界効果を評価する点で、全行（選択の有無に依らない）から取る。
    ///
    /// # Errors
    /// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
    pub fn marginal_effects(
        &self,
        at: MarginalEffectsAt,
        target: HeckmanTarget,
        confidence_level: f64,
    ) -> Result<MarginalEffects, MleError> {
        heckman_marginal_effects(self, at, target, confidence_level)
    }
}

#[cfg(test)]
mod tests;
