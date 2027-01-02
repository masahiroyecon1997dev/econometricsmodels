//! 多項ロジット（順序のないカテゴリの最尤推定）の推定量`MultinomialLogitEstimator`（`fit`の契約と
//! getter）。入力データ・確率と対数尤度・目的関数・予測に必要な最小の状態・`fit`の本体は
//! 子モジュールに置く。
//!
//! ## モデル
//!
//! `P(y = j | x) = exp(x'β_j) / Σ_l exp(x'β_l)`で、基準カテゴリ`b`は`β_b = 0`とする。係数の組は
//! 基準以外の`J-1`個で、パラメータは方程式（カテゴリの昇順）を外側、係数を内側にした`(J-1)k`個の
//! 平坦なベクトルで持つ。
//!
//! - 対数尤度: `Σᵢ ln P(y = yᵢ | xᵢ)`（大域凹）
//! - スコアのブロック`j`: `Σᵢ (1[yᵢ=j] - P_ij) xᵢ`
//! - Hessianのブロック`(a, b)`: `-Σᵢ P_ia (1[a=b] - P_ib) xᵢxᵢ'`
//!
//! # ファイル構成
//!
//! - `input.rs`: `MultinomialLogitInput`と`y`のカテゴリの検査
//! - `model.rs`: softmaxの確率・対数確率と対数尤度
//! - `problem.rs`: `MultinomialLogitProblem`（`CostFunction`/`Gradient`/`Hessian`）とスコア
//! - `fitted.rs`: `MultinomialLogitFitted`（カテゴリの確率・的中表・`from_parts`）
//! - `marginal_effects.rs`: 限界効果とそのデルタ法
//! - `fit.rs`: `fit`の本体
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

use faer::Mat;

use crate::nonlinear::common::{
    CategoryMarginalEffects, MarginalEffectsAt, MleError, MleFitOptions,
};
use crate::shared::cov_rank::CovRankBound;
use crate::shared::inference;

mod fit;
mod fitted;
mod input;
mod marginal_effects;
mod model;
mod problem;
#[cfg(test)]
mod test_support;

pub use fitted::MultinomialLogitFitted;
pub use input::MultinomialLogitInput;

/// 多項ロジットの推定結果。`fit`の入力検証・最適化・分離検出・`cov_type`に応じた標準誤差の計算を
/// 通過した状態を表す。
///
/// 係数ごとの量（`params`・`std_errors`等）は長さ`(J-1)k`で、基準以外のカテゴリ（昇順）が外側、
/// `input().param_names()`の順の係数が内側。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」参照）。
#[derive(Debug)]
pub struct MultinomialLogitEstimator {
    /// 予測・的中表・限界効果に必要な状態（入力データ・カテゴリ・係数・係数の分散共分散行列）
    fitted: MultinomialLogitFitted,
    /// 標準誤差（元のスケール）
    std_errors: Vec<f64>,
    /// z統計量 = `params / std_errors`
    test_stats: Vec<f64>,
    /// 両側p値（標準正規分布）
    p_values: Vec<f64>,
    /// 信頼区間の下限
    conf_lower: Vec<f64>,
    /// 信頼区間の上限
    conf_upper: Vec<f64>,
    /// 収束したかどうか（分離を検出した、または確認できなかったときは`false`）
    converged: bool,
    /// `cov_type`が`Cluster`のときのクラスター数`G`。
    n_clusters: Option<usize>,
    /// 実際の反復回数
    n_iter: usize,
    /// 対数尤度（収束点で評価）
    log_likelihood: f64,
    /// 切片だけのモデルの対数尤度`Σⱼ nⱼ ln(nⱼ/n)`。`include_intercept=false`でも同じ（Logitと同じく、
    /// そのときは推定したモデルの入れ子にならないので`lr_statistic`が負になりうる）
    log_likelihood_null: f64,
    /// 尤度比検定統計量
    lr_statistic: f64,
    /// 尤度比検定のp値（`df_model == 0`ならNaN）
    lr_p_value: f64,
    /// McFadden疑似決定係数
    pseudo_r_squared: f64,
    /// 赤池情報量規準（パラメータ数は`(J-1)k`）
    aic: f64,
    /// ベイズ情報量規準（パラメータ数は`(J-1)k`）
    bic: f64,
    /// モデルの自由度`(J-1)(k-1)`
    df_model: usize,
    /// 残差自由度`n - (J-1)k`
    df_resid: i64,
}

impl MultinomialLogitEstimator {
    /// 負の対数尤度を`solver`（Newton-Raphson/BFGS/L-BFGS）で最小化し、係数・標準誤差・z値・
    /// p値・信頼区間・適合度統計量を推定する。
    ///
    /// 最適化は標準化した説明変数（切片ありは中心化と尺度、切片なしは尺度だけ）で行い、結果を元の
    /// スケールへ戻す。初期値は傾き0、切片`ln(n_j / n_base)`。収束点のHessianは`solver`に依らず
    /// 解析式で評価する。収束後に完全分離・準完全分離をLPで判定する。
    ///
    /// # Errors
    /// 検査の順に:
    /// - `confidence_level`・`max_iter`・`tol`が範囲外
    /// - `y`が整数でない・カテゴリ数が3〜10でない・コードに欠番がある・`base_category`が`y`に無い
    /// - 係数が無い、または`n <= k`（`cov_type`が`hc1`・`opg`・`cluster`なら`n <= (J-1)k`も）
    /// - クラスターの指定が無い、クラスター数が2未満または傾きの数`(J-1)(k - k_constant)`以下
    /// - `y`が定数: `CommonError::OutcomeConstant`
    /// - 設計行列がランク落ち: `MleError::SingularDesignMatrix`
    /// - 最適化の失敗（`NonConvergence`・`StoppedShortOfMaximum`・`SingularHessian`・
    ///   `LineSearchFailed`等。前の2つは`raise_on_non_convergence=false`ならエラーにしない）
    /// - 完全分離・準完全分離（`SeparationDetected`）、判定が数値的に完了しない
    ///   （`SeparationCheckFailed`）。どちらも`raise_on_non_convergence=false`ならエラーにせず
    ///   `converged=false`
    ///
    /// `raise_on_non_convergence=false`でも、分離したデータでは収束点の共分散が作れず
    /// `SingularHessian`になることがある。
    pub fn fit(input: MultinomialLogitInput, options: MleFitOptions) -> Result<Self, MleError> {
        fit::fit_multinomial_logit(input, options)
    }

    /// 予測・限界効果に必要な最小の状態を取り出す。
    pub fn into_fitted(self) -> MultinomialLogitFitted {
        self.fitted
    }

    pub fn input(&self) -> &MultinomialLogitInput {
        self.fitted.input()
    }

    /// `y`のカテゴリのコード（基準を含む`J`個、昇順）
    pub fn categories(&self) -> &[i64] {
        self.fitted.categories()
    }

    /// 基準カテゴリのコード
    pub fn base_category(&self) -> i64 {
        self.fitted.base_category()
    }

    pub fn params(&self) -> &[f64] {
        self.fitted.params()
    }

    pub fn cov_params(&self) -> &Mat<f64> {
        self.fitted.cov_params()
    }

    pub fn std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    pub fn test_stats(&self) -> &[f64] {
        &self.test_stats
    }

    pub fn p_values(&self) -> &[f64] {
        &self.p_values
    }

    pub fn conf_lower(&self) -> &[f64] {
        &self.conf_lower
    }

    pub fn conf_upper(&self) -> &[f64] {
        &self.conf_upper
    }

    /// クラスター数`G`。`cov_type`が`Cluster`でなければ`None`。
    pub fn n_clusters(&self) -> Option<usize> {
        self.n_clusters
    }

    /// クラスターロバストの`cov_params`のランクの上限がパラメータ数を下回るときの上限。
    /// 未収束ではスコアの総和が0にならない。
    pub fn cov_rank_bound(&self) -> Option<CovRankBound> {
        CovRankBound::below_params(self.n_clusters?, self.cov_params().nrows(), self.converged)
    }

    pub fn converged(&self) -> bool {
        self.converged
    }

    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    pub fn log_likelihood_null(&self) -> f64 {
        self.log_likelihood_null
    }

    pub fn lr_statistic(&self) -> f64 {
        self.lr_statistic
    }

    pub fn lr_p_value(&self) -> f64 {
        self.lr_p_value
    }

    /// 尤度比検定の自由度`(J-1)(k-1)`。説明変数が無いモデル（と、切片なしで説明変数が1個のモデル）は
    /// `None`
    pub fn lr_df(&self) -> Option<usize> {
        (self.df_model > 0).then_some(self.df_model)
    }

    pub fn pseudo_r_squared(&self) -> f64 {
        self.pseudo_r_squared
    }

    pub fn aic(&self) -> f64 {
        self.aic
    }

    pub fn bic(&self) -> f64 {
        self.bic
    }

    pub fn n_obs(&self) -> usize {
        self.fitted.input().nobs()
    }

    pub fn df_model(&self) -> usize {
        self.df_model
    }

    pub fn df_resid(&self) -> i64 {
        self.df_resid
    }

    /// 検定統計量の分布（常に標準正規分布）
    pub fn stat_dist(&self) -> inference::StatDist {
        inference::StatDist::Normal
    }

    /// 学習データの各観測の全カテゴリの確率（[`MultinomialLogitFitted::predict`]）
    pub fn predict(&self) -> Vec<Vec<f64>> {
        self.fitted.predict()
    }

    /// 新しいデータの各観測の全カテゴリの確率（[`MultinomialLogitFitted::predict_new_data`]）
    pub fn predict_new_data(&self, new_x_columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.fitted.predict_new_data(new_x_columns)
    }

    /// 的中表（[`MultinomialLogitFitted::pred_table`]）
    pub fn pred_table(&self) -> Mat<f64> {
        self.fitted.pred_table()
    }

    /// 限界効果（[`MultinomialLogitFitted::marginal_effects`]）
    pub fn marginal_effects(
        &self,
        at: MarginalEffectsAt,
        confidence_level: f64,
    ) -> Result<CategoryMarginalEffects, MleError> {
        self.fitted.marginal_effects(at, confidence_level)
    }
}
