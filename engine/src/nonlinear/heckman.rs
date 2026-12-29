//! Heckmanの標本選択モデル（Tobit II型）の推定量`HeckmanEstimator`（two-step推定。`fit`の契約と
//! getter）。入力データ、`fit`の本体、共分散、予測に必要な状態`HeckmanFitted`は子モジュールに置く。
//!
//! ## モデルと推定
//!
//! 選択式は`s_i = 1(z_i'γ + u_i > 0)`、アウトカム式は`y_i = x_i'β + ε_i`で、`y_i`は`s_i = 1`の行でだけ
//! 観測される。`(u_i, ε_i)`は2変量正規で`Var(u_i) = 1`・`Var(ε_i) = σ²`・`Corr = ρ`。
//!
//! 1. 全行で`s`を`z`にProbit回帰して`γ̂`を得る。
//! 2. 選択された行で逆ミルズ比`λ_i = φ(z_i'γ̂)/Φ(z_i'γ̂)`を作り、`y`を`W = [X, λ]`に最小二乗して
//!    `b = (β̂, β̂_λ)`を得る。
//!
//! `δ_i = λ_i(λ_i + z_i'γ̂)`（0と1の間）、`e`を2段目の残差として`σ̂² = e'e/n₁ + β̂_λ²·mean(δ_i)`、
//! `ρ̂ = β̂_λ/σ̂`（`n₁`は選択された行数）。`|ρ̂| > 1`になる場合は±1に丸めて`σ̂ = |β̂_λ|`にする
//! （`rho_truncated`）。係数は変えない。
//!
//! ## 係数の並び
//!
//! `params`・`std_errors`等と`cov_params`の行・列は`[β（`outcome_param_names`）, γ
//! （`selection_param_names`）, β_λ]`の順（切片はそれぞれの先頭の`"const"`）。
//!
//! # 共分散
//!
//! `classical`はHeckman(1979)の解析的な補正。`hc0`・`hc1`・`cluster`は、1段目のProbitのスコアと2段目の
//! 正規方程式を積み上げたモーメント条件のサンドイッチ分散。`hc1`・`cluster`の小標本補正は行列全体に
//! 1つの係数を掛け、`n`は全行数、`k`は両方の式の全パラメータ数にする。このため選択式の`hc1`の
//! 標準誤差は単独のProbit（`k`は選択式の列数）と少し違う（`hc0`は一致する）。
//!
//! # 予測と限界効果
//!
//! 対象は[`HeckmanTarget`]の3つ。的中表は選択式のもの。
//!
//! # ファイル構成
//!
//! - `input.rs`: `HeckmanInput`
//! - `options.rs`: `HeckmanCovType`・`HeckmanFitOptions`
//! - `fit.rs`: `fit`の本体（入力検証・1段目のProbit・2段目の最小二乗・推論）
//! - `cov.rs`: classical共分散とサンドイッチ分散（どちらも方程式をまたぐブロックを含む）
//! - `fitted.rs`: `HeckmanFitted`・`HeckmanTarget`と、予測・的中表
//! - `marginal_effects.rs`: 限界効果の値とヤコビアン
//! - `test_support.rs`: テストが共有するデータ

use faer::Mat;

use crate::nonlinear::common::{MarginalEffects, MarginalEffectsAt, MleError};
use crate::shared::cov_rank::CovRankBound;
use crate::shared::inference::StatDist;

mod cov;
mod fit;
mod fitted;
mod input;
mod marginal_effects;
mod options;
#[cfg(test)]
mod test_support;

pub use fitted::{HeckmanFitted, HeckmanTarget};
pub use input::HeckmanInput;
pub use options::{HeckmanCovType, HeckmanFitOptions};

/// 逆ミルズ比の係数`β_λ`の名前。
pub const INVERSE_MILLS_RATIO_NAME: &str = "inverse_mills_ratio";

/// Heckmanの推定結果。`fit`の入力検証・2つの段階の推定・共分散の計算を通過した状態を表す。
#[derive(Debug)]
pub struct HeckmanEstimator {
    /// 係数・共分散と、予測に必要な状態。
    fitted: HeckmanFitted,
    /// 標準誤差（`params`と同じ並び）。
    std_errors: Vec<f64>,
    /// z統計量
    test_stats: Vec<f64>,
    /// 両側p値（標準正規分布）
    p_values: Vec<f64>,
    /// 信頼区間の下限
    conf_lower: Vec<f64>,
    /// 信頼区間の上限
    conf_upper: Vec<f64>,
    /// アウトカム式の誤差の標準偏差`σ̂`
    sigma: f64,
    /// 2つの誤差の相関`ρ̂`
    rho: f64,
    /// `ρ̂`を±1に丸めたか
    rho_truncated: bool,
    /// アウトカム式の傾き（切片と`β_λ`を除く）が全て0というWald検定の統計量。傾きが無ければNaN
    wald_statistic: f64,
    /// 同じ検定のp値（自由度`df_model`のカイ二乗分布）
    wald_p_value: f64,
    /// 1段目のProbitが収束したか
    converged: bool,
    /// `cov_type`が`Cluster`のときのクラスター数`G`。
    n_clusters: Option<usize>,
    /// 1段目のProbitの反復回数
    n_iter: usize,
    /// 全行の数
    n_obs: usize,
    /// 選択された行の数
    n_selected: usize,
    /// アウトカム式の傾きの数
    df_model: usize,
}

impl HeckmanEstimator {
    /// two-step推定量を求める。係数の検定は標準正規分布。
    ///
    /// # Errors
    /// 次の順に調べる。
    /// - `confidence_level`・`max_iter`・`tol`が範囲外
    /// - 選択式の説明変数が全てアウトカム式にも含まれる: `MleError::ExclusionRestrictionMissing`
    /// - `selected`が`{0.0, 1.0}`以外の値を含む: `MleError::InvalidSelectionIndicator`、全行で同じ値:
    ///   `MleError::SelectionIndicatorConstant`
    /// - 選択された行数が`[X, λ]`の列数以下: `CommonError::InsufficientObservations`
    ///   （`stage=OUTCOME_EQUATION`）
    /// - `cov_type`が`Hc1`・`Cluster`で全行数が全パラメータ数以下:
    ///   `CommonError::InsufficientObservations`
    /// - `cov_type`が`Cluster`: グループが無い（`CommonError::MissingClusterColumn`）、行数が違う
    ///   （`CommonError::ClusterDimensionMismatch`）、クラスター数が2未満
    ///   （`CommonError::InsufficientClusters`）・アウトカム式の傾きの数以下
    ///   （`CommonError::InsufficientClustersForInference`）
    /// - 切片があり、選択された行の`y`が定数: `CommonError::OutcomeConstant`（`stage=OUTCOME_EQUATION`）
    /// - 1段目のProbitのエラー（特異な設計行列・分離・非収束等。`stage=SELECTION_EQUATION`）
    /// - `[X, λ]`が特異または悪条件: `MleError::SingularDesignMatrix`・
    ///   `CommonError::NearSingularMatrix`（`stage=OUTCOME_EQUATION`）
    /// - 2段目が完全適合: `CommonError::PerfectFit`（`stage=OUTCOME_EQUATION`）
    /// - 傾きの共分散が数値的に特異で全体のWald検定が計算できない: `CommonError::NearSingularMatrix`
    ///   （`stage=OUTCOME_EQUATION`）
    pub fn fit(input: HeckmanInput, options: HeckmanFitOptions) -> Result<Self, MleError> {
        fit::fit_heckman(input, options)
    }

    /// 予測に必要な状態
    pub fn fitted(&self) -> &HeckmanFitted {
        &self.fitted
    }

    /// 予測に必要な状態を取り出す
    pub fn into_fitted(self) -> HeckmanFitted {
        self.fitted
    }

    /// 学習データの予測値。実装は[`HeckmanFitted::predict`]。
    pub fn predict(&self, target: HeckmanTarget) -> Vec<Option<f64>> {
        self.fitted.predict(target)
    }

    /// 新規データの予測値。実装は[`HeckmanFitted::predict_new_data`]。
    pub fn predict_new_data(
        &self,
        target: HeckmanTarget,
        n_rows: usize,
        new_x_columns: &[Vec<f64>],
        new_x_select_columns: &[Vec<f64>],
    ) -> Vec<f64> {
        self.fitted
            .predict_new_data(target, n_rows, new_x_columns, new_x_select_columns)
    }

    /// 選択式の的中表。実装は[`HeckmanFitted::pred_table`]。
    pub fn pred_table(&self, threshold: f64) -> Mat<f64> {
        self.fitted.pred_table(threshold)
    }

    /// 限界効果。実装は[`HeckmanFitted::marginal_effects`]。
    ///
    /// # Errors
    /// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
    pub fn marginal_effects(
        &self,
        at: MarginalEffectsAt,
        target: HeckmanTarget,
        confidence_level: f64,
    ) -> Result<MarginalEffects, MleError> {
        self.fitted.marginal_effects(at, target, confidence_level)
    }

    /// アウトカム式の係数名（切片ありなら先頭が`"const"`）
    pub fn outcome_param_names(&self) -> &[String] {
        self.fitted.outcome_param_names()
    }

    /// 選択式の係数名（切片ありなら先頭が`"const"`）
    pub fn selection_param_names(&self) -> &[String] {
        self.fitted.selection_param_names()
    }

    /// 係数（`[β, γ, β_λ]`）
    pub fn params(&self) -> &[f64] {
        self.fitted.params()
    }

    /// 係数の分散共分散行列（`params`と同じ並び）
    pub fn cov_params(&self) -> &Mat<f64> {
        self.fitted.cov_params()
    }

    /// 標準誤差（`params`と同じ並び）
    pub fn std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    /// 係数の検定の分布（標準正規分布）
    pub fn stat_dist(&self) -> StatDist {
        StatDist::Normal
    }

    /// z統計量
    pub fn test_stats(&self) -> &[f64] {
        &self.test_stats
    }

    /// 両側p値（標準正規分布）
    pub fn p_values(&self) -> &[f64] {
        &self.p_values
    }

    /// 信頼区間の下限
    pub fn conf_lower(&self) -> &[f64] {
        &self.conf_lower
    }

    /// 信頼区間の上限
    pub fn conf_upper(&self) -> &[f64] {
        &self.conf_upper
    }

    /// アウトカム式の誤差の標準偏差`σ̂`
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// 2つの誤差の相関`ρ̂`（`[-1, 1]`）
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// `ρ̂`を±1に丸めたか
    pub fn rho_truncated(&self) -> bool {
        self.rho_truncated
    }

    /// アウトカム式の傾きが全て0というWald検定の統計量（傾きが無ければNaN）
    pub fn wald_statistic(&self) -> f64 {
        self.wald_statistic
    }

    /// 同じ検定のp値（自由度`df_model`のカイ二乗分布）
    pub fn wald_p_value(&self) -> f64 {
        self.wald_p_value
    }

    /// 選択バイアスが無い（`ρ = 0`）という検定の統計量。two-stepでは`β_λ`のz統計量
    pub fn selection_bias_statistic(&self) -> f64 {
        // `β_λ`は並びの末尾（`[β, γ, β_λ]`）。`fit`が長さ1以上を保証する。
        self.test_stats[self.test_stats.len() - 1]
    }

    /// 同じ検定の両側p値
    pub fn selection_bias_p_value(&self) -> f64 {
        self.p_values[self.p_values.len() - 1]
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

    /// 1段目のProbitが収束したか
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// 1段目のProbitの反復回数
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// 全行の数
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// 選択された行の数
    pub fn n_selected(&self) -> usize {
        self.n_selected
    }

    /// アウトカム式の傾きの数
    pub fn df_model(&self) -> usize {
        self.df_model
    }
}
