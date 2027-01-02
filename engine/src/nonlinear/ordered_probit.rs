//! 順序プロビット（潜在変数＋閾値モデルの最尤推定）の推定量`OrderedProbitEstimator`（`fit`の契約とgetter）。
//! 入力データ、予測に必要な最小の状態`OrderedProbitFitted`、`fit`の本体は子モジュールに置く
//! （順序ロジットと同じ構成。違うのはリンクと初期値だけ）。
//!
//! ## モデル
//!
//! `y* = x'β + ε`（`ε`は標準正規分布）、`y = j ⇔ τ_{j-1} < y* ≤ τ_j`（`τ_0 = -∞`、
//! `τ_K = +∞`）。`P(y = j | x) = F(τ_j - x'β) - F(τ_{j-1} - x'β)`。閾値`K-1`個が切片の役割をするので
//! 切片は持たない（`include_intercept`は無い）。パラメータは傾き`β`（`k`個）の後に閾値（`K-1`個）を
//! 並べ、閾値の名前は隣り合う2つのコードを`|`で結ぶ（`"1|2"`。`MASS::polr`と同じ。値も`polr`の
//! `zeta`と同じく閾値そのもの）。対数尤度は`(β, τ)`について大域的に凹（`τ`が単調増加の領域上）。
//!
//! 定義式（スコア・Hessian・共分散・適合度）の正本は公開ドキュメントの手法のページ。尤度・勾配・
//! Hessianの骨格と数値の安定化（対数空間）は順序ロジットと共有し、`nonlinear/common/ordered/`にある
//! （リンクは`NormalLink`。`ln Φ`は深い左裾で`erfc`が0になるので`shared::normal::ln_normal_cdf`の
//! 漸近展開を使う。Probitの`U_CLAMP`型のクランプは使わない）。
//!
//! # ファイル構成
//!
//! - `input.rs`: `OrderedProbitInput`
//! - `fitted.rs`: `OrderedProbitFitted`（`from_parts`・予測・的中表・限界効果）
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
#[cfg(test)]
mod test_support;

pub use fitted::OrderedProbitFitted;
pub use input::OrderedProbitInput;

/// 順序プロビットの推定結果。`fit`の検証・最適化・`cov_type`に応じた標準誤差・適合度統計量の計算を
/// 通過した状態を表す。フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」参照）。
///
/// パラメータを並べる配列（`params`・`std_errors`等）は、傾き`k`個の後に閾値`K-1`個（長さ`k+K-1`）。
#[derive(Debug)]
pub struct OrderedProbitEstimator {
    /// 予測・的中表に必要な状態（入力データ・カテゴリ・パラメータの名前・パラメータ・共分散）
    fitted: OrderedProbitFitted,
    /// 標準誤差（元のスケール）。`cov_params`の対角成分の平方根
    std_errors: Vec<f64>,
    /// z統計量 = `params / std_errors`
    test_stats: Vec<f64>,
    /// 両側p値（標準正規分布）
    p_values: Vec<f64>,
    /// 信頼区間の下限
    conf_lower: Vec<f64>,
    /// 信頼区間の上限
    conf_upper: Vec<f64>,
    /// 収束したかどうか（分離を検出し`raise_on_non_convergence=false`なら`false`）
    converged: bool,
    /// `cov_type`が`Cluster`のときのクラスター数`G`。
    n_clusters: Option<usize>,
    /// 実際の反復回数
    n_iter: usize,
    /// 対数尤度`ℓ(θ̂)`（元のスケールで評価）
    log_likelihood: f64,
    /// 閾値だけのモデルの対数尤度`Σⱼ nⱼ ln(nⱼ/n)`（閉形式。フィットしたモデルと常に入れ子）
    log_likelihood_null: f64,
    /// 尤度比検定統計量`2(ℓ(θ̂) - ℓ_null)`
    lr_statistic: f64,
    /// 尤度比検定のp値（自由度`df_model = k`のカイ二乗分布の上側確率）
    lr_p_value: f64,
    /// McFadden疑似決定係数`1 - ℓ(θ̂)/ℓ_null`
    pseudo_r_squared: f64,
    /// 赤池情報量規準`-2ℓ(θ̂) + 2(k+K-1)`
    aic: f64,
    /// ベイズ情報量規準`-2ℓ(θ̂) + ln(n)(k+K-1)`
    bic: f64,
    /// モデルの自由度（傾きの数`k`。帰無モデルにも閾値が残るので閾値は数えない）
    df_model: usize,
    /// 残差自由度`n - (k+K-1)`
    df_resid: i64,
}

impl OrderedProbitEstimator {
    /// `solver`（Newton-Raphson/BFGS/L-BFGS）で負の対数尤度を最小化し、傾きと閾値、`cov_type`に応じた
    /// 標準誤差・z値・p値・信頼区間、適合度統計量を推定する。
    ///
    /// 閾値は再パラメータ化せず直接最適化する（尤度が大域的に凹で、コストのHessianが常に半正定値）。
    /// 閾値の順序（狭義単調増加）は、`newton`ではコスト`+∞`の候補をLMラダーが棄却することで、
    /// `bfgs`/`lbfgs`ではline searchのステップ幅の上限で保つ。説明変数は平均を引いて標準偏差で割ってから
    /// 最適化し（閾値が平均を吸収する再パラメータ化。`CenteredScale`）、パラメータと共分散を元の
    /// スケールへ戻す。初期値は閾値だけのモデルの厳密解（`β=0`、閾値は累積比率の`Φ⁻¹`）。
    ///
    /// 標準誤差は収束点の観測情報行列（`Classical`）・OPG・サンドイッチ（`Hc0`/`Hc1`）・クラスター
    /// ロバスト（`Cluster`）から作る。`Hc1`とクラスターの補正の`k`は総パラメータ数`k+K-1`。検定分布は
    /// 標準正規分布。
    ///
    /// # Errors
    /// 検査の順に:
    /// - `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
    /// - `max_iter`が範囲外: `MleError::InvalidMaxIter`、`tol`が正でない: `MleError::InvalidTol`
    /// - `y`に整数でない値（絶対値`2^53-1`超を含む）: `MleError::OutcomeNotInteger`
    /// - `y`の異なる値が2個以上で、3個未満または30個超: `MleError::OutcomeCategoryCountOutOfRange`
    /// - `y`のコードに欠番: `MleError::OutcomeCategoriesNotConsecutive`
    /// - `x`の列名が閾値の名前と一致: `MleError::CutpointNameCollision`
    /// - `x`が空: `CommonError::NoRegressors`
    /// - 観測数`n`が傾きの数`k`以下: `CommonError::InsufficientObservations`（暗黙の切片を加えた設計が必ずランク落ち）
    /// - `cov_type`が`Hc1`・`Opg`・`Cluster`で、観測数`n`が総パラメータ数`k+K-1`以下: `CommonError::InsufficientObservations`
    ///   （小標本補正かOPGの逆行列が定義できないため。`Classical`・`Hc0`は`n<=k+K-1`でも弾かず、分離・特異は後続の検査が報告する）
    /// - `cov_type=Cluster`でグループキー未指定・クラスター数が2未満・傾きの数`k`以下:
    ///   `CommonError::MissingClusterColumn`・`InsufficientClusters`・`InsufficientClustersForInference`
    /// - `y`の値が1種類: `CommonError::OutcomeConstant`
    /// - `x`に（丸め誤差の範囲で）定数の列: `MleError::RegressorConstantWithCutpoints`（該当列を全て）
    /// - `x`に暗黙の切片を加えた設計がランク落ち: `MleError::SingularDesignMatrix`
    /// - `raise_on_non_convergence=true`かつ`max_iter`回で未収束: `MleError::NonConvergence`
    /// - `raise_on_non_convergence=true`で、停止点が最尤解から遠い: `MleError::StoppedShortOfMaximum`
    ///   （距離を推定できないほどHessianが特異なら`MleError::SingularHessian`）
    /// - 収束後に完全分離・準完全分離を検出（`raise_on_non_convergence=true`）: `MleError::SeparationDetected`。
    ///   分離の判定が数値的に完了しない: `MleError::SeparationCheckFailed`
    /// - 収束点のHessian・OPG行列が特異: `MleError::SingularHessian`・`SingularOpgMatrix`
    /// - line searchの失敗・評価回数の総枠の超過（`bfgs`/`lbfgs`）: `MleError::LineSearchFailed`・
    ///   `EvaluationBudgetExceeded`
    pub fn fit(input: OrderedProbitInput, options: MleFitOptions) -> Result<Self, MleError> {
        fit::fit_ordered_probit(input, options)
    }

    /// 推定に使った入力データ
    pub fn input(&self) -> &OrderedProbitInput {
        self.fitted.input()
    }

    /// `y`のカテゴリのコード（昇順、`K`個）
    pub fn categories(&self) -> &[i64] {
        self.fitted.categories()
    }

    /// 全パラメータの名前（`x`の列名の後に閾値の名前`"lo|hi"`）
    pub fn param_names(&self) -> &[String] {
        self.fitted.param_names()
    }

    /// 閾値の名前（`param_names`の末尾`K-1`個）
    pub fn cutpoint_names(&self) -> &[String] {
        self.fitted.cutpoint_names()
    }

    /// パラメータ（元のスケール、傾きの後に閾値）
    pub fn params(&self) -> &[f64] {
        self.fitted.params()
    }

    /// 閾値（`cutpoints()[j]`は`categories()[j]`と`categories()[j+1]`の間）
    pub fn cutpoints(&self) -> &[f64] {
        self.fitted.cutpoints()
    }

    /// パラメータの分散共分散行列（元のスケール）
    pub fn cov_params(&self) -> &Mat<f64> {
        self.fitted.cov_params()
    }

    pub fn std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    pub fn test_stats(&self) -> &[f64] {
        &self.test_stats
    }

    /// 検定統計量の分布（常に標準正規分布）
    pub fn stat_dist(&self) -> inference::StatDist {
        inference::StatDist::Normal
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

    /// 尤度比検定の自由度（傾きの数）。`x`が空のモデルは`fit`が弾くので常に`Some`（Logit等と同じ型）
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

    /// 学習データの各観測の全カテゴリの確率（[`OrderedProbitFitted::predict`]）
    pub fn predict(&self) -> Vec<Vec<f64>> {
        self.fitted.predict()
    }

    /// 新しいデータの各観測の全カテゴリの確率（[`OrderedProbitFitted::predict_new_data`]）
    pub fn predict_new_data(&self, new_x_columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.fitted.predict_new_data(new_x_columns)
    }

    /// 的中表（[`OrderedProbitFitted::pred_table`]）
    pub fn pred_table(&self) -> Mat<f64> {
        self.fitted.pred_table()
    }

    /// 限界効果（[`OrderedProbitFitted::marginal_effects`]）
    ///
    /// # Errors
    /// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
    pub fn marginal_effects(
        &self,
        at: MarginalEffectsAt,
        confidence_level: f64,
    ) -> Result<CategoryMarginalEffects, MleError> {
        self.fitted.marginal_effects(at, confidence_level)
    }

    /// 予測・的中表に必要な状態を取り出す（`engine_pybind`の結果オブジェクトが保持する）
    pub fn into_fitted(self) -> OrderedProbitFitted {
        self.fitted
    }
}
