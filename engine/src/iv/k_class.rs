//! k-class推定量（LIML・Fuller修正LIML・κ指定）の点推定・標準誤差・適合度統計量。
//!
//! ## 数式
//!
//! `X = [x_exog, x_endog]`、`Z = [x_exog, instruments]`、`M_Z = I − P_Z`として
//!
//! ```text
//! β̂(κ) = H⁻¹ X'(I − κM_Z)y,   H = X'(I − κM_Z)X = X̂'X̂ − (κ − 1) V'V
//! ```
//!
//! （`X̂ = P_Z X`、`V = M_Z X`）。`κ = 0`はOLS、`κ = 1`は2SLS。LIMLの`κ`は`W = [y, x_endog]`の
//! `det(W'M_X1 W − κ W'M_Z W) = 0`の最小の根（`M_X1`は外生変数の残差化。`k_class/kappa.rs`）で、
//! Fuller修正は`κ_LIML − α/(n − l)`（`l`は`Z`の列数）。修正後の`κ`が負になる`α`はエラーにする
//! （指定する`κ`が0以上であることと揃える。負の`κ`は標準誤差が0に近づく結果を返す）。
//!
//! ## 標準誤差
//!
//! classicalは`s² H⁻¹`（`s² = e'e/(n − k)`、`e = y − Xβ̂`）。それ以外は`H⁻¹ (meat) H⁻¹`で、meatは
//! 2SLSと同じ（スコアは`X̂`と構造残差`e`。HC2・HC3のレバレッジも`X̂`の射影行列の対角）。この形が
//! 妥当なのは`κ`が1に近いとき（LIML・Fuller）で、`κ = 0`を指定してもOLSのロバスト標準誤差には
//! 一致しない。
//!
//! ## ファイル構成
//!
//! このファイルは外から見える面（`KClassEstimator`の構造体・getter・`IvEstimate`の実装と`fit`の契約）
//! だけを持つ。ロジックは`k_class/`の`fit.rs`（`fit`の本体）・`kappa.rs`（LIMLのκ）・`solve.rs`
//! （直交座標でのk-class方程式の解）。

use crate::iv::common::{IvError, IvEstimate, IvInput, KClassSpec};
use crate::linear::ols::CovType;
use crate::shared::inference;
use crate::shared::kernel::HacKernel;
use crate::shared::overid_kind::OverIdKind;
use faer::Mat;

mod fit;
mod kappa;
mod solve;

/// k-class推定の点推定結果。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」参照）。
#[derive(Debug)]
pub struct KClassEstimator {
    /// 実際に使ったκ（LIMLは求めた値、Fullerは修正後の値、指定ならその値）。
    kappa: f64,
    weak_instrument_f_statistics: Vec<(String, f64)>,
    params: Mat<f64>,
    param_names: Vec<String>,
    dep_var_name: String,
    cov_type: CovType,
    /// 構造残差 `e = y - Xβ̂`（n, 1）。元の尺度（重みありは`√w`で割り戻す）。
    residuals: Mat<f64>,
    std_errors: Mat<f64>,
    cov_params: Mat<f64>,
    test_stats: Mat<f64>,
    p_values: Mat<f64>,
    conf_lower: Mat<f64>,
    conf_upper: Mat<f64>,
    df_resid: usize,
    /// t検定・信頼区間・F検定の自由度。`cov_type=Cluster`のときだけ`G-1`。
    df_inference: usize,
    hac_used: Option<(HacKernel, f64)>,
    n_clusters: Option<usize>,
    df_model: usize,
    r_squared: f64,
    adj_r_squared: f64,
    wald_statistic: Option<f64>,
    wald_p_value: Option<f64>,
    wu_hausman_statistic: Option<f64>,
    wu_hausman_p_value: Option<f64>,
    wu_hausman_df: Option<(usize, usize)>,
    overid_kind: Option<OverIdKind>,
    overid_statistic: Option<f64>,
    overid_p_value: Option<f64>,
    overid_df: Option<usize>,
}

impl KClassEstimator {
    /// `IvInput`からk-classの点推定・標準誤差・適合度統計量を求める。
    ///
    /// `cov_type`/`confidence_level`の扱いは2SLSと同じ（`two_sls.rs`のモジュールdoc）。
    ///
    /// # Errors
    /// - `confidence_level`が`(0, 1)`の範囲外、`spec`の値が範囲外
    ///   （`IvError::InvalidFullerAlpha`・`InvalidKappa`）、識別の順序条件・観測数・クラスター数・
    ///   定数の被説明変数: `validate_iv_fit_inputs`
    /// - 第一段階回帰が失敗: `IvError::FirstStageFailed`
    /// - `X̂`が特異: `IvError::SecondStageFailed`
    /// - 構造残差が丸め誤差の範囲で0: `CommonError::PerfectFit`
    /// - Fullerの`alpha`が大きく、修正後のκが負になる: `IvError::FullerAlphaTooLarge`
    /// - 指定した`kappa`が大きく`H`が正定値でない: `IvError::KappaTooLarge`
    /// - それ以外で`H`が数値的にほぼ特異: `CommonError::NearSingularMatrix`
    /// - `cov_type`起因のエラーは2SLSと同じ
    pub fn fit(
        input: IvInput,
        spec: KClassSpec,
        cov_type: CovType,
        confidence_level: f64,
    ) -> Result<Self, IvError> {
        fit::fit_k_class(input, spec, cov_type, confidence_level)
    }

    /// 実際に使ったκ。
    pub fn kappa(&self) -> f64 {
        self.kappa
    }

    /// 内生変数ごとの弱操作変数診断（部分F統計量、`x_endog_names`と同じ順序）。
    pub fn weak_instrument_f_statistics(&self) -> &[(String, f64)] {
        &self.weak_instrument_f_statistics
    }

    /// Wu-Hausman内生性検定の統計量（推定量に依らず2SLSと同じ値）。定義できなければ`None`。
    pub fn wu_hausman_statistic(&self) -> Option<f64> {
        self.wu_hausman_statistic
    }

    /// Wu-Hausman内生性検定のp値。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_p_value(&self) -> Option<f64> {
        self.wu_hausman_p_value
    }

    /// Wu-Hausman検定の自由度`(分子, 分母)`。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_df(&self) -> Option<(usize, usize)> {
        self.wu_hausman_df
    }

    /// 過剰識別検定の種類。`overid_statistic()`が`None`のときだけ`None`。
    pub fn overid_kind(&self) -> Option<OverIdKind> {
        self.overid_kind
    }

    /// 過剰識別検定の統計量（2SLSと同じ定義を、この推定量の構造残差に当てはめた値）。
    /// κを指定した推定・丁度識別・`cov_type=Cluster`でクラスター数が全操作変数の数より少ないときは`None`。
    pub fn overid_statistic(&self) -> Option<f64> {
        self.overid_statistic
    }

    /// 過剰識別検定のp値。`overid_statistic()`と同じ条件で`None`。
    pub fn overid_p_value(&self) -> Option<f64> {
        self.overid_p_value
    }

    /// 過剰識別検定の自由度（χ²）。`overid_statistic()`と同じ条件で`None`。
    pub fn overid_df(&self) -> Option<usize> {
        self.overid_df
    }

    /// `wald_statistic()`の自由度`(分子, 分母)`（F）。傾き係数が無ければ`None`。
    pub fn wald_df(&self) -> Option<(usize, usize)> {
        (self.df_model > 0).then_some((self.df_model, self.df_inference))
    }
}

impl IvEstimate for KClassEstimator {
    fn params(&self) -> &Mat<f64> {
        &self.params
    }

    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }

    fn nobs(&self) -> usize {
        self.residuals.nrows()
    }

    fn k(&self) -> usize {
        self.params.nrows()
    }

    /// 推定方程式は`X̂'e = (κ − 1)V'e`なので、総和が0になるのは`κ = 1`だけ（丁度識別のLIMLは
    /// `liml_kappa`が`1.0`ちょうどを返す）。
    fn cluster_scores_sum_to_zero(&self) -> bool {
        self.kappa == 1.0
    }

    fn cov_type(&self) -> &CovType {
        &self.cov_type
    }

    fn hac_kernel_used(&self) -> Option<HacKernel> {
        self.hac_used.map(|(kernel, _)| kernel)
    }

    fn hac_bandwidth_used(&self) -> Option<f64> {
        self.hac_used.map(|(_, bandwidth)| bandwidth)
    }

    fn n_clusters(&self) -> Option<usize> {
        self.n_clusters
    }

    fn residuals(&self) -> &Mat<f64> {
        &self.residuals
    }

    fn std_errors(&self) -> &Mat<f64> {
        &self.std_errors
    }

    fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    fn test_stats(&self) -> &Mat<f64> {
        &self.test_stats
    }

    fn stat_dist(&self) -> inference::StatDist {
        inference::StatDist::T {
            df: self.df_inference,
        }
    }

    fn p_values(&self) -> &Mat<f64> {
        &self.p_values
    }

    fn conf_lower(&self) -> &Mat<f64> {
        &self.conf_lower
    }

    fn conf_upper(&self) -> &Mat<f64> {
        &self.conf_upper
    }

    fn df_resid(&self) -> usize {
        self.df_resid
    }

    fn df_model(&self) -> usize {
        self.df_model
    }

    fn r_squared(&self) -> f64 {
        self.r_squared
    }

    fn adj_r_squared(&self) -> f64 {
        self.adj_r_squared
    }

    fn wald_statistic(&self) -> Option<f64> {
        self.wald_statistic
    }

    fn wald_p_value(&self) -> Option<f64> {
        self.wald_p_value
    }
}
