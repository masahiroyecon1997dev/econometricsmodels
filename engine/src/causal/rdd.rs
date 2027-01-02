//! 回帰不連続デザイン（sharp・fuzzy）の局所多項式推定。
//!
//! 閾値の左右を別々に当てはめ、閾値での値の差を効果とする。fuzzyは`y`の段差を実際の処置の段差
//! （第1段階）で割った比を効果とする。結果は2行で、`conventional`は通常の局所多項式の推定値と
//! 標準誤差、`robust`はバイアス補正した推定値とその補正を考慮した標準誤差。

mod bandwidth;
mod fit;
mod input;
mod local_fit;
mod neighbors;
mod options;
mod variance;

#[cfg(test)]
mod test_support;

pub use input::{RddColumnNames, RddInput, RddTreatment};
pub use options::{
    BandwidthMethod, Bandwidths, BySide, CovType, Kernel, NN_MATCHES, PolynomialOrder, Side,
    TreatedSide,
};

use crate::causal::common::CausalError;
use crate::shared::inference::InferenceStat;

/// 結果の1行。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RddRow {
    pub estimate: f64,
    pub std_error: f64,
    /// 標準正規分布による検定統計量・p値・信頼区間。
    pub inference: InferenceStat,
}

/// fuzzyの第1段階（実際の処置の段差）の1行。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RddFirstStageRow {
    pub estimate: f64,
    /// 丸め誤差の範囲で0なら0（処置が閾値のどちら側かで完全に決まる場合など）。
    pub std_error: f64,
    /// 標準誤差が0なら`None`。
    pub inference: Option<InferenceStat>,
}

/// fuzzyの第1段階。行の意味は主な結果と同じ。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RddFirstStage {
    pub conventional: RddFirstStageRow,
    pub robust: RddFirstStageRow,
}

/// RDDの推定結果。
#[derive(Debug)]
pub struct RddEstimator {
    conventional: RddRow,
    robust: RddRow,
    first_stage: Option<RddFirstStage>,
    bandwidths: Bandwidths,
    bandwidth_method: BandwidthMethod,
    n_obs_by_side: BySide<usize>,
    n_effective: BySide<usize>,
    n_unique: BySide<usize>,
    n_clusters: Option<usize>,
    n_effective_clusters: Option<BySide<usize>>,
    polynomial_order: PolynomialOrder,
    kernel: Kernel,
    cov_type: CovType,
    cutoff: f64,
    treated_side: TreatedSide,
    confidence_level: f64,
    dep_var_name: String,
}

impl RddEstimator {
    /// 推定する。`bandwidths`が`None`なら、左右で共通の帯域幅を選ぶ（`mserd`）。`input`に処置の列が
    /// あればfuzzy。
    ///
    /// # Errors
    /// - `confidence_level`が`(0, 1)`の範囲外
    /// - 自動選択の途中の当てはめに、観測か異なる値が足りない
    /// - ある側の窓で、観測が当てはめの係数の数+1に満たない、または異なる値が係数の数に足りない
    /// - ある側の窓の`running`の値が互いに近すぎて、当てはめられない
    /// - `Hc2`・`Hc3`で、てこ比が1の観測がある
    /// - `Cluster`で、クラスターのコードが無い、行数が合わない、またはクラスターが2つ未満
    /// - `Cluster`で、ある側の窓のクラスターが当てはめの係数の数以下（自動選択の途中の当てはめは
    ///   2つ未満）
    /// - ある行の残差が両側とも丸め誤差の範囲で0、または標準誤差が丸め誤差の範囲で0
    /// - fuzzyで、第1段階の通常の段差が丸め誤差の範囲で0
    /// - fuzzyの自動選択で、閾値の近くの処置の変化が足りず、線形化できない
    pub fn fit(
        input: &RddInput,
        bandwidths: Option<Bandwidths>,
        polynomial_order: PolynomialOrder,
        kernel: Kernel,
        cov_type: CovType,
        confidence_level: f64,
    ) -> Result<Self, CausalError> {
        fit::fit_rdd(
            input,
            bandwidths,
            polynomial_order,
            kernel,
            cov_type,
            confidence_level,
        )
    }

    /// 通常の推定値と通常の標準誤差。
    pub fn conventional(&self) -> RddRow {
        self.conventional
    }

    /// バイアス補正した推定値とロバストな標準誤差。推論にはこちらを使う。
    pub fn robust(&self) -> RddRow {
        self.robust
    }

    /// fuzzyの第1段階。sharpは`None`。
    pub fn first_stage(&self) -> Option<RddFirstStage> {
        self.first_stage
    }

    /// 使った2つの帯域幅。
    pub fn bandwidths(&self) -> Bandwidths {
        self.bandwidths
    }

    /// 帯域幅の決め方。
    pub fn bandwidth_method(&self) -> BandwidthMethod {
        self.bandwidth_method
    }

    /// 閾値の左右の観測数。
    pub fn n_obs_by_side(&self) -> BySide<usize> {
        self.n_obs_by_side
    }

    /// `h`の窓の中で、カーネルの重みが正の観測数。
    pub fn n_effective(&self) -> BySide<usize> {
        self.n_effective
    }

    /// `running`の異なる値の数。
    pub fn n_unique(&self) -> BySide<usize> {
        self.n_unique
    }

    /// データ全体のクラスター数。`CovType::Cluster`以外は`None`。
    pub fn n_clusters(&self) -> Option<usize> {
        self.n_clusters
    }

    /// `h`の窓の中で、カーネルの重みが正の観測に現れるクラスターの数。`CovType::Cluster`以外は
    /// `None`。
    pub fn n_effective_clusters(&self) -> Option<BySide<usize>> {
        self.n_effective_clusters
    }

    /// 観測数。
    pub fn n_obs(&self) -> usize {
        self.n_obs_by_side.left + self.n_obs_by_side.right
    }

    pub fn polynomial_order(&self) -> PolynomialOrder {
        self.polynomial_order
    }

    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    pub fn cov_type(&self) -> &CovType {
        &self.cov_type
    }

    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    pub fn treated_side(&self) -> TreatedSide {
        self.treated_side
    }

    pub fn confidence_level(&self) -> f64 {
        self.confidence_level
    }

    pub fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }
}
