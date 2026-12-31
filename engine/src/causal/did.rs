//! 差分の差分法（Callaway–Sant'Anna）。処置の開始時点が同じ群`g`と時点`t`ごとに、
//! 基準期との2×2比較で処置効果ATT(g,t)を推定する。処置時点が共通でも群ごとに違っても
//! 同じ入力と出力で扱う。データはパネル（不均衡を含む）か反復クロスセクション。
//!
//! 入力型と検査は`input`、(g,t)ごとの比較と影響関数は`att_gt`、標準誤差は`cov`、
//! `fit`の本体は`fit`。

mod att_gt;
mod cov;
mod fit;
mod input;
mod options;
#[cfg(test)]
mod test_support;

pub use att_gt::{CellInference, GroupTimeEffect};
pub use input::{DidColumnNames, DidInput};
pub use options::{ControlGroup, CovType};

use crate::causal::common::CausalError;

/// DIDの推定結果。時点は、データに現れる時点を順に並べた`periods()`の添字で表す。
#[derive(Debug, Clone)]
pub struct DidEstimator {
    group_time_effects: Vec<GroupTimeEffect>,
    periods: Vec<i64>,
    n_obs: usize,
    n_entities: Option<usize>,
    n_clusters: Option<usize>,
    confidence_level: f64,
    dep_var_name: String,
}

impl DidEstimator {
    /// ATT(g,t)。群（処置の開始時点）の順、群の中では時点の順。基準期の行は`effect`が0で
    /// 推論の値がない。基準期以外で比較ができない(g,t)は`effect`も推論の値もない。
    pub fn group_time_effects(&self) -> &[GroupTimeEffect] {
        &self.group_time_effects
    }

    /// データに現れる時点（順序を表す整数値、昇順）。
    pub fn periods(&self) -> &[i64] {
        &self.periods
    }

    /// 行数。
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// 個体数。反復クロスセクションは`None`。
    pub fn n_entities(&self) -> Option<usize> {
        self.n_entities
    }

    /// クラスター数。`CovType::Cluster`以外は`None`。
    pub fn n_clusters(&self) -> Option<usize> {
        self.n_clusters
    }

    /// 信頼区間の水準。
    pub fn confidence_level(&self) -> f64 {
        self.confidence_level
    }

    /// 被説明変数の列名。
    pub fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }

    /// 推定する。検定統計量の分布は標準正規分布。
    ///
    /// `anticipation`は予期効果の期数で、基準期は処置の開始の`1 + anticipation`期前になる。
    ///
    /// # Errors
    /// - `confidence_level`が`(0, 1)`の範囲外
    /// - `CovType::Cluster`で、クラスターが無い・長さが行数と違う・2未満・個体内で変わる
    /// - 基準期のない処置群の観測がある
    /// - `ControlGroup::NeverTreated`で、処置されない観測が無い
    /// - 処置後の(g,t)が1つも推定できない
    pub fn fit(
        input: &DidInput,
        control_group: ControlGroup,
        anticipation: usize,
        cov_type: &CovType,
        confidence_level: f64,
    ) -> Result<Self, CausalError> {
        fit::fit_did(
            input,
            control_group,
            anticipation,
            cov_type,
            confidence_level,
        )
    }
}
