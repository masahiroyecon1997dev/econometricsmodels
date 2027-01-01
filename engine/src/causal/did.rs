//! 差分の差分法（Callaway–Sant'Anna）。処置の開始時点が同じ群`g`と時点`t`ごとに、
//! 基準期との2×2比較で処置効果ATT(g,t)を推定する。処置時点が共通でも群ごとに違っても
//! 同じ入力と出力で扱う。データはパネル（不均衡を含む）か反復クロスセクション。
//!
//! 共変量がある場合（[`DidInput::with_covariates`]）は、(g,t)ごとの二重頑健推定になる。
//!
//! 入力型と検査は`input`、(g,t)ごとの比較と影響関数は`att_gt`、共変量がある場合の推定は
//! `doubly_robust`、集約は`aggregate`、標準誤差と共分散は`cov`、`fit`の本体は`fit`、
//! 事前トレンド検定は`pre_trend`。

mod aggregate;
mod att_gt;
mod cov;
mod doubly_robust;
mod fit;
mod input;
mod options;
mod pre_trend;
#[cfg(test)]
mod test_support;

pub use aggregate::{CalendarEffect, CohortEffect, EventStudyEffect, OverallEffect};
pub use att_gt::{EffectInference, GroupTimeEffect};
pub use input::{DidColumnNames, DidInput};
pub use options::{ControlGroup, CovType, RelativeTime};
pub use pre_trend::{
    PreTrendCoefficient, PreTrendData, PreTrendExclusion, PreTrendExclusionReason, PreTrendTest,
};

use faer::Mat;

use crate::causal::common::CausalError;
use aggregate::Aggregates;

/// DIDの推定結果。時点は、データに現れる時点を順に並べた`periods()`の添字で表す。
#[derive(Debug, Clone)]
pub struct DidEstimator {
    group_time_effects: Vec<GroupTimeEffect>,
    aggregates: Aggregates,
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

    /// 全体ATT。群ごとの処置後の効果の平均を、群の大きさで重み付けする。
    pub fn overall_att(&self) -> OverallEffect {
        self.aggregates.overall
    }

    /// 相対時点ごとの効果（相対時点の順）。予期の期間も含む。
    pub fn event_study(&self) -> &[EventStudyEffect] {
        &self.aggregates.event_study
    }

    /// 群ごとの処置後の効果の平均（群の順）。処置後の(g,t)が推定できない群は含まない。
    pub fn cohort_effects(&self) -> &[CohortEffect] {
        &self.aggregates.cohort_effects
    }

    /// 時点ごとの効果（時点の順）。処置が始まった群がある時点だけを含む。
    pub fn calendar_effects(&self) -> &[CalendarEffect] {
        &self.aggregates.calendar_effects
    }

    /// 基準期を除くイベントスタディの共分散行列。行と列の並びは[`Self::event_study_cov_times`]。
    /// 推論の値が無い行（標準誤差が丸め誤差の範囲で0）は、行と列が0。
    pub fn event_study_cov(&self) -> &Mat<f64> {
        &self.aggregates.event_study_cov
    }

    /// [`Self::event_study_cov`]の行と列に対応する相対時点（昇順）。
    pub fn event_study_cov_times(&self) -> &[i64] {
        &self.aggregates.event_study_cov_times
    }

    /// イベントスタディの処置前の係数がすべて0かどうかのWald検定。分布は、検定した係数の数を
    /// 自由度とするχ²分布。予期の期間は含めない。予期の期の(g,t)も平均している係数と、
    /// 標準誤差が丸め誤差の範囲で0の係数は除き、[`PreTrendTest::excluded`]に載せる。推定
    /// できない(g,t)は係数の平均に入らないので、相対時点の(g,t)がすべて推定できなければ、
    /// その係数は検定にも`excluded`にも現れない。
    ///
    /// # Errors
    /// - 処置前の(g,t)を含む係数が無い
    /// - 処置前の係数がすべて除かれる
    /// - 係数の共分散行列が特異。抽出の単位（クラスター、個体、反復クロスセクションの行）の
    ///   数が検定する係数の数以下なら必ず特異になる
    pub fn pre_trend_test(&self) -> Result<PreTrendTest, CausalError> {
        self.pre_trend_data()?.test()
    }

    /// [`Self::pre_trend_test`]に要る値。検定は[`PreTrendData::test`]。
    ///
    /// # Errors
    /// イベントスタディの行と共分散が食い違う（`INTERNAL_ERROR`）。
    pub fn pre_trend_data(&self) -> Result<PreTrendData, CausalError> {
        pre_trend::pre_trend_data(self)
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

    /// 信頼区間の水準が`(0, 1)`の範囲内かを調べる。[`Self::fit`]も調べるが、データの検査
    /// （[`DidInput`]の構築）より先に設定の誤りを報告したい呼び出し側が、先に呼ぶ。
    ///
    /// # Errors
    /// 範囲外。
    pub fn check_confidence_level(confidence_level: f64) -> Result<(), CausalError> {
        fit::check_confidence_level(confidence_level)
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
    /// - 共変量があり、ある(g,t)の傾向スコアのロジット（完全分離・共線性・観測数不足等）か
    ///   回帰（観測数が係数の数以下・共線性）が推定できない、または対照がすべて打ち切られる
    pub fn fit(
        input: &DidInput,
        control_group: ControlGroup,
        anticipation: usize,
        relative_time: RelativeTime,
        cov_type: &CovType,
        confidence_level: f64,
    ) -> Result<Self, CausalError> {
        fit::fit_did(
            input,
            control_group,
            anticipation,
            relative_time,
            cov_type,
            confidence_level,
        )
    }
}
