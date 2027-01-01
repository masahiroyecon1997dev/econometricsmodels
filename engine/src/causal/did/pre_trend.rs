//! 事前トレンド検定。イベントスタディの処置前の係数がすべて0かどうかのWald検定（χ²）。
//!
//! 予期の期間は対象に含めない。`RelativeTime::Values`で時点が不等間隔のときは、1つの係数が
//! 処置前の(g,t)と予期の期の(g,t)の両方を平均しうるので、その係数も除く。標準誤差が丸め
//! 誤差の範囲で0の係数は検定できないので除く。除いた係数は結果に載せる（パッケージは警告を
//! 出さないので、結果から分かるようにする）。

use faer::Mat;

use super::DidEstimator;
use crate::causal::common::CausalError;
use crate::shared::error::{CommonError, MatrixKind};
use crate::shared::wald::wald_chi2_test;

/// 事前トレンド検定の結果。
#[derive(Debug, Clone, PartialEq)]
pub struct PreTrendTest {
    /// Wald統計量。
    pub statistic: f64,
    pub p_value: f64,
    /// χ²分布の自由度（検定した係数の数）。
    pub df: usize,
    /// 検定した係数の相対時点（昇順）。
    pub relative_times: Vec<i64>,
    /// 処置前の(g,t)を含むのに検定から除いた係数（相対時点の昇順）。
    pub excluded: Vec<PreTrendExclusion>,
}

/// 事前トレンド検定から除いた係数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreTrendExclusion {
    pub relative_time: i64,
    pub reason: PreTrendExclusionReason,
}

/// 係数を事前トレンド検定から除いた理由。両方に当たる係数は`MixedWithAnticipation`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTrendExclusionReason {
    /// 予期の期の(g,t)も平均している。
    MixedWithAnticipation,
    /// 標準誤差が丸め誤差の範囲で0。
    ZeroStdError,
}

/// 事前トレンド検定に要る、イベントスタディの1つの係数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreTrendCoefficient {
    pub relative_time: i64,
    pub effect: f64,
    /// 推論の値がある（標準誤差が丸め誤差の範囲で0でない）。
    pub has_inference: bool,
    /// 予期の期間より前の(g,t)を平均している。
    pub averages_pre_treatment: bool,
    /// 予期の期間の(g,t)を平均している。
    pub averages_anticipation: bool,
}

/// 事前トレンド検定に要る値。結果を保持する側（バインディング）は、推定量全体でなくこれを持つ。
#[derive(Debug, Clone)]
pub struct PreTrendData {
    coefficients: Vec<PreTrendCoefficient>,
    cov: Mat<f64>,
    n_units: usize,
}

impl PreTrendData {
    /// `coefficients`はイベントスタディの共分散の行と同じ並び（基準期を除く相対時点の順）、
    /// `cov`はその共分散行列、`n_units`は抽出の単位（クラスター、個体、反復クロスセクションの行）の数。
    ///
    /// # Errors
    /// `cov`の大きさが係数の数と合わない（`INTERNAL_ERROR`）。
    pub fn from_parts(
        coefficients: Vec<PreTrendCoefficient>,
        cov: Mat<f64>,
        n_units: usize,
    ) -> Result<Self, CausalError> {
        if cov.nrows() != coefficients.len() || cov.ncols() != coefficients.len() {
            return Err(CommonError::internal(
                "the event study covariance does not match the coefficients",
            )
            .into());
        }
        Ok(Self {
            coefficients,
            cov,
            n_units,
        })
    }

    /// イベントスタディの共分散の行と同じ並びの係数。
    pub fn coefficients(&self) -> &[PreTrendCoefficient] {
        &self.coefficients
    }

    /// イベントスタディの共分散行列。
    pub fn cov(&self) -> &Mat<f64> {
        &self.cov
    }

    /// 抽出の単位の数。
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// 検定する。詳細は[`DidEstimator::pre_trend_test`]。
    ///
    /// # Errors
    /// [`DidEstimator::pre_trend_test`]と同じ。
    pub fn test(&self) -> Result<PreTrendTest, CausalError> {
        // 検定する係数の添字。
        let mut tested = Vec::new();
        let mut excluded = Vec::new();
        for (index, coefficient) in self.coefficients.iter().enumerate() {
            if !coefficient.averages_pre_treatment {
                continue;
            }
            let reason = if coefficient.averages_anticipation {
                Some(PreTrendExclusionReason::MixedWithAnticipation)
            } else if !coefficient.has_inference {
                Some(PreTrendExclusionReason::ZeroStdError)
            } else {
                None
            };
            match reason {
                Some(reason) => excluded.push(PreTrendExclusion {
                    relative_time: coefficient.relative_time,
                    reason,
                }),
                None => tested.push(index),
            }
        }

        if tested.is_empty() {
            return Err(no_coefficient(&excluded));
        }
        // 影響関数の和は0なので、共分散のランクは抽出の単位の数より小さい。丸め誤差で固有値の
        // 判定を通りうるので、数で分かる特異性は先に弾く。
        let df = tested.len();
        let singular = || CausalError::PreTrendCovarianceSingular {
            n_coefficients: df,
            n_units: self.n_units,
        };
        if self.n_units <= df {
            return Err(singular());
        }

        let params = Mat::from_fn(df, 1, |i, _| self.coefficients[tested[i]].effect);
        let cov = Mat::from_fn(df, df, |i, j| *self.cov.get(tested[i], tested[j]));
        // 単位の数が足りていても特異になる（処置がクラスター単位なら、ランクはさらに下がる）。
        let (statistic, p_value) = wald_chi2_test(&params, &cov, 0, df).map_err(|e| match e {
            CommonError::NearSingularMatrix {
                matrix: MatrixKind::CoefficientCovariance,
            } => singular(),
            other => other.into(),
        })?;

        Ok(PreTrendTest {
            statistic,
            p_value,
            df,
            relative_times: tested
                .iter()
                .map(|&i| self.coefficients[i].relative_time)
                .collect(),
            excluded,
        })
    }
}

/// [`DidEstimator::pre_trend_data`]の本体。
pub(super) fn pre_trend_data(estimator: &DidEstimator) -> Result<PreTrendData, CausalError> {
    let aggregates = &estimator.aggregates;
    let coefficients = aggregates
        .event_study_cov_times
        .iter()
        .zip(&aggregates.event_study_periods)
        .map(|(&relative_time, periods)| {
            let row = aggregates
                .event_study
                .iter()
                .find(|row| row.relative_time == relative_time)
                .ok_or_else(|| {
                    CommonError::internal("an event study coefficient has no row".to_string())
                })?;
            Ok(PreTrendCoefficient {
                relative_time,
                effect: row.effect,
                has_inference: row.inference.is_some(),
                averages_pre_treatment: periods.pre_treatment,
                averages_anticipation: periods.anticipation,
            })
        })
        .collect::<Result<Vec<_>, CausalError>>()?;
    let n_units = estimator
        .n_clusters
        .or(estimator.n_entities)
        .unwrap_or(estimator.n_obs);
    PreTrendData::from_parts(coefficients, aggregates.event_study_cov.clone(), n_units)
}

/// 検定する係数が残らないときのエラー。
fn no_coefficient(excluded: &[PreTrendExclusion]) -> CausalError {
    if excluded.is_empty() {
        return CausalError::PreTrendPeriodsEmpty;
    }
    let with = |reason| {
        excluded
            .iter()
            .filter(|e| e.reason == reason)
            .map(|e| e.relative_time)
            .collect()
    };
    CausalError::PreTrendCoefficientsAllExcluded {
        mixed: with(PreTrendExclusionReason::MixedWithAnticipation),
        zero_std_error: with(PreTrendExclusionReason::ZeroStdError),
    }
}
