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

/// [`DidEstimator::pre_trend_test`]の本体。
pub(super) fn pre_trend_test(estimator: &DidEstimator) -> Result<PreTrendTest, CausalError> {
    let aggregates = &estimator.aggregates;
    // 検定する係数の`(共分散の行の添字, 相対時点, 効果)`。
    let mut tested = Vec::new();
    let mut excluded = Vec::new();
    for (index, (&relative_time, periods)) in aggregates
        .event_study_cov_times
        .iter()
        .zip(&aggregates.event_study_periods)
        .enumerate()
    {
        if !periods.pre_treatment {
            continue;
        }
        let row = aggregates
            .event_study
            .iter()
            .find(|row| row.relative_time == relative_time)
            .ok_or_else(|| {
                CommonError::internal("an event study coefficient has no row".to_string())
            })?;
        let reason = if periods.anticipation {
            Some(PreTrendExclusionReason::MixedWithAnticipation)
        } else if row.inference.is_none() {
            Some(PreTrendExclusionReason::ZeroStdError)
        } else {
            None
        };
        match reason {
            Some(reason) => excluded.push(PreTrendExclusion {
                relative_time,
                reason,
            }),
            None => tested.push((index, relative_time, row.effect)),
        }
    }

    if tested.is_empty() {
        return Err(no_coefficient(&excluded));
    }
    // 影響関数の和は0なので、共分散のランクは抽出の単位の数より小さい。丸め誤差で固有値の
    // 判定を通りうるので、数で分かる特異性は先に弾く。
    let n_units = estimator
        .n_clusters
        .or(estimator.n_entities)
        .unwrap_or(estimator.n_obs);
    let df = tested.len();
    let singular = || CausalError::PreTrendCovarianceSingular {
        n_coefficients: df,
        n_units,
    };
    if n_units <= df {
        return Err(singular());
    }

    let params = Mat::from_fn(df, 1, |i, _| tested[i].2);
    let cov = Mat::from_fn(df, df, |i, j| {
        *aggregates.event_study_cov.get(tested[i].0, tested[j].0)
    });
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
        relative_times: tested.iter().map(|&(_, e, _)| e).collect(),
        excluded,
    })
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
