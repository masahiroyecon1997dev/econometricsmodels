//! RDDの推定の本体。

use crate::causal::common::CausalError;
use crate::shared::covariance::unit_leverage_rows;
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::inference::{compute_inference_stat, critical_value};
use crate::shared::normal::StandardNormal;
use crate::shared::parallelism::ensure_serial;
use crate::shared::validation::validate_cluster_groups;

use super::bandwidth::select_mserd;
use super::input::RddInput;
use super::local_fit::{SideFit, SideRow, fit_side};
use super::options::{
    BandwidthMethod, Bandwidths, BySide, CovType, Kernel, PolynomialOrder, Side, TreatedSide,
};
use super::variance::{is_rounding_noise, side_variance};
use super::{RddEstimator, RddRow};

/// [`RddEstimator::fit`]の本体。
pub(super) fn fit_rdd(
    input: &RddInput,
    bandwidths: Option<Bandwidths>,
    order: PolynomialOrder,
    kernel: Kernel,
    cov_type: CovType,
    confidence_level: f64,
) -> Result<RddEstimator, CausalError> {
    ensure_serial();
    if !(confidence_level > 0.0 && confidence_level < 1.0) {
        return Err(CommonError::InvalidConfidenceLevel { confidence_level }.into());
    }
    let n_clusters = match &cov_type {
        CovType::Cluster { groups } => {
            let groups = groups.as_ref().ok_or(CommonError::MissingClusterColumn {
                setting: ClusterSetting::CovType,
            })?;
            Some(validate_cluster_groups(
                groups,
                input.n_obs(),
                ClusterSetting::CovType,
            )?)
        }
        _ => None,
    };

    let (bandwidths, bandwidth_method) = match bandwidths {
        Some(bandwidths) => (bandwidths, BandwidthMethod::Manual),
        None => (
            select_mserd(input, order, kernel, &cov_type)?,
            BandwidthMethod::Mserd,
        ),
    };

    let fit = |data, side| {
        fit_side(
            data,
            side,
            input.cutoff,
            bandwidths,
            order,
            kernel,
            &cov_type,
        )
    };
    let left = fit(&input.sides.left, Side::Left)?;
    let right = fit(&input.sides.right, Side::Right)?;
    if matches!(cov_type, CovType::Hc2 | CovType::Hc3) {
        check_leverage(input.n_obs(), &left, &right)?;
    }

    let crit = critical_value(&StandardNormal, confidence_level);
    let row = |select: fn(&SideFit) -> &SideRow| -> Result<RddRow, CausalError> {
        let (l, r) = (select(&left), select(&right));
        if l.perfect_fit && r.perfect_fit {
            return Err(CommonError::PerfectFit.into());
        }
        // 水準の差と切片の差を別々に取る（水準の大きい`y`で桁落ちしない）。
        let above_minus_below = (right.level - left.level) + (r.intercept - l.intercept);
        let estimate = match input.treated_side {
            TreatedSide::Above => above_minus_below,
            TreatedSide::Below => -above_minus_below,
        };
        let std_error = (side_variance(l, &cov_type)? + side_variance(r, &cov_type)?).sqrt();
        if is_rounding_noise(std_error, &[l, r]) {
            return Err(CommonError::PerfectFit.into());
        }
        Ok(RddRow {
            estimate,
            std_error,
            inference: compute_inference_stat(&StandardNormal, estimate, std_error, crit),
        })
    };
    let conventional = row(|side| &side.conventional)?;
    let robust = row(|side| &side.robust)?;

    let sides = &input.sides;
    Ok(RddEstimator {
        conventional,
        robust,
        bandwidths,
        bandwidth_method,
        n_obs_by_side: BySide {
            left: sides.left.rows.len(),
            right: sides.right.rows.len(),
        },
        n_effective: BySide {
            left: left.n_effective,
            right: right.n_effective,
        },
        n_unique: BySide {
            left: sides.left.n_unique(),
            right: sides.right.n_unique(),
        },
        n_clusters,
        n_effective_clusters: left
            .n_effective_clusters
            .zip(right.n_effective_clusters)
            .map(|(left, right)| BySide { left, right }),
        polynomial_order: order,
        kernel,
        cov_type,
        cutoff: input.cutoff,
        treated_side: input.treated_side,
        confidence_level,
        dep_var_name: input.names.y.clone(),
    })
}

/// てこ比が1の観測があれば、両側を合わせた数と最初の行（入力の行番号）で報告する。
/// ロバスト行と通常の行の当てはめの両方を調べる。
fn check_leverage(n_obs: usize, left: &SideFit, right: &SideFit) -> Result<(), CausalError> {
    let mut leverage = vec![0.0_f64; n_obs];
    for side in [left, right] {
        for row in [&side.conventional, &side.robust] {
            for (&i, &h) in side.rows.iter().zip(&row.leverage) {
                leverage[i] = leverage[i].max(h);
            }
        }
    }
    match unit_leverage_rows(&leverage) {
        None => Ok(()),
        Some((n_affected, first_row)) => Err(CommonError::UnitLeverage {
            n_affected,
            first_row,
        }
        .into()),
    }
}

#[cfg(test)]
mod tests;
