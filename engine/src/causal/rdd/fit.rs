//! RDDの推定の本体。

use crate::causal::common::CausalError;
use crate::shared::covariance::unit_leverage_rows;
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::inference::{compute_inference_stat, critical_value};
use crate::shared::normal::StandardNormal;
use crate::shared::parallelism::ensure_serial;
use crate::shared::validation::validate_cluster_groups;

use super::bandwidth::select_mserd;
use super::input::{RddInput, SideData};
use super::local_fit::{Linearization, Outcome, SideDesign, SideFit, SideRow, check_side_clusters};
use super::options::{
    BandwidthMethod, Bandwidths, BySide, CovType, Kernel, PolynomialOrder, Side, TreatedSide,
};
use super::variance::{is_rounding_noise, is_zero_treatment_effect, side_variance};
use super::{RddEstimator, RddFirstStage, RddFirstStageRow, RddRow};

/// 片側の当てはめ一式。
struct SideResult {
    design: SideDesign,
    y: SideFit,
    /// fuzzyの処置の当てはめと、線形化に使う`y`と処置の偏差。
    treatment: Option<TreatmentResult>,
}

struct TreatmentResult {
    fit: SideFit,
    y: Outcome,
    treated: Outcome,
}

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

    let fit = |data: &SideData, side| -> Result<SideResult, CausalError> {
        let design = SideDesign::new(data, side, input.cutoff, bandwidths, order, kernel)?;
        let y_outcome = design.outcome(&data.y);
        let y = design.fit(&y_outcome, &cov_type);
        check_side_clusters(&y, side, bandwidths)?;
        let treatment = data.treated.as_deref().map(|treated| {
            let treated = design.outcome(treated);
            TreatmentResult {
                fit: design.fit(&treated, &cov_type),
                y: y_outcome,
                treated,
            }
        });
        Ok(SideResult {
            design,
            y,
            treatment,
        })
    };
    let left = fit(&input.sides.left, Side::Left)?;
    let right = fit(&input.sides.right, Side::Right)?;
    if matches!(cov_type, CovType::Hc2 | CovType::Hc3) {
        check_leverage(input.n_obs(), &left, &right)?;
    }

    let crit = critical_value(&StandardNormal, confidence_level);
    let row = |estimate: f64, l: &SideRow, r: &SideRow| -> Result<RddRow, CausalError> {
        let std_error = row_std_error(l, r, &cov_type)?.ok_or(CommonError::PerfectFit)?;
        Ok(RddRow {
            estimate,
            std_error,
            inference: compute_inference_stat(&StandardNormal, estimate, std_error, crit),
        })
    };
    // 段差の符号を、処置される側でない側から処置される側への変化にする。
    let sign = match input.treated_side {
        TreatedSide::Above => 1.0,
        TreatedSide::Below => -1.0,
    };
    let (conventional, robust, first_stage) = match (&left.treatment, &right.treatment) {
        (Some(l), Some(r)) => {
            let first_stage_row =
                |select: fn(&SideFit) -> &SideRow| -> Result<RddFirstStageRow, CausalError> {
                    let estimate = sign * jump(&l.fit, &r.fit, select);
                    // 両側で処置が窓の中の位置で完全に決まると標準誤差は0で、検定できない。
                    let std_error = row_std_error(select(&l.fit), select(&r.fit), &cov_type)?;
                    Ok(RddFirstStageRow {
                        estimate,
                        std_error: std_error.unwrap_or(0.0),
                        inference: std_error
                            .map(|se| compute_inference_stat(&StandardNormal, estimate, se, crit)),
                    })
                };
            let first_stage = RddFirstStage {
                conventional: first_stage_row(|side| &side.conventional)?,
                robust: first_stage_row(|side| &side.robust)?,
            };

            // 比は左右の向き（`sign`）に依らない。
            let denominator = jump(&l.fit, &r.fit, |side| &side.conventional);
            if is_zero_treatment_effect(denominator) {
                return Err(CausalError::FirstStageJumpZero {
                    column: input.treatment_column.clone().unwrap_or_default(),
                });
            }
            let ratio = jump(&left.y, &right.y, |side| &side.conventional) / denominator;
            // バイアス補正は比を線形化して行う（補正した段差どうしの比ではない）。
            let y_bias = jump(&left.y, &right.y, |side| &side.conventional)
                - jump(&left.y, &right.y, |side| &side.robust);
            let treated_bias = denominator - jump(&l.fit, &r.fit, |side| &side.robust);
            let corrected = ratio - (y_bias - ratio * treated_bias) / denominator;

            let linearization = Linearization { ratio, denominator };
            let linearized = |side: &SideResult, t: &TreatmentResult| {
                side.design
                    .fit_linearized(linearization, &t.y, &t.treated, &cov_type)
            };
            let (z_left, z_right) = (linearized(&left, l), linearized(&right, r));
            (
                row(ratio, &z_left.conventional, &z_right.conventional)?,
                row(corrected, &z_left.robust, &z_right.robust)?,
                Some(first_stage),
            )
        }
        _ => {
            let conventional = sign * jump(&left.y, &right.y, |side| &side.conventional);
            let robust = sign * jump(&left.y, &right.y, |side| &side.robust);
            (
                row(conventional, &left.y.conventional, &right.y.conventional)?,
                row(robust, &left.y.robust, &right.y.robust)?,
                None,
            )
        }
    };

    let sides = &input.sides;
    Ok(RddEstimator {
        conventional,
        robust,
        first_stage,
        bandwidths,
        bandwidth_method,
        n_obs_by_side: BySide {
            left: sides.left.rows.len(),
            right: sides.right.rows.len(),
        },
        n_effective: BySide {
            left: left.design.n_effective,
            right: right.design.n_effective,
        },
        n_unique: BySide {
            left: sides.left.n_unique(),
            right: sides.right.n_unique(),
        },
        n_clusters,
        n_effective_clusters: effective_clusters(&left.y)
            .zip(effective_clusters(&right.y))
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

/// 閾値の上の値から下の値を引いた段差。水準の差と切片の差を別々に取る（水準の大きい値で桁落ち
/// しない）。
fn jump(left: &SideFit, right: &SideFit, select: fn(&SideFit) -> &SideRow) -> f64 {
    (right.level - left.level) + (select(right).intercept - select(left).intercept)
}

/// 左右の分散を足した標準誤差。残差が両側とも丸め誤差の範囲で0か、標準誤差が丸め誤差の範囲で0なら、
/// 定義できないので`None`。
fn row_std_error(
    left: &SideRow,
    right: &SideRow,
    cov_type: &CovType,
) -> Result<Option<f64>, CausalError> {
    if left.perfect_fit && right.perfect_fit {
        return Ok(None);
    }
    let std_error = (side_variance(left, cov_type)? + side_variance(right, cov_type)?).sqrt();
    Ok((!is_rounding_noise(std_error, &[left, right])).then_some(std_error))
}

/// `h`の窓の中のクラスターの数（`Cluster`以外は`None`）。
fn effective_clusters(side: &SideFit) -> Option<usize> {
    side.conventional
        .clusters
        .as_ref()
        .map(|c| c.groups.n_groups())
}

/// てこ比が1の観測があれば、両側を合わせた数と最初の行（入力の行番号）で報告する。
/// ロバスト行と通常の行の当てはめの両方を調べる。
fn check_leverage(n_obs: usize, left: &SideResult, right: &SideResult) -> Result<(), CausalError> {
    let mut leverage = vec![0.0_f64; n_obs];
    for side in [left, right] {
        for row in [&side.y.conventional, &side.y.robust] {
            for (&i, &h) in side.design.rows.iter().zip(&row.leverage) {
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
