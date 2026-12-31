//! `DidEstimator::fit`の本体。

use super::DidEstimator;
use super::att_gt::{CellInference, Comparison, GroupTimeEffect};
use super::cov::std_error;
use super::input::DidInput;
use super::options::{ControlGroup, CovType};
use crate::causal::common::CausalError;
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::{compute_inference_stat, critical_value};
use crate::shared::normal::StandardNormal;
use crate::shared::parallelism::ensure_serial;
use crate::shared::validation::validate_cluster_groups;

/// [`DidEstimator::fit`]の本体。
pub(super) fn fit_did(
    input: &DidInput,
    control_group: ControlGroup,
    anticipation: usize,
    cov_type: &CovType,
    confidence_level: f64,
) -> Result<DidEstimator, CausalError> {
    ensure_serial();
    if !(confidence_level > 0.0 && confidence_level < 1.0) {
        return Err(CommonError::InvalidConfidenceLevel { confidence_level }.into());
    }
    let (clusters, n_clusters) = match cov_type {
        CovType::Robust => (None, None),
        CovType::Cluster { groups, column } => {
            let groups = groups.as_ref().ok_or(CommonError::MissingClusterColumn {
                setting: ClusterSetting::CovType,
            })?;
            let g = validate_clusters(input, groups, column)?;
            (Some(groups.select_rows(&input.first_rows)), Some(g))
        }
    };
    check_base_periods(input, anticipation)?;
    if control_group == ControlGroup::NeverTreated && input.cohorts.iter().all(Option::is_some) {
        return Err(CausalError::NeverTreatedGroupEmpty {
            column: input.names.treated.clone(),
        });
    }

    let mut cohorts: Vec<usize> = input.cohorts.iter().flatten().copied().collect();
    cohorts.sort_unstable();
    cohorts.dedup();
    let comparisons: Vec<Comparison> = cohorts
        .iter()
        .flat_map(|&g| {
            (0..input.n_periods())
                .map(move |t| Comparison::new(input, g, t, control_group, anticipation))
        })
        .collect();
    if !comparisons
        .iter()
        .any(|c| c.time >= c.cohort && c.effect().is_some())
    {
        return Err(CausalError::PostTreatmentEffectsNotEstimable {
            column: input.names.treatment_time.clone(),
        });
    }

    let crit = critical_value(&StandardNormal, confidence_level);
    let mut psi = vec![0.0; input.n_units()];
    let group_time_effects = comparisons
        .iter()
        .map(|comparison| {
            let (effect, inference) = if comparison.is_reference() {
                (Some(0.0), None)
            } else if let Some(effect) = comparison.effect() {
                comparison.influence(input, &mut psi);
                let se = std_error(&psi, clusters.as_ref());
                // 群と対照が1個体ずつ等では標準誤差が0になり、検定できない。
                let inference =
                    (!comparison.is_zero_up_to_rounding(input, se)).then(|| CellInference {
                        std_error: se,
                        stat: compute_inference_stat(&StandardNormal, effect, se, crit),
                    });
                (Some(effect), inference)
            } else {
                (None, None)
            };
            GroupTimeEffect {
                cohort: comparison.cohort,
                time: comparison.time,
                n_treated: comparison.n_treated,
                n_control: comparison.n_control,
                effect,
                inference,
            }
        })
        .collect();

    Ok(DidEstimator {
        group_time_effects,
        periods: input.periods.clone(),
        n_obs: input.entity.nobs(),
        n_entities: input.n_units(),
        n_clusters,
        confidence_level,
        dep_var_name: input.names.y.clone(),
    })
}

/// クラスターが2つ以上あり、個体内で一定であることを検査して、クラスター数を返す。
fn validate_clusters(
    input: &DidInput,
    groups: &GroupCodes,
    column: &str,
) -> Result<usize, CausalError> {
    let n_clusters = validate_cluster_groups(groups, input.entity.nobs(), ClusterSetting::CovType)?;
    let units = input.entity.codes();
    let codes = groups.codes();
    if let Some(row) =
        (0..codes.len()).find(|&row| codes[row] != codes[input.first_rows[units[row]]])
    {
        return Err(CausalError::ColumnVariesWithinEntity {
            column: column.to_string(),
            argument: "cluster",
            row,
        });
    }
    Ok(n_clusters)
}

/// どの処置群の個体にも、処置の開始より`1 + anticipation`期前の時点があることを検査する。
fn check_base_periods(input: &DidInput, anticipation: usize) -> Result<(), CausalError> {
    let without_base: Vec<usize> = (0..input.n_units())
        .filter(|&unit| input.cohorts[unit].is_some_and(|g| g <= anticipation))
        .map(|unit| input.first_rows[unit])
        .collect();
    match without_base.iter().min() {
        None => Ok(()),
        Some(&row) => Err(CausalError::TreatedEntitiesWithoutBasePeriod {
            column: input.names.treatment_time.clone(),
            count: without_base.len(),
            row,
            anticipation,
        }),
    }
}

#[cfg(test)]
mod tests;
