//! `DidEstimator::fit`の本体。

use super::DidEstimator;
use super::aggregate::aggregate;
use super::att_gt::{Comparison, GroupTimeEffect};
use super::cov::{inference, std_error};
use super::input::{DidInput, Sample};
use super::options::{ControlGroup, CovType, RelativeTime};
use crate::causal::common::CausalError;
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::critical_value;
use crate::shared::normal::StandardNormal;
use crate::shared::parallelism::ensure_serial;
use crate::shared::validation::validate_cluster_groups;

/// [`DidEstimator::check_confidence_level`]の本体。
pub(super) fn check_confidence_level(confidence_level: f64) -> Result<(), CausalError> {
    if !(confidence_level > 0.0 && confidence_level < 1.0) {
        return Err(CommonError::InvalidConfidenceLevel { confidence_level }.into());
    }
    Ok(())
}

/// [`DidEstimator::fit`]の本体。
pub(super) fn fit_did(
    input: &DidInput,
    control_group: ControlGroup,
    anticipation: usize,
    relative_time: RelativeTime,
    cov_type: &CovType,
    confidence_level: f64,
) -> Result<DidEstimator, CausalError> {
    ensure_serial();
    check_confidence_level(confidence_level)?;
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
    let mut comparisons: Vec<Comparison> = cohorts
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

    if input.covariates.is_some() {
        for comparison in comparisons
            .iter_mut()
            .filter(|c| !c.is_reference() && c.effect().is_some())
        {
            comparison.adjust(input)?;
        }
    }

    let relative_times: Vec<i64> = comparisons
        .iter()
        .map(|c| time_since(input, relative_time, c.cohort, c.time))
        .collect();
    let crit = critical_value(&StandardNormal, confidence_level);
    let mut psi = vec![0.0; input.n_units()];
    let group_time_effects = comparisons
        .iter()
        .zip(&relative_times)
        .map(|(comparison, &relative_time)| {
            let (effect, inference) = if comparison.is_reference() {
                (Some(0.0), None)
            } else if let Some(effect) = comparison.effect() {
                psi.fill(0.0);
                comparison.add_influence(input, 1.0, &mut psi);
                let se = std_error(&psi, clusters.as_ref());
                (
                    Some(effect),
                    inference(effect, se, comparison.scale(), crit),
                )
            } else {
                (None, None)
            };
            GroupTimeEffect {
                cohort: comparison.cohort,
                time: comparison.time,
                relative_time,
                n_treated: comparison.n_treated(),
                n_control: comparison.n_control(),
                n_trimmed: comparison.n_trimmed(),
                effect,
                inference,
            }
        })
        .collect();
    let aggregates = aggregate(
        input,
        &comparisons,
        &relative_times,
        clusters.as_ref(),
        crit,
    );

    Ok(DidEstimator {
        group_time_effects,
        aggregates,
        periods: input.periods.clone(),
        n_obs: input.n_obs(),
        n_entities: matches!(input.sample, Sample::Panel { .. }).then_some(input.n_units()),
        n_clusters,
        confidence_level,
        dep_var_name: input.names.y.clone(),
    })
}

/// 時点`time`の、群`cohort`の処置の開始からの経過。
fn time_since(input: &DidInput, relative_time: RelativeTime, cohort: usize, time: usize) -> i64 {
    match relative_time {
        RelativeTime::Periods => time as i64 - cohort as i64,
        RelativeTime::Values => input.periods[time].saturating_sub(input.periods[cohort]),
    }
}

/// クラスターが2つ以上あり、個体内で一定であることを検査して、クラスター数を返す。
fn validate_clusters(
    input: &DidInput,
    groups: &GroupCodes,
    column: &str,
) -> Result<usize, CausalError> {
    let n_clusters = validate_cluster_groups(groups, input.n_obs(), ClusterSetting::CovType)?;
    let codes = groups.codes();
    let first_row = |row: usize| input.first_rows[input.unit_of(row)];
    if let Some(row) = (0..codes.len()).find(|&row| codes[row] != codes[first_row(row)]) {
        return Err(CausalError::ColumnVariesWithinEntity {
            column: column.to_string(),
            argument: "cluster",
            row,
        });
    }
    Ok(n_clusters)
}

/// どの処置群の観測にも、処置の開始より`1 + anticipation`期前の時点があることを検査する。
fn check_base_periods(input: &DidInput, anticipation: usize) -> Result<(), CausalError> {
    let mut without_base = (0..input.n_obs())
        .filter(|&row| input.cohorts[input.unit_of(row)].is_some_and(|g| g <= anticipation));
    match without_base.next() {
        None => Ok(()),
        Some(row) => Err(CausalError::TreatedObservationsWithoutBasePeriod {
            column: input.names.treatment_time.clone(),
            count: 1 + without_base.count(),
            row,
            anticipation,
        }),
    }
}

#[cfg(test)]
mod tests;
