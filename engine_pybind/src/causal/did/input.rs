//! DIDの引数の組み合わせの検査と、`data`の列の取り込み。

use engine::causal::did::{
    ControlGroup, CovType, DidColumnNames, DidEstimator, DidInput, RelativeTime,
};
use engine::shared::error::ClusterSetting;
use engine::shared::error_catalog::{ErrorCode, ParamValue};
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::{DIDOptions, DidColumns};
use crate::causal::common::causal_error_to_pyerr;
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    extract_entity_groups, extract_event_times, extract_f64_column, extract_f64_columns,
    extract_optional_cluster_groups,
};
use crate::shared::errors::user_error;
use crate::shared::option_values::parse_choice;
use crate::shared::validation::{
    RoleValue, reject_unused_option, require_cluster, validate_no_duplicate_roles,
    validate_no_duplicate_within_role,
};

/// パースした設定。結果に正規の名前で載せる。
#[derive(Debug, Clone, Copy)]
pub(super) struct Settings {
    pub(super) control_group: ControlGroup,
    pub(super) anticipation: usize,
    pub(super) relative_time: RelativeTime,
    pub(super) cov_type_name: &'static str,
}

const CONTROL_GROUPS: [(&str, ControlGroup); 2] = [
    ("never_treated", ControlGroup::NeverTreated),
    ("not_yet_treated", ControlGroup::NotYetTreated),
];

const RELATIVE_TIMES: [(&str, RelativeTime); 2] = [
    ("periods", RelativeTime::Periods),
    ("values", RelativeTime::Values),
];

/// `control_group`の正規の名前。
pub(super) fn control_group_name(value: ControlGroup) -> &'static str {
    match value {
        ControlGroup::NeverTreated => CONTROL_GROUPS[0].0,
        ControlGroup::NotYetTreated => CONTROL_GROUPS[1].0,
    }
}

/// `relative_time`の正規の名前。
pub(super) fn relative_time_name(value: RelativeTime) -> &'static str {
    match value {
        RelativeTime::Periods => RELATIVE_TIMES[0].0,
        RelativeTime::Values => RELATIVE_TIMES[1].0,
    }
}

/// データを見ない検査。順序は、値のパース → 引数とオプションの組み合わせ → 列の役割の重複。
fn check_arguments(columns: &DidColumns, options: &DIDOptions) -> PyResult<Settings> {
    let cov_type_name = parse_choice(
        "cov_type",
        &options.cov_type,
        &[("robust", "robust"), ("cluster", "cluster")],
    )?;
    let control_group = parse_choice("control_group", &options.control_group, &CONTROL_GROUPS)?;
    let relative_time = parse_choice("relative_time", &options.relative_time, &RELATIVE_TIMES)?;
    let anticipation = usize::try_from(options.anticipation).map_err(|_| {
        user_error(
            ErrorCode::AnticipationNegative,
            vec![("value", ParamValue::from(options.anticipation))],
        )
    })?;
    // 使われないオプション → 必須の指定の欠落、の順。`entity=None`と
    // `repeated_cross_section=True`は、両方そろって指定する。
    reject_unused_option(
        "repeated_cross_section",
        options.repeated_cross_section,
        columns.entity.is_none(),
        "entity=None",
    )?;
    let clustered = cov_type_name == "cluster";
    reject_unused_option(
        "cluster",
        options.cluster.is_some(),
        clustered,
        "cov_type=\"cluster\"",
    )?;
    if columns.entity.is_none() && !options.repeated_cross_section {
        return Err(user_error(ErrorCode::RepeatedCrossSectionRequired, vec![]));
    }
    if clustered {
        require_cluster(options.cluster.as_deref(), ClusterSetting::CovType)?;
    }

    let mut roles = vec![
        ("y", RoleValue::Single(&columns.y)),
        ("treated", RoleValue::Single(&columns.treated)),
        ("treatment_time", RoleValue::Single(&columns.treatment_time)),
        ("time", RoleValue::Single(&columns.time)),
    ];
    if let Some(entity) = &columns.entity {
        roles.push(("entity", RoleValue::Single(entity)));
    }
    roles.push(("covariates", RoleValue::Multi(&options.covariates)));
    validate_no_duplicate_roles(&roles)?;
    // 切片は`engine`が加えるが、結果に共変量の係数名は出ないので、`"const"`という列も普通の
    // 列として受け付ける（定数の列なら、行列が特異というエラーになる）。
    validate_no_duplicate_within_role("covariates", &options.covariates)?;

    Ok(Settings {
        control_group,
        anticipation,
        relative_time,
        cov_type_name,
    })
}

/// 取り込んだ入力。
pub(super) struct BuiltInput {
    pub(super) input: DidInput,
    pub(super) cov_type: CovType,
    /// 時点ごと（時間順）の、その時点を持つ最初の行。
    pub(super) label_rows: Vec<usize>,
    /// `label_rows`の行の、`engine`に渡した時点の値（昇順）。
    pub(super) periods: Vec<i64>,
    pub(super) settings: Settings,
}

/// 引数を検査して、`data`の列から`engine`の入力を作る。
///
/// # Errors
/// - 引数・オプションの組み合わせが不正: `ValidationError`
/// - 列が無い・dtypeや値が使えない: `ValidationError`
pub(super) fn build_did_input(
    df: &DataFrame,
    columns: &DidColumns,
    options: &DIDOptions,
) -> PyResult<BuiltInput> {
    let settings = check_arguments(columns, options)?;
    let y = extract_f64_column(df, &columns.y, ColumnSource::new("y", "data"))?;
    let treated = extract_f64_column(df, &columns.treated, ColumnSource::new("treated", "data"))?;
    let times = extract_event_times(
        df,
        &columns.time,
        &columns.treatment_time,
        &treated,
        settings.relative_time == RelativeTime::Values,
    )?;
    let entities = columns
        .entity
        .as_deref()
        .map(|entity| extract_entity_groups(df, entity, ColumnSource::new("entity", "data")))
        .transpose()?;
    let covariates = extract_f64_columns(
        df,
        &options.covariates,
        ColumnSource::new("covariates", "data"),
    )?;
    let cov_type = if settings.cov_type_name == "cluster" {
        CovType::Cluster {
            groups: extract_optional_cluster_groups(
                df,
                options.cluster.as_deref(),
                ColumnSource::new("cluster", "data"),
            )?,
            column: options.cluster.clone().unwrap_or_default(),
        }
    } else {
        CovType::Robust
    };
    // 設定の誤りは、`DidInput`が行うデータの検査より先に報告する。
    DidEstimator::check_confidence_level(options.confidence_level)
        .map_err(causal_error_to_pyerr)?;

    let names = DidColumnNames {
        y: columns.y.clone(),
        treated: columns.treated.clone(),
        treatment_time: columns.treatment_time.clone(),
        time: columns.time.clone(),
    };
    let input = match entities {
        Some(entities) => DidInput::new(
            &y,
            &treated,
            &times.treatment_time,
            entities,
            &times.time,
            names,
        ),
        None => DidInput::repeated_cross_section(
            &y,
            &treated,
            &times.treatment_time,
            &times.time,
            names,
        ),
    }
    .and_then(|input| input.with_covariates(&covariates, options.covariates.clone()))
    .map_err(causal_error_to_pyerr)?;

    let label_rows = first_rows_by_period(&times.time);
    let periods = label_rows.iter().map(|&row| times.time[row]).collect();
    Ok(BuiltInput {
        input,
        cov_type,
        label_rows,
        periods,
        settings,
    })
}

/// 時点の値ごと（昇順）の、最初の行。
fn first_rows_by_period(time: &[i64]) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..time.len()).collect();
    rows.sort_by_key(|&row| time[row]);
    rows.dedup_by_key(|row| time[*row]);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_rows_by_period_follows_the_order_of_the_values() {
        assert_eq!(first_rows_by_period(&[5, 2, 5, 9, 2]), vec![1, 0, 3]);
        assert_eq!(first_rows_by_period(&[]), Vec::<usize>::new());
    }
}
