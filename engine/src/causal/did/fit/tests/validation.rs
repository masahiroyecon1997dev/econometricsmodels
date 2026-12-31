//! `fit`が返すエラー。

use super::*;
use crate::causal::did::test_support::{staggered, staggered_clusters, unbalanced};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

fn fit_with(
    columns: &Columns,
    control_group: ControlGroup,
    anticipation: usize,
    cov_type: CovType,
    confidence_level: f64,
) -> CausalError {
    DidEstimator::fit(
        &columns.input().unwrap(),
        control_group,
        anticipation,
        RelativeTime::Periods,
        &cov_type,
        confidence_level,
    )
    .unwrap_err()
}

fn cluster(groups: Option<GroupCodes>) -> CovType {
    CovType::Cluster {
        groups,
        column: "state".to_string(),
    }
}

#[test]
fn confidence_level_must_be_between_zero_and_one() {
    for level in [0.0, 1.0, f64::NAN] {
        let error = fit_with(
            &staggered(),
            ControlGroup::NeverTreated,
            0,
            CovType::Robust,
            level,
        );
        assert!(matches!(
            error,
            CausalError::Common(CommonError::InvalidConfidenceLevel { .. })
        ));
    }
}

#[test]
fn cluster_needs_a_cluster_column() {
    let error = fit_with(
        &staggered(),
        ControlGroup::NeverTreated,
        0,
        cluster(None),
        0.95,
    );

    assert!(matches!(
        error,
        CausalError::Common(CommonError::MissingClusterColumn { .. })
    ));
}

#[test]
fn cluster_needs_two_clusters() {
    let one = GroupCodes::from_labels(&vec!["a".to_string(); 108]);

    let error = fit_with(
        &staggered(),
        ControlGroup::NeverTreated,
        0,
        cluster(Some(one)),
        0.95,
    );

    assert!(matches!(
        error,
        CausalError::Common(CommonError::InsufficientClusters { g: 1, .. })
    ));
}

#[test]
fn cluster_must_be_constant_within_an_entity() {
    let mut labels: Vec<String> = (0..108).map(|row| (row / 6 % 7).to_string()).collect();
    labels[9] = "other".to_string();

    let error = fit_with(
        &staggered(),
        ControlGroup::NeverTreated,
        0,
        cluster(Some(GroupCodes::from_labels(&labels))),
        0.95,
    );

    assert_eq!(
        error,
        CausalError::ColumnVariesWithinEntity {
            column: "state".to_string(),
            argument: "cluster",
            row: 9,
        }
    );
}

#[test]
fn a_cohort_treated_from_the_first_period_is_rejected() {
    let mut columns = staggered();
    for g in &mut columns.treatment_time {
        if *g == Some(3) {
            *g = Some(1);
        }
    }

    let error = fit_with(
        &columns,
        ControlGroup::NeverTreated,
        0,
        CovType::Robust,
        0.95,
    );

    assert_eq!(
        error,
        CausalError::TreatedObservationsWithoutBasePeriod {
            column: "adopt".to_string(),
            count: 36,
            row: 36,
            anticipation: 0,
        }
    );
}

#[test]
fn anticipation_needs_earlier_periods() {
    // 時点3の群は前に2期あるので、予期は1期まで。
    let error = fit_with(
        &staggered(),
        ControlGroup::NeverTreated,
        2,
        CovType::Robust,
        0.95,
    );

    assert_eq!(
        error,
        CausalError::TreatedObservationsWithoutBasePeriod {
            column: "adopt".to_string(),
            count: 36,
            row: 36,
            anticipation: 2,
        }
    );
    let huge = fit_with(
        &staggered(),
        ControlGroup::NeverTreated,
        usize::MAX,
        CovType::Robust,
        0.95,
    );
    assert!(matches!(
        huge,
        CausalError::TreatedObservationsWithoutBasePeriod { count: 72, .. }
    ));
}

#[test]
fn never_treated_controls_need_an_untreated_entity() {
    let mut columns = staggered();
    columns.treated.fill(1.0);
    for g in &mut columns.treatment_time {
        g.get_or_insert(6);
    }

    let error = fit_with(
        &columns,
        ControlGroup::NeverTreated,
        0,
        CovType::Robust,
        0.95,
    );

    assert_eq!(
        error,
        CausalError::NeverTreatedGroupEmpty {
            column: "treated".to_string()
        }
    );
}

#[test]
fn not_yet_treated_needs_a_control_after_some_treatment() {
    // 全個体が同じ時点から処置されると、処置後に対照がない。
    let columns = Columns::balanced(
        &[1, 2, 3],
        &[Some(2), Some(2)],
        &[vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 7.0]],
    );

    let error = fit_with(
        &columns,
        ControlGroup::NotYetTreated,
        0,
        CovType::Robust,
        0.95,
    );

    assert_eq!(
        error,
        CausalError::PostTreatmentEffectsNotEstimable {
            column: "adopt".to_string()
        }
    );
}

#[test]
fn errors_render_their_catalog_message() {
    let error = fit_with(
        &staggered(),
        ControlGroup::NeverTreated,
        2,
        cluster(Some(staggered_clusters())),
        0.95,
    );

    assert_eq!(
        error.to_string(),
        "Column 'adopt' (given as treatment_time) in data has 36 treated observation(s) that \
         start treatment too early, the first at row 36 (0-based): no time period comes before \
         the treatment and its 2 anticipation period(s)."
    );
}

#[test]
fn a_repeated_cross_section_does_not_need_clusters_constant_within_a_name() {
    // 行が抽出の単位なので、どの行がどのクラスターでもよい。
    let labels: Vec<String> = (0..108).map(|row| (row % 7).to_string()).collect();

    let result = DidEstimator::fit(
        &staggered().cross_section().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &cluster(Some(GroupCodes::from_labels(&labels))),
        0.95,
    )
    .unwrap();

    assert_eq!(result.n_clusters(), Some(7));
}

#[test]
fn cluster_must_be_constant_within_an_entity_of_an_unbalanced_panel() {
    let (columns, mut labels) = unbalanced();
    let row = columns.entity.iter().rposition(|e| e == "000004").unwrap();
    labels[row] = "other".to_string();

    let error = fit_with(
        &columns,
        ControlGroup::NeverTreated,
        0,
        cluster(Some(GroupCodes::from_labels(&labels))),
        0.95,
    );

    assert_eq!(
        error,
        CausalError::ColumnVariesWithinEntity {
            column: "state".to_string(),
            argument: "cluster",
            row,
        }
    );
}

#[test]
fn a_repeated_cross_section_needs_a_control_after_some_treatment() {
    let columns = Columns::balanced(
        &[1, 2, 3],
        &[Some(2), Some(2)],
        &[vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 7.0]],
    );

    let error = DidEstimator::fit(
        &columns.cross_section().unwrap(),
        ControlGroup::NotYetTreated,
        0,
        RelativeTime::Periods,
        &CovType::Robust,
        0.95,
    )
    .unwrap_err();

    assert!(matches!(
        error,
        CausalError::PostTreatmentEffectsNotEstimable { .. }
    ));
}
