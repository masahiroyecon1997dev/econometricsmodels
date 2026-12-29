use super::{data, options};
use crate::nonlinear::common::{CovType, MleError, MleFitOptions};
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::test_support::{input, input_from, input_with};
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::error_catalog::Stage;
use crate::shared::group_codes::GroupCodes;

#[test]
fn missing_exclusion_restriction_is_an_error() {
    let err =
        HeckmanEstimator::fit_mle(input_with(&data(), &["x1", "x2"], &["x1"], true), options())
            .unwrap_err();
    assert_eq!(err, MleError::ExclusionRestrictionMissing);
}

#[test]
fn a_constant_selection_indicator_is_an_error() {
    let mut d = data();
    d.s.fill(1.0);
    let err = HeckmanEstimator::fit_mle(input(&d, true), options()).unwrap_err();
    assert!(matches!(err, MleError::SelectionIndicatorConstant { .. }));
}

#[test]
fn as_many_parameters_as_rows_is_an_error() {
    // 8行で`[const, x1, x2, const, x1, z1, ρ, σ]`の8個。
    let d = data();
    let rows: Vec<usize> = (0..200)
        .filter(|&i| d.s[i] == 1.0)
        .take(6)
        .chain((0..200).filter(|&i| d.s[i] == 0.0).take(2))
        .collect();
    let take = |c: &[f64]| rows.iter().map(|&i| c[i]).collect::<Vec<_>>();
    let y = rows.iter().map(|&i| d.y[i]).collect();
    let (x1, x2, z1) = (take(&d.x1), take(&d.x2), take(&d.z1));
    let err = HeckmanEstimator::fit_mle(
        input_from(
            y,
            &[("x1", &x1), ("x2", &x2)],
            take(&d.s),
            &[("x1", &x1), ("z1", &z1)],
            true,
        ),
        options(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        MleError::Common(CommonError::InsufficientObservations { n: 8, k: 8 })
    );
}

#[test]
fn too_few_clusters_for_the_slopes_is_an_error() {
    let mut opts = options();
    let labels: Vec<String> = (0..200).map(|i| (i % 2).to_string()).collect();
    opts.cov_type = CovType::Cluster {
        groups: Some(GroupCodes::from_labels(&labels)),
    };
    let err = HeckmanEstimator::fit_mle(input(&data(), true), opts).unwrap_err();
    assert!(matches!(
        err,
        MleError::Common(CommonError::InsufficientClustersForInference { .. })
    ));
}

#[test]
fn a_missing_cluster_column_is_an_error() {
    let mut opts = options();
    opts.cov_type = CovType::Cluster { groups: None };
    let err = HeckmanEstimator::fit_mle(input(&data(), true), opts).unwrap_err();
    assert_eq!(
        err,
        MleError::Common(CommonError::MissingClusterColumn {
            setting: ClusterSetting::CovType
        })
    );
}

#[test]
fn collinear_columns_are_reported_with_their_equation() {
    let d = data();
    let twice: Vec<f64> = d.x1.iter().map(|v| 2.0 * v).collect();
    let collinear = |x: &[(&str, &[f64])], x_select: &[(&str, &[f64])]| {
        HeckmanEstimator::fit_mle(
            input_from(d.y.clone(), x, d.s.clone(), x_select, true),
            options(),
        )
        .unwrap_err()
    };
    let expected = |stage| MleError::InStage {
        stage,
        source: Box::new(MleError::SingularDesignMatrix {
            columns: vec!["x1".to_string(), "t".to_string()],
        }),
    };
    assert_eq!(
        collinear(
            &[("x2", &d.x2)],
            &[("x1", &d.x1), ("t", &twice), ("z1", &d.z1)]
        ),
        expected(Stage::SelectionEquation)
    );
    assert_eq!(
        collinear(
            &[("x1", &d.x1), ("t", &twice)],
            &[("x1", &d.x1), ("z1", &d.z1)]
        ),
        expected(Stage::OutcomeEquation)
    );
}

#[test]
fn options_out_of_range_are_errors() {
    let error = |change: fn(&mut MleFitOptions)| {
        let mut opts = options();
        change(&mut opts);
        HeckmanEstimator::fit_mle(input(&data(), true), opts).unwrap_err()
    };
    assert_eq!(
        error(|o| o.confidence_level = 1.0),
        MleError::Common(CommonError::InvalidConfidenceLevel {
            confidence_level: 1.0
        })
    );
    assert_eq!(
        error(|o| o.max_iter = 0),
        MleError::InvalidMaxIter { max_iter: 0 }
    );
    assert_eq!(error(|o| o.tol = 0.0), MleError::InvalidTol { tol: 0.0 });
}

#[test]
fn too_few_selected_rows_for_the_outcome_equation_is_an_error() {
    let mut d = data();
    // 選択された行を4行にする（`[const, x1, x2]`と`λ`の4列）。
    let mut selected = 0;
    for (s, y) in d.s.iter_mut().zip(&mut d.y) {
        if *s == 1.0 {
            selected += 1;
            if selected > 4 {
                *s = 0.0;
                *y = None;
            }
        }
    }
    let err = HeckmanEstimator::fit_mle(input(&d, true), options()).unwrap_err();
    assert_eq!(
        err,
        MleError::InStage {
            stage: Stage::OutcomeEquation,
            source: Box::new(MleError::Common(CommonError::InsufficientObservations {
                n: 4,
                k: 4
            })),
        }
    );
}

/// 選択された行の`y`を差し替えたときのエラー。
fn outcome_error(y: impl Fn(f64, f64) -> f64) -> MleError {
    let mut d = data();
    for i in 0..200 {
        if d.y[i].is_some() {
            d.y[i] = Some(y(d.x1[i], d.x2[i]));
        }
    }
    HeckmanEstimator::fit_mle(input(&d, true), options()).unwrap_err()
}

#[test]
fn a_constant_or_exactly_fitted_outcome_is_an_error_of_the_outcome_equation() {
    for (err, source) in [
        (
            outcome_error(|_, _| 2.0),
            CommonError::OutcomeConstant {
                column: "y".to_string(),
            },
        ),
        (
            outcome_error(|x1, x2| 1.0 + x1 - x2),
            CommonError::PerfectFit,
        ),
    ] {
        let MleError::InStage {
            stage,
            source: cause,
        } = err
        else {
            panic!("expected a stage, got {err:?}");
        };
        assert_eq!(stage, Stage::OutcomeEquation);
        assert_eq!(
            std::mem::discriminant(&*cause),
            std::mem::discriminant(&MleError::Common(source))
        );
    }
}
