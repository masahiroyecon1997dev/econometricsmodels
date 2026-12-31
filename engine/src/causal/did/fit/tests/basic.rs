//! 基本の挙動とgetter。

use super::*;
use crate::causal::did::test_support::{staggered, staggered_clusters};
use crate::shared::group_codes::GroupCodes;

#[test]
fn cells_are_ordered_by_cohort_then_time_and_describe_the_data() {
    let result = fit_default(&staggered()).unwrap();

    let cells: Vec<(usize, usize)> = result
        .group_time_effects()
        .iter()
        .map(|c| (c.cohort, c.time))
        .collect();
    let expected: Vec<(usize, usize)> = [2, 4]
        .iter()
        .flat_map(|&g| (0..6).map(move |t| (g, t)))
        .collect();
    assert_eq!(cells, expected);
    assert_eq!(result.periods(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(result.n_obs(), 108);
    assert_eq!(result.n_entities(), 18);
    assert_eq!(result.n_clusters(), None);
    assert_eq!(result.confidence_level(), 0.95);
    assert_eq!(result.dep_var_name(), "y");
}

#[test]
fn the_reference_period_has_a_zero_effect_without_inference() {
    let result = fit_default(&staggered()).unwrap();

    let reference = result.group_time_effects()[1];

    assert_eq!((reference.cohort, reference.time), (2, 1));
    assert_eq!(reference.effect, Some(0.0));
    assert_eq!(reference.inference, None);
    assert_eq!((reference.n_treated, reference.n_control), (6, 6));
}

#[test]
fn a_cell_without_controls_has_neither_an_effect_nor_inference() {
    let mut columns = staggered();
    // 処置されない個体を時点5からの群に移すと、時点5以降は時点3の群に対照がない。
    columns.treated.fill(1.0);
    for g in &mut columns.treatment_time {
        g.get_or_insert(5);
    }

    let result = DidEstimator::fit(
        &columns.input().unwrap(),
        ControlGroup::NotYetTreated,
        0,
        &CovType::Robust,
        0.95,
    )
    .unwrap();

    let cell = result.group_time_effects()[4];
    assert_eq!((cell.cohort, cell.time, cell.n_control), (2, 4, 0));
    assert_eq!(cell.effect, None);
    assert_eq!(cell.inference, None);
}

#[test]
fn one_treated_and_one_control_entity_give_an_effect_without_inference() {
    let columns = Columns::balanced(&[1, 2], &[None, Some(2)], &[vec![1.0, 2.0], vec![3.0, 7.0]]);

    let result = fit_default(&columns).unwrap();

    let cell = result.group_time_effects()[1];
    assert_eq!(cell.effect, Some(3.0));
    assert_eq!(cell.inference, None);
}

#[test]
fn a_single_treated_entity_still_gets_a_std_error_from_the_controls() {
    let columns = Columns::balanced(
        &[1, 2],
        &[None, None, Some(2)],
        &[vec![1.0, 2.0], vec![3.0, 6.0], vec![0.0, 9.0]],
    );

    let result = fit_default(&columns).unwrap();

    // 対照の変化は1と3。処置群の分散は0になる。
    let inference = result.group_time_effects()[1].inference.unwrap();
    assert!((inference.std_error - 0.5_f64.sqrt()).abs() < 1e-15);
}

/// 処置群と対照がそれぞれ1つのクラスターに収まる2群のデータ（各8個体・2期）。
fn one_cluster_per_group(scale: f64) -> (Columns, GroupCodes) {
    let treatment: Vec<Option<i64>> = (0..16).map(|i| (i >= 8).then_some(2)).collect();
    let outcomes: Vec<Vec<f64>> = (0..16)
        .map(|i| {
            let x = f64::from(i);
            vec![scale * (0.1 * x + 0.7), scale * (0.37 * x * x % 1.9 + 0.3)]
        })
        .collect();
    let labels: Vec<String> = (0..16)
        .flat_map(|i| std::iter::repeat_n(format!("{}", i / 8), 2))
        .collect();
    (
        Columns::balanced(&[1, 2], &treatment, &outcomes),
        GroupCodes::from_labels(&labels),
    )
}

#[test]
fn a_cluster_variance_that_is_zero_up_to_rounding_gives_no_inference() {
    for scale in [1e-12, 1.0, 1e12] {
        let (columns, clusters) = one_cluster_per_group(scale);
        let fit = |cov_type: CovType| {
            DidEstimator::fit(
                &columns.input().unwrap(),
                ControlGroup::NeverTreated,
                0,
                &cov_type,
                0.95,
            )
            .unwrap()
            .group_time_effects()[1]
        };

        let cluster = fit(CovType::Cluster {
            groups: Some(clusters.clone()),
            column: "state".to_string(),
        });
        let robust = fit(CovType::Robust);

        // クラスター内の偏差の和は恒等的に0。個体を独立とみなせば検定できる。
        assert_eq!(cluster.inference, None, "scale {scale}");
        assert!(robust.inference.is_some(), "scale {scale}");
    }
}

#[test]
fn identical_changes_within_each_group_give_no_inference() {
    // 0.1の平均は丸めで0.1と一致せず、偏差が`1e-17`程度残る。
    let columns = Columns::balanced(
        &[1, 2],
        &[None, None, None, Some(2), Some(2), Some(2)],
        &[
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.1],
            vec![0.0, 0.1],
            vec![0.0, 0.1],
        ],
    );

    let cell = fit_default(&columns).unwrap().group_time_effects()[1];

    assert!((cell.effect.unwrap() - 0.1).abs() < 1e-15);
    assert_eq!(cell.inference, None);
}

#[test]
fn a_small_variation_on_a_large_level_is_still_tested() {
    let columns = Columns::balanced(
        &[1, 2],
        &[None, None, Some(2), Some(2)],
        &[
            vec![1e9, 1e9 + 1.0],
            vec![1e9, 1e9 + 1.001],
            vec![1e9, 1e9 + 3.0],
            vec![1e9, 1e9 + 3.001],
        ],
    );

    let cell = fit_default(&columns).unwrap().group_time_effects()[1];

    assert!(cell.inference.is_some());
}

#[test]
fn inference_uses_the_standard_normal_distribution() {
    let result = DidEstimator::fit(
        &staggered().input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        &CovType::Robust,
        0.9,
    )
    .unwrap();

    let cell = result.group_time_effects()[2];
    let (effect, inference) = (cell.effect.unwrap(), cell.inference.unwrap());
    let half_width = 1.644_853_626_951_472_7 * inference.std_error;
    assert!((inference.stat.stat - effect / inference.std_error).abs() < 1e-12);
    assert!((inference.stat.conf_high - (effect + half_width)).abs() < 1e-10);
    assert!((inference.stat.conf_low - (effect - half_width)).abs() < 1e-10);
}

#[test]
fn cluster_std_errors_report_the_number_of_clusters() {
    let result = DidEstimator::fit(
        &staggered().input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        &CovType::Cluster {
            groups: Some(staggered_clusters()),
            column: "state".to_string(),
        },
        0.95,
    )
    .unwrap();

    assert_eq!(result.n_clusters(), Some(7));
}

#[test]
fn the_row_order_does_not_change_the_cluster_results() {
    let sorted = staggered();
    let clusters: Vec<String> = sorted.entity.iter().map(|e| e[2..].to_string()).collect();
    let fit = |columns: &Columns, labels: &[String]| {
        DidEstimator::fit(
            &columns.input().unwrap(),
            ControlGroup::NotYetTreated,
            0,
            &CovType::Cluster {
                groups: Some(GroupCodes::from_labels(labels)),
                column: "state".to_string(),
            },
            0.95,
        )
        .unwrap()
    };
    let mut reversed = sorted.clone();
    reversed.y.reverse();
    reversed.treated.reverse();
    reversed.treatment_time.reverse();
    reversed.entity.reverse();
    reversed.time.reverse();
    let reversed_clusters: Vec<String> = clusters.iter().rev().cloned().collect();

    let a = fit(&sorted, &clusters);
    let b = fit(&reversed, &reversed_clusters);

    assert_eq!(a.group_time_effects(), b.group_time_effects());
}

#[test]
fn fit_pins_faer_global_parallelism_to_seq() {
    faer::set_global_parallelism(faer::Par::rayon(0));

    fit_default(&staggered()).unwrap();

    assert!(matches!(faer::get_global_parallelism(), faer::Par::Seq));
}
