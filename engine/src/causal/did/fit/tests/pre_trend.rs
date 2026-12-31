//! 事前トレンド検定。
//!
//! 参照値は、R `did` 2.5.1の`aggte(type = "dynamic")`の影響関数のうち処置前の列`psi`
//! （相対時点が`-1 - anticipation`より前）から`V = crossprod(psi) / n^2`
//! （クラスターは`rowsum(psi, cluster_vector)`）を作り、`W = b' V^-1 b`と
//! `pchisq(W, length(b), lower.tail = FALSE)`を計算した値。データと`att_gt`の呼び出しは
//! `aggregate_reference.rs`と同じ。
//!
//! 不均衡パネルは`did`に相当する推定が無いので、(g,t)ごとに2期とも観測された個体を
//! `DRDID::drdid_panel`に渡した影響関数を全個体の尺度にし、群の大きさで重み付けして
//! 構成比の項を足した`psi`から同じ式で計算した値（定義は`aggregate`のdoc）。

use super::*;
use crate::causal::did::test_support::{formula, uneven, uneven_unbalanced, without_never_treated};
use crate::causal::did::{PreTrendExclusion, PreTrendExclusionReason, PreTrendTest};
use crate::shared::group_codes::GroupCodes;

fn fit_input(
    input: &DidInput,
    control_group: ControlGroup,
    anticipation: usize,
    relative_time: RelativeTime,
    cov_type: &CovType,
) -> DidEstimator {
    DidEstimator::fit(
        input,
        control_group,
        anticipation,
        relative_time,
        cov_type,
        0.95,
    )
    .unwrap()
}

fn cluster(labels: &[String]) -> CovType {
    CovType::Cluster {
        groups: Some(GroupCodes::from_labels(labels)),
        column: "cl".to_string(),
    }
}

/// 行の個体の番号を`n`で割った余りをクラスターにする。
fn clusters_by_unit(columns: &Columns, n: usize) -> CovType {
    let labels: Vec<String> = columns
        .entity
        .iter()
        .map(|e| (e.parse::<usize>().unwrap() % n).to_string())
        .collect();
    cluster(&labels)
}

fn assert_matches(test: &PreTrendTest, relative_times: &[i64], statistic: f64, p_value: f64) {
    assert_eq!(test.relative_times, relative_times);
    assert_eq!(test.df, relative_times.len());
    assert_eq!(test.excluded, vec![]);
    assert!(
        (test.statistic / statistic - 1.0).abs() < 1e-8,
        "{}",
        test.statistic
    );
    assert!(
        (test.p_value / p_value - 1.0).abs() < 1e-8,
        "{}",
        test.p_value
    );
}

#[test]
fn a_balanced_panel_matches_the_wald_test_from_the_influence_functions_of_did() {
    let (columns, clusters) = uneven();
    let input = columns.input().unwrap();
    for (cov_type, statistic, p_value) in [
        (CovType::Robust, 0.09180134932735504, 0.9928028066211787),
        (cluster(&clusters), 0.052975258875235756, 0.9968081914448946),
    ] {
        let result = fit_input(
            &input,
            ControlGroup::NeverTreated,
            0,
            RelativeTime::Periods,
            &cov_type,
        );

        let test = result.pre_trend_test().unwrap();

        assert_matches(&test, &[-4, -3, -2], statistic, p_value);
    }
}

#[test]
fn anticipation_periods_are_not_tested() {
    let (columns, clusters) = uneven();
    let input = columns.input().unwrap();
    for (cov_type, statistic, p_value) in [
        (CovType::Robust, 0.7548068537324202, 0.6856394127338703),
        (cluster(&clusters), 3.685867393219701, 0.15835218673163112),
    ] {
        let result = fit_input(
            &input,
            ControlGroup::NotYetTreated,
            1,
            RelativeTime::Periods,
            &cov_type,
        );

        let test = result.pre_trend_test().unwrap();

        // 相対時点-1は予期の期で、除いた係数にも数えない。
        assert!(result.event_study_cov_times().contains(&-1));
        assert_matches(&test, &[-4, -3], statistic, p_value);
    }
}

#[test]
fn a_repeated_cross_section_matches_the_wald_test_of_did() {
    let (columns, clusters) = uneven_unbalanced();
    let input = columns.cross_section().unwrap();
    for (cov_type, statistic, p_value) in [
        (CovType::Robust, 0.28314558318545113, 0.9631665343316493),
        (cluster(&clusters), 0.17551859263621916, 0.9814411763884585),
    ] {
        let result = fit_input(
            &input,
            ControlGroup::NeverTreated,
            0,
            RelativeTime::Periods,
            &cov_type,
        );

        let test = result.pre_trend_test().unwrap();

        assert_matches(&test, &[-4, -3, -2], statistic, p_value);
    }
}

#[test]
fn an_unbalanced_panel_matches_the_wald_test_from_the_influence_functions_of_drdid() {
    let (columns, clusters) = uneven_unbalanced();
    let input = columns.input().unwrap();
    for (cov_type, statistic, p_value) in [
        (CovType::Robust, 0.22818713788763176, 0.9729155578564085),
        (cluster(&clusters), 0.24736345382346026, 0.9696036016069618),
    ] {
        let result = fit_input(
            &input,
            ControlGroup::NeverTreated,
            0,
            RelativeTime::Periods,
            &cov_type,
        );

        let test = result.pre_trend_test().unwrap();

        assert_matches(&test, &[-4, -3, -2], statistic, p_value);
    }
}

#[test]
fn not_yet_treated_controls_match_the_wald_test_of_did() {
    for ((columns, clusters), relative_times, expected) in [
        (
            uneven(),
            vec![-4, -3, -2],
            [
                (0.06923425205596002, 0.9952543275496597),
                (0.16320166811881265, 0.9832990257461757),
            ],
        ),
        // 処置されない個体が無いデータ。クラスターでは棄却する。
        (
            without_never_treated(),
            vec![-3, -2],
            [
                (5.074066398879289, 0.07910072810056976),
                (37.53047631232888, 7.085338725221399e-09),
            ],
        ),
    ] {
        let input = columns.input().unwrap();
        for (cov_type, (statistic, p_value)) in [CovType::Robust, cluster(&clusters)]
            .into_iter()
            .zip(expected)
        {
            let result = fit_input(
                &input,
                ControlGroup::NotYetTreated,
                0,
                RelativeTime::Periods,
                &cov_type,
            );

            let test = result.pre_trend_test().unwrap();

            assert_matches(&test, &relative_times, statistic, p_value);
        }
    }
}

#[test]
fn counting_relative_time_in_values_only_relabels_evenly_spaced_periods() {
    let treatment: Vec<Option<i64>> = (0..18).map(|i| [None, Some(30), Some(50)][i / 6]).collect();
    let (columns, _) = formula(&[10, 20, 30, 40, 50, 60], &treatment);
    let input = columns.input().unwrap();
    let test = |relative_time| {
        fit_input(
            &input,
            ControlGroup::NeverTreated,
            0,
            relative_time,
            &CovType::Robust,
        )
        .pre_trend_test()
        .unwrap()
    };

    let periods = test(RelativeTime::Periods);
    let values = test(RelativeTime::Values);

    assert_eq!(periods.relative_times, vec![-4, -3, -2]);
    assert_eq!(values.relative_times, vec![-40, -30, -20]);
    assert_eq!(values.statistic, periods.statistic);
}

/// 時点2000・2001・2002・2003・2006・2007で、個体0-5は処置されず、6-11は2003、12-17は
/// 2006から処置。予期1期・時刻の値の差で数えると、相対時点-3の係数は2003の群の処置前
/// （2000年）と2006の群の予期の期（2003年）を平均する。
fn irregular() -> Columns {
    let times = [2000, 2001, 2002, 2003, 2006, 2007];
    let treatment: Vec<Option<i64>> = (0..18)
        .map(|i| [None, Some(2003), Some(2006)][i / 6])
        .collect();
    formula(&times, &treatment).0
}

fn fit_irregular(columns: &Columns) -> DidEstimator {
    fit_input(
        &columns.input().unwrap(),
        ControlGroup::NeverTreated,
        1,
        RelativeTime::Values,
        &CovType::Robust,
    )
}

#[test]
fn a_coefficient_that_also_averages_anticipation_is_left_out_and_reported() {
    let result = fit_irregular(&irregular());

    let test = result.pre_trend_test().unwrap();

    assert_eq!(test.relative_times, vec![-6, -5]);
    assert_eq!(test.df, 2);
    assert_eq!(
        test.excluded,
        vec![PreTrendExclusion {
            relative_time: -3,
            reason: PreTrendExclusionReason::MixedWithAnticipation,
        }]
    );
    // 2×2の共分散の逆行列を直接書いた二次形式。
    let index = |e: i64| {
        result
            .event_study_cov_times()
            .iter()
            .position(|&t| t == e)
            .unwrap()
    };
    let effect = |e: i64| {
        result
            .event_study()
            .iter()
            .find(|r| r.relative_time == e)
            .unwrap()
            .effect
    };
    let cov = |a: i64, b: i64| *result.event_study_cov().get(index(a), index(b));
    let (x, y) = (effect(-6), effect(-5));
    let (a, b, c) = (cov(-6, -6), cov(-6, -5), cov(-5, -5));
    let expected = (x * x * c - 2.0 * x * y * b + y * y * a) / (a * c - b * b);
    assert!((test.statistic / expected - 1.0).abs() < 1e-10);
}

/// 個体内で、時点`to`の値を時点`from`の値に`shift`を足した値にする。
fn copy_period(columns: &mut Columns, from: i64, to: i64, shift: f64) {
    for row in 0..columns.y.len() {
        if columns.time[row] != to {
            continue;
        }
        let source = (0..columns.y.len())
            .find(|&r| columns.entity[r] == columns.entity[row] && columns.time[r] == from)
            .unwrap();
        columns.y[row] = columns.y[source] + shift;
    }
}

#[test]
fn a_coefficient_left_out_for_both_reasons_is_reported_as_mixed() {
    // 相対時点-3を作る2つの比較の変化を、全個体で同じにする（標準誤差が0）。
    let original = irregular();
    let mut columns = original.clone();
    copy_period(&mut columns, 2001, 2000, 3.0);
    copy_period(&mut columns, 2002, 2003, 5.0);
    // 2006の群の2000年は戻す。残すと、相対時点-6と-5の係数が共線になる。
    for row in 0..columns.y.len() {
        if columns.time[row] == 2000 && columns.treatment_time[row] == Some(2006) {
            columns.y[row] = original.y[row];
        }
    }
    let result = fit_irregular(&columns);
    let row = result
        .event_study()
        .iter()
        .find(|r| r.relative_time == -3)
        .unwrap();
    assert_eq!(row.inference, None);

    let test = result.pre_trend_test().unwrap();

    assert_eq!(
        test.excluded,
        vec![PreTrendExclusion {
            relative_time: -3,
            reason: PreTrendExclusionReason::MixedWithAnticipation,
        }]
    );
}

/// 8個体で、後半4個体が最後の時点から処置。
fn one_cohort(n_periods: i64) -> Columns {
    let times: Vec<i64> = (1..=n_periods).collect();
    let treatment: Vec<Option<i64>> = (0..8).map(|i| (i >= 4).then_some(n_periods)).collect();
    formula(&times, &treatment).0
}

#[test]
fn the_error_lists_both_reasons_when_every_coefficient_is_left_out() {
    // 2000年と2001年を2002年の値にすると、相対時点-6と-5の標準誤差は0になる。残る-3は
    // 予期の期と混ざる。
    let mut columns = irregular();
    copy_period(&mut columns, 2002, 2000, 0.0);
    copy_period(&mut columns, 2002, 2001, 0.0);
    let result = fit_irregular(&columns);

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(
        error,
        CausalError::PreTrendCoefficientsAllExcluded {
            mixed: vec![-3],
            zero_std_error: vec![-6, -5],
        }
    );
}

#[test]
fn a_coefficient_with_a_zero_std_error_is_left_out_and_reported() {
    let mut columns = one_cohort(5);
    copy_period(&mut columns, 4, 1, 2.0);
    let result = fit_default(&columns).unwrap();

    let test = result.pre_trend_test().unwrap();

    assert_eq!(test.relative_times, vec![-3, -2]);
    assert_eq!(test.df, 2);
    assert_eq!(
        test.excluded,
        vec![PreTrendExclusion {
            relative_time: -4,
            reason: PreTrendExclusionReason::ZeroStdError,
        }]
    );
}

#[test]
fn only_the_tested_coefficients_count_against_the_number_of_clusters() {
    // 処置前の係数は3つだが1つは除くので、3クラスターで検定できる。
    let mut columns = one_cohort(5);
    copy_period(&mut columns, 4, 1, 2.0);
    let result = fit_input(
        &columns.input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &clusters_by_unit(&columns, 3),
    );

    let test = result.pre_trend_test().unwrap();

    assert_eq!(test.relative_times, vec![-3, -2]);
    assert_eq!(test.excluded.len(), 1);
}

#[test]
fn zero_std_errors_are_reported_before_the_number_of_clusters() {
    // 群と対照がそれぞれ1クラスターだと、すべての標準誤差が0になる。
    let columns = one_cohort(5);
    let labels: Vec<String> = columns.treated.iter().map(f64::to_string).collect();
    let result = fit_input(
        &columns.input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &cluster(&labels),
    );

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(
        error,
        CausalError::PreTrendCoefficientsAllExcluded {
            mixed: vec![],
            zero_std_error: vec![-4, -3, -2],
        }
    );
}

#[test]
fn the_test_fails_when_every_coefficient_is_left_out() {
    let mut columns = one_cohort(3);
    copy_period(&mut columns, 2, 1, 2.0);
    let result = fit_default(&columns).unwrap();

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(
        error,
        CausalError::PreTrendCoefficientsAllExcluded {
            mixed: vec![],
            zero_std_error: vec![-2],
        }
    );
}

#[test]
fn the_test_fails_without_a_period_before_the_base_period() {
    let result = fit_default(&one_cohort(2)).unwrap();

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(error, CausalError::PreTrendPeriodsEmpty);
}

#[test]
fn an_anticipation_coefficient_alone_is_not_a_pre_treatment_coefficient() {
    let result = fit_input(
        &one_cohort(3).input().unwrap(),
        ControlGroup::NeverTreated,
        1,
        RelativeTime::Periods,
        &CovType::Robust,
    );
    assert_eq!(result.event_study_cov_times(), [-1, 0]);

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(error, CausalError::PreTrendPeriodsEmpty);
}

/// [`one_cohort`]の4期のデータから、処置群の時点`times`の行を除いた反復クロスセクションを推定する。
fn fit_without_treated_rows(times: &[i64]) -> DidEstimator {
    let mut columns = one_cohort(4);
    for row in (0..columns.y.len()).rev() {
        if columns.treated[row] == 1.0 && times.contains(&columns.time[row]) {
            columns.remove(row);
        }
    }
    fit_input(
        &columns.cross_section().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &CovType::Robust,
    )
}

#[test]
fn a_period_that_cannot_be_estimated_is_neither_tested_nor_left_out() {
    let test = fit_without_treated_rows(&[1]).pre_trend_test().unwrap();

    assert_eq!(test.relative_times, vec![-2]);
    assert_eq!(test.excluded, vec![]);

    let error = fit_without_treated_rows(&[1, 2])
        .pre_trend_test()
        .unwrap_err();
    assert_eq!(error, CausalError::PreTrendPeriodsEmpty);
}

#[test]
fn the_test_needs_more_clusters_than_coefficients() {
    let (columns, _) = uneven();
    let input = columns.input().unwrap();
    let fit = |n: usize| {
        fit_input(
            &input,
            ControlGroup::NeverTreated,
            0,
            RelativeTime::Periods,
            &clusters_by_unit(&columns, n),
        )
        .pre_trend_test()
    };

    assert_eq!(
        fit(3).unwrap_err(),
        CausalError::PreTrendCovarianceSingular {
            n_coefficients: 3,
            n_units: 3,
        }
    );
    assert_eq!(fit(4).unwrap().df, 3);
}

#[test]
fn the_test_needs_more_entities_than_coefficients() {
    let times: Vec<i64> = (1..=7).collect();
    let (columns, _) = formula(&times, &[None, None, Some(7), Some(7)]);
    let result = fit_default(&columns).unwrap();

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(
        error,
        CausalError::PreTrendCovarianceSingular {
            n_coefficients: 5,
            n_units: 4,
        }
    );
}

#[test]
fn treatment_by_cluster_can_be_singular_with_more_clusters_than_coefficients() {
    // 処置群と対照がそれぞれ2クラスター。各群の中の和が0になるので、共分散のランクは
    // 4 - 2 = 2で、係数3つには足りない。
    let columns = one_cohort(5);
    let labels: Vec<String> = columns
        .entity
        .iter()
        .map(|e| (e.parse::<usize>().unwrap() / 2).to_string())
        .collect();
    let result = fit_input(
        &columns.input().unwrap(),
        ControlGroup::NeverTreated,
        0,
        RelativeTime::Periods,
        &cluster(&labels),
    );

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(
        error,
        CausalError::PreTrendCovarianceSingular {
            n_coefficients: 3,
            n_units: 4,
        }
    );
}

#[test]
fn collinear_coefficients_are_a_singular_covariance() {
    // 時点1と2の値が全個体で同じなので、相対時点-3と-2の係数は同じになる。
    let mut columns = one_cohort(4);
    copy_period(&mut columns, 1, 2, 0.0);
    let result = fit_default(&columns).unwrap();

    let error = result.pre_trend_test().unwrap_err();

    assert_eq!(
        error,
        CausalError::PreTrendCovarianceSingular {
            n_coefficients: 2,
            n_units: 8,
        }
    );
}
