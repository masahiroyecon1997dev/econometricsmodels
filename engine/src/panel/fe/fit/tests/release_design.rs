//! `FeEstimator::fit_releasing_design_with_absorption`のテスト: `fit_with_absorption`と同じ結果・同じエラーで、
//! within変換後の設計行列だけを持たない。

use super::{dk_time_from, strings};
use crate::panel::fe::FeEstimator;
use crate::panel::fe::FixedEffects;
use crate::panel::fe::input::{FeAbsorption, FeCovType, FeEffects, FeInput};
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;
use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};
use faer::Mat;

const ENTITIES: usize = 8;
const PERIODS: usize = 5;

/// 決定的な非自明データ（`x`3列、不均一な誤差）。`drop_last`なら末尾の1行を除いて不均衡にする。
fn input(drop_last: bool) -> FeInput {
    let n = ENTITIES * PERIODS - usize::from(drop_last);
    let entity: Vec<String> = (0..n).map(|i| format!("e{}", i / PERIODS)).collect();
    let time: Vec<String> = (0..n).map(|i| format!("{}", i % PERIODS)).collect();
    let x: Vec<Vec<f64>> = (0..3)
        .map(|j| {
            (0..n)
                .map(|i| ((i * (3 + 2 * j) + 5 * j) % 17) as f64 - 8.0 + 0.1 * j as f64)
                .collect()
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let noise = (((i * 11) % 7) as f64 - 3.0) * (1.0 + (i % 4) as f64 * 0.5);
            (i / PERIODS) as f64 + x[0][i] - 0.5 * x[1][i] + 0.3 * x[2][i] + noise
        })
        .collect();
    FeInput::from_columns(
        &y,
        &x,
        strings(&["a", "b", "c"]),
        &entity,
        Some(&time),
        "y".into(),
    )
    .unwrap()
}

fn cov_types(input: &FeInput) -> Vec<FeCovType> {
    vec![
        FeCovType::Classical,
        FeCovType::Hc1,
        FeCovType::Hc2,
        FeCovType::Hc3,
        FeCovType::Cluster {
            groups: Some(input.entity_codes().clone()),
        },
        FeCovType::Dk {
            kernel: HacKernel::Bartlett,
            bandwidth: Some(2.0),
            time: dk_time_from(input),
        },
    ]
}

/// `exact`ならビット一致、そうでなければ相対`1e-10`（絶対値が1未満の値は絶対`1e-10`）で比べる。
fn close(a: f64, b: f64, exact: bool, label: &str) {
    if exact {
        assert_eq!(a, b, "{label}");
    } else {
        assert!(
            (a - b).abs() <= 1e-10 * b.abs().max(1.0),
            "{label}: {a} vs {b}"
        );
    }
}

/// 固定効果を、次元をまたいで`(ID, 効果)`の列にする（比較用）。
fn effect_values(fixed: FixedEffects) -> Vec<(String, f64)> {
    match fixed {
        FixedEffects::OneWay(entity) => entity.into_iter().collect(),
        FixedEffects::TwoWay { entity, time } => entity.into_iter().chain(time).collect(),
        FixedEffects::MultiWay(dimensions) => dimensions.into_iter().flatten().collect(),
    }
}

fn fit(input: FeInput, effects: FeEffects, cov: FeCovType, release: bool) -> FeEstimator {
    let absorption = FeAbsorption::default();
    if release {
        FeEstimator::fit_releasing_design_with_absorption(input, effects, cov, 0.95, &absorption)
    } else {
        FeEstimator::fit_with_absorption(input, effects, cov, 0.95, &absorption)
    }
    .unwrap()
}

/// `released`と`borrowed`の推定結果が一致する。`exact`ならビット一致、そうでなければ相対`1e-10`の範囲。
fn assert_same_fit(released: &FeEstimator, borrowed: &FeEstimator, exact: bool, label: &str) {
    // classicalは`Q`を組み立てず、Householder列から`Q'y`と残差を求めるので、丸め誤差の範囲で一致する。
    // それ以外は同じ演算なのでビット単位で一致する。
    let mat = |a: &Mat<f64>, b: &Mat<f64>, what: &str| {
        assert_eq!(
            (a.nrows(), a.ncols()),
            (b.nrows(), b.ncols()),
            "{label} {what}"
        );
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                close(
                    *a.get(i, j),
                    *b.get(i, j),
                    exact,
                    &format!("{label} {what}"),
                );
            }
        }
    };
    mat(released.params(), borrowed.params(), "params");
    mat(released.residuals(), borrowed.residuals(), "residuals");
    mat(released.std_errors(), borrowed.std_errors(), "std_errors");
    mat(released.cov_params(), borrowed.cov_params(), "cov_params");
    mat(released.test_stats(), borrowed.test_stats(), "test_stats");
    mat(released.p_values(), borrowed.p_values(), "p_values");
    mat(released.conf_lower(), borrowed.conf_lower(), "conf_lower");
    mat(released.conf_upper(), borrowed.conf_upper(), "conf_upper");
    let scalar = |a: Option<f64>, b: Option<f64>, what: &str| match (a, b) {
        (Some(a), Some(b)) => close(a, b, exact, &format!("{label} {what}")),
        (a, b) => assert_eq!(a, b, "{label} {what}"),
    };
    scalar(
        released.f_statistic(),
        borrowed.f_statistic(),
        "f_statistic",
    );
    scalar(released.f_p_value(), borrowed.f_p_value(), "f_p_value");
    scalar(
        Some(released.log_likelihood()),
        Some(borrowed.log_likelihood()),
        "log_likelihood",
    );
    scalar(
        Some(released.r_squared_within()),
        Some(borrowed.r_squared_within()),
        "r2w",
    );
    scalar(
        Some(released.r_squared_between()),
        Some(borrowed.r_squared_between()),
        "r2b",
    );
    scalar(
        Some(released.r_squared_overall()),
        Some(borrowed.r_squared_overall()),
        "r2o",
    );
    scalar(Some(released.aic()), Some(borrowed.aic()), "aic");
    scalar(Some(released.bic()), Some(borrowed.bic()), "bic");
    assert_eq!(released.df_resid(), borrowed.df_resid(), "{label}");
    assert_eq!(released.df_inference(), borrowed.df_inference(), "{label}");
    assert_eq!(released.n_clusters(), borrowed.n_clusters(), "{label}");
    // 固定効果は元の`FeInput`と係数から復元する（設計行列は使わない）。
    let (a, b) = (
        effect_values(released.fixed_effects()),
        effect_values(borrowed.fixed_effects()),
    );
    assert_eq!(a.len(), b.len(), "{label}");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.0, y.0, "{label}");
        close(x.1, y.1, exact, &format!("{label} fixed_effects"));
    }
}

#[test]
fn fit_releasing_design_matches_fit_for_every_structure_and_cov_type() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_matches_fit_for_every_structure_and_cov_type",
        || {
            let cases = [
                (FeEffects::OneWay, false),
                (FeEffects::TwoWay, false),
                (FeEffects::TwoWay, true),
            ];
            for (effects, unbalanced) in cases {
                for cov in cov_types(&input(unbalanced)) {
                    let label = format!("{effects:?} unbalanced={unbalanced} {cov:?}");
                    let borrowed = fit(input(unbalanced), effects, cov.clone(), false);
                    let released = fit(input(unbalanced), effects, cov.clone(), true);

                    assert_same_fit(
                        &released,
                        &borrowed,
                        !matches!(cov, FeCovType::Classical),
                        &label,
                    );
                }
            }
        },
    );
}

#[test]
fn fit_releasing_design_keeps_the_metadata_and_refuses_to_expose_the_design() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_keeps_the_metadata_and_refuses_to_expose_the_design",
        || {
            let released = fit(input(false), FeEffects::OneWay, FeCovType::Classical, true);
            let within = released.within_input();
            assert_eq!(within.nobs(), ENTITIES * PERIODS);
            assert_eq!(within.k(), 3);
            assert_eq!(within.param_names(), strings(&["a", "b", "c"]).as_slice());
            assert_eq!(within.dep_var_name(), "y");
            assert!(!within.has_intercept());
            assert_eq!(within.y().nrows(), ENTITIES * PERIODS);
        },
    );
}

#[test]
#[should_panic(expected = "the design matrix was released")]
fn fit_releasing_design_makes_the_design_unavailable() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_makes_the_design_unavailable",
        || {
            let released = fit(input(false), FeEffects::OneWay, FeCovType::Classical, true);
            let _ = released.within_input().x();
        },
    );
}

#[test]
fn fit_releasing_design_reports_the_same_collinear_columns_as_fit() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_reports_the_same_collinear_columns_as_fit",
        || {
            // 3列目を1列目の2倍にして共線にする。
            let n = ENTITIES * PERIODS;
            let entity: Vec<String> = (0..n).map(|i| format!("e{}", i / PERIODS)).collect();
            let x1: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
            let x2: Vec<f64> = (0..n).map(|i| ((i * 5) % 13) as f64).collect();
            let x3: Vec<f64> = x1.iter().map(|v| 2.0 * v).collect();
            let y: Vec<f64> = (0..n).map(|i| ((i * 3) % 7) as f64 + x1[i]).collect();
            let build = || {
                FeInput::from_columns(
                    &y,
                    &[x1.clone(), x2.clone(), x3.clone()],
                    strings(&["a", "b", "c"]),
                    &entity,
                    None,
                    "y".into(),
                )
                .unwrap()
            };
            let absorption = FeAbsorption::default();
            let borrowed = FeEstimator::fit_with_absorption(
                build(),
                FeEffects::OneWay,
                FeCovType::Classical,
                0.95,
                &absorption,
            )
            .err()
            .unwrap();
            let released = FeEstimator::fit_releasing_design_with_absorption(
                build(),
                FeEffects::OneWay,
                FeCovType::Classical,
                0.95,
                &absorption,
            )
            .err()
            .unwrap();
            assert_eq!(format!("{released:?}"), format!("{borrowed:?}"));
        },
    );
}

/// 3つの効果（個体・時点・第3の効果。第3は行ごとに決める）を持つ入力。
fn input_multi_way() -> FeInput {
    let n = ENTITIES * PERIODS;
    let label = |prefix: &str, f: &dyn Fn(usize) -> usize| -> Vec<String> {
        (0..n).map(|i| format!("{prefix}{}", f(i))).collect()
    };
    let groups = [
        label("e", &|i| i / PERIODS),
        label("t", &|i| i % PERIODS),
        label("g", &|i| (i * 7 + i / PERIODS) % 4),
    ];
    let x: Vec<Vec<f64>> = (0..2)
        .map(|j| {
            (0..n)
                .map(|i| ((i * (3 + 2 * j) + 5 * j) % 17) as f64 - 8.0 + 0.1 * j as f64)
                .collect()
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let noise = (((i * 11) % 7) as f64 - 3.0) * (1.0 + (i % 4) as f64 * 0.5);
            (i / PERIODS) as f64 + x[0][i] - 0.5 * x[1][i] + noise
        })
        .collect();
    FeInput::from_effect_groups(
        &y,
        &x,
        strings(&["a", "b"]),
        groups.iter().map(|l| GroupCodes::from_labels(l)).collect(),
        "y".into(),
    )
    .unwrap()
}

#[test]
fn fit_releasing_design_matches_fit_for_multi_way_effects() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_matches_fit_for_multi_way_effects",
        || {
            for cov in [
                FeCovType::Classical,
                FeCovType::Hc1,
                FeCovType::Hc2,
                FeCovType::Cluster {
                    groups: Some(input_multi_way().entity_codes().clone()),
                },
            ] {
                let label = format!("MultiWay {cov:?}");
                let borrowed = fit(input_multi_way(), FeEffects::MultiWay, cov.clone(), false);
                let released = fit(input_multi_way(), FeEffects::MultiWay, cov.clone(), true);
                assert_same_fit(
                    &released,
                    &borrowed,
                    !matches!(cov, FeCovType::Classical),
                    &label,
                );
            }
        },
    );
}

#[test]
fn fit_releasing_design_matches_fit_without_regressors() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_matches_fit_without_regressors",
        || {
            // `x = []`（固定効果のみ）。設計行列は0列で、`Q`を作らない経路も`k == 0`は`Q`ありに委譲する。
            let n = ENTITIES * PERIODS;
            let entity: Vec<String> = (0..n).map(|i| format!("e{}", i / PERIODS)).collect();
            let y: Vec<f64> = (0..n)
                .map(|i| (i / PERIODS) as f64 + (((i * 11) % 7) as f64 - 3.0))
                .collect();
            let build =
                || FeInput::from_columns(&y, &[], vec![], &entity, None, "y".into()).unwrap();
            let borrowed = fit(build(), FeEffects::OneWay, FeCovType::Classical, false);
            let released = fit(build(), FeEffects::OneWay, FeCovType::Classical, true);
            assert_same_fit(&released, &borrowed, true, "no regressors");
        },
    );
}

#[test]
fn fit_releasing_design_returns_the_same_error_for_a_perfect_fit() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "fit_releasing_design_returns_the_same_error_for_a_perfect_fit",
        || {
            // `y`が`x`と個体効果だけで決まり、残差が0になる。
            let n = ENTITIES * PERIODS;
            let entity: Vec<String> = (0..n).map(|i| format!("e{}", i / PERIODS)).collect();
            let x1: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
            let y: Vec<f64> = (0..n).map(|i| 2.0 * x1[i] + (i / PERIODS) as f64).collect();
            let build = || {
                FeInput::from_columns(
                    &y,
                    std::slice::from_ref(&x1),
                    strings(&["a"]),
                    &entity,
                    None,
                    "y".into(),
                )
                .unwrap()
            };
            let absorption = FeAbsorption::default();
            let borrowed = FeEstimator::fit_with_absorption(
                build(),
                FeEffects::OneWay,
                FeCovType::Classical,
                0.95,
                &absorption,
            )
            .err()
            .unwrap();
            let released = FeEstimator::fit_releasing_design_with_absorption(
                build(),
                FeEffects::OneWay,
                FeCovType::Classical,
                0.95,
                &absorption,
            )
            .err()
            .unwrap();
            assert_eq!(format!("{released:?}"), format!("{borrowed:?}"));
        },
    );
}
