//! 不均衡パネルの2-way（対称平方根で変換する経路）。

use faer::{Mat, Side};

use crate::linear::ols::{CovType, OlsEstimator, OlsInput};
use crate::panel::common::{PanelError, TimeKeys};
use crate::panel::fe::FeAbsorption;
use crate::panel::re::test_support::*;
use crate::panel::re::{ReCovType, ReEffects, ReEstimator, ReInput, VarianceMethod};
use crate::shared::error::ErrorInfo;
use crate::shared::error_catalog::{ErrorCode, Stage};
use crate::shared::group_codes::GroupCodes;

const METHODS: [VarianceMethod; 3] = [
    VarianceMethod::SwamyArora,
    VarianceMethod::WallaceHussain,
    VarianceMethod::Amemiya,
];

/// 6×4のパネルから、どの個体・時点もsingletonにならないように5行を落とした行。
fn rows() -> Vec<usize> {
    (0..24)
        .filter(|r| ![1, 6, 11, 12, 19].contains(r))
        .collect()
}

fn fit(input: ReInput, cov_type: ReCovType, method: VarianceMethod) -> ReEstimator {
    ReEstimator::fit_with_variance_method(input, ReEffects::TwoWay, cov_type, method, 0.95).unwrap()
}

fn values(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

fn assert_all(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (j, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_rel(a, e, tol, &format!("{label}[{j}]"));
    }
}

#[test]
fn coefficients_match_plm() {
    // R: `coef(plm(y ~ x1 + x2, model = "random", effect = "twoways"))`（`re_two_way_small.csv`から
    // 同じ5行を除く）。`plm`の不均衡2-wayは係数だけが厳密なGLSで、標準誤差は参照にしない。
    #[rustfmt::skip]
    let cases = [
        (VarianceMethod::SwamyArora, [0.962_600_523_194_391_6, 1.865_055_427_939_329, -2.104_525_852_556_214]),
        (VarianceMethod::WallaceHussain, [1.065_382_104_776_28, 2.197_516_720_610_879, -2.251_857_751_694_573]),
        (VarianceMethod::Amemiya, [0.874_302_404_813_894, 1.480_817_541_501_657, -1.379_950_900_151_826]),
    ];
    for (method, expected) in cases {
        let input = subset_input(&rows(), &["x1", "x2"], true);
        let re = fit(input, ReCovType::Classical, method);
        assert_all(
            &values(re.estimator().params()),
            &expected,
            1e-10,
            &format!("{method:?}"),
        );
    }
}

/// 分散成分を与えた密な`A = Ω/σ_ε²`の固有値分解で作った`A^{-1/2}`で、`y`と`[1, X]`を変換する。
fn dense_transform(re: &ReEstimator) -> (Vec<f64>, Vec<Vec<f64>>) {
    let input = re.input();
    let n = input.nobs();
    let entity = input.entity_codes().codes();
    let time = input.time_codes().unwrap().codes();
    let ratio_u = re.sigma2_u() / re.sigma2_eps();
    let ratio_lambda = re.sigma2_lambda().unwrap() / re.sigma2_eps();
    let a = Mat::from_fn(n, n, |i, j| {
        f64::from(u8::from(i == j))
            + ratio_u * f64::from(u8::from(entity[i] == entity[j]))
            + ratio_lambda * f64::from(u8::from(time[i] == time[j]))
    });
    let eigen = a.self_adjoint_eigen(Side::Lower).unwrap();
    let (u, lambda) = (eigen.U(), eigen.S().column_vector());
    let root = Mat::from_fn(n, n, |i, j| {
        (0..n)
            .map(|k| u[(i, k)] * u[(j, k)] / lambda[k].sqrt())
            .sum::<f64>()
    });
    let apply = |column: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| (0..n).map(|j| root[(i, j)] * column[j]).sum())
            .collect()
    };
    let mut x = vec![apply(&vec![1.0; n])];
    x.extend(input.x().iter().map(|c| apply(c)));
    (apply(input.y()), x)
}

#[test]
fn every_cov_type_matches_least_squares_on_the_densely_transformed_data() {
    // 残差・係数・標準誤差が、密な`Ω^{-1/2}`で変換したデータへの最小二乗と一致する。古典的な分散は
    // 変換後の回帰の残差分散を使う定義で、HC2・HC3は素のレバレッジ。
    for (method, names) in [
        (VarianceMethod::SwamyArora, ["x1", "x2"]),
        (VarianceMethod::WallaceHussain, ["x1", "xi"]),
        (VarianceMethod::Amemiya, ["x1", "x2"]),
    ] {
        for (cov_type, ols_cov) in [
            (ReCovType::Classical, CovType::Classical),
            (ReCovType::Hc1, CovType::Hc1),
            (ReCovType::Hc2, CovType::Hc2),
            (ReCovType::Hc3, CovType::Hc3),
        ] {
            let re = fit(subset_input(&rows(), &names, true), cov_type, method);
            let (y, x) = dense_transform(&re);
            let labels = (0..x.len()).map(|j| format!("c{j}")).collect();
            let ols_input = OlsInput::from_columns(&y, &x, labels, false, "y".into()).unwrap();
            let ols = OlsEstimator::fit(ols_input, ols_cov, 0.95).unwrap();
            let label = format!("{method:?} {names:?}");
            assert_all(
                &values(re.estimator().params()),
                &values(ols.params()),
                1e-9,
                &label,
            );
            assert_all(
                &values(re.std_errors()),
                &values(ols.std_errors()),
                1e-9,
                &label,
            );
            assert_all(
                &values(re.estimator().residuals()),
                &values(ols.residuals()),
                1e-8,
                &label,
            );
        }
    }
}

#[test]
fn public_weights_follow_the_group_sizes() {
    let re = fit(
        subset_input(&rows(), &["x1"], true),
        ReCovType::Classical,
        VarianceMethod::SwamyArora,
    );
    let weight = |count: usize, sigma2: f64| {
        1.0 - (re.sigma2_eps() / (count as f64 * sigma2 + re.sigma2_eps())).sqrt()
    };
    let entity = re.input().entity_codes().counts();
    let time = re.input().time_codes().unwrap().counts();
    let by_entity: Vec<f64> = entity.iter().map(|&c| weight(c, re.sigma2_u())).collect();
    let by_time: Vec<f64> = time
        .iter()
        .map(|&c| weight(c, re.sigma2_lambda().unwrap()))
        .collect();
    assert_all(re.theta_by_entity(), &by_entity, 1e-14, "entity");
    assert_all(re.theta_by_time().unwrap(), &by_time, 1e-14, "time");
    assert_eq!(re.df_resid(), 19 - 2);
}

#[test]
fn swapping_the_effects_leaves_the_estimates_unchanged() {
    let kept = rows();
    let c = two_way_columns();
    let pick = |v: &[f64]| kept.iter().map(|&r| v[r]).collect::<Vec<_>>();
    let labels = |v: &[String]| kept.iter().map(|&r| v[r].clone()).collect::<Vec<_>>();
    let swapped = ReInput::from_columns(
        &pick(&c.y),
        &[pick(&c.x1), pick(&x2_values())],
        strings(&["x1", "x2"]),
        &labels(&c.time),
        Some(&labels(&c.entity)),
        "y".into(),
    )
    .unwrap();
    for method in METHODS {
        let base = fit(
            subset_input(&kept, &["x1", "x2"], true),
            ReCovType::Classical,
            method,
        );
        let other = fit(
            ReInput::from_group_codes(
                swapped.y(),
                swapped.x(),
                swapped.x_names().to_vec(),
                GroupCodes::from_labels(&labels(&c.time)),
                Some(TimeKeys::lexicographic(labels(&c.entity))),
                "y".into(),
            )
            .unwrap(),
            ReCovType::Classical,
            method,
        );
        assert_all(
            &values(other.estimator().params()),
            &values(base.estimator().params()),
            1e-10,
            "params",
        );
        assert_all(
            &values(other.std_errors()),
            &values(base.std_errors()),
            1e-10,
            "std_errors",
        );
        assert_rel(
            other.hausman_statistic().unwrap(),
            base.hausman_statistic().unwrap(),
            1e-9,
            "hausman",
        );
    }
}

#[test]
fn cluster_and_dk_covariances_and_the_hausman_test_are_computed() {
    let input = || subset_input(&rows(), &["x1", "x2"], true);
    let c = two_way_columns();
    let entity: Vec<String> = rows().iter().map(|&r| c.entity[r].clone()).collect();
    let period: Vec<String> = rows().iter().map(|&r| c.time[r].clone()).collect();
    let cov_types = [
        ReCovType::Cluster {
            groups: Some(GroupCodes::from_labels(&entity)),
        },
        ReCovType::Dk {
            kernel: crate::shared::kernel::HacKernel::Bartlett,
            bandwidth: Some(1.0),
            time: TimeKeys::lexicographic(period),
        },
    ];
    for cov_type in cov_types {
        let re = fit(input(), cov_type, VarianceMethod::SwamyArora);
        assert!(re.std_errors()[(1, 0)] > 0.0);
        assert!(re.hausman_statistic().unwrap() >= 0.0);
        assert_eq!(re.hausman_df(), Some(2));
    }
}

#[test]
fn columns_without_two_way_within_variation_are_not_tested() {
    // `xi`（個体間でのみ）・`xt`（時点間でのみ）は2-way within変換後に0で、`z`は両次元で変動する。
    // どの分散比でも、`X̃`が識別できない列の判定が数値積分の誤差に左右されない。
    let re = fit(
        subset_input(&rows(), &["x1", "xi", "z"], true),
        ReCovType::Classical,
        VarianceMethod::WallaceHussain,
    );
    assert_eq!(re.hausman_df(), Some(2));
    let re = fit(
        subset_input(&rows(), &["xi", "xt"], true),
        ReCovType::Classical,
        VarianceMethod::WallaceHussain,
    );
    assert_eq!(re.hausman_statistic(), None);
    assert_eq!(re.r_squared_within(), 0.0);
}

#[test]
fn zero_variance_components_reduce_to_pooled_ols() {
    // グループ効果の無いデータで両方の分散が0に切り上げられると、変換は恒等になる。
    let c = two_way_columns();
    let y: Vec<f64> = rows()
        .iter()
        .map(|&r| 2.0 * c.x1[r] + 0.1 * ((r * 7) % 5) as f64)
        .collect();
    let x1: Vec<f64> = rows().iter().map(|&r| c.x1[r]).collect();
    let labels = |v: &[String]| rows().iter().map(|&r| v[r].clone()).collect::<Vec<_>>();
    let input = ReInput::from_columns(
        &y,
        std::slice::from_ref(&x1),
        strings(&["x1"]),
        &labels(&c.entity),
        Some(&labels(&c.time)),
        "y".into(),
    )
    .unwrap();
    let re = fit(input, ReCovType::Classical, VarianceMethod::SwamyArora);
    assert_eq!((re.sigma2_u(), re.sigma2_lambda()), (0.0, Some(0.0)));
    let ols_input = OlsInput::from_columns(&y, &[x1], strings(&["x1"]), true, "y".into()).unwrap();
    let ols = OlsEstimator::fit(ols_input, CovType::Classical, 0.95).unwrap();
    assert_all(
        &values(re.estimator().params()),
        &values(ols.params()),
        1e-12,
        "params",
    );
}

fn fit_with(absorption: FeAbsorption, input: ReInput) -> Result<ReEstimator, PanelError> {
    ReEstimator::fit_with_absorption(
        input,
        ReEffects::TwoWay,
        ReCovType::Classical,
        VarianceMethod::SwamyArora,
        0.95,
        &absorption,
    )
}

#[test]
fn absorption_settings_are_validated_and_non_convergence_names_the_regression() {
    let input = || subset_input(&rows(), &["x1"], true);
    let invalid = FeAbsorption {
        max_iter: 0,
        ..FeAbsorption::default()
    };
    assert!(matches!(
        fit_with(invalid, input()),
        Err(PanelError::InvalidMaxIter { .. })
    ));
    let invalid = FeAbsorption {
        tol: 0.0,
        ..FeAbsorption::default()
    };
    // バランスパネルでは使わないが、値の範囲は検査する。
    assert!(matches!(
        fit_with(invalid, two_way_input(&["x1"])),
        Err(PanelError::InvalidTol { .. })
    ));
    let one_pass = FeAbsorption {
        max_iter: 1,
        ..FeAbsorption::default()
    };
    let report = fit_with(one_pass, input()).unwrap_err().report();
    assert_eq!(report.code(), ErrorCode::AbsorptionNotConverged);
    assert_eq!(
        report.stage(),
        Some(&Stage::VarianceComponentWithinRegression)
    );
}

#[test]
fn more_than_3000_levels_in_the_smaller_dimension_are_rejected() {
    // 3001個体・3001時点の鎖（どの水準も2行）。射影の前に弾くので速い。
    let levels = 3001;
    let entity: Vec<String> = (0..levels)
        .flat_map(|i| [i, i])
        .map(|i| format!("e{i:05}"))
        .collect();
    let time: Vec<String> = (0..levels)
        .flat_map(|i| [i, (i + 1) % levels])
        .map(|t| format!("t{t:05}"))
        .collect();
    let x: Vec<f64> = (0..2 * levels).map(|i| (i as f64).sin()).collect();
    let input = ReInput::from_columns(
        &x,
        std::slice::from_ref(&x),
        strings(&["x1"]),
        &entity,
        Some(&time),
        "y".into(),
    )
    .unwrap();
    assert_eq!(
        fit_with(FeAbsorption::default(), input).unwrap_err(),
        PanelError::TwoWayRandomEffectsDimensionTooLarge {
            column: "time".to_string(),
            n_levels: levels,
            max_levels: 3000,
        }
    );
}

#[test]
fn effects_that_define_the_same_groups_make_the_moment_equations_singular() {
    // 個体と時点が同じ区分（各4行の8グループ）だと、2つの効果の分散を分けられない。
    let labels: Vec<String> = (0..32).map(|i| format!("g{}", i / 4)).collect();
    let x: Vec<f64> = (0..32).map(|i| (i as f64 * 0.9).sin()).collect();
    let y: Vec<f64> = (0..32).map(|i| (i as f64 * 2.3 + 1.0).cos()).collect();
    for method in METHODS {
        let input = ReInput::from_columns(
            &y,
            std::slice::from_ref(&x),
            strings(&["x1"]),
            &labels,
            Some(&labels),
            "y".into(),
        )
        .unwrap();
        let err = ReEstimator::fit_with_variance_method(
            input,
            ReEffects::TwoWay,
            ReCovType::Classical,
            method,
            0.95,
        )
        .unwrap_err();
        assert_eq!(
            err,
            PanelError::VarianceComponentsMomentsSingular {
                method: method.as_str()
            }
        );
    }
}
