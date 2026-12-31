//! 説明変数の無いモデル（切片だけ）と級内相関`icc`のテスト。

use crate::panel::common::PanelError;
use crate::panel::common::cluster_on_entity;
use crate::panel::re::ReCovType;
use crate::panel::re::ReEffects;
use crate::panel::re::ReEstimator;
use crate::panel::re::ReInput;
use crate::panel::re::VarianceMethod;
use crate::panel::re::test_support::*;

/// 3個体×4期のバランスパネル。個体平均は2.5・5.5・10.5。
const BALANCED_Y: [f64; 12] = [
    1.0, 3.0, 2.0, 4.0, 5.0, 4.0, 7.0, 6.0, 9.0, 12.0, 10.0, 11.0,
];

fn balanced_input(with_time: bool) -> ReInput {
    let entity = strings(&["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]);
    let time = strings(&["1", "2", "3", "4", "1", "2", "3", "4", "1", "2", "3", "4"]);
    ReInput::from_columns(
        &BALANCED_Y,
        &[],
        vec![],
        &entity,
        with_time.then_some(&time),
        "y".to_string(),
    )
    .unwrap()
}

#[test]
fn balanced_one_way_null_model_matches_the_anova_estimator() {
    // バランスの1-wayで切片だけのモデルは、一元配置の分散分析の推定量になる:
    // σ_ε² = MSW、σ_u² = (MSB - MSW) / T、切片は全体平均、標準誤差はsqrt(MSB / n)。
    let re = ReEstimator::fit(
        balanced_input(false),
        ReEffects::OneWay,
        ReCovType::Classical,
        0.95,
    )
    .unwrap();

    let grand_mean = BALANCED_Y.iter().sum::<f64>() / 12.0;
    let mut ssw = 0.0;
    let mut ssb = 0.0;
    for group in BALANCED_Y.chunks(4) {
        let mean = group.iter().sum::<f64>() / 4.0;
        ssw += group.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
        ssb += 4.0 * (mean - grand_mean).powi(2);
    }
    let msw = ssw / 9.0;
    let msb = ssb / 2.0;
    let sigma2_u = (msb - msw) / 4.0;

    assert_rel(re.sigma2_eps(), msw, 1e-12, "sigma2_eps");
    assert_rel(re.sigma2_u(), sigma2_u, 1e-12, "sigma2_u");
    assert_rel(
        *re.estimator().params().get(0, 0),
        grand_mean,
        1e-12,
        "const",
    );
    assert_rel(*re.std_errors().get(0, 0), (msb / 12.0).sqrt(), 1e-12, "se");
    let icc = re.icc().unwrap();
    assert_rel(icc, sigma2_u / (sigma2_u + msw), 1e-12, "icc");
}

#[test]
fn null_model_has_no_slope_statistics() {
    for (effects, with_time) in [(ReEffects::OneWay, false), (ReEffects::TwoWay, true)] {
        let re = ReEstimator::fit(
            balanced_input(with_time),
            effects,
            ReCovType::Classical,
            0.95,
        )
        .unwrap();

        assert_eq!(re.estimator().input().param_names(), ["const"]);
        assert_eq!(re.df_model(), 1);
        assert_eq!(re.df_resid(), 11);
        assert_eq!(re.f_statistic(), None);
        assert_eq!(re.f_p_value(), None);
        assert_eq!(re.f_df(), None);
        assert_eq!(re.hausman_statistic(), None);
        assert_eq!(re.hausman_df(), None);
        assert_eq!(re.r_squared_within(), 0.0);
        assert_eq!(re.r_squared_between(), 0.0);
        assert_eq!(re.r_squared_overall(), 0.0);
    }
}

#[test]
fn null_model_is_estimated_for_every_cov_type() {
    let time = strings(&["1", "2", "3", "4", "1", "2", "3", "4", "1", "2", "3", "4"]);
    for (name, cov_type) in all_cov_types(&time) {
        let input = balanced_input(false);
        let cov_type = cluster_on_entity(cov_type, input.entity_codes());
        let re = ReEstimator::fit(input, ReEffects::OneWay, cov_type, 0.95)
            .unwrap_or_else(|err| panic!("{name}: {err}"));
        let se = *re.std_errors().get(0, 0);
        assert!(se.is_finite() && se > 0.0, "{name}: {se}");
    }
}

#[test]
fn icc_is_zero_when_the_entity_variance_is_clipped_to_zero() {
    // 個体平均がすべて同じなので、σ_u²の推定値は負になり0に切り上げる。
    let entity = strings(&["a", "a", "b", "b", "c", "c"]);
    let y = [1.0, 3.0, 3.0, 1.0, 0.0, 4.0];
    let input = ReInput::from_columns(&y, &[], vec![], &entity, None, "y".to_string()).unwrap();

    let re = ReEstimator::fit(input, ReEffects::OneWay, ReCovType::Classical, 0.95).unwrap();

    assert_eq!(re.sigma2_u(), 0.0);
    assert_eq!(re.icc(), Some(0.0));
}

#[test]
fn icc_is_none_for_two_way_null_models_and_for_models_with_regressors() {
    let two_way = ReEstimator::fit(
        balanced_input(true),
        ReEffects::TwoWay,
        ReCovType::Classical,
        0.95,
    )
    .unwrap();
    assert_eq!(two_way.icc(), None);

    let with_regressors = ReEstimator::fit(
        time_invariant_input(&["x1", "x2"]),
        ReEffects::OneWay,
        ReCovType::Classical,
        0.95,
    )
    .unwrap();
    assert_eq!(with_regressors.icc(), None);
}

#[test]
fn every_variance_method_estimates_an_unbalanced_two_way_null_model() {
    // 不均衡の2-wayは、内部FE（交互射影）と対称平方根の経路を`x`が空のまま通る。
    // このモデルでは3つの推定法の分散成分が一致する。
    let entity = strings(&["a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d"]);
    let time = strings(&["1", "2", "3", "1", "2", "3", "1", "2", "3", "1", "2"]);
    let y = [1.0, 3.0, 2.0, 4.0, 5.5, 4.0, 7.0, 6.0, 9.5, 12.0, 10.0];
    let fit = |method| {
        let input =
            ReInput::from_columns(&y, &[], vec![], &entity, Some(&time), "y".to_string()).unwrap();
        ReEstimator::fit_with_variance_method(
            input,
            ReEffects::TwoWay,
            ReCovType::Classical,
            method,
            0.95,
        )
        .unwrap()
    };
    let base = fit(VarianceMethod::SwamyArora);

    for method in [VarianceMethod::WallaceHussain, VarianceMethod::Amemiya] {
        let re = fit(method);
        assert_rel(re.sigma2_eps(), base.sigma2_eps(), 1e-10, "sigma2_eps");
        assert_close(re.sigma2_u(), base.sigma2_u(), 1e-10, "sigma2_u");
        assert_close(
            re.sigma2_lambda().unwrap(),
            base.sigma2_lambda().unwrap(),
            1e-10,
            "sigma2_lambda",
        );
        assert_eq!(re.icc(), None);
    }
}

#[test]
fn null_model_rejects_an_outcome_constant_within_every_entity() {
    // `σ_ε² = 0`になり級内相関が常に1になる入力は、どの推定法でも拒否する。
    let entity = strings(&["a", "a", "b", "b", "c", "c"]);
    let y = [1.0, 1.0, 2.0, 2.0, 5.0, 5.0];

    for method in [
        VarianceMethod::SwamyArora,
        VarianceMethod::WallaceHussain,
        VarianceMethod::Amemiya,
    ] {
        let input = ReInput::from_columns(&y, &[], vec![], &entity, None, "y".to_string()).unwrap();
        let result = ReEstimator::fit_with_variance_method(
            input,
            ReEffects::OneWay,
            ReCovType::Classical,
            method,
            0.95,
        );
        assert!(
            matches!(result, Err(PanelError::OutcomeConstantWithinEntity { .. })),
            "{method:?}: {result:?}"
        );
    }
}
