use super::*;
use crate::iv::two_sls::TwoSlsEstimator;
use crate::shared::inference::StatDist;
use crate::shared::overid_kind::OverIdKind;

#[test]
fn liml_exposes_the_metadata_of_an_over_identified_fit() {
    let est = fit(input(), KClassSpec::Liml, CovType::Classical);

    assert!(est.kappa() > 1.0, "kappa={}", est.kappa());
    assert_eq!(est.nobs(), N);
    assert_eq!(est.k(), 4);
    assert_eq!(est.df_resid(), N - 4);
    assert_eq!(est.df_model(), 3);
    assert_eq!(est.param_names(), ["const", "x1", "e1", "e2"]);
    assert_eq!(est.dep_var_name(), "y");
    assert_eq!(est.stat_dist(), StatDist::T { df: N - 4 });
    assert_eq!(est.wald_df(), Some((3, N - 4)));
    assert_eq!(est.hac_bandwidth_used(), None);
    assert_eq!(est.n_clusters(), None);
    assert_eq!(est.weak_instrument_f_statistics().len(), 2);
    assert_eq!(est.overid_kind(), Some(OverIdKind::Sargan));
    assert_eq!(est.overid_df(), Some(1));
    assert!(est.overid_statistic().unwrap() >= 0.0);
    assert!(est.overid_p_value().is_some());
    assert_eq!(est.wu_hausman_df(), Some((2, N - 6)));
}

#[test]
fn wu_hausman_does_not_depend_on_the_estimator() {
    let two_sls = TwoSlsEstimator::fit(input(), CovType::Hc1, 0.95).unwrap();
    for spec in [
        KClassSpec::Liml,
        KClassSpec::Fuller { alpha: 1.0 },
        KClassSpec::Fixed { kappa: 0.0 },
    ] {
        let est = fit(input(), spec, CovType::Hc1);
        assert_eq!(est.wu_hausman_statistic(), two_sls.wu_hausman_statistic());
        assert_eq!(est.wu_hausman_p_value(), two_sls.wu_hausman_p_value());
        assert_eq!(
            est.weak_instrument_f_statistics(),
            two_sls.weak_instrument_f_statistics()
        );
    }
}

#[test]
fn fuller_subtracts_alpha_over_the_residual_degrees_of_freedom_of_the_first_stage() {
    let liml = fit(input(), KClassSpec::Liml, CovType::Classical);
    for alpha in [1.0, 4.0] {
        let fuller = fit(input(), KClassSpec::Fuller { alpha }, CovType::Classical);
        // `l`は`[const, x1, z1, z2, z3]`の5列。
        assert_close(
            fuller.kappa(),
            liml.kappa() - alpha / ((N - 5) as f64),
            1e-15,
            "kappa",
        );
    }
}

#[test]
fn a_given_kappa_is_used_as_is_and_has_no_overidentification_test() {
    let est = fit(
        input(),
        KClassSpec::Fixed { kappa: 0.5 },
        CovType::Classical,
    );

    assert_eq!(est.kappa(), 0.5);
    assert_eq!(est.overid_kind(), None);
    assert_eq!(est.overid_statistic(), None);
    assert_eq!(est.overid_p_value(), None);
    assert_eq!(est.overid_df(), None);
}

#[test]
fn just_identified_liml_is_2sls() {
    for cov_type in all_cov_types() {
        let liml = fit(input_with(2, None), KClassSpec::Liml, cov_type.clone());
        let two_sls = TwoSlsEstimator::fit(input_with(2, None), cov_type, 0.95).unwrap();

        assert_eq!(liml.kappa(), 1.0);
        assert_eq!(liml.overid_statistic(), None);
        assert_columns_close(liml.params(), two_sls.params(), 1e-12, "params");
        assert_columns_close(liml.cov_params(), two_sls.cov_params(), 1e-12, "cov_params");
    }
}

/// 整数の重みは行の複製と同じ（`κ_LIML`は比なので複製で変わらない）。
#[test]
fn integer_weights_equal_replicated_rows() {
    let weights: Vec<f64> = (0..N).map(|i| (i % 3 + 1) as f64).collect();
    let c = columns();
    let replicate = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .zip(&weights)
            .flat_map(|(&value, &w)| std::iter::repeat_n(value, w as usize))
            .collect()
    };
    let replicated = Columns {
        y: replicate(&c.y),
        x1: replicate(&c.x1),
        endog: c.endog.iter().map(|v| replicate(v)).collect(),
        z: c.z.iter().map(|v| replicate(v)).collect(),
    };

    let weighted = fit(
        input_with(3, Some(&weights)),
        KClassSpec::Liml,
        CovType::Classical,
    );
    let unweighted = fit(
        input_from(&replicated, 3, None),
        KClassSpec::Liml,
        CovType::Classical,
    );

    assert_close(weighted.kappa(), unweighted.kappa(), 1e-12, "kappa");
    assert_columns_close(weighted.params(), unweighted.params(), 1e-10, "params");
}
