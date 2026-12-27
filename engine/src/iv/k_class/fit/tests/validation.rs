use super::*;
use crate::shared::error::CommonError;

fn fit_err(input: IvInput, spec: KClassSpec, confidence_level: f64) -> IvError {
    KClassEstimator::fit(input, spec, CovType::Classical, confidence_level).unwrap_err()
}

#[test]
fn values_out_of_range_are_rejected() {
    assert_eq!(
        fit_err(input(), KClassSpec::Fixed { kappa: -0.5 }, 0.95),
        IvError::InvalidKappa { kappa: -0.5 }
    );
    assert_eq!(
        fit_err(input(), KClassSpec::Fuller { alpha: 0.0 }, 0.95),
        IvError::InvalidFullerAlpha { alpha: 0.0 }
    );
}

/// 検査の順は`confidence_level` → `kappa`・`fuller_alpha` → 識別（2SLS・GMMと同じ順位）。
#[test]
fn value_checks_come_after_the_confidence_level_and_before_identification() {
    assert_eq!(
        fit_err(input(), KClassSpec::Fixed { kappa: -1.0 }, 1.5),
        IvError::Common(CommonError::InvalidConfidenceLevel {
            confidence_level: 1.5
        })
    );
    assert_eq!(
        fit_err(input_with(1, None), KClassSpec::Fixed { kappa: -1.0 }, 0.95),
        IvError::InvalidKappa { kappa: -1.0 }
    );
    assert_eq!(
        fit_err(input_with(1, None), KClassSpec::Liml, 0.95),
        IvError::InsufficientInstruments {
            n_instruments: 1,
            n_endog: 2
        }
    );
}

#[test]
fn a_kappa_that_makes_the_matrix_indefinite_is_rejected() {
    assert_eq!(
        fit_err(input(), KClassSpec::Fixed { kappa: 1e6 }, 0.95),
        IvError::KappaTooLarge { kappa: 1e6 }
    );
}

#[test]
fn an_exact_structural_equation_is_a_perfect_fit() {
    let mut c = columns();
    c.y = (0..N)
        .map(|i| 1.0 + c.x1[i] + c.endog[0][i] - c.endog[1][i])
        .collect();
    for spec in [
        KClassSpec::Liml,
        KClassSpec::Fuller { alpha: 1.0 },
        KClassSpec::Fixed { kappa: 0.5 },
    ] {
        assert_eq!(
            fit_err(input_from(&c, 3, None), spec, 0.95),
            IvError::Common(CommonError::PerfectFit),
            "{spec:?}"
        );
    }
}
