use super::*;
use crate::shared::error::{CommonError, MatrixKind};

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
fn a_fuller_alpha_that_makes_kappa_negative_is_rejected() {
    // `columns()`は`l = 5`（定数・`x1`・除外操作変数3個）。
    let liml = fit(input(), KClassSpec::Liml, CovType::Classical).kappa();
    let upper = liml * ((N - 5) as f64);

    let at_the_limit = fit(
        input(),
        KClassSpec::Fuller { alpha: upper },
        CovType::Classical,
    );
    assert!((0.0..1e-12).contains(&at_the_limit.kappa()));

    let alpha = upper * (1.0 + 1e-12);
    assert_eq!(
        fit_err(input(), KClassSpec::Fuller { alpha }, 0.95),
        IvError::FullerAlphaTooLarge { alpha, upper }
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

/// `y`の平均が大きいと、丸め誤差で`[y, x_endog]`の列が厳密には従属にならない。
#[test]
fn an_exact_structural_equation_with_a_large_mean_is_a_perfect_fit() {
    let mut c = columns();
    c.y = (0..N)
        .map(|i| 1e6 + c.x1[i] + c.endog[0][i] - c.endog[1][i])
        .collect();
    for spec in [KClassSpec::Liml, KClassSpec::Fuller { alpha: 1.0 }] {
        assert_eq!(
            fit_err(input_from(&c, 3, None), spec, 0.95),
            IvError::Common(CommonError::PerfectFit),
            "{spec:?}"
        );
    }
}

/// `y`の残差が丸め誤差より大きいまま条件数だけが上限を超えると、LIMLはκを解けない（2SLSは推定できる）。
#[test]
fn a_nearly_exact_structural_equation_has_no_liml_kappa() {
    // 内生変数1個。`5e-8`は、完全フィット（`4e-8`以下）と解ける大きさ（`7e-8`以上）の間。
    let mut c = columns();
    c.endog.truncate(1);
    c.y = (0..N)
        .map(|i| 1.0 + c.x1[i] + 2.0 * c.endog[0][i] + 5e-8 * c.z[2][i] * c.z[2][i])
        .collect();
    fit(
        input_from(&c, 3, None),
        KClassSpec::Fixed { kappa: 1.0 },
        CovType::Classical,
    );
    assert_eq!(
        fit_err(input_from(&c, 3, None), KClassSpec::Liml, 0.95),
        IvError::Common(CommonError::NearSingularMatrix {
            matrix: MatrixKind::KClassMoment
        })
    );
}

/// 丸めを持ち込まず`κ_LIML = 1`を返す丁度識別では、Fullerの上限は`n − l`ちょうど。
#[test]
fn the_fuller_limit_of_a_just_identified_model_is_n_minus_l() {
    // `input_with(2, None)`は`l = 4`。
    let upper = (N - 4) as f64;
    let at_the_limit = fit(
        input_with(2, None),
        KClassSpec::Fuller { alpha: upper },
        CovType::Classical,
    );
    assert_eq!(at_the_limit.kappa(), 0.0);
    let alpha = upper + 1.0;
    assert_eq!(
        fit_err(input_with(2, None), KClassSpec::Fuller { alpha }, 0.95),
        IvError::FullerAlphaTooLarge { alpha, upper }
    );
}
