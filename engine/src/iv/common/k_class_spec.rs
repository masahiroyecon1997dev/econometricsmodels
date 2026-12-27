//! k-class推定量（LIML・Fuller・κ指定）の設定。

use super::error::IvError;

/// k-classのどのκを使うか。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KClassSpec {
    /// LIML（κはデータから求める最小固有値）。
    Liml,
    /// Fuller修正LIML: `κ = κ_LIML − alpha/(n − l)`（`l`は全操作変数の数）。
    Fuller { alpha: f64 },
    /// 利用者が指定するκ（`0`はOLS、`1`は2SLS）。
    Fixed { kappa: f64 },
}

impl KClassSpec {
    /// 値の範囲を検査する。データは見ない。
    ///
    /// # Errors
    /// - `Fuller`の`alpha`が有限の正の値でない: `IvError::InvalidFullerAlpha`
    /// - `Fixed`の`kappa`が有限の0以上の値でない: `IvError::InvalidKappa`
    pub fn validate(&self) -> Result<(), IvError> {
        match *self {
            Self::Liml => Ok(()),
            Self::Fuller { alpha } => {
                if alpha.is_finite() && alpha > 0.0 {
                    Ok(())
                } else {
                    Err(IvError::InvalidFullerAlpha { alpha })
                }
            }
            Self::Fixed { kappa } => {
                if kappa.is_finite() && kappa >= 0.0 {
                    Ok(())
                } else {
                    Err(IvError::InvalidKappa { kappa })
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts_the_boundaries_of_the_ranges() {
        for spec in [
            KClassSpec::Liml,
            KClassSpec::Fuller { alpha: 1e-300 },
            KClassSpec::Fixed { kappa: 0.0 },
            KClassSpec::Fixed { kappa: 1e6 },
        ] {
            assert_eq!(spec.validate(), Ok(()), "{spec:?}");
        }
    }

    #[test]
    fn validate_rejects_a_fuller_alpha_that_is_not_positive_and_finite() {
        for alpha in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(
                matches!(
                    KClassSpec::Fuller { alpha }.validate(),
                    Err(IvError::InvalidFullerAlpha { .. })
                ),
                "{alpha}"
            );
        }
    }

    #[test]
    fn validate_rejects_a_kappa_that_is_negative_or_not_finite() {
        for kappa in [-1e-300, -1.0, f64::INFINITY, f64::NAN] {
            assert!(
                matches!(
                    KClassSpec::Fixed { kappa }.validate(),
                    Err(IvError::InvalidKappa { .. })
                ),
                "{kappa}"
            );
        }
    }
}
