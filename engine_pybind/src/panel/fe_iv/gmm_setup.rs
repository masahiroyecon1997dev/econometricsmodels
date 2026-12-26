//! `estimator="gmm"`のときの、`engine::panel::fe_iv::gmm::FeGmmType`の組み立てと、`c_stat`の重み。
//!
//! `iv/common/gmm_setup.rs`に対応する。重みの種類は`FeWeightType`（`hac`を型で持たない）。重みが`cluster`の
//! ときは`cluster`列が必須で、`effects`の列では補わない。欠落は`check_fe_iv_options`がデータを読む前に
//! 弾く（`FeWeightType::Cluster`の`groups`は必須なので、ここでも同じエラーを備えとして持つ）。

use engine::panel::common::PanelError;
use engine::panel::fe_iv::gmm::{CueSettings, FeGmmType, FeWeightType};
use engine::shared::error::ClusterSetting;
use polars::prelude::DataFrame;
use pyo3::PyResult;

use super::option_values::{GmmKind, OptionValues, WeightKind};
use super::options::FEIVOptions;
use crate::panel::common::panel_error_to_pyerr;
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::extract_optional_cluster_groups;

/// `gmm_max_iter`・`gmm_tol`の実効既定値（`IVOptions`と同じ。`FEIVOptions`の既定値は`None`のため、使われる
/// モード（`gmm_type="iterated"`・`"cue"`）でここに解決する）。
const DEFAULT_GMM_MAX_ITER: i64 = 100;
const DEFAULT_GMM_TOL: f64 = 1e-6;

/// 反復の上限と許容誤差（指定が無ければ実効既定値）。範囲（負値を含む）の検査はengineの`fit`が行う。
fn iteration_settings(options: &FEIVOptions) -> (i64, f64) {
    (
        options.gmm_max_iter.unwrap_or(DEFAULT_GMM_MAX_ITER),
        options.gmm_tol.unwrap_or(DEFAULT_GMM_TOL),
    )
}

/// `gmm_type`・重み・反復の設定を`FeGmmType`にする。`entity_name`（`effects`の1つ目の列名）は、重みが
/// `cluster`で`cluster`列が無いときのエラーの案内に載せる。
pub(super) fn resolve_gmm_type(
    df: &DataFrame,
    options: &FEIVOptions,
    values: &OptionValues,
    entity_name: &str,
) -> PyResult<FeGmmType> {
    let weight = || -> PyResult<FeWeightType> {
        Ok(match values.weight {
            WeightKind::Classical => FeWeightType::Classical,
            WeightKind::Robust => FeWeightType::Robust,
            WeightKind::Cluster => FeWeightType::Cluster {
                groups: extract_optional_cluster_groups(
                    df,
                    options.cluster.as_deref(),
                    ColumnSource::new("cluster", "data"),
                )?
                .ok_or_else(|| {
                    panel_error_to_pyerr(PanelError::ClusterColumnRequired {
                        setting: ClusterSetting::GmmWeightType,
                        example: entity_name.to_string(),
                    })
                })?,
            },
        })
    };
    Ok(match values.gmm_type {
        GmmKind::OneStep => FeGmmType::OneStep,
        GmmKind::TwoStep => FeGmmType::TwoStep { weight: weight()? },
        GmmKind::Iterated => {
            let (max_iter, tol) = iteration_settings(options);
            FeGmmType::Iterated {
                weight: weight()?,
                max_iter,
                tol,
            }
        }
        GmmKind::Cue => {
            let (max_iter, tol) = iteration_settings(options);
            FeGmmType::Cue {
                weight: weight()?,
                max_iter,
                tol,
            }
        }
    })
}

/// `c_stat`の重み: `two_step`・`iterated`・`cue`は`fit()`の重み、重み行列を持たない`one_step`は`Classical`。
/// `gmm_type`を値で受けて重みを移す（`Cluster`の`GroupCodes`は行数に比例するので複製しない）。
pub(super) fn c_statistic_weight(gmm_type: FeGmmType) -> FeWeightType {
    match gmm_type {
        FeGmmType::TwoStep { weight }
        | FeGmmType::Iterated { weight, .. }
        | FeGmmType::Cue { weight, .. } => weight,
        FeGmmType::OneStep => FeWeightType::Classical,
    }
}

/// `c_stat`をCUE版にする設定: `gmm_type="cue"`のときだけ、`fit()`と同じ`gmm_max_iter`・`gmm_tol`。
/// `c_statistic_weight`が`gmm_type`を移す前に呼ぶ。
pub(super) fn c_statistic_cue(gmm_type: &FeGmmType) -> Option<CueSettings> {
    match gmm_type {
        FeGmmType::Cue { max_iter, tol, .. } => Some(CueSettings {
            max_iter: *max_iter,
            tol: *tol,
        }),
        _ => None,
    }
}

/// `estimator="2sls"`の`c_stat`が受け付ける`cov_type`（エラーの`allowed`に載せる）。重みの対応は
/// `FeWeightType::for_cov_type`。
pub(super) const C_STATISTIC_2SLS_COV_TYPES: [&str; 5] =
    ["classical", "hc1", "hc2", "hc3", "cluster"];

#[cfg(test)]
mod tests {
    use super::super::option_values::parse_option_values;
    use super::*;
    use engine::panel::fe::FeAbsorption;
    use engine::shared::group_codes::GroupCodes;
    use polars::df;

    /// `estimator="gmm"`のオプション（`cov_type`は`cluster`）。`gmm_type`・`gmm_weight_type`・反復の設定は
    /// 呼び出し側が上書きする。
    fn gmm_options() -> FEIVOptions {
        FEIVOptions {
            estimator: "gmm".to_string(),
            cov_type: "cluster".to_string(),
            confidence_level: 0.95,
            cluster: None,
            dk_time: None,
            dk_bandwidth: None,
            dk_kernel: None,
            gmm_type: None,
            gmm_weight_type: None,
            gmm_max_iter: None,
            gmm_tol: None,
            raise_on_non_convergence: None,
            tol: FeAbsorption::default().tol,
            max_iter: 10000,
            windmeijer: false,
        }
    }

    /// `cluster`列を持つデータ。
    fn frame() -> DataFrame {
        df!("cluster" => ["x", "y", "x", "y"]).unwrap()
    }

    fn cluster() -> GroupCodes {
        GroupCodes::from_labels_without_keys(&["x", "y", "x", "y"].map(String::from))
    }

    fn resolve(options: &FEIVOptions) -> PyResult<FeGmmType> {
        let values = parse_option_values(options).unwrap();
        resolve_gmm_type(&frame(), options, &values, "id")
    }

    /// 重みが`cluster`で、`cluster`列を指定した`gmm`のオプション。
    fn cluster_weight_options() -> FEIVOptions {
        FEIVOptions {
            cluster: Some("cluster".to_string()),
            gmm_weight_type: Some("cluster".to_string()),
            ..gmm_options()
        }
    }

    #[test]
    fn the_default_is_two_step_with_the_classical_weight() {
        // `gmm_type`・`gmm_weight_type`を指定しないと、2段階・`classical`の重みになる。
        assert_eq!(
            resolve(&gmm_options()).unwrap(),
            FeGmmType::TwoStep {
                weight: FeWeightType::Classical
            }
        );
    }

    #[test]
    fn the_cluster_weight_uses_the_cluster_column() {
        assert_eq!(
            resolve(&cluster_weight_options()).unwrap(),
            FeGmmType::TwoStep {
                weight: FeWeightType::Cluster { groups: cluster() }
            }
        );
    }

    #[test]
    fn the_cluster_weight_without_a_cluster_column_is_an_error() {
        let options = FEIVOptions {
            cluster: None,
            ..cluster_weight_options()
        };
        assert!(resolve(&options).is_err());
    }

    #[test]
    fn classical_and_robust_weights_need_no_cluster_column() {
        for (name, expected) in [
            ("classical", FeWeightType::Classical),
            ("robust", FeWeightType::Robust),
        ] {
            let options = FEIVOptions {
                gmm_weight_type: Some(name.to_string()),
                ..gmm_options()
            };
            assert_eq!(
                resolve(&options).unwrap(),
                FeGmmType::TwoStep { weight: expected }
            );
        }
    }

    #[test]
    fn one_step_has_no_weight() {
        let options = FEIVOptions {
            gmm_type: Some("one_step".to_string()),
            ..gmm_options()
        };
        assert_eq!(resolve(&options).unwrap(), FeGmmType::OneStep);
    }

    #[test]
    fn iterated_defaults_to_one_hundred_iterations_and_a_tolerance_of_one_millionth() {
        let options = FEIVOptions {
            gmm_type: Some("iterated".to_string()),
            ..gmm_options()
        };
        assert_eq!(
            resolve(&options).unwrap(),
            FeGmmType::Iterated {
                weight: FeWeightType::Classical,
                max_iter: DEFAULT_GMM_MAX_ITER,
                tol: DEFAULT_GMM_TOL,
            }
        );
        assert_eq!((DEFAULT_GMM_MAX_ITER, DEFAULT_GMM_TOL), (100, 1e-6));
    }

    #[test]
    fn iterated_takes_the_explicit_iteration_settings() {
        let options = FEIVOptions {
            gmm_type: Some("iterated".to_string()),
            gmm_weight_type: Some("robust".to_string()),
            gmm_max_iter: Some(7),
            gmm_tol: Some(1e-9),
            ..gmm_options()
        };
        assert_eq!(
            resolve(&options).unwrap(),
            FeGmmType::Iterated {
                weight: FeWeightType::Robust,
                max_iter: 7,
                tol: 1e-9,
            }
        );
    }

    #[test]
    fn cue_uses_the_default_iteration_settings_and_explicit_values() {
        let options = FEIVOptions {
            gmm_type: Some("cue".to_string()),
            gmm_weight_type: Some("robust".to_string()),
            ..gmm_options()
        };
        assert_eq!(
            resolve(&options).unwrap(),
            FeGmmType::Cue {
                weight: FeWeightType::Robust,
                max_iter: DEFAULT_GMM_MAX_ITER,
                tol: DEFAULT_GMM_TOL,
            }
        );
        let options = FEIVOptions {
            gmm_max_iter: Some(9),
            gmm_tol: Some(1e-8),
            ..options
        };
        assert_eq!(
            resolve(&options).unwrap(),
            FeGmmType::Cue {
                weight: FeWeightType::Robust,
                max_iter: 9,
                tol: 1e-8,
            }
        );
    }

    #[test]
    fn c_statistic_is_computed_with_the_cue_only_for_a_cue_fit() {
        let cue = FeGmmType::Cue {
            weight: FeWeightType::Robust,
            max_iter: 9,
            tol: 1e-8,
        };
        assert_eq!(
            c_statistic_cue(&cue),
            Some(CueSettings {
                max_iter: 9,
                tol: 1e-8
            })
        );
        assert_eq!(c_statistic_weight(cue), FeWeightType::Robust);
        assert_eq!(c_statistic_cue(&FeGmmType::OneStep), None);
        assert_eq!(
            c_statistic_cue(&FeGmmType::Iterated {
                weight: FeWeightType::Classical,
                max_iter: 5,
                tol: 1e-6
            }),
            None
        );
    }

    #[test]
    fn the_range_of_gmm_max_iter_is_left_to_the_engine() {
        // 3未満・上限超過（負値を含む）の検査はengineが行う（`FeGmmEstimator`の`fit`）。ここでは値をそのまま渡す。
        let options = FEIVOptions {
            gmm_type: Some("iterated".to_string()),
            gmm_weight_type: Some("robust".to_string()),
            gmm_max_iter: Some(0),
            ..gmm_options()
        };
        assert_eq!(
            resolve(&options).unwrap(),
            FeGmmType::Iterated {
                weight: FeWeightType::Robust,
                max_iter: 0,
                tol: DEFAULT_GMM_TOL,
            }
        );
    }

    #[test]
    fn a_negative_gmm_max_iter_is_left_to_the_engine() {
        // 負値も`i64`のままengineへ渡し、範囲違反は`fit`が報告する（`confidence_level`の次の順位）。
        let options = FEIVOptions {
            gmm_type: Some("iterated".to_string()),
            gmm_weight_type: Some("robust".to_string()),
            gmm_max_iter: Some(-1),
            ..gmm_options()
        };
        assert_eq!(
            resolve(&options).unwrap(),
            FeGmmType::Iterated {
                weight: FeWeightType::Robust,
                max_iter: -1,
                tol: DEFAULT_GMM_TOL,
            }
        );
    }

    #[test]
    fn c_statistic_weight_follows_the_fit_and_falls_back_to_classical() {
        assert_eq!(
            c_statistic_weight(FeGmmType::OneStep),
            FeWeightType::Classical
        );
        assert_eq!(
            c_statistic_weight(FeGmmType::TwoStep {
                weight: FeWeightType::Robust
            }),
            FeWeightType::Robust
        );
        assert_eq!(
            c_statistic_weight(FeGmmType::Iterated {
                weight: FeWeightType::Classical,
                max_iter: 5,
                tol: 1e-6
            }),
            FeWeightType::Classical
        );
    }
}
