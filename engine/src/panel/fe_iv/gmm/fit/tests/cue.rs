//! 連続更新GMM（`FeGmmType::Cue`）。共有の核（`shared::gmm_cue`）の数式は`shared`側のテストが見るので、
//! ここは固定効果つきの配線（within変換後の行列で呼ぶ・`s_scale`・C統計量・検証）を確かめる。

use super::{
    STRUCTURES, entity_cluster_weight, entity_labels, fit, input_spec, model, one_way_input,
    two_step, unbalanced_rows,
};
use crate::panel::common::PanelError;
use crate::panel::fe::{FeAbsorption, FeCovType, FeEffects};
use crate::panel::fe_iv::gmm::{
    CStatisticTarget, CueSettings, FeGmmEstimator, FeGmmType, FeWeightType, fe_gmm_c_statistic,
};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

fn cue(weight: FeWeightType) -> FeGmmType {
    FeGmmType::Cue {
        weight,
        max_iter: 100,
        tol: 1e-6,
    }
}

fn weights() -> Vec<(&'static str, FeWeightType)> {
    vec![
        ("classical", FeWeightType::Classical),
        ("robust", FeWeightType::Robust),
        ("cluster", entity_cluster_weight()),
    ]
}

/// どの固定効果の構造・重みでも収束し、係数・標準誤差が有限になる。
#[test]
fn cue_converges_with_finite_inference_for_every_structure_and_weight() {
    within_timeout(NUMERIC_TEST_LIMIT, "cue_converges", || {
        for structure in STRUCTURES {
            for (label, weight) in weights() {
                // 不均衡パネルは行を取り除くので、クラスターのコードも同じ行から作る。
                let weight = match (&weight, structure) {
                    (FeWeightType::Cluster { .. }, "two_way_unbalanced") => {
                        let labels = entity_labels();
                        let kept: Vec<String> = unbalanced_rows()
                            .into_iter()
                            .map(|r| labels[r].clone())
                            .collect();
                        FeWeightType::Cluster {
                            groups: GroupCodes::from_labels_without_keys(&kept),
                        }
                    }
                    _ => weight,
                };
                let (input, effects) = model(structure);
                let estimator = fit(input, effects, cue(weight))
                    .unwrap_or_else(|e| panic!("{structure}/{label}: {e:?}"));
                assert!(estimator.converged(), "{structure}/{label}");
                for j in 0..estimator.params().nrows() {
                    assert!(
                        estimator.params().get(j, 0).is_finite(),
                        "{structure}/{label}"
                    );
                    assert!(
                        estimator.std_errors().get(j, 0).is_finite(),
                        "{structure}/{label}"
                    );
                }
            }
        }
    });
}

/// 丁度識別は最適化せず1段階GMM（2SLS）の解を返す（`n_iter = 2`、`converged`、Hansen Jなし）。
#[test]
fn cue_equals_one_step_when_just_identified() {
    within_timeout(NUMERIC_TEST_LIMIT, "cue_just_identified", || {
        let (input, effects) = model("just_identified");
        let cue_fit = fit(input, effects, cue(FeWeightType::Robust)).unwrap();
        let (input, effects) = model("just_identified");
        let one_step = fit(input, effects, FeGmmType::OneStep).unwrap();
        for j in 0..one_step.params().nrows() {
            let (a, b) = (*cue_fit.params().get(j, 0), *one_step.params().get(j, 0));
            assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} vs {b}");
        }
        assert_eq!((cue_fit.n_iter(), cue_fit.converged()), (2, true));
        assert_eq!(cue_fit.hansen_j_statistic(), None);
    });
}

/// CUEとの2段階GMMのHansen Jはどちらも有限で非負、自由度が同じ（`J`の尺度が違う`S`で測るので、
/// 値の大小は比べない。`J(β̂_cue) ≤ J(β̂_two_step)`の確認は`shared::gmm_cue`のテスト）。
#[test]
fn cue_and_two_step_hansen_j_are_finite_non_negative_with_the_same_degrees_of_freedom() {
    within_timeout(NUMERIC_TEST_LIMIT, "cue_j_finite", || {
        for (label, weight) in weights() {
            let (input, effects) = model("one_way");
            let cue_fit = fit(input, effects, cue(weight.clone())).unwrap();
            let (input, effects) = model("one_way");
            let two = fit(input, effects, two_step(weight)).unwrap();
            let (j_cue, j_two) = (
                cue_fit.hansen_j_statistic().unwrap(),
                two.hansen_j_statistic().unwrap(),
            );
            assert!(j_cue.is_finite() && j_cue >= 0.0, "{label}");
            assert!(j_two.is_finite() && j_two >= 0.0, "{label}");
            assert_eq!(cue_fit.hansen_j_df(), two.hansen_j_df(), "{label}");
        }
    });
}

/// CUE版のC統計量: 非負で、除外操作変数だけを検定するとき`J_e`は`fit()`のHansen Jと一致する
/// （どちらも`s_scale`を同じ倍率で掛ける）。
#[test]
fn cue_c_statistic_is_non_negative_and_ties_to_the_fit() {
    within_timeout(NUMERIC_TEST_LIMIT, "cue_c_statistic", || {
        let settings = CueSettings {
            max_iter: 100,
            tol: 1e-6,
        };
        for (label, weight) in weights() {
            let (input, effects) = model("one_way");
            let target = CStatisticTarget {
                endog: vec![],
                instruments: vec![1],
            };
            let c = fe_gmm_c_statistic(
                &input,
                effects,
                &FeAbsorption::default(),
                &target,
                &weight,
                Some(settings),
            )
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            assert!(c.statistic >= 0.0 && c.statistic.is_finite(), "{label}");
            let fitted = fit(input, effects, cue(weight)).unwrap();
            let j = fitted.hansen_j_statistic().unwrap();
            assert!(
                (c.j_with_tested - j).abs() <= 1e-8 * j.abs().max(1.0),
                "{label}: {} vs {j}",
                c.j_with_tested
            );
        }
    });
}

/// `max_iter`・`tol`は`Iterated`と同じ範囲を検証する。
#[test]
fn cue_validates_max_iter_and_tol() {
    for invalid in [0_i64, 1, 2, 10_001, -1] {
        let err = fit(
            one_way_input(),
            FeEffects::OneWay,
            FeGmmType::Cue {
                weight: FeWeightType::Classical,
                max_iter: invalid,
                tol: 1e-6,
            },
        )
        .map(|_| ())
        .unwrap_err();
        assert_eq!(
            err,
            PanelError::Common(CommonError::InvalidGmmMaxIter { max_iter: invalid })
        );
    }
}

/// C統計量の`CueSettings`も同じ範囲を検証し、検定の対象などより先に報告する。
#[test]
fn cue_c_statistic_validates_the_settings_before_anything_else() {
    let c_statistic = |max_iter: i64, tol: f64| {
        let (input, effects) = model("one_way");
        // 空の検定対象（それ自体がエラー）でも、設定値のエラーが先になる。
        fe_gmm_c_statistic(
            &input,
            effects,
            &FeAbsorption::default(),
            &CStatisticTarget::default(),
            &FeWeightType::Robust,
            Some(CueSettings { max_iter, tol }),
        )
        .unwrap_err()
    };
    assert_eq!(
        c_statistic(-1, 1e-6),
        PanelError::Common(CommonError::InvalidGmmMaxIter { max_iter: -1 })
    );
    assert_eq!(
        c_statistic(100, 0.0),
        PanelError::Common(CommonError::InvalidGmmTol { gmm_tol: 0.0 })
    );
}

/// 収束しないとき、既定は`GmmNonConvergence`、`raise_on_non_convergence = false`なら`converged() == false`。
#[test]
fn cue_non_convergence_is_raised_or_returned() {
    within_timeout(NUMERIC_TEST_LIMIT, "cue_non_convergence", || {
        let tight = || FeGmmType::Cue {
            weight: FeWeightType::Robust,
            max_iter: 3,
            tol: 1e-300,
        };
        let make = || input_spec(&super::all_rows(), &[entity_labels()], 1, 1, 2);
        let raised = FeGmmEstimator::fit(
            make(),
            FeEffects::OneWay,
            tight(),
            true,
            FeCovType::Classical,
            0.95,
        )
        .map(|_| ())
        .unwrap_err();
        assert!(
            matches!(
                raised,
                PanelError::Common(CommonError::GmmNonConvergence { .. })
            ),
            "{raised:?}"
        );
        let returned = FeGmmEstimator::fit(
            make(),
            FeEffects::OneWay,
            tight(),
            false,
            FeCovType::Classical,
            0.95,
        )
        .unwrap();
        assert!(!returned.converged());
    });
}
