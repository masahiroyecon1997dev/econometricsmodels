//! `cov_type`に追従する過剰識別検定。
//!
//! 独立な確かめ方は2つ:
//! - **ダミー変数を明示した2SLSのscore検定**（Wooldridge, 1995）: 再推定をせず、追加の操作変数の
//!   残差と構造残差の積のスコアから組む。within変換も`shared::gmm_overid`も通らない。ロバストな重みは
//!   `(n − neffects)/n`を掛け、クラスターは掛けない。
//! - **固定効果つきGMM**: 同じ重みの2段階GMM（1段階目がFE-2SLS）のHansen Jと一致する。
//!
//! `cov_type=Classical`のSarganは`sargan.rs`。

use faer::Mat;
use faer::Side;
use faer::prelude::Solve;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use super::{all_rows, entity_labels, fit, input_spec, third_labels, time_labels};
use crate::panel::common::TimeKeys;
use crate::panel::fe::{FeCovType, FeEffects};
use crate::panel::fe_iv::common::test_support::dummies;
use crate::panel::fe_iv::common::{FeIvInput, RoleColumns};
use crate::panel::fe_iv::gmm::{FeGmmEstimator, FeGmmType, FeWeightType};
use crate::panel::fe_iv::two_sls::FeTwoSlsEstimator;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;
use crate::shared::least_squares::least_squares;
use crate::shared::overid_kind::OverIdKind;

const RTOL: f64 = 1e-8;

/// 過剰識別の入力（外生変数・内生変数・操作変数の数）。
const OVER_IDENTIFIED: [(usize, usize, usize); 4] = [(1, 1, 2), (1, 1, 3), (0, 2, 3), (2, 1, 3)];

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= RTOL * expected.abs().max(1e-12),
        "{label}: {actual} vs {expected}"
    );
}

struct Structure {
    name: &'static str,
    rows: Vec<usize>,
    dimensions: Vec<Vec<String>>,
    effects: FeEffects,
}

fn structures() -> Vec<Structure> {
    let unbalanced: Vec<usize> = all_rows()
        .into_iter()
        .filter(|r| ![3, 17, 22, 30].contains(r))
        .collect();
    let structure = |name, rows: &[usize], dimensions, effects| Structure {
        name,
        rows: rows.to_vec(),
        dimensions,
        effects,
    };
    vec![
        structure(
            "1-way",
            &all_rows(),
            vec![entity_labels()],
            FeEffects::OneWay,
        ),
        structure(
            "1-way unbalanced",
            &unbalanced,
            vec![entity_labels()],
            FeEffects::OneWay,
        ),
        structure(
            "2-way",
            &all_rows(),
            vec![entity_labels(), time_labels()],
            FeEffects::TwoWay,
        ),
        structure(
            "2-way unbalanced",
            &unbalanced,
            vec![entity_labels(), time_labels()],
            FeEffects::TwoWay,
        ),
        structure(
            "3-way",
            &all_rows(),
            vec![entity_labels(), time_labels(), third_labels()],
            FeEffects::MultiWay,
        ),
    ]
}

fn mat(columns: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(columns[0].len(), columns.len(), |i, j| columns[j][i])
}

/// ダミー変数を明示した2SLSのscore検定の統計量と、ダミーの数。追加の操作変数（後ろの
/// `len(instruments) − len(x_endog)`本）を`X̂`に回帰した残差`r`と構造残差`e`の積`s_i = e_i r_i`から
/// `(Σs)'S⁻¹(Σs)`を作る。`S`は`group`が`None`なら`Σ s_i s_i'`、`Some`ならグループごとの和の外積。
fn dummy_score_statistic(input: &FeIvInput, group: Option<&GroupCodes>) -> (f64, usize) {
    let n = input.nobs();
    let d = dummies(input.index().effect_codes());
    let (k_exog, k_endog) = (input.k_exog(), input.k_endog());
    let q = input.k_instruments() - k_endog;

    let mut x: Vec<Vec<f64>> = input.x_exog().to_vec();
    x.extend(input.x_endog().iter().cloned());
    x.extend(d.iter().cloned());
    let mut z: Vec<Vec<f64>> = input.x_exog().to_vec();
    z.extend(input.instruments().iter().cloned());
    z.extend(d.iter().cloned());

    let z_mat = mat(&z);
    let mut x_hat = x.clone();
    for j in 0..k_endog {
        let first = least_squares(&z_mat, &mat(&[input.x_endog()[j].clone()])).unwrap();
        let fitted = &z_mat * &first.params;
        x_hat[k_exog + j] = (0..n).map(|i| *fitted.get(i, 0)).collect();
    }
    let x_hat = mat(&x_hat);
    let y = mat(&[input.y().to_vec()]);
    let beta = least_squares(&x_hat, &y).unwrap().params;
    let e = &y - &mat(&x) * &beta;

    let extra: Vec<Vec<f64>> = input.instruments()[k_endog..].to_vec();
    let residuals: Vec<Mat<f64>> = extra
        .iter()
        .map(|column| {
            least_squares(&x_hat, &mat(std::slice::from_ref(column)))
                .unwrap()
                .residuals
        })
        .collect();
    let score = Mat::from_fn(n, q, |i, a| *e.get(i, 0) * *residuals[a].get(i, 0));

    let rows = group.map_or(n, GroupCodes::n_groups);
    let mut summed = Mat::<f64>::zeros(rows, q);
    for i in 0..n {
        let g = group.map_or(i, |codes| codes.codes()[i]);
        for a in 0..q {
            *summed.get_mut(g, a) += *score.get(i, a);
        }
    }
    let s = summed.transpose() * &summed;
    let total = Mat::from_fn(q, 1, |a, _| (0..n).map(|i| *score.get(i, a)).sum());
    let solved = s.llt(Side::Lower).unwrap().solve(&total);
    let quad = total.transpose() * &solved;
    (*quad.get(0, 0), d.len())
}

/// `cluster`の列にする、行を絞った入力のグループ。
fn picked(labels: &[String], rows: &[usize]) -> GroupCodes {
    let picked: Vec<String> = rows.iter().map(|&r| labels[r].clone()).collect();
    GroupCodes::from_labels(&picked)
}

fn clustered_by(groups: GroupCodes) -> FeCovType {
    FeCovType::Cluster {
        groups: Some(groups),
    }
}

fn check_statistic(estimator: &FeTwoSlsEstimator, expected: f64, df: usize, label: &str) {
    let statistic = estimator.overid_statistic().unwrap();
    assert_close(statistic, expected, label);
    assert_eq!(estimator.overid_df(), Some(df), "{label}");
    let p = ChiSquared::new(df as f64).unwrap().sf(statistic);
    assert!(
        (estimator.overid_p_value().unwrap() - p).abs() < 1e-12,
        "{label}"
    );
}

#[test]
fn robust_and_cluster_match_the_score_test_on_the_dummy_variables() {
    for Structure {
        name,
        rows,
        dimensions,
        effects,
    } in structures()
    {
        for spec @ (k_exog, k_endog, k_inst) in OVER_IDENTIFIED {
            let make = || input_spec(&rows, &dimensions, k_exog, k_endog, k_inst);
            let df = k_inst - k_endog;
            let n = rows.len() as f64;

            let (score, n_dummies) = dummy_score_statistic(&make(), None);
            let expected = score * (n - n_dummies as f64) / n;
            let robust = fit(make(), effects, FeCovType::Hc1).unwrap();
            check_statistic(&robust, expected, df, &format!("{name} {spec:?} hc1"));

            let entity = picked(&entity_labels(), &rows);
            let (score, _) = dummy_score_statistic(&make(), Some(&entity));
            let clustered = fit(make(), effects, clustered_by(entity)).unwrap();
            check_statistic(&clustered, score, df, &format!("{name} {spec:?} cluster"));
        }
    }
}

#[test]
fn equals_the_two_step_fe_gmm_hansen_j_of_the_same_weight() {
    for Structure {
        name,
        rows,
        dimensions,
        effects,
    } in structures()
    {
        for spec @ (k_exog, k_endog, k_inst) in OVER_IDENTIFIED {
            let make = || input_spec(&rows, &dimensions, k_exog, k_endog, k_inst);
            let entity = picked(&entity_labels(), &rows);
            for (cov_type, weight) in [
                (FeCovType::Hc1, FeWeightType::Robust),
                (
                    clustered_by(entity.clone()),
                    FeWeightType::Cluster {
                        groups: entity.clone(),
                    },
                ),
            ] {
                let label = format!("{name} {spec:?} {weight:?}");
                let gmm = FeGmmEstimator::fit(
                    make(),
                    effects,
                    FeGmmType::TwoStep { weight },
                    true,
                    FeCovType::Classical,
                    0.95,
                )
                .unwrap();
                let two_sls = fit(make(), effects, cov_type).unwrap();
                assert_close(
                    two_sls.overid_statistic().unwrap(),
                    gmm.hansen_j_statistic().unwrap(),
                    &label,
                );
                assert_eq!(two_sls.overid_df(), gmm.hansen_j_df(), "{label}");
            }
        }
    }
}

/// `Hc2`・`Hc3`は`Hc1`と同じ検定（重みの`S`にHCの補正は入れない）。`Classical`のSarganとは異なる。
#[test]
fn hc_variants_share_one_statistic_that_differs_from_sargan() {
    let make = || input_spec(&all_rows(), &[entity_labels()], 1, 1, 3);
    let statistic = |cov_type| {
        fit(make(), FeEffects::OneWay, cov_type)
            .unwrap()
            .overid_statistic()
            .unwrap()
    };
    let hc1 = statistic(FeCovType::Hc1);
    assert_eq!(statistic(FeCovType::Hc2), hc1);
    assert_eq!(statistic(FeCovType::Hc3), hc1);
    assert!((statistic(FeCovType::Classical) - hc1).abs() > 1e-6 * hc1);
}

/// 種類は統計量を作る分岐に従う（`Classical`はSargan、`Hc1`〜`Hc3`・`Cluster`はHansen J）。
/// 統計量が`None`（`Dk`）なら種類も`None`。
#[test]
fn kind_follows_the_test_that_computes_the_statistic() {
    let make = || input_spec(&all_rows(), &[entity_labels()], 1, 1, 3);
    let kind = |cov_type| {
        fit(make(), FeEffects::OneWay, cov_type)
            .unwrap()
            .overid_kind()
    };
    assert_eq!(kind(FeCovType::Classical), Some(OverIdKind::Sargan));
    for cov_type in [
        FeCovType::Hc1,
        FeCovType::Hc2,
        FeCovType::Hc3,
        clustered_by(picked(&entity_labels(), &all_rows())),
    ] {
        assert_eq!(kind(cov_type), Some(OverIdKind::HansenJ));
    }
    assert_eq!(kind(dk()), None);
}

fn dk() -> FeCovType {
    FeCovType::Dk {
        kernel: HacKernel::Bartlett,
        bandwidth: None,
        time: TimeKeys::lexicographic(time_labels()),
    }
}

/// `Dk`は重みを持たないので、過剰識別でも検定しない（推定は成功する）。
#[test]
fn is_none_for_driscoll_kraay() {
    let estimator = fit(
        input_spec(&all_rows(), &[entity_labels()], 1, 1, 3),
        FeEffects::OneWay,
        dk(),
    )
    .unwrap();
    assert_eq!(estimator.overid_statistic(), None);
    assert_eq!(estimator.overid_p_value(), None);
    assert_eq!(estimator.overid_df(), None);
}

#[test]
fn is_none_when_just_identified_or_without_endogenous_variables_for_every_cov_type() {
    let entity = || picked(&entity_labels(), &all_rows());
    for (k_exog, k_endog, k_inst) in [(1, 1, 1), (0, 2, 2), (1, 0, 2)] {
        let input = || {
            let base = input_spec(&all_rows(), &[entity_labels()], k_exog, 2, 3);
            FeIvInput::from_group_codes(
                base.y(),
                "y".to_string(),
                RoleColumns {
                    names: base.x_exog_names().to_vec(),
                    columns: base.x_exog(),
                },
                RoleColumns {
                    names: base.x_endog_names()[..k_endog].to_vec(),
                    columns: &base.x_endog()[..k_endog],
                },
                RoleColumns {
                    names: base.instrument_names()[..k_inst].to_vec(),
                    columns: &base.instruments()[..k_inst],
                },
                vec![entity()],
            )
            .unwrap()
        };
        for cov_type in [
            FeCovType::Classical,
            FeCovType::Hc1,
            FeCovType::Hc3,
            clustered_by(entity()),
            dk(),
        ] {
            let estimator = fit(input(), FeEffects::OneWay, cov_type).unwrap();
            let label = format!("{k_exog}/{k_endog}/{k_inst}");
            assert_eq!(estimator.overid_statistic(), None, "{label}");
            assert_eq!(estimator.overid_p_value(), None, "{label}");
            assert_eq!(estimator.overid_df(), None, "{label}");
        }
    }
}

/// クラスター数`G`が全操作変数の数`l`より少ないと`S`が必ず特異になるので`None`（`fit`は成功する）。
/// `G = l`は定義できる。`third`は3水準。
#[test]
fn cluster_is_none_below_the_instrument_count_and_defined_at_it() {
    let third = || picked(&third_labels(), &all_rows());
    // l = 1 + 3 = 4 > G = 3。
    let below = fit(
        input_spec(&all_rows(), &[entity_labels()], 1, 1, 3),
        FeEffects::OneWay,
        clustered_by(third()),
    )
    .unwrap();
    assert_eq!(below.overid_statistic(), None);
    assert_eq!(below.overid_p_value(), None);
    assert_eq!(below.overid_df(), None);

    // l = 1 + 2 = 3 = G。
    let make = || input_spec(&all_rows(), &[entity_labels()], 1, 1, 2);
    let at = fit(make(), FeEffects::OneWay, clustered_by(third())).unwrap();
    let (score, _) = dummy_score_statistic(&make(), Some(&third()));
    check_statistic(&at, score, 1, "G = l");
}

/// 外生変数がほぼ共線（`x2 = x1 + 1e-7·ノイズ`）でクラスター重みの`S`がほぼ特異になる入力。
/// 2SLSの`fit`は成功し、過剰識別検定だけが`None`になる。ロバストな重み（`Hc1`）は計算できる。
#[test]
fn near_singular_cluster_weight_degrades_to_none_without_failing_fit() {
    const N: usize = 60;
    let column = |f: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..N).map(f).collect() };
    let x1 = column(&|i| ((i * 7) % 13) as f64 - 6.0);
    let x2 = column(&|i| x1[i] + 1e-7 * (((i * 5) % 11) as f64 - 5.0));
    let z1 = column(&|i| ((i * 3) % 7) as f64 - 3.0);
    let z2 = column(&|i| ((i * 11) % 9) as f64 - 4.0);
    let z3 = column(&|i| ((i * 2) % 5) as f64 - 2.0);
    let endog =
        column(&|i| 0.8 * z1[i] + 0.5 * z2[i] + 0.3 * z3[i] + 0.4 * x1[i] + (i as f64 * 1.7).sin());
    let y = column(&|i| 2.0 * x1[i] + 3.0 * x2[i] + 1.5 * endog[i] + (i as f64 * 2.9).cos());
    let codes = |n_groups: usize| {
        GroupCodes::from_labels(
            &(0..N)
                .map(|i| (i % n_groups).to_string())
                .collect::<Vec<_>>(),
        )
    };
    let input = || {
        FeIvInput::from_group_codes(
            &y,
            "y".to_string(),
            RoleColumns {
                names: vec!["x1".to_string(), "x2".to_string()],
                columns: &[x1.clone(), x2.clone()],
            },
            RoleColumns {
                names: vec!["endog".to_string()],
                columns: std::slice::from_ref(&endog),
            },
            RoleColumns {
                names: vec!["z1".to_string(), "z2".to_string(), "z3".to_string()],
                columns: &[z1.clone(), z2.clone(), z3.clone()],
            },
            vec![codes(6)],
        )
        .unwrap()
    };

    let clustered = fit(input(), FeEffects::OneWay, clustered_by(codes(8))).unwrap();
    assert_eq!(clustered.overid_statistic(), None);
    assert_eq!(clustered.overid_p_value(), None);
    assert_eq!(clustered.overid_df(), None);
    assert!((0..3).all(|j| clustered.std_errors().get(j, 0).is_finite()));

    let robust = fit(input(), FeEffects::OneWay, FeCovType::Hc1).unwrap();
    assert!(robust.overid_statistic().is_some());
    assert_eq!(robust.overid_df(), Some(2));
}
