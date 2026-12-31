//! Windmeijer（2005）補正（`fit_with_windmeijer`）のテスト。補正の代数そのものの検証（有限差分の
//! オラクル）は`shared/gmm_windmeijer.rs`にあり、ここは`fit`への配線（点推定・Hansen Jが変わらない、
//! 丁度識別で補正が0、`cov_type`との対応、全体Wald、適用できない組み合わせの拒否）を確かめる。

use crate::iv::common::IvError;
use crate::iv::common::IvEstimate;
use crate::iv::common::IvInput;
use crate::iv::gmm::GmmEstimator;
use crate::iv::gmm::GmmType;
use crate::iv::gmm::WeightType;
use crate::iv::gmm::test_support::*;
use crate::linear::ols::CovType;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;

/// 16観測・定数項あり・内生変数1個。`n_instruments`が1なら丁度識別、2なら過剰識別。
fn input(n_instruments: usize) -> IvInput {
    let (y, x_endog, z1, z2) = heteroskedastic_test_columns();
    let (instruments, names) = if n_instruments == 1 {
        (vec![z1], vec!["z1".to_string()])
    } else {
        (vec![z1, z2], vec!["z1".to_string(), "z2".to_string()])
    };
    IvInput::from_columns(
        &y,
        &[],
        vec![],
        std::slice::from_ref(&x_endog),
        vec!["endog1".to_string()],
        &instruments,
        names,
        true,
        "y".to_string(),
    )
    .unwrap()
}

fn groups() -> Option<GroupCodes> {
    Some(GroupCodes::from_labels_without_keys(&labelled_groups(
        16, 4, "g",
    )))
}

fn hac_time_order() -> Vec<f64> {
    (0..16).map(|i| i as f64).collect()
}

/// 補正が定義される`(重み, 対応する cov_type)`。
fn matching_settings() -> Vec<(WeightType, CovType)> {
    vec![
        (WeightType::Robust, CovType::Hc0),
        (WeightType::Robust, CovType::Hc1),
        (
            WeightType::Cluster { groups: groups() },
            CovType::Cluster { groups: groups() },
        ),
        (
            WeightType::Hac {
                kernel: HacKernel::Bartlett,
                bandwidth: Some(2.0),
                time_order: hac_time_order(),
            },
            CovType::Hac {
                kernel: HacKernel::Bartlett,
                bandwidth: Some(2.0),
                time_order: hac_time_order(),
            },
        ),
    ]
}

fn fit(
    n_instruments: usize,
    weight: &WeightType,
    cov_type: &CovType,
    windmeijer: bool,
) -> Result<GmmEstimator, IvError> {
    let gmm_type = GmmType::TwoStep {
        weight: weight.clone(),
    };
    if windmeijer {
        GmmEstimator::fit_with_windmeijer(
            input(n_instruments),
            gmm_type,
            true,
            cov_type.clone(),
            0.95,
        )
    } else {
        GmmEstimator::fit(input(n_instruments), gmm_type, true, cov_type.clone(), 0.95)
    }
}

/// 補正は分散だけを変える: 点推定・Hansen J・反復の回数は補正の有無で同じで、`windmeijer()`が立つ。
#[test]
fn windmeijer_changes_only_the_covariance() {
    for (weight, cov_type) in matching_settings() {
        let plain = fit(2, &weight, &cov_type, false).unwrap();
        let corrected = fit(2, &weight, &cov_type, true).unwrap();
        assert!(!plain.windmeijer() && corrected.windmeijer());
        assert_eq!(plain.params(), corrected.params());
        assert_eq!(plain.hansen_j_statistic(), corrected.hansen_j_statistic());
        assert_eq!(
            plain.wu_hausman_statistic(),
            corrected.wu_hausman_statistic()
        );
        assert_eq!(plain.n_iter(), corrected.n_iter());
        assert_ne!(plain.cov_params(), corrected.cov_params(), "{weight:?}");
    }
}

/// 丁度識別では`D = 0`で、補正済みの分散は補正なしの一般形のサンドイッチと同じ値になる
/// （`Ω̂`と`S`が同じ残差・同じ小標本補正の対応で一致するため）。
#[test]
fn windmeijer_equals_the_uncorrected_sandwich_when_just_identified() {
    for (weight, cov_type) in matching_settings() {
        let plain = fit(1, &weight, &cov_type, false).unwrap();
        let corrected = fit(1, &weight, &cov_type, true).unwrap();
        let (a, b) = (plain.cov_params(), corrected.cov_params());
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                let scale = a.get(r, c).abs().max(1e-12);
                assert!(
                    (*a.get(r, c) - *b.get(r, c)).abs() <= 1e-8 * scale,
                    "{weight:?} {cov_type:?} ({r},{c}): {} vs {}",
                    a.get(r, c),
                    b.get(r, c)
                );
            }
        }
    }
}

/// 標準誤差・z統計量・全体Waldは補正済みの分散から作られる（傾きが1つなので`Wald = z²`）。
#[test]
fn inference_and_the_overall_wald_use_the_corrected_covariance() {
    for (weight, cov_type) in matching_settings() {
        let fitted = fit(2, &weight, &cov_type, true).unwrap();
        let cov = fitted.cov_params();
        for i in 0..2 {
            let expected = cov.get(i, i).sqrt();
            assert!((*fitted.std_errors().get(i, 0) - expected).abs() <= 1e-12 * expected);
        }
        let z = *fitted.test_stats().get(1, 0);
        let wald = fitted.wald_statistic().unwrap();
        assert!(
            (wald - z * z).abs() <= 1e-8 * wald,
            "{weight:?}: {wald} vs {}",
            z * z
        );
    }
}

/// 小標本補正は`cov_type`に従う: `Hc1`の分散は`Hc0`の`n/(n-k)`倍、クラスター数・ラグ数も
/// `cov_type`側の値が結果に出る。
#[test]
fn small_sample_factor_follows_cov_type() {
    let hc0 = fit(2, &WeightType::Robust, &CovType::Hc0, true).unwrap();
    let hc1 = fit(2, &WeightType::Robust, &CovType::Hc1, true).unwrap();
    let ratio = 16.0 / 14.0;
    for r in 0..2 {
        for c in 0..2 {
            let expected = ratio * *hc0.cov_params().get(r, c);
            assert!((*hc1.cov_params().get(r, c) - expected).abs() <= 1e-10 * expected.abs());
        }
    }
    let (weight, cov_type) = matching_settings().remove(2);
    assert_eq!(
        fit(2, &weight, &cov_type, true).unwrap().n_clusters(),
        Some(4)
    );
    let (weight, cov_type) = matching_settings().remove(3);
    assert_eq!(
        fit(2, &weight, &cov_type, true)
            .unwrap()
            .hac_bandwidth_used(),
        Some(2.0)
    );
}

/// 適用できない組み合わせは、Rust APIの誤用として`INTERNAL_ERROR`で推定の前に拒否する
/// （利用者向けの検証は`engine_pybind`）。
#[test]
fn inapplicable_settings_are_rejected_as_internal_errors() {
    let robust = || GmmType::TwoStep {
        weight: WeightType::Robust,
    };
    let other_groups = Some(GroupCodes::from_labels_without_keys(&labelled_groups(
        16, 8, "h",
    )));
    let cases: Vec<(GmmType, CovType)> = vec![
        (GmmType::OneStep, CovType::Hc0),
        (
            GmmType::Iterated {
                weight: WeightType::Robust,
                max_iter: 10,
                tol: 1e-6,
            },
            CovType::Hc0,
        ),
        (
            GmmType::TwoStep {
                weight: WeightType::Classical,
            },
            CovType::Classical,
        ),
        (robust(), CovType::Classical),
        (robust(), CovType::Hc2),
        (robust(), CovType::Hc3),
        (robust(), CovType::Cluster { groups: groups() }),
        (
            GmmType::TwoStep {
                weight: WeightType::Cluster { groups: groups() },
            },
            CovType::Cluster {
                groups: other_groups,
            },
        ),
        (
            GmmType::TwoStep {
                weight: WeightType::Hac {
                    kernel: HacKernel::Bartlett,
                    bandwidth: Some(2.0),
                    time_order: hac_time_order(),
                },
            },
            CovType::Hac {
                kernel: HacKernel::Bartlett,
                bandwidth: Some(3.0),
                time_order: hac_time_order(),
            },
        ),
    ];
    for (gmm_type, cov_type) in cases {
        let err = GmmEstimator::fit_with_windmeijer(
            input(2),
            gmm_type.clone(),
            true,
            cov_type.clone(),
            0.95,
        )
        .unwrap_err();
        assert!(
            matches!(err, IvError::Common(CommonError::Internal { .. })),
            "{gmm_type:?} {cov_type:?}: {err:?}"
        );
    }
}
