//! 連続更新GMM（`GmmType::Cue`）の`fit`を通すテスト。目的関数・勾配・最適化は`shared/gmm_cue.rs`にあり、
//! ここは配線（Hansen J・共分散・収束の扱い・検証・Windmeijerとの排他）を確かめる。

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

fn cue(weight: WeightType, max_iter: i64) -> GmmType {
    GmmType::Cue {
        weight,
        max_iter,
        tol: 1e-6,
    }
}

fn weights() -> Vec<WeightType> {
    vec![
        WeightType::Classical,
        WeightType::Robust,
        WeightType::Cluster {
            groups: Some(GroupCodes::from_labels_without_keys(&labelled_groups(
                16, 4, "g",
            ))),
        },
        WeightType::Hac {
            kernel: HacKernel::Bartlett,
            bandwidth: Some(2.0),
            time_order: (0..16).map(|i| i as f64).collect(),
        },
    ]
}

/// CUEは収束し、Hansen J・標準誤差・Waldが有限になる（全ての重みの種類）。
#[test]
fn fit_converges_with_finite_inference() {
    for weight in weights() {
        let two = GmmEstimator::fit(
            input(2),
            GmmType::TwoStep {
                weight: weight.clone(),
            },
            true,
            CovType::Classical,
            0.95,
        )
        .unwrap();
        let fitted =
            GmmEstimator::fit(input(2), cue(weight.clone(), 100), true, CovType::Hc1, 0.95)
                .unwrap();
        assert!(fitted.converged(), "{weight:?}");
        assert!(fitted.n_iter() >= 1, "{weight:?}");
        let j = fitted.hansen_j_statistic().unwrap();
        assert!(j.is_finite() && j >= 0.0, "{weight:?}: {j}");
        assert!(two.hansen_j_statistic().unwrap().is_finite());
        assert!(fitted.std_errors().get(0, 0).is_finite());
        assert!(fitted.wald_statistic().unwrap().is_finite());
    }
}

/// 丁度識別ではCUEは最適化せず、2SLSと同じ点推定・`n_iter = 2`・収束で、Hansen Jは`None`。
#[test]
fn fit_equals_two_sls_when_just_identified() {
    let two = GmmEstimator::fit(input(1), GmmType::OneStep, true, CovType::Hc0, 0.95).unwrap();
    for weight in weights() {
        let fitted =
            GmmEstimator::fit(input(1), cue(weight.clone(), 100), true, CovType::Hc0, 0.95);
        let fitted = match fitted {
            Ok(fitted) => fitted,
            // クラスター数が重み行列の次元に足りない設定は検証で弾かれる（丁度識別は`G <= l`）。
            Err(IvError::Common(CommonError::InsufficientClustersForWeightMatrix { .. })) => {
                continue;
            }
            Err(other) => panic!("{weight:?}: {other:?}"),
        };
        for r in 0..two.params().nrows() {
            let (a, b) = (*two.params().get(r, 0), *fitted.params().get(r, 0));
            assert!(
                (a - b).abs() <= 1e-9 * a.abs().max(1.0),
                "{weight:?}: {a} vs {b}"
            );
        }
        assert_eq!(fitted.n_iter(), 2);
        assert!(fitted.converged());
        assert_eq!(fitted.hansen_j_statistic(), None);
    }
}

/// `max_iter`が小さいと未収束で、`raise_on_non_convergence`が`true`なら`GmmNonConvergence`、
/// `false`なら`converged = false`の結果を返す。
#[test]
fn fit_handles_non_convergence_like_iterated_gmm() {
    let weight = WeightType::Robust;
    let raised = GmmEstimator::fit(input(2), cue(weight.clone(), 3), true, CovType::Hc0, 0.95);
    assert!(
        matches!(
            raised,
            Err(IvError::Common(CommonError::GmmNonConvergence { .. }))
        ),
        "{:?}",
        raised.map(|f| f.n_iter())
    );
    let relaxed = GmmEstimator::fit(input(2), cue(weight, 3), false, CovType::Hc0, 0.95).unwrap();
    assert!(!relaxed.converged());
}

/// `max_iter`・`tol`の範囲は`Iterated`と同じ（`max_iter`は3以上、`tol`は正の有限値）。
#[test]
fn fit_validates_max_iter_and_tol() {
    for invalid in [0_i64, 1, 2, 10_001, -1] {
        let result = GmmEstimator::fit(
            input(2),
            cue(WeightType::Robust, invalid),
            true,
            CovType::Hc0,
            0.95,
        );
        assert!(matches!(
            result,
            Err(IvError::Common(CommonError::InvalidGmmMaxIter { .. }))
        ));
    }
    for tol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        let result = GmmEstimator::fit(
            input(2),
            GmmType::Cue {
                weight: WeightType::Robust,
                max_iter: 100,
                tol,
            },
            true,
            CovType::Hc0,
            0.95,
        );
        assert!(matches!(
            result,
            Err(IvError::Common(CommonError::InvalidGmmTol { .. }))
        ));
    }
}

/// Windmeijer補正は`TwoStep`だけに定義される（`Cue`は適用できない組み合わせとして拒否）。
#[test]
fn windmeijer_is_rejected_with_cue() {
    let result = GmmEstimator::fit_with_windmeijer(
        input(2),
        cue(WeightType::Robust, 100),
        true,
        CovType::Hc0,
        0.95,
    );
    assert!(matches!(
        result,
        Err(IvError::Common(CommonError::Internal { .. }))
    ));
}

/// `weight_type()`は`Cue`の重みを返す。
#[test]
fn weight_type_getter_returns_the_cue_weight() {
    let fitted = GmmEstimator::fit(
        input(2),
        cue(WeightType::Robust, 100),
        true,
        CovType::Hc0,
        0.95,
    )
    .unwrap();
    assert_eq!(fitted.weight_type(), Some(&WeightType::Robust));
}
