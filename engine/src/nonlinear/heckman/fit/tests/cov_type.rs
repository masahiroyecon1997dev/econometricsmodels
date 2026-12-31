//! `cov_type`別の共分散の性質（参照値との照合は`reference.rs`）。

use super::*;
use crate::nonlinear::common::{CovType, MleFitOptions};
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::nonlinear::heckman::test_support::input_from;
use crate::nonlinear::probit::{ProbitEstimator, ProbitInput};
use crate::shared::group_codes::GroupCodes;

fn data() -> Data {
    generate(ORDINARY.seed, ORDINARY.n, ORDINARY.true_rho, true)
}

fn fit(cov_type: HeckmanCovType) -> HeckmanEstimator {
    let mut fit_options = options();
    fit_options.cov_type = cov_type;
    HeckmanEstimator::fit(input(&data(), true), fit_options).unwrap()
}

/// 行番号を`g`で割った余りのクラスター。
fn labels(n: usize, g: usize) -> GroupCodes {
    let labels: Vec<String> = (0..n).map(|i| (i % g).to_string()).collect();
    GroupCodes::from_labels(&labels)
}

fn cluster(g: usize) -> HeckmanCovType {
    HeckmanCovType::Cluster {
        groups: Some(labels(ORDINARY.n, g)),
    }
}

/// `actual`の共分散が`base`の`factor`倍であること（対角の大きさに対する相対誤差）。
fn assert_scaled(actual: &HeckmanEstimator, base: &HeckmanEstimator, factor: f64) {
    let p = base.params().len();
    for i in 0..p {
        for j in 0..p {
            let scale = factor * base.std_errors()[i] * base.std_errors()[j];
            let expected = factor * *base.cov_params().get(i, j);
            let got = *actual.cov_params().get(i, j);
            assert!(
                (got - expected).abs() <= 1e-12 * scale,
                "cov[{i},{j}]: {got} vs {expected}"
            );
        }
    }
    let wald = base.wald_statistic() / factor;
    assert!((actual.wald_statistic() - wald).abs() <= 1e-10 * wald);
}

#[test]
fn cov_type_changes_the_inference_but_not_the_estimates() {
    let classical = fit(HeckmanCovType::Classical);
    for cov_type in [HeckmanCovType::Hc0, HeckmanCovType::Hc1, cluster(15)] {
        let robust = fit(cov_type);
        assert_eq!(robust.params(), classical.params());
        assert_eq!(robust.sigma(), classical.sigma());
        assert_eq!(robust.rho(), classical.rho());
        assert_ne!(robust.std_errors(), classical.std_errors());
        // 選択バイアスの検定は、同じ共分散の`β_λ`のz統計量。
        assert_eq!(
            robust.selection_bias_statistic(),
            robust.params()[6] / robust.std_errors()[6]
        );
        for i in 0..7 {
            assert_eq!(robust.std_errors()[i], robust.cov_params().get(i, i).sqrt());
            for j in 0..7 {
                let scale = robust.std_errors()[i] * robust.std_errors()[j];
                let asymmetry = *robust.cov_params().get(i, j) - *robust.cov_params().get(j, i);
                assert!(asymmetry.abs() <= 1e-12 * scale, "cov[{i},{j}]");
            }
        }
    }
}

/// `hc1`は`hc0`の`n/(n-k)`倍（`n`は全行数、`k`は両方の式の全パラメータ数）。
#[test]
fn hc1_scales_hc0_by_all_rows_and_all_parameters() {
    let factor = 200.0 / (200.0 - 7.0);
    assert_scaled(&fit(HeckmanCovType::Hc1), &fit(HeckmanCovType::Hc0), factor);
}

/// 1行1クラスターは、`hc0`の`G/(G-1)·(n-1)/(n-k)`倍。
#[test]
fn singleton_clusters_reduce_to_the_scaled_hc0() {
    let factor = (200.0 / 199.0) * (199.0 / 193.0);
    assert_scaled(&fit(cluster(200)), &fit(HeckmanCovType::Hc0), factor);
}

/// 選択式のブロックは、`hc0`なら単独のProbitと一致する。`hc1`・`cluster`は、小標本補正の`k`が
/// 選択式の列数（3）ではなく全パラメータ数（7）になる分だけ大きい。
#[test]
fn selection_block_relates_to_a_standalone_probit() {
    let d = data();
    let probit = |cov_type| {
        ProbitEstimator::fit(
            ProbitInput::from_columns(
                &d.s,
                &[d.x1.clone(), d.z1.clone()],
                vec!["x1".to_string(), "z1".to_string()],
                true,
                "s".to_string(),
            )
            .unwrap(),
            MleFitOptions {
                solver: SolverType::Newton,
                max_iter: 100,
                tol: 1e-10,
                raise_on_non_convergence: true,
                cov_type,
                confidence_level: 0.95,
            },
        )
        .unwrap()
    };
    let groups = CovType::Cluster {
        groups: Some(labels(ORDINARY.n, 15)),
    };
    for (heckman_type, probit_type, ratio) in [
        (HeckmanCovType::Hc0, CovType::Hc0, 1.0),
        (HeckmanCovType::Hc1, CovType::Hc1, 197.0 / 193.0),
        (cluster(15), groups, 197.0 / 193.0),
    ] {
        let est = fit(heckman_type);
        let probit = probit(probit_type);
        for i in 0..3 {
            for j in 0..3 {
                let scale = (probit.cov_params().get(i, i) * probit.cov_params().get(j, j)).sqrt();
                let expected = ratio * *probit.cov_params().get(i, j);
                let got = *est.cov_params().get(3 + i, 3 + j);
                assert!(
                    (got - expected).abs() <= 1e-10 * ratio * scale,
                    "selection cov[{i},{j}]: {got} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn an_intercept_only_outcome_equation_has_robust_errors_but_no_wald_test() {
    let d = data();
    for cov_type in [HeckmanCovType::Hc0, cluster(2)] {
        let mut fit_options = options();
        fit_options.cov_type = cov_type;
        let est = HeckmanEstimator::fit(
            input_from(
                d.y.clone(),
                &[],
                d.s.clone(),
                &[("x1", &d.x1), ("z1", &d.z1)],
                true,
            ),
            fit_options,
        )
        .unwrap();
        assert!(est.std_errors().iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(est.wald_statistic().is_nan());
    }
}

/// 選択式だけの説明変数に大きな定数を足しても、切片以外の係数と標準誤差は変わらない。元の尺度の
/// `V_γ`を使って2段目の分散を作ると、平均が標準偏差の`1e9`倍で標準誤差が桁違いになる。
#[test]
fn a_large_mean_of_a_selection_regressor_does_not_lose_precision() {
    let d = data();
    // `2^-20`の倍数にすると、`2^30`を足しても丸めが入らない。
    let grid = (2.0_f64).powi(20);
    let z1: Vec<f64> = d.z1.iter().map(|v| (v * grid).round() / grid).collect();
    let shifted: Vec<f64> = z1.iter().map(|v| v + (2.0_f64).powi(30)).collect();
    let fit_with = |z1: &[f64], cov_type: HeckmanCovType| {
        let mut fit_options = options();
        fit_options.cov_type = cov_type;
        let input = input_from(
            d.y.clone(),
            &[("x1", &d.x1), ("x2", &d.x2)],
            d.s.clone(),
            &[("x1", &d.x1), ("z1", z1)],
            true,
        );
        HeckmanEstimator::fit(input, fit_options).unwrap()
    };
    for cov_type in [
        HeckmanCovType::Classical,
        HeckmanCovType::Hc0,
        HeckmanCovType::Hc1,
        cluster(15),
    ] {
        let base = fit_with(&z1, cov_type.clone());
        let moved = fit_with(&shifted, cov_type.clone());
        // 並びは`[const, x1, x2, 選択式のconst, x1, z1, λ]`。切片（0・3）は平行移動で変わる。
        let slopes = [1, 2, 4, 5, 6];
        for i in slopes {
            for j in slopes {
                // 0に近い要素があるので、対角の大きさを尺度にする。
                let scale = base.std_errors()[i] * base.std_errors()[j];
                let (a, b) = (*moved.cov_params().get(i, j), *base.cov_params().get(i, j));
                assert!(
                    (a - b).abs() <= 1e-8 * scale,
                    "{cov_type:?} cov[{i},{j}]: {a} vs {b}"
                );
            }
            for (what, a, b) in [
                ("param", moved.params()[i], base.params()[i]),
                ("std_error", moved.std_errors()[i], base.std_errors()[i]),
            ] {
                assert!(
                    (a - b).abs() <= 1e-8 * b.abs(),
                    "{cov_type:?} {what}[{i}]: {a} vs {b}"
                );
            }
        }
    }
}
