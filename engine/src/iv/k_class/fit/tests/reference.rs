//! 閉形式・独立再計算・他の推定量との照合。参照実装（linearmodels・ivreg2r）との照合は`tests/iv/`。

use super::*;
use crate::iv::gmm::GmmEstimator;
use crate::iv::two_sls::TwoSlsEstimator;
use crate::shared::gmm_iteration::GmmType;
use crate::shared::gmm_weight::WeightType;
use faer::Side;
use faer::prelude::Solve;

fn inverse(m: &Mat<f64>) -> Mat<f64> {
    m.partial_piv_lu()
        .solve(Mat::<f64>::identity(m.nrows(), m.ncols()))
}

/// `[const, x1, e1, e2]`と`[const, x1, z1, z2, z3]`と`y`。
fn matrices() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let c = columns();
    let x = Mat::from_fn(N, 4, |i, j| match j {
        0 => 1.0,
        1 => c.x1[i],
        _ => c.endog[j - 2][i],
    });
    let z = Mat::from_fn(N, 5, |i, j| match j {
        0 => 1.0,
        1 => c.x1[i],
        _ => c.z[j - 2][i],
    });
    let y = Mat::from_fn(N, 1, |i, _| c.y[i]);
    (x, z, y)
}

/// `M = I − X(X'X)⁻¹X'`（n×n）。
fn annihilator(x: &Mat<f64>) -> Mat<f64> {
    let projection = x * inverse(&(x.transpose() * x)) * x.transpose();
    Mat::<f64>::identity(x.nrows(), x.nrows()) - projection
}

/// `n×n`の`M_Z`から正規方程式をそのまま解く（実装の直交座標を通らない）。
/// 戻り値は`(β, H⁻¹, X̂, e)`。
fn brute_force(kappa: f64) -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
    let (x, z, y) = matrices();
    let mz = annihilator(&z);
    let a = Mat::<f64>::identity(N, N) - &mz * faer::Scale(kappa);
    let h_inverse = inverse(&(x.transpose() * &a * &x));
    let beta = &h_inverse * (x.transpose() * &a * &y);
    let x_hat = &x - &mz * &x;
    let e = &y - &x * &beta;
    (beta, h_inverse, x_hat, e)
}

#[test]
fn fixed_kappa_matches_the_normal_equations() {
    for kappa in [0.0, 0.5, 1.0, 1.02] {
        let (beta, h_inverse, _, e) = brute_force(kappa);
        let est = fit(input(), KClassSpec::Fixed { kappa }, CovType::Classical);

        let s2 = (e.transpose() * &e)[(0, 0)] / ((N - 4) as f64);
        let cov = &h_inverse * faer::Scale(s2);
        assert_columns_close(est.params(), &beta, 1e-9, "params");
        assert_columns_close(est.cov_params(), &cov, 1e-9, "cov_params");
    }
}

#[test]
fn robust_covariances_use_the_first_stage_fitted_scores_and_the_k_class_bread() {
    let kappa = 0.7;
    let (_, h_inverse, x_hat, e) = brute_force(kappa);
    let xhx_inverse = inverse(&(x_hat.transpose() * &x_hat));
    let leverage: Vec<f64> = (0..N)
        .map(|i| {
            let row = x_hat.subrows(i, 1);
            (row * &xhx_inverse * row.transpose())[(0, 0)]
        })
        .collect();
    let n_over_df = (N as f64) / ((N - 4) as f64);

    for (cov_type, weight) in [
        (
            CovType::Hc0,
            Box::new(|_: usize| 1.0) as Box<dyn Fn(usize) -> f64>,
        ),
        (CovType::Hc1, Box::new(move |_| n_over_df)),
        (CovType::Hc2, Box::new(|i: usize| 1.0 / (1.0 - leverage[i]))),
        (
            CovType::Hc3,
            Box::new(|i: usize| 1.0 / (1.0 - leverage[i]).powi(2)),
        ),
    ] {
        let scores = Mat::from_fn(N, 4, |i, j| weight(i).sqrt() * e[(i, 0)] * x_hat[(i, j)]);
        let cov = &h_inverse * (scores.transpose() * &scores) * &h_inverse;
        let est = fit(input(), KClassSpec::Fixed { kappa }, cov_type.clone());
        assert_columns_close(est.cov_params(), &cov, 1e-9, &format!("{cov_type:?}"));
    }
}

/// `κ = 1`は、全`cov_type`で2SLSと同じ結果になる（検定・信頼区間を含む）。
#[test]
fn kappa_one_is_2sls_for_every_cov_type() {
    for cov_type in all_cov_types() {
        let label = format!("{cov_type:?}");
        let est = fit(input(), KClassSpec::Fixed { kappa: 1.0 }, cov_type.clone());
        let two_sls = TwoSlsEstimator::fit(input(), cov_type, 0.95).unwrap();

        assert_columns_close(est.params(), two_sls.params(), 1e-12, &label);
        assert_columns_close(est.cov_params(), two_sls.cov_params(), 1e-12, &label);
        assert_columns_close(est.p_values(), two_sls.p_values(), 1e-12, &label);
        assert_columns_close(est.conf_lower(), two_sls.conf_lower(), 1e-12, &label);
        assert_columns_close(est.residuals(), two_sls.residuals(), 1e-12, &label);
        assert_eq!(est.stat_dist(), two_sls.stat_dist(), "{label}");
        assert_eq!(
            est.hac_bandwidth_used(),
            two_sls.hac_bandwidth_used(),
            "{label}"
        );
        assert_eq!(est.n_clusters(), two_sls.n_clusters(), "{label}");
        assert_close(
            est.wald_statistic().unwrap(),
            two_sls.wald_statistic().unwrap(),
            1e-12,
            &label,
        );
        assert_close(est.r_squared(), two_sls.r_squared(), 1e-12, &label);
        assert_close(est.adj_r_squared(), two_sls.adj_r_squared(), 1e-12, &label);
    }
}

/// 古典的な重みの連続更新GMMは、点推定がLIMLに一致する（目的関数が同じ固有値問題になる）。
#[test]
fn liml_coefficients_equal_the_continuously_updated_gmm_with_the_classical_weight() {
    let liml = fit(input(), KClassSpec::Liml, CovType::Classical);
    let cue = GmmEstimator::fit(
        input(),
        GmmType::Cue {
            weight: WeightType::Classical,
            max_iter: 500,
            tol: 1e-10,
        },
        true,
        CovType::Classical,
        0.95,
    )
    .unwrap();

    assert_columns_close(liml.params(), cue.params(), 1e-7, "params");
}

/// `κ_LIML`は`det(W'M_X1 W − κ W'M_Z W) = 0`の最小の根: その`κ`で行列は半正定値かつ特異になる。
#[test]
fn liml_kappa_is_the_smallest_generalized_eigenvalue() {
    let c = columns();
    let w = Mat::from_fn(N, 3, |i, j| match j {
        0 => c.y[i],
        _ => c.endog[j - 1][i],
    });
    let (_, z, _) = matrices();
    let x1 = z.subcols(0, 2).to_owned();
    let restricted = w.transpose() * annihilator(&x1) * &w;
    let unrestricted = w.transpose() * annihilator(&z) * &w;

    let kappa = fit(input(), KClassSpec::Liml, CovType::Classical).kappa();
    let difference = &restricted - &unrestricted * faer::Scale(kappa);
    let eigenvalues = difference.self_adjoint_eigenvalues(Side::Lower).unwrap();
    let scale = eigenvalues.iter().fold(0.0_f64, |acc, e| acc.max(e.abs()));
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        smallest.abs() <= 1e-10 * scale,
        "kappa={kappa}: eigenvalues={eigenvalues:?}"
    );
}

/// LIMLの過剰識別検定は、LIMLの構造残差でのSargan（`n·e'P_Z e / e'e`）。
#[test]
fn liml_sargan_uses_the_liml_residuals() {
    let (_, z, _) = matrices();
    let est = fit(input(), KClassSpec::Liml, CovType::Classical);
    let e = est.residuals();
    let projected = &z * inverse(&(z.transpose() * &z)) * (z.transpose() * e);
    let statistic = (N as f64) * (e.transpose() * projected)[(0, 0)] / (e.transpose() * e)[(0, 0)];

    assert_close(est.overid_statistic().unwrap(), statistic, 1e-10, "sargan");
}

/// `det(W'M_X1 W − κ W'M_Z W) = 0`の最小の根であること（`M_Z W`が特異でも確かめられる形）。
fn assert_smallest_root(c: &Columns, kappa: f64) {
    let n = c.y.len();
    let w = Mat::from_fn(n, c.endog.len() + 1, |i, j| match j {
        0 => c.y[i],
        _ => c.endog[j - 1][i],
    });
    let z = Mat::from_fn(n, 5, |i, j| match j {
        0 => 1.0,
        1 => c.x1[i],
        _ => c.z[j - 2][i],
    });
    let x1 = z.subcols(0, 2).to_owned();
    let restricted = w.transpose() * annihilator(&x1) * &w;
    let unrestricted = w.transpose() * annihilator(&z) * &w;
    let difference = &restricted - &unrestricted * faer::Scale(kappa);
    let eigenvalues = difference.self_adjoint_eigenvalues(Side::Lower).unwrap();
    let scale = eigenvalues.iter().fold(0.0_f64, |acc, e| acc.max(e.abs()));
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        smallest.abs() <= 1e-9 * scale,
        "kappa={kappa}: eigenvalues={eigenvalues:?}"
    );
}

/// 内生変数と操作変数の間に厳密な一次関係がある（`M_Z W`が特異になる）データでも、LIMLは2SLSと同じく
/// 推定できる。`y`の側に関係がある場合と、内生変数どうしの側にある場合。
#[test]
fn liml_is_defined_when_an_instrument_completes_a_linear_identity() {
    let mut in_outcome = columns();
    in_outcome.y = (0..N)
        .map(|i| in_outcome.endog[0][i] + in_outcome.z[0][i])
        .collect();
    let mut in_endogenous = columns();
    in_endogenous.endog[1] = (0..N)
        .map(|i| in_endogenous.z[0][i] - in_endogenous.endog[0][i])
        .collect();

    for c in [in_outcome, in_endogenous] {
        let est = fit(
            input_from(&c, 3, None),
            KClassSpec::Liml,
            CovType::Classical,
        );
        assert_smallest_root(&c, est.kappa());
    }
}

/// 観測数が全操作変数の数と内生変数の数の和に満たなくても（`M_Z W`の階数が足りない）、2SLSと同じく
/// `n > l`なら推定できる。
#[test]
fn liml_needs_no_more_observations_than_2sls() {
    let c = columns();
    let cut = |v: &[f64]| v[..6].to_vec();
    let truncated = Columns {
        y: cut(&c.y),
        x1: cut(&c.x1),
        endog: c.endog.iter().map(|v| cut(v)).collect(),
        z: c.z.iter().map(|v| cut(v)).collect(),
    };
    let est = fit(
        input_from(&truncated, 3, None),
        KClassSpec::Liml,
        CovType::Classical,
    );

    assert!(est.kappa() >= 1.0);
    assert_smallest_root(&truncated, est.kappa());
}

/// `y`の平均が標準偏差に比べて大きくても、完全フィットと誤判定しない（κと傾きは平行移動に依らない）。
#[test]
fn liml_accepts_an_outcome_with_a_large_mean() {
    let base = fit(input(), KClassSpec::Liml, CovType::Classical);
    let mut shifted = columns();
    shifted.y = shifted.y.iter().map(|y| y + 1e8).collect();
    let moved = fit(
        input_from(&shifted, 3, None),
        KClassSpec::Liml,
        CovType::Classical,
    );

    assert_close(moved.kappa(), base.kappa(), 1e-6, "kappa");
    for j in 1..base.k() {
        assert_close(
            *moved.params().get(j, 0),
            *base.params().get(j, 0),
            1e-5,
            "slopes",
        );
    }
}
