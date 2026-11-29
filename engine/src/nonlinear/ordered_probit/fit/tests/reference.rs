//! 参照実装（statsmodels）の値・閉形式・元のスケールでの独立な再計算との照合。

use super::{baseline_input, fit, input_from};
use crate::nonlinear::common::{CovType, SolverType};
use crate::nonlinear::common::{NormalLink, OrderedProblem, ordered_log_likelihood};
use crate::shared::group_codes::GroupCodes;
use argmin::core::Hessian;
use faer::Mat;
use faer::linalg::solvers::DenseSolveCore;

fn assert_close(actual: &[f64], expected: &[f64], rtol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= rtol * e.abs().max(1e-12),
            "{what}[{j}]: {a} vs {e} (rel {})",
            (a - e).abs() / e.abs()
        );
    }
}

/// statsmodels 0.15（`OrderedModel(distr="probit").fit(method="newton", tol=1e-14)`）の値。閾値は
/// statsmodelsの`τ₁`と`log`増分から直接の`τ`に直したもの（標準誤差は同じヤコビアンでデルタ法）。データは
/// `simulated_input`のxorshiftと`Φ⁻¹`をPythonで再現したもの（カテゴリの度数222・223・205・150）。
/// 実測の最大相対差は点推定`1.8e-10`、標準誤差`8.8e-8`（`hc0`は`1.9e-7`）。標準誤差はstatsmodelsの
/// Hessian・スコアが数値微分なのでずれ、`1e-6`で比べる（本実装の解析的な値は下の再計算で確かめる）。
#[test]
fn baseline_matches_statsmodels() {
    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    assert!((est.log_likelihood() - -903.9570859940854).abs() < 1e-10);
    assert!((est.log_likelihood_null() - -1099.6833584852773).abs() < 1e-10);
    assert_close(
        est.params(),
        &[
            0.7234770280132189,
            -0.4452493814466027,
            1.2721188606303118,
            -3.392970466067816,
            -2.3855361034957205,
            -1.3993267670454423,
        ],
        1e-9,
        "params",
    );
    assert_close(
        est.std_errors(),
        &[
            0.07372784370022335,
            0.07279093996868265,
            0.07536783901658169,
            0.249579664607434,
            0.23852170349960777,
            0.23371067527333073,
        ],
        1e-6,
        "std_errors",
    );
    let hc0 = fit(baseline_input(), SolverType::Newton, CovType::Hc0).unwrap();
    assert_close(
        hc0.std_errors(),
        &[
            0.07441653717402985,
            0.07279844310648236,
            0.07445504160992257,
            0.25479104736702374,
            0.24364421024340027,
            0.23703291519431777,
        ],
        1e-6,
        "hc0 std_errors",
    );
}

/// 元のスケールの`x`で組んだ問題（標準化を通らない）のHessian・スコアから、`cov_type`ごとの共分散を
/// 独立に作り直し、`fit`（標準化空間で計算して`JΣJᵀ`で戻す）と照合する。
#[test]
fn covariances_match_a_recomputation_in_the_original_scale() {
    let input = baseline_input();
    let n = input.nobs();
    let category: Vec<usize> = (0..n).map(|i| *input.y().get(i, 0) as usize - 1).collect();
    let labels: Vec<String> = (0..n).map(|i| format!("g{}", i % 40)).collect();
    let groups = GroupCodes::from_labels_without_keys(&labels);

    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let params = est.params().to_vec();
    let p = params.len();
    let problem = OrderedProblem::<NormalLink>::new(input.x().clone(), category, 3);
    let cost_hessian = problem.hessian(&params).unwrap();
    let info = Mat::from_fn(p, p, |i, j| cost_hessian[i][j]);
    let bread = info.partial_piv_lu().inverse();
    let scores = problem.scores(&params).unwrap();
    let meat = scores.transpose() * &scores;
    let k_total = p as f64;
    let n_f = n as f64;

    let mut cluster_meat = Mat::<f64>::zeros(p, p);
    for g in 0..40 {
        let s_g = Mat::from_fn(p, 1, |j, _| {
            (0..n)
                .filter(|i| i % 40 == g)
                .map(|i| *scores.get(i, j))
                .sum::<f64>()
        });
        cluster_meat += &s_g * s_g.transpose();
    }
    let cluster_factor = 40.0 / 39.0 * (n_f - 1.0) / (n_f - k_total);

    let expected = [
        (CovType::Classical, bread.clone()),
        (CovType::Opg, meat.partial_piv_lu().inverse()),
        (CovType::Hc0, &bread * &meat * &bread),
        (
            CovType::Hc1,
            (&bread * &meat * &bread) * faer::Scale(n_f / (n_f - k_total)),
        ),
        (
            CovType::Cluster {
                groups: Some(groups),
            },
            (&bread * &cluster_meat * &bread) * faer::Scale(cluster_factor),
        ),
    ];
    for (cov_type, expected) in expected {
        let label = format!("{cov_type:?}");
        let est = fit(baseline_input(), SolverType::Newton, cov_type).unwrap();
        for a in 0..p {
            for b in 0..p {
                let (got, want) = (*est.cov_params().get(a, b), *expected.get(a, b));
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs().max(1e-3),
                    "{label} ({a},{b}): {got} vs {want}"
                );
            }
        }
    }
}

/// 古典的な共分散は、元のスケールの対数尤度を差分で2回微分したHessianの逆行列（の符号反転）と一致する
/// （解析的なHessianの式と、標準化の逆変換の両方の確認）。
#[test]
fn classical_covariance_matches_the_inverse_of_a_finite_difference_hessian() {
    let input = baseline_input();
    let n = input.nobs();
    let category: Vec<usize> = (0..n).map(|i| *input.y().get(i, 0) as usize - 1).collect();
    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let params = est.params().to_vec();
    let p = params.len();
    let h = 1e-4;
    let ll = |theta: &[f64]| ordered_log_likelihood::<NormalLink>(input.x(), &category, theta);
    let numeric = Mat::from_fn(p, p, |a, b| {
        let at = |da: f64, db: f64| {
            let mut t = params.clone();
            t[a] += da;
            t[b] += db;
            ll(&t)
        };
        -(at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4.0 * h * h)
    });
    let expected = numeric.partial_piv_lu().inverse();
    for a in 0..p {
        for b in 0..p {
            let (got, want) = (*est.cov_params().get(a, b), *expected.get(a, b));
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1e-2),
                "({a},{b}): {got} vs {want}"
            );
        }
    }
}

/// `x`の列のアフィン変換`x' = 10x + 5`に対し、傾きは`1/10`倍、閾値は`5·β/10`だけ平行移動し、
/// 対数尤度は変わらない（標準化が吸収するので、最適化は同じ問題を解く）。
#[test]
fn estimates_transform_correctly_under_an_affine_change_of_a_regressor() {
    let input = baseline_input();
    let n = input.nobs();
    let y: Vec<f64> = (0..n).map(|i| *input.y().get(i, 0)).collect();
    let column =
        |j: usize, f: &dyn Fn(f64) -> f64| (0..n).map(|i| f(*input.x().get(i, j))).collect();
    let transformed = input_from(
        &y,
        vec![
            column(0, &|v| 10.0 * v + 5.0),
            column(1, &|v| v),
            column(2, &|v| v),
        ],
    );
    let base = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    let moved = fit(transformed, SolverType::Newton, CovType::Classical).unwrap();
    let b0 = base.params()[0];
    let mut expected = base.params().to_vec();
    expected[0] = b0 / 10.0;
    for t in &mut expected[3..] {
        *t += 5.0 * b0 / 10.0;
    }
    assert_close(moved.params(), &expected, 1e-10, "params");
    assert!((moved.log_likelihood() - base.log_likelihood()).abs() < 1e-9);
    assert!((moved.std_errors()[0] - base.std_errors()[0] / 10.0).abs() < 1e-10);
}
