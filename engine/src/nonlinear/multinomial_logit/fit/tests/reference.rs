//! 参照実装（statsmodels）の値・元のスケールでの独立な再計算との照合。

use super::{assert_close, baseline_columns, baseline_input, fit, input_from};
use crate::nonlinear::common::{CovType, SolverType};
use crate::nonlinear::multinomial_logit::MultinomialLogitInput;
use crate::shared::group_codes::GroupCodes;
use faer::Mat;
use faer::linalg::solvers::DenseSolveCore;

/// statsmodels 0.15（`MNLogit(...).fit(method="newton", tol=1e-12)`と`cov_type="HC0"`）の値。
/// 説明変数は定数項を先頭に置き、`params`は列（カテゴリ）の順に並べ直したもの。
#[test]
fn baseline_matches_statsmodels() {
    let est = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
    assert!((est.log_likelihood() - -755.1688890285093).abs() < 1e-9);
    assert_close(
        est.params(),
        &[
            1.7783962508663327,
            0.8020846122921744,
            -0.8427935475213211,
            2.110319046280794,
            -0.5297259779127761,
            -0.5973869914738295,
            -0.5021440403654215,
            0.3313371593830388,
            0.29501427741856495,
        ],
        1e-8,
        "params",
    );
    assert_close(
        est.std_errors(),
        &[
            0.808546682301631,
            0.26964594461995234,
            0.2728002169217165,
            0.628301573691671,
            0.2043260249113476,
            0.20574508772548442,
            0.6399736256284833,
            0.1980238295990634,
            0.2022077800093063,
        ],
        1e-8,
        "std_errors",
    );
    let hc0 = fit(baseline_input(), SolverType::Newton, CovType::Hc0).unwrap();
    assert_close(
        hc0.std_errors(),
        &[
            0.8111629362568953,
            0.2833144146192484,
            0.27746136913367614,
            0.6084803700733827,
            0.2048610803589326,
            0.19956167945284461,
            0.638308980518885,
            0.19818217631529167,
            0.20118809246428948,
        ],
        1e-8,
        "hc0 std_errors",
    );
}

/// 元のスケールの`x`から、情報行列とスコアを定義どおりに組んで`cov_type`ごとの共分散を作り直し、
/// `fit`（標準化空間で計算して`JΣJᵀ`で戻す）と照合する。基準以外のカテゴリをまたぐ成分も比べる。
#[test]
fn covariances_match_a_recomputation_in_the_original_scale() {
    check_covariances_by_recomputation(baseline_input);
}

/// 切片なしは、平均を引かずに尺度だけをそろえる別の標準化を通る。
#[test]
fn covariances_without_an_intercept_match_a_recomputation() {
    check_covariances_by_recomputation(|| {
        let (y, x) = baseline_columns();
        input_from(&y, &x, false, None)
    });
}

fn check_covariances_by_recomputation(make_input: impl Fn() -> MultinomialLogitInput) {
    let input = make_input();
    let (n, k, m) = (input.nobs(), input.k(), 3);
    let p = m * k;
    let labels: Vec<String> = (0..n).map(|i| format!("g{}", i % 40)).collect();
    let groups = GroupCodes::from_labels_without_keys(&labels);
    let est = fit(make_input(), SolverType::Newton, CovType::Classical).unwrap();
    let params = est.params();

    let mut info = Mat::<f64>::zeros(p, p);
    let mut scores = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let weights: Vec<f64> = (0..m)
            .map(|j| {
                (0..k)
                    .map(|c| *input.x().get(i, c) * params[j * k + c])
                    .sum::<f64>()
                    .exp()
            })
            .collect();
        let total = 1.0 + weights.iter().sum::<f64>();
        let prob: Vec<f64> = weights.iter().map(|w| w / total).collect();
        // 基準はコード1。
        let observed = *input.y().get(i, 0) as usize;
        for a in 0..m {
            let indicator = f64::from(observed == a + 2);
            for c in 0..k {
                *scores.get_mut(i, a * k + c) = (indicator - prob[a]) * *input.x().get(i, c);
            }
            for b in 0..m {
                let weight = prob[a] * (f64::from(a == b) - prob[b]);
                for c in 0..k {
                    for d in 0..k {
                        *info.get_mut(a * k + c, b * k + d) +=
                            weight * *input.x().get(i, c) * *input.x().get(i, d);
                    }
                }
            }
        }
    }
    let bread = info.partial_piv_lu().inverse();
    let gram = scores.transpose() * &scores;
    let opg = gram.partial_piv_lu().inverse();
    let hc0 = &bread * &gram * &bread;
    let n_groups = 40;
    let mut group_scores = Mat::<f64>::zeros(n_groups, p);
    for i in 0..n {
        for a in 0..p {
            *group_scores.get_mut(i % n_groups, a) += *scores.get(i, a);
        }
    }
    let correction = (n_groups as f64 / (n_groups - 1) as f64) * ((n - 1) as f64 / (n - p) as f64);
    let meat = group_scores.transpose() * &group_scores;
    let cluster = &bread * &meat * &bread;

    let cases: [(CovType, &Mat<f64>, f64); 5] = [
        (CovType::Classical, &bread, 1.0),
        (CovType::Opg, &opg, 1.0),
        (CovType::Hc0, &hc0, 1.0),
        (CovType::Hc1, &hc0, n as f64 / (n - p) as f64),
        (
            CovType::Cluster {
                groups: Some(groups),
            },
            &cluster,
            correction,
        ),
    ];
    for (cov_type, expected, factor) in cases {
        let what = format!("{cov_type:?}");
        let what = what
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_string();
        let est = fit(make_input(), SolverType::Newton, cov_type).unwrap();
        for a in 0..p {
            for b in 0..p {
                let want = factor * expected.get(a, b);
                let got = *est.cov_params().get(a, b);
                // 相関の尺度で比べる（0に近い共分散の相対誤差は意味を持たない）。
                let scale = (factor * expected.get(a, a) * factor * expected.get(b, b)).sqrt();
                assert!(
                    (got - want).abs() < 1e-9 * scale,
                    "{what}({a}, {b}): {got} vs {want}"
                );
            }
        }
    }
}
