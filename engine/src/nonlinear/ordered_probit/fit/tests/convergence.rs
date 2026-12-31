//! ソルバー・収束・非収束・分離・中心化の効果。

use super::super::super::test_support::{simulated_input, three_category_input};
use super::{baseline_input, fit, input_from, options};
use crate::nonlinear::common::test_support::condition_number;
use crate::nonlinear::common::{
    CenteredScale, CovType, FeasibleRegion, MleError, MleFitOptions, SolverType,
    run_solver_keeping_problem_in_region,
};
use crate::nonlinear::common::{NormalLink, OrderedProblem};
use crate::nonlinear::ordered_probit::{OrderedProbitEstimator, OrderedProbitInput};
use crate::shared::normal::StandardNormal;
use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};
use argmin::core::Hessian;
use faer::Mat;
use statrs::distribution::ContinuousCDF;

const SOLVERS: [SolverType; 3] = [SolverType::Newton, SolverType::Bfgs, SolverType::Lbfgs];

fn assert_params_agree(a: &[f64], b: &[f64], rtol: f64, what: &str) {
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= rtol * y.abs().max(1.0),
            "{what}[{j}]: {x} vs {y}"
        );
    }
}

/// `bfgs`/`lbfgs`は既定の`tol`で`newton`と約`1e-7`以内で一致する（`newton`との差は停止点の`|H⁻¹g|`。
/// `nonlinear/common`の準ニュートン法と同じ性質）。
#[test]
fn quasi_newton_solvers_agree_with_newton() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "quasi_newton_solvers_agree_with_newton",
        || {
            let newton = fit(baseline_input(), SolverType::Newton, CovType::Classical).unwrap();
            for solver in [SolverType::Bfgs, SolverType::Lbfgs] {
                let est = fit(baseline_input(), solver, CovType::Classical).unwrap();
                assert!(est.converged(), "{solver:?}");
                assert_params_agree(est.params(), newton.params(), 1e-6, &format!("{solver:?}"));
            }
        },
    );
}

/// カテゴリ数の上限（`K=30`、閾値29個）でも3つのソルバーが収束し、閾値の順序を保って一致する
/// （準ニュートン法のline searchがステップ幅の上限で試行点を実行可能領域に保つ）。
#[test]
fn all_solvers_converge_with_thirty_categories() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "all_solvers_converge_with_thirty_categories",
        || {
            let cutpoints: Vec<f64> = (0..29).map(|j| -2.0 + 4.0 * j as f64 / 28.0).collect();
            let input = || simulated_input(1500, &[1.0, -0.5], &[0.0, 2.0], &cutpoints, 1, 11);
            let newton = fit(input(), SolverType::Newton, CovType::Classical).unwrap();
            assert_eq!(newton.categories().len(), 30);
            for solver in SOLVERS {
                let est = fit(input(), solver, CovType::Classical).unwrap();
                assert!(est.converged(), "{solver:?}");
                assert!(
                    est.cutpoints().windows(2).all(|w| w[0] < w[1]),
                    "{solver:?}"
                );
                assert_params_agree(est.params(), newton.params(), 1e-6, &format!("{solver:?}"));
            }
        },
    );
}

/// 最上位・最下位のカテゴリにだけ現れるダミー（準完全分離）は、収束後のLPが検出する。1観測を隣のカテゴリに
/// 足すと分離ではなくなり、通常どおり収束する。
#[test]
fn quasi_complete_separation_is_detected_and_a_near_miss_is_not() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "quasi_complete_separation_is_detected_and_a_near_miss_is_not",
        || {
            let base = baseline_input();
            let n = base.nobs();
            let y: Vec<f64> = (0..n).map(|i| *base.y().get(i, 0)).collect();
            let x1: Vec<f64> = (0..n).map(|i| *base.x().get(i, 0)).collect();
            let dummy_in = |category: f64| -> Vec<f64> {
                (0..n)
                    .map(|i| {
                        if y[i] == category && i % 3 == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            };
            for (category, neighbour) in [(4.0, 3.0), (1.0, 2.0)] {
                let dummy = dummy_in(category);
                let separated = || input_from(&y, vec![x1.clone(), dummy.clone()]);
                for solver in SOLVERS {
                    // 準ニュートン法は、係数が発散する方向で`max_iter`に達してから止まることがあり、そのときは
                    // 分離の判定（収束したときだけ行う）の前に`NonConvergence`になる（どちらになるかはデータと
                    // ソルバーによる）。どちらも分離データを推定値として返さない。
                    let err = fit(separated(), solver, CovType::Classical).unwrap_err();
                    assert!(
                        err == MleError::SeparationDetected
                            || (solver != SolverType::Newton
                                && matches!(err, MleError::NonConvergence { .. })),
                        "{category} {solver:?}: {err:?}"
                    );
                    // `raise_on_non_convergence=false`では分離を`converged=false`として続ける。準完全分離の停止点は
                    // Hessianがほぼ特異で、データによっては`SingularHessian`になりうる（Logit/Probitと同じ契約。
                    // OrderedLogitの同じデータでは最上位のダミーが特異になる）。このデータの順序プロビットでは両方とも
                    // 未収束の結果を返すので、挙動が変わったら気づけるよう固定する。
                    let result = OrderedProbitEstimator::fit(
                        separated(),
                        MleFitOptions {
                            raise_on_non_convergence: false,
                            ..options(solver, CovType::Classical)
                        },
                    );
                    assert!(!result.unwrap().converged(), "{category} {solver:?}");
                }

                let first_neighbour = (0..n).find(|&i| y[i] == neighbour).unwrap();
                let mut near_miss = dummy.clone();
                near_miss[first_neighbour] = 1.0;
                let est = fit(
                    input_from(&y, vec![x1.clone(), near_miss]),
                    SolverType::Newton,
                    CovType::Classical,
                )
                .unwrap();
                assert!(est.converged(), "{category}");
            }
        },
    );
}

/// カテゴリが`x1`の区間で決定論的に決まる（完全分離）データは、全ソルバーで`SeparationDetected`。
#[test]
fn complete_separation_is_detected() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "complete_separation_is_detected",
        || {
            let x1: Vec<f64> = (0..30)
                .map(|i| i as f64 / 10.0 + if i % 2 == 0 { 0.03 } else { 0.0 })
                .collect();
            let y: Vec<f64> = x1
                .iter()
                .map(|v| 1.0 + (v / 1.0).floor().min(2.0))
                .collect();
            let x2: Vec<f64> = (0..30).map(|i| ((i * 7) % 5) as f64).collect();
            for solver in SOLVERS {
                assert_eq!(
                    fit(
                        input_from(&y, vec![x1.clone(), x2.clone()]),
                        solver,
                        CovType::Classical
                    )
                    .unwrap_err(),
                    MleError::SeparationDetected,
                    "{solver:?}"
                );
            }
        },
    );
}

/// `max_iter`で打ち切ると、`raise_on_non_convergence=true`なら`NonConvergence`、`false`なら全ソルバー・
/// 全`cov_type`で未収束の結果を返す（打ち切り点も閾値の順序を保つ）。
#[test]
fn truncated_runs_raise_or_return_unconverged_results() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "truncated_runs_raise_or_return_unconverged_results",
        || {
            let truncated = |solver, cov_type, raise| MleFitOptions {
                max_iter: 1,
                raise_on_non_convergence: raise,
                ..options(solver, cov_type)
            };
            assert_eq!(
                OrderedProbitEstimator::fit(
                    baseline_input(),
                    truncated(SolverType::Newton, CovType::Classical, true)
                )
                .unwrap_err(),
                MleError::NonConvergence { n_iter: 1 }
            );
            for solver in SOLVERS {
                for cov_type in [CovType::Classical, CovType::Opg, CovType::Hc0, CovType::Hc1] {
                    let est = OrderedProbitEstimator::fit(
                        baseline_input(),
                        truncated(solver, cov_type.clone(), false),
                    )
                    .unwrap();
                    assert!(!est.converged(), "{solver:?} {cov_type:?}");
                    assert!(est.cutpoints().windows(2).all(|w| w[0] < w[1]));
                    assert!(
                        est.std_errors()
                            .iter()
                            .all(|se| se.is_finite() && *se > 0.0)
                    );
                }
            }
        },
    );
}

/// 平均を引く標準化（中心化）は、平均の大きい列があっても標準化空間のHessianの条件数を小さく保つ
/// （閾値が平均を吸収する）。標準偏差で割るだけだと、閾値の方向と列がほぼ共線になり悪条件になる。
#[test]
fn centering_keeps_the_standardized_hessian_well_conditioned() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "centering_keeps_the_standardized_hessian_well_conditioned",
        || {
            let input: OrderedProbitInput =
                simulated_input(600, &[0.3, -0.2], &[25.0, 12.0], &[1.5, 2.0, 2.6], 1, 3);
            let n = input.nobs();
            let category: Vec<usize> = (0..n).map(|i| *input.y().get(i, 0) as usize - 1).collect();
            let mut counts = [0.0_f64; 4];
            for &r in &category {
                counts[r] += 1.0;
            }
            let mut cumulative = 0.0;
            let mut null_params = vec![0.0, 0.0];
            for c in &counts[..3] {
                cumulative += c;
                null_params.push(StandardNormal.inverse_cdf(cumulative / n as f64));
            }

            let scale = CenteredScale::fit(input.x());
            let centered = OrderedProblem::<NormalLink>::new(
                scale.standardize(input.x()),
                category.clone(),
                3,
            );
            let cond_centered = condition_number(&centered.hessian(&null_params).unwrap());
            let scaled_only = Mat::from_fn(n, 2, |i, j| *input.x().get(i, j) / scale.stds()[j]);
            let scaled = OrderedProblem::<NormalLink>::new(scaled_only, category, 3);
            let cond_scaled = condition_number(&scaled.hessian(&null_params).unwrap());
            assert!(
                cond_centered < 50.0,
                "centered condition number={cond_centered}"
            );
            assert!(
                cond_scaled > 1e3,
                "scaled-only condition number={cond_scaled}"
            );
        },
    );
}

/// 準ニュートン法のline searchのステップ幅の上限（`FeasibleRegion::IncreasingFrom`）が実際に効くことの
/// 回帰ガード。閾値が最適点より大きく開いた初期値`(β, τ) = (0, -8, 8)`からは、最初の探索方向が閾値を
/// 閉じる向きで、上限が無いとline searchの試行点が閾値の順序を破り（領域の外で勾配を求めて）失敗する。
/// 上限があれば`newton`と同じ点へ収束する。
#[test]
fn quasi_newton_line_search_is_kept_inside_the_feasible_region() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "quasi_newton_line_search_is_kept_inside_the_feasible_region",
        || {
            let input = three_category_input();
            let n = input.nobs();
            let category: Vec<usize> = (0..n).map(|i| *input.y().get(i, 0) as usize - 1).collect();
            let run = |solver, region| {
                let problem =
                    OrderedProblem::<NormalLink>::new(input.x().clone(), category.clone(), 2);
                run_solver_keeping_problem_in_region(
                    problem,
                    region,
                    solver,
                    vec![0.0, -8.0, 8.0],
                    100,
                    1e-9,
                    n,
                    true,
                )
                .map(|(output, _)| output)
            };
            let newton = run(SolverType::Newton, FeasibleRegion::IncreasingFrom(1)).unwrap();
            for solver in [SolverType::Bfgs, SolverType::Lbfgs] {
                assert!(
                    run(solver, FeasibleRegion::Unbounded).is_err(),
                    "{solver:?} without the bound"
                );
                let bounded = run(solver, FeasibleRegion::IncreasingFrom(1)).unwrap();
                assert!(bounded.converged, "{solver:?}");
                assert_params_agree(
                    &bounded.params,
                    &newton.params,
                    1e-7,
                    &format!("{solver:?}"),
                );
            }
        },
    );
}

/// 深い裾の悪い初期値（`β = 60`で`|τ - x'β|`が約100、`Φ`が0にアンダーフローし、`P`経由のスコアの比は
/// `0/0`になる点）からでも、対数空間の式で3つのソルバーが既定に近い初期値と同じ点へ収束する
/// （準ニュートン法は最初のline searchを勾配の大きい点から始める）。
#[test]
fn all_solvers_converge_from_a_far_tail_starting_point() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "all_solvers_converge_from_a_far_tail_starting_point",
        || {
            let input = three_category_input();
            let n = input.nobs();
            let category: Vec<usize> = (0..n).map(|i| *input.y().get(i, 0) as usize - 1).collect();
            let run = |solver, start: Vec<f64>| {
                let problem =
                    OrderedProblem::<NormalLink>::new(input.x().clone(), category.clone(), 2);
                run_solver_keeping_problem_in_region(
                    problem,
                    FeasibleRegion::IncreasingFrom(1),
                    solver,
                    start,
                    100,
                    1e-9,
                    n,
                    true,
                )
                .map(|(output, _)| output)
                .unwrap()
            };
            let near = run(SolverType::Newton, vec![0.0, -0.5, 0.5]);
            assert!(near.converged);
            for solver in SOLVERS {
                let far = run(solver, vec![60.0, -1.0, 1.0]);
                assert!(far.converged, "{solver:?}");
                let rtol = if solver == SolverType::Newton {
                    1e-8
                } else {
                    1e-6
                };
                assert_params_agree(&far.params, &near.params, rtol, &format!("{solver:?}"));
            }
        },
    );
}
