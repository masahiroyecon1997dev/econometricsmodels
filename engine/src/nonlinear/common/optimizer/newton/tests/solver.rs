//! `run_solver`の収束・非収束・特異Hessianのテスト。

use crate::nonlinear::common::MleError;
use crate::nonlinear::common::SolverType;
use crate::nonlinear::common::optimizer::linalg::l2_norm;
use crate::nonlinear::common::optimizer::solver::{
    run_solver, run_solver_keeping_problem, run_solver_keeping_problem_avoiding_saddles,
};
use crate::nonlinear::common::optimizer::test_support::*;
use argmin::core::CostFunction;
use argmin::core::Error as OptimizerError;
use argmin::core::Gradient;
use argmin::core::Hessian;
use std::cell::RefCell;

/// `Hessian`が常にゼロ行列（特異）を返すダミー問題。`newton_step`の特異性検出を
/// `run_solver`経由で（`FaerNewton`・`convert_optimizer_error`のダウンキャストを含めて）
/// 検証する。
#[derive(Clone)]
struct SingularHessianProblem;

impl CostFunction for SingularHessianProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, _param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        Ok(0.0)
    }
}

impl Gradient for SingularHessianProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, _param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        Ok(vec![1.0])
    }
}

impl Hessian for SingularHessianProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, _param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        Ok(vec![vec![0.0]])
    }
}

/// `FaerNewton`の収束判定が「実際に返却するパラメータでの勾配」を正しく見ているかを
/// 検証する回帰テスト（「更新前のパラメータ」の勾配で
/// 収束判定すると誤る）。
///
/// `|θ|<1`の領域は勾配に比べてHessianが極端に小さく、Newtonステップが大きくジャンプする。
/// ジャンプ先（`|θ|>=1`）では勾配が大きい。`converged=true`が返るなら、実際に返却された
/// `params`での勾配（このテスト内で独立に再計算する）がtol未満でなければならない
/// （旧実装はこの不変条件を満たさないケースがあった）。
#[derive(Clone)]
struct IllConditionedProblem;

impl CostFunction for IllConditionedProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, _param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        Ok(0.0)
    }
}

impl Gradient for IllConditionedProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        Ok(vec![if param[0].abs() < 1.0 { 1e-8 } else { 500.0 }])
    }
}

impl Hessian for IllConditionedProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        Ok(vec![vec![if param[0].abs() < 1.0 { 1e-12 } else { 1.0 }]])
    }
}

/// `Σ (exp(θᵢ-aᵢ) - (θᵢ-aᵢ))`（最小点`θ = a`）。2次関数ではないので収束までに数回の反復が
/// 要る。コストを評価した点をビット列で記録する。
struct CostRecordingProblem {
    target: Vec<f64>,
    cost_points: RefCell<Vec<Vec<u64>>>,
}

impl CostFunction for CostRecordingProblem {
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        self.cost_points
            .borrow_mut()
            .push(param.iter().map(|v| v.to_bits()).collect());
        Ok(param
            .iter()
            .zip(&self.target)
            .map(|(p, a)| (p - a).exp() - (p - a))
            .sum())
    }
}

impl Gradient for CostRecordingProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        Ok(param
            .iter()
            .zip(&self.target)
            .map(|(p, a)| (p - a).exp() - 1.0)
            .collect())
    }
}

impl Hessian for CostRecordingProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;
    fn hessian(&self, param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        let k = param.len();
        Ok((0..k)
            .map(|i| {
                (0..k)
                    .map(|j| {
                        if i == j {
                            (param[i] - self.target[i]).exp()
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect())
    }
}

/// LMラダーが受理した候補のコストは次の反復で使い回し、同じ点を評価し直さない。
#[test]
fn run_solver_newton_does_not_evaluate_the_cost_twice_at_the_same_point() {
    let problem = CostRecordingProblem {
        target: vec![1.0, -2.0],
        cost_points: RefCell::new(Vec::new()),
    };
    let (output, problem) = run_solver_keeping_problem(
        problem,
        SolverType::Newton,
        vec![0.0, 0.0],
        35,
        1e-6,
        1,
        true,
    )
    .unwrap();

    assert!(output.converged);
    assert!((output.params[0] - 1.0).abs() < 1e-6, "{:?}", output.params);
    assert!((output.params[1] + 2.0).abs() < 1e-6, "{:?}", output.params);
    // 受理した点で次の反復に進む経路を通っていることを確かめる。
    assert!(output.n_iter >= 3, "n_iter={}", output.n_iter);

    let points = problem.cost_points.into_inner();
    for (i, point) in points.iter().enumerate() {
        assert!(!points[..i].contains(point), "evaluated twice: {point:?}");
    }
}

#[test]
fn run_solver_newton_converges_to_known_minimum() {
    let output = run_solver(
        quadratic_problem(),
        SolverType::Newton,
        vec![0.0, 0.0],
        35,
        1e-6,
        1,
        true,
    )
    .unwrap();

    assert!(output.converged);
    assert!((output.params[0] - 3.0).abs() < 1e-8, "{:?}", output.params);
    assert!(
        (output.params[1] - (-2.0)).abs() < 1e-8,
        "{:?}",
        output.params
    );
    // `QuadraticProblem::hessian`は`diag_a`（コスト関数のHessian）をそのまま返すが、
    // `SolverOutput.hessian`は`run_solver`内部で符号反転した「対数尤度そのもの」
    // 相当の値になる（`run_solver`のdocコメント「Hessianトレイトの符号規約」参照）。
    assert!((output.hessian[0][0] - (-2.0)).abs() < 1e-9);
    assert!((output.hessian[1][1] - (-5.0)).abs() < 1e-9);
    // Newtonは2次関数を1ステップで解くため、収束までの反復回数は小さいはず
    assert!(output.n_iter <= 2, "n_iter={}", output.n_iter);
}

#[test]
fn run_solver_newton_returns_non_convergence_error_when_max_iter_is_too_small() {
    let result = run_solver(
        quadratic_problem(),
        SolverType::Newton,
        vec![1000.0, -1000.0],
        0,
        1e-12,
        1,
        true,
    );

    assert!(matches!(result, Err(MleError::NonConvergence { .. })));
}

#[test]
fn run_solver_newton_returns_result_without_raising_when_raise_on_non_convergence_is_false() {
    let output = run_solver(
        quadratic_problem(),
        SolverType::Newton,
        vec![1000.0, -1000.0],
        0,
        1e-12,
        1,
        false,
    )
    .unwrap();

    assert!(!output.converged);
    assert_eq!(output.n_iter, 0);
}

#[test]
fn run_solver_newton_returns_singular_hessian_error() {
    let result = run_solver(
        SingularHessianProblem,
        SolverType::Newton,
        vec![0.0],
        35,
        1e-6,
        1,
        true,
    );

    assert!(
        matches!(result, Err(MleError::SingularHessian)),
        "{:?}",
        result
    );
}

#[test]
fn faer_newton_terminate_reflects_gradient_at_returned_params_not_previous_params() {
    // 開始点[0.5]は|θ|<1の領域（勾配1e-8 < tol、ただしHessianは1e-12とさらに小さい）。
    // 修正前の実装は「更新前のparam」の勾配で収束判定していたため、init()相当の処理が
    // 無く、この開始点でも1回next_iterを実行してから収束判定していた: 勾配1e-8/Hessian
    // 1e-12でNewtonステップが[0.5]から遠く離れた点（|θ|>=1の領域、真の勾配500）へ
    // オーバーシュートし、そこで「更新前(=[0.5])の勾配1e-8」を使って誤ってconverged=true
    // を返していた（実際に返すparamsの真の勾配は500で全く収束していない）。
    //
    // 修正後はinit()が開始点[0.5]の勾配をあらかじめstateに格納するため、最初の
    // terminate()チェック（next_iter実行前）で正しく収束と判定され、[0.5]から一歩も
    // 動かずにconverged=trueを返す。
    let output = run_solver(
        IllConditionedProblem,
        SolverType::Newton,
        vec![0.5],
        10,
        1e-6,
        1,
        false,
    )
    .unwrap();

    assert!(output.converged, "{:?}", output);
    let actual_grad = IllConditionedProblem.gradient(&output.params).unwrap();
    assert!(
        l2_norm(&actual_grad) < 1e-6,
        "converged=true was reported but the actual gradient at the returned params {:?} is {:?}",
        output.params,
        actual_grad
    );
}

/// `f(x, y) = x² - y² + y⁴`。原点が鞍点で、最小点は`y = ±1/√2`。
struct SaddleProblem;

impl CostFunction for SaddleProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, p: &Self::Param) -> Result<f64, OptimizerError> {
        Ok(p[0].powi(2) - p[1].powi(2) + p[1].powi(4))
    }
}

impl Gradient for SaddleProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, p: &Self::Param) -> Result<Vec<f64>, OptimizerError> {
        Ok(vec![2.0 * p[0], -2.0 * p[1] + 4.0 * p[1].powi(3)])
    }
}

impl Hessian for SaddleProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, p: &Self::Param) -> Result<Vec<Vec<f64>>, OptimizerError> {
        Ok(vec![vec![2.0, 0.0], vec![0.0, -2.0 + 12.0 * p[1].powi(2)]])
    }
}

/// 生のNewtonステップは不定符号の点から鞍点に向かい、勾配が0なので収束したことになる。
/// 鞍点を避ける入口は、正定値にしたステップだけを使って最小点に着く。
#[test]
fn run_solver_avoiding_saddles_leaves_a_saddle_that_the_raw_step_converges_to() {
    let start = vec![0.5, 1.0e-3];
    let raw = run_solver(
        SaddleProblem,
        SolverType::Newton,
        start.clone(),
        35,
        1e-8,
        1,
        true,
    )
    .unwrap();
    assert!(raw.converged);
    assert!(raw.params[1].abs() < 1e-6, "{:?}", raw.params);

    let (output, _) = run_solver_keeping_problem_avoiding_saddles(
        SaddleProblem,
        SolverType::Newton,
        start,
        35,
        1e-8,
        1,
        true,
    )
    .unwrap();
    assert!(output.converged);
    assert!(output.params[0].abs() < 1e-6, "{:?}", output.params);
    assert!(
        (output.params[1] - 0.5_f64.sqrt()).abs() < 1e-6,
        "{:?}",
        output.params
    );
}
