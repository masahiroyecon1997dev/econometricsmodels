//! ソルバーのテストが共有する目的関数。

use argmin::core::CostFunction;
use argmin::core::Error as OptimizerError;
use argmin::core::Gradient;
use argmin::core::Hessian;
use std::cell::Cell;

/// テスト用のダミー目的関数: `f(θ) = 0.5 (θ - target)' A (θ - target)`
/// （`A`は対角行列、対角成分は正でAは正定値）。最小点は`θ = target`、
/// そこでのHessianは`A`自身（既知の解析解で検証できる）。
#[derive(Clone)]
pub(super) struct QuadraticProblem {
    target: Vec<f64>,
    diag_a: Vec<f64>,
}

impl CostFunction for QuadraticProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        let cost = param
            .iter()
            .zip(self.target.iter())
            .zip(self.diag_a.iter())
            .map(|((p, t), a)| 0.5 * a * (p - t).powi(2))
            .sum();
        Ok(cost)
    }
}

impl Gradient for QuadraticProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        Ok(param
            .iter()
            .zip(self.target.iter())
            .zip(self.diag_a.iter())
            .map(|((p, t), a)| a * (p - t))
            .collect())
    }
}

impl Hessian for QuadraticProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, _param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        let k = self.diag_a.len();
        Ok((0..k)
            .map(|i| {
                (0..k)
                    .map(|j| if i == j { self.diag_a[i] } else { 0.0 })
                    .collect()
            })
            .collect())
    }
}

/// `f(x)=x⁴/4-x²/2`（極小点`x=±1`、`|x|<1/√3`で`f''<0`）。初期点のHessianが正定値でない
/// 場合の初期化（フォールバック）を確かめるための1変数の非凸問題。
pub(super) struct Quartic;

impl CostFunction for Quartic {
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, p: &Self::Param) -> Result<Self::Output, OptimizerError> {
        Ok(p[0].powi(4) / 4.0 - p[0].powi(2) / 2.0)
    }
}

impl Gradient for Quartic {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, p: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        Ok(vec![p[0].powi(3) - p[0]])
    }
}

impl Hessian for Quartic {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;
    fn hessian(&self, p: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        Ok(vec![vec![3.0 * p[0].powi(2) - 1.0]])
    }
}

pub(super) fn quadratic_problem() -> QuadraticProblem {
    QuadraticProblem {
        target: vec![3.0, -2.0],
        diag_a: vec![2.0, 5.0],
    }
}

/// 大標本の尤度の収束点近傍を模した問題: 2次関数`COST_OFFSET + ½·H_DIAG·‖θ-target‖²`に、
/// パラメータのビット列から決まる振幅`NOISE`の決定的なジッターを加える（`n`個の
/// 対数尤度の和の丸め誤差の模擬）。勾配は各成分が`GRAD_FLOOR`で下げ止まる
/// （`newton/tests/stall.rs`のテストの`FloatingPointFloorProblem`と同じ、総和勾配の丸め誤差の床の模擬）。収束点近傍では
/// 勾配とジッターを含むコストが整合せず、line searchは十分減少条件を満たすステップを
/// 見つけられずに異常終了する（`QUASI_NEWTON_STALL_GRAD_FACTOR`のdocコメント参照）。
/// `evaluations`はcost・勾配の呼び出し回数の合計（`run_solver`が所有権を取るため`Rc`で共有）。
#[derive(Clone)]
pub(super) struct NoisyCostFloorProblem {
    target: Vec<f64>,
    pub(super) evaluations: std::rc::Rc<Cell<u64>>,
}

impl NoisyCostFloorProblem {
    const COST_OFFSET: f64 = 1.0e5;
    const H_DIAG: f64 = 1.0e6;
    const NOISE: f64 = 1.0e-10;
    const GRAD_FLOOR: f64 = 5.0e-2;

    pub(super) fn new() -> Self {
        Self {
            target: vec![2.0, -1.0],
            evaluations: std::rc::Rc::new(Cell::new(0)),
        }
    }

    /// パラメータのビット列をハッシュした`[-NOISE, NOISE]`の決定的な値。
    pub(super) fn jitter(param: &[f64]) -> f64 {
        let hash = param.iter().fold(0x9E37_79B9_7F4A_7C15_u64, |acc, p| {
            (acc ^ p.to_bits()).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        });
        let unit = (hash >> 11) as f64 / (1_u64 << 53) as f64;
        (2.0 * unit - 1.0) * Self::NOISE
    }
}

impl CostFunction for NoisyCostFloorProblem {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, OptimizerError> {
        self.evaluations.set(self.evaluations.get() + 1);
        let quadratic: f64 = param
            .iter()
            .zip(self.target.iter())
            .map(|(p, t)| 0.5 * Self::H_DIAG * (p - t).powi(2))
            .sum();
        Ok(Self::COST_OFFSET + quadratic + Self::jitter(param))
    }
}

impl Gradient for NoisyCostFloorProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        self.evaluations.set(self.evaluations.get() + 1);
        Ok(param
            .iter()
            .zip(self.target.iter())
            .map(|(p, t)| {
                let raw = Self::H_DIAG * (p - t);
                if raw.abs() < Self::GRAD_FLOOR {
                    Self::GRAD_FLOOR.copysign(if raw == 0.0 { 1.0 } else { raw })
                } else {
                    raw
                }
            })
            .collect())
    }
}

impl Hessian for NoisyCostFloorProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, _param: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        Ok(vec![vec![Self::H_DIAG, 0.0], vec![0.0, Self::H_DIAG]])
    }
}

/// 収束点近傍でコストが丸めで平坦になる問題: `COST_OFFSET + Σ dᵢ⁴/4`（`d = θ - target`）。
/// コストが`1e3`のため、`|d|`が約`5e-4`を切ると真の減少量（`d⁴/4`）がコストのULP（約`1.1e-13`）を
/// 下回り、コストは同じ値のまま勾配`d³`だけが下がり続ける（`n`個の対数尤度の和が大きい大標本の
/// 収束点近傍の模擬）。コストの`COST_OFFSET`は`f64`で丸めずに足すので、減少量がULPを下回ると
/// 隣のパラメータ点のコストが完全に一致する。
pub(super) struct FlatCostQuarticProblem;

impl FlatCostQuarticProblem {
    pub(super) const TARGET: [f64; 2] = [1.0, -0.5];
    const COST_OFFSET: f64 = 1.0e3;
}

impl CostFunction for FlatCostQuarticProblem {
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, p: &Self::Param) -> Result<Self::Output, OptimizerError> {
        let quartic: f64 = p
            .iter()
            .zip(Self::TARGET)
            .map(|(x, t)| (x - t).powi(4) / 4.0)
            .sum();
        Ok(Self::COST_OFFSET + quartic)
    }
}

impl Gradient for FlatCostQuarticProblem {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, p: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        Ok(p.iter()
            .zip(Self::TARGET)
            .map(|(x, t)| (x - t).powi(3))
            .collect())
    }
}

impl Hessian for FlatCostQuarticProblem {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;
    fn hessian(&self, p: &Self::Param) -> Result<Self::Hessian, OptimizerError> {
        let k = p.len();
        Ok((0..k)
            .map(|i| {
                (0..k)
                    .map(|j| {
                        if i == j {
                            3.0 * (p[i] - Self::TARGET[i]).powi(2)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect())
    }
}
