//! 多項ロジットの分離のLPを解く、双対の単体法[`DualSimplex`]。
//!
//! 2値・順序モデル・TobitのLPは`shared/linear_program.rs`の`DenseSimplex`（主問題のタブロー）で
//! 解く。多項ロジットは変数が`(J-1)k`個になり、作業集合も数千行になるので、基底が変数の数の
//! 正方行列で済むこちらを使う。行を足すと列が1本増えるだけで今の基底は許容のままなので、
//! `shared::linear_program::LinearProgramSolver`（1つのLPを解く）とは別の形にしている。
//!
//! 悪条件のデータ（ほぼ同じ列がある等）では`DenseSimplex`より失敗が多いので、他のモデルには
//! 使わない。多項ロジットでは、変数が少なければ失敗したときに`DenseSimplex`で
//! 解き直す（`lp.rs`の`detect_multinomial_separation`）。

use faer::Mat;
use faer::linalg::solvers::Solve;

use crate::shared::linear_program::LpError;

/// `|x_j|`が`bound`をこれより大きく超えたら、`w_j`を入れる。
const OPTIMALITY_TOLERANCE: f64 = 1e-9;
/// 制約の簡約費用（`b_i - a_i'x`）がこれより負なら`λ_i`を入れる。**右辺の摂動（`1e-11`級）より
/// 十分小さく取ること**: 許容領域が原点だけの錐制約では、解が摂動と同じ桁になる。
const CONSTRAINT_TOLERANCE: f64 = 1e-12;
/// ピボット要素の絶対値の下限（ゼロ割・桁落ちを避ける）。
const PIVOT_TOLERANCE: f64 = 1e-9;
/// 1回の`maximize`のピボット回数の上限を決める係数（`変数の数+制約の数`に掛ける）。
const PIVOT_LIMIT_FACTOR: usize = 50;
/// 退化を避けるため、制約の右辺に足す決定的な微小摂動の基準値（[`rhs_perturbation`]）。
const RHS_PERTURBATION: f64 = 1e-11;
/// 目的関数の係数に足す決定的な微小摂動の基準値（[`objective_perturbation`]）。
const OBJECTIVE_PERTURBATION: f64 = 1e-9;
/// 最適と判定した基底の`λ`がこれより負なら、数値的な異常とする。
const FEASIBILITY_TOLERANCE: f64 = 1e-7;
/// ステップ長がこれ以下のピボットを退化ピボットとみなす。
const DEGENERATE_STEP_TOLERANCE: f64 = 1e-13;
/// 退化ピボットがこの回数続いたらBland規則に切り替える。
const DEGENERATE_PIVOTS_BEFORE_BLAND: usize = 100;
/// 基底の逆行列を作り直すまでのピボット回数。
const REFACTOR_INTERVAL: usize = 100;
/// 基底の`w_j`の値の絶対値がこれより大きいときだけ、作り直した値の符号を採る。
const SIGN_TOLERANCE: f64 = 1e-11;

/// 双対問題の変数。Bland規則の順序は、全ての`Residual`の後に`Multiplier`。
#[derive(Debug, Clone, Copy, PartialEq)]
enum Variable {
    /// 符号が自由な残差`w_j`（列は単位ベクトル`e_j`、費用は`bound |w_j|`）。
    Residual(usize),
    /// 制約`i`の乗数`λ_i >= 0`（列は`a_i`、費用は摂動を足した右辺）。
    Multiplier(usize),
}

#[derive(Debug)]
struct Constraint {
    /// `a_i`の非零成分。
    column: Vec<(usize, f64)>,
    /// 摂動を足した右辺。
    cost: f64,
}

/// 入る変数。
#[derive(Debug)]
struct Entering {
    variable: Variable,
    /// 値を動かす向き（`Multiplier`は常に`1.0`）。
    direction: f64,
    /// 簡約費用（負）。
    reduced_cost: f64,
}

/// 比検定で、基底の変数が0に達する点。
#[derive(Debug)]
struct Breakpoint {
    /// 基底の中の位置。
    position: usize,
    /// そこまでのステップ長。
    length: f64,
    /// 変化の速さ`|Δ|`。
    rate: f64,
    /// 通り越したときの傾きの増分。通り越せない（`λ`）なら`None`。
    slope_increase: Option<f64>,
}

/// 双対問題を解く単体法。
///
/// ```text
/// minimize    Σ_i b_i λ_i + bound Σ_j |w_j|
/// subject to  Σ_i a_i λ_i + w = c,   λ >= 0
/// ```
///
/// この問題の単体乗数が元の問題の解`x`になる（元の問題から見ると双対単体法にあたる）。基底は
/// 変数の数`k`の正方行列なので、制約が多くても大きくならない。制約を足すことは列を足すことに
/// 当たり、今の基底は許容のままなので、そこから解き直せる。最初の基底は`w = c`で、Phase 1は
/// 要らない。
///
/// - **ピボット規則**: 簡約費用が最も負の変数を入れる（Dantzig規則）。退化ピボットが
///   `DEGENERATE_PIVOTS_BEFORE_BLAND`回続いたら、巡回しないBland規則に切り替え、
///   非退化ピボットが出たら戻す。
/// - **比検定**: 符号が自由な`w_j`は0を通り越せるので、目的関数の傾きが負である間は先へ進む
///   （通り越すと傾きが`2 bound |Δ_j|`増える）。`λ_i`は0で止まる。
/// - **右辺の摂動**: 制約の右辺に、行ごとに異なる`1e-11`級の決定的な値を足す
///   （`rhs_perturbation`）。双対では`λ`の費用になる（双対の退化を解く）。分離検出で
///   ほぼ分離のデータを分離とみなす境界もこの大きさで決まる。
/// - **目的関数の摂動**: `c`の成分ごとに、符号の向きに`1e-9`級の決定的な値を足す
///   （`objective_perturbation`）。双対では基底の変数の値を決める右辺なので、`c`の多くが0の問題
///   （厳密な当てはまりのLP）でも、最初の基底が退化しない。返す解は摂動後の目的関数の最適解で、
///   元の目的関数の値は最適値から`1e-9 × 変数の数`の桁しか離れない。
/// - 最適と判定したら、`λ`が非負であることを確かめてから返す。
/// - 基底の逆行列は、`REFACTOR_INTERVAL`回のピボットごとと、最適と判定したときに作り直す。
#[derive(Debug)]
pub(super) struct DualSimplex {
    objective: Vec<f64>,
    bound: f64,
    constraints: Vec<Constraint>,
    /// 基底の変数（`k`個。添字が基底の中の位置）。
    basis: Vec<Variable>,
    residual_in_basis: Vec<bool>,
    multiplier_in_basis: Vec<bool>,
    /// 基底行列の逆行列（`k×k`、行優先）。
    inverse: Vec<f64>,
    /// 基底の変数の値（位置の順）。
    values: Vec<f64>,
    /// 基底の`w_j`の符号（位置の順。値が0のときの費用の向きも決める）。
    signs: Vec<f64>,
    pivots_since_refactor: usize,
}

impl DualSimplex {
    /// 目的関数`c`と箱の大きさを決めて、箱以外の制約が無いLPを作る。
    pub(super) fn new(objective: &[f64], bound: f64) -> Result<Self, LpError> {
        if !objective.iter().all(|v| v.is_finite()) || !bound.is_finite() || bound <= 0.0 {
            return Err(LpError::InvalidInput);
        }
        let k = objective.len();
        let objective: Vec<f64> = objective
            .iter()
            .enumerate()
            .map(|(j, &c)| {
                let shift = objective_perturbation(j);
                if c >= 0.0 { c + shift } else { c - shift }
            })
            .collect();
        let mut inverse = vec![0.0; k * k];
        for j in 0..k {
            inverse[j * k + j] = 1.0;
        }
        Ok(Self {
            values: objective.clone(),
            signs: objective.iter().map(|c| c.signum()).collect(),
            objective,
            bound,
            constraints: Vec::new(),
            basis: (0..k).map(Variable::Residual).collect(),
            residual_in_basis: vec![true; k],
            multiplier_in_basis: Vec::new(),
            inverse,
            pivots_since_refactor: 0,
        })
    }

    /// 制約`row'x <= rhs`（`rhs >= 0`。原点が常に許容解）を足す。
    pub(super) fn add_constraint(&mut self, row: &[f64], rhs: f64) -> Result<(), LpError> {
        if row.len() != self.objective.len() {
            return Err(LpError::DimensionMismatch);
        }
        if !row.iter().all(|v| v.is_finite()) || !rhs.is_finite() {
            return Err(LpError::InvalidInput);
        }
        if rhs < 0.0 {
            return Err(LpError::OriginInfeasible);
        }
        let column = row
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(j, &v)| (j, v))
            .collect();
        let cost = rhs + rhs_perturbation(self.constraints.len());
        self.constraints.push(Constraint { column, cost });
        self.multiplier_in_basis.push(false);
        Ok(())
    }

    /// 今の制約での最適解`x`（長さは変数の数、各成分は`[-bound, bound]`内）。
    pub(super) fn maximize(&mut self) -> Result<Vec<f64>, LpError> {
        let limit = PIVOT_LIMIT_FACTOR * (self.objective.len() + self.constraints.len());
        let mut pivots = 0;
        let mut degenerate_run = 0;
        loop {
            let prices = self.prices();
            let bland = degenerate_run >= DEGENERATE_PIVOTS_BEFORE_BLAND;
            let Some(entering) = self.entering(&prices, bland) else {
                // 逆行列を作り直した値でも最適なら終わる。
                if self.pivots_since_refactor == 0 {
                    if !self.multipliers_are_nonnegative() {
                        return Err(LpError::DegeneratePivot);
                    }
                    let bound = self.bound;
                    return Ok(prices.iter().map(|v| v.clamp(-bound, bound)).collect());
                }
                self.refactor()?;
                continue;
            };
            if pivots == limit {
                return Err(LpError::IterationLimit { pivots });
            }
            pivots += 1;
            let length = self.pivot(&entering, bland)?;
            degenerate_run = if length <= DEGENERATE_STEP_TOLERANCE {
                degenerate_run + 1
            } else {
                0
            };
            if self.pivots_since_refactor >= REFACTOR_INTERVAL {
                self.refactor()?;
            }
        }
    }

    /// 単体乗数（基底の費用`×`基底の逆行列）。最適な基底では元の問題の解になる。
    fn prices(&self) -> Vec<f64> {
        let k = self.objective.len();
        let mut prices = vec![0.0; k];
        for (position, variable) in self.basis.iter().enumerate() {
            let cost = match *variable {
                Variable::Residual(_) => self.bound * self.signs[position],
                Variable::Multiplier(i) => self.constraints[i].cost,
            };
            for (price, &v) in prices
                .iter_mut()
                .zip(&self.inverse[position * k..(position + 1) * k])
            {
                *price += cost * v;
            }
        }
        prices
    }

    /// 基底の`λ`が全て非負か（`NaN`は非負でないとみなす）。長いステップの比検定は負の値を0と
    /// して扱うので、丸め誤差で負になった`λ`は、簡約費用からは分からない。そのまま返すと、解が
    /// 最適でないのに「分離なし」と判定しうる。
    fn multipliers_are_nonnegative(&self) -> bool {
        self.basis
            .iter()
            .zip(&self.values)
            .all(|(variable, &value)| {
                matches!(variable, Variable::Residual(_)) || value >= -FEASIBILITY_TOLERANCE
            })
    }

    /// 簡約費用が負の非基底の変数。Dantzig規則なら最も負のもの、Bland規則なら順序が最初のもの。
    fn entering(&self, prices: &[f64], bland: bool) -> Option<Entering> {
        let residuals = prices
            .iter()
            .enumerate()
            .filter(|&(j, _)| !self.residual_in_basis[j])
            .filter_map(|(j, &price)| {
                let reduced_cost = self.bound - price.abs();
                (reduced_cost < -OPTIMALITY_TOLERANCE).then(|| Entering {
                    variable: Variable::Residual(j),
                    direction: price.signum(),
                    reduced_cost,
                })
            });
        let multipliers = self
            .constraints
            .iter()
            .enumerate()
            .filter(|&(i, _)| !self.multiplier_in_basis[i])
            .filter_map(|(i, constraint)| {
                let activity: f64 = constraint.column.iter().map(|&(j, v)| v * prices[j]).sum();
                let reduced_cost = constraint.cost - activity;
                (reduced_cost < -CONSTRAINT_TOLERANCE).then_some(Entering {
                    variable: Variable::Multiplier(i),
                    direction: 1.0,
                    reduced_cost,
                })
            });
        let mut candidates = residuals.chain(multipliers);
        if bland {
            candidates.next()
        } else {
            candidates.min_by(|a, b| a.reduced_cost.total_cmp(&b.reduced_cost))
        }
    }

    /// `entering`を基底に入れるピボットを行い、ステップ長を返す。
    fn pivot(&mut self, entering: &Entering, bland: bool) -> Result<f64, LpError> {
        let k = self.objective.len();
        // `B⁻¹ a`（`a`は入る変数の列）。
        let alpha: Vec<f64> = (0..k)
            .map(|position| {
                let row = &self.inverse[position * k..(position + 1) * k];
                match entering.variable {
                    Variable::Residual(j) => row[j],
                    Variable::Multiplier(i) => self.constraints[i]
                        .column
                        .iter()
                        .map(|&(j, v)| row[j] * v)
                        .sum(),
                }
            })
            .collect();
        let (leaving, length, passed) = self.ratio_test(&alpha, entering, bland)?;

        for position in passed {
            self.signs[position] = -self.signs[position];
        }
        for (value, &a) in self.values.iter_mut().zip(&alpha) {
            *value -= length * entering.direction * a;
        }
        match self.basis[leaving] {
            Variable::Residual(j) => self.residual_in_basis[j] = false,
            Variable::Multiplier(i) => self.multiplier_in_basis[i] = false,
        }
        match entering.variable {
            Variable::Residual(j) => self.residual_in_basis[j] = true,
            Variable::Multiplier(i) => self.multiplier_in_basis[i] = true,
        }
        self.basis[leaving] = entering.variable;
        self.values[leaving] = entering.direction * length;
        self.signs[leaving] = entering.direction;

        let scale = 1.0 / alpha[leaving];
        for v in &mut self.inverse[leaving * k..(leaving + 1) * k] {
            *v *= scale;
        }
        let pivot_row = self.inverse[leaving * k..(leaving + 1) * k].to_vec();
        for (position, &factor) in alpha.iter().enumerate() {
            if position == leaving || factor == 0.0 {
                continue;
            }
            for (v, &p) in self.inverse[position * k..(position + 1) * k]
                .iter_mut()
                .zip(&pivot_row)
            {
                *v -= factor * p;
            }
        }
        self.pivots_since_refactor += 1;
        Ok(length)
    }

    /// 退出する位置・ステップ長・通り越した`w_j`の位置を返す。
    fn ratio_test(
        &self,
        alpha: &[f64],
        entering: &Entering,
        bland: bool,
    ) -> Result<(usize, f64, Vec<usize>), LpError> {
        let mut breakpoints: Vec<Breakpoint> = Vec::new();
        for (position, variable) in self.basis.iter().enumerate() {
            // 値が減る速さ。
            let delta = entering.direction * alpha[position];
            let value = self.values[position];
            match *variable {
                Variable::Multiplier(_) if delta > PIVOT_TOLERANCE => {
                    breakpoints.push(Breakpoint {
                        position,
                        length: value.max(0.0) / delta,
                        rate: delta,
                        slope_increase: None,
                    });
                }
                Variable::Residual(_) if self.signs[position] * delta > PIVOT_TOLERANCE => {
                    breakpoints.push(Breakpoint {
                        position,
                        length: (self.signs[position] * value).max(0.0) / delta.abs(),
                        rate: delta.abs(),
                        slope_increase: Some(2.0 * self.bound * delta.abs()),
                    });
                }
                _ => {}
            }
        }
        // 双対の目的関数は下に有界なので、どこかで止まる。候補が無いのは数値的な退化。
        if bland {
            // Bland規則: 最小のステップ長。同じなら変数の順序が最初のもの。通り越さない。
            let order = |position: usize| match self.basis[position] {
                Variable::Residual(j) => j,
                Variable::Multiplier(i) => self.objective.len() + i,
            };
            return breakpoints
                .iter()
                .min_by(|a, b| {
                    a.length
                        .total_cmp(&b.length)
                        .then_with(|| order(a.position).cmp(&order(b.position)))
                })
                .map(|b| (b.position, b.length, Vec::new()))
                .ok_or(LpError::DegeneratePivot);
        }
        // 同じステップ長なら、ピボット要素の絶対値が大きいものを先にする。
        breakpoints.sort_by(|a, b| {
            a.length
                .total_cmp(&b.length)
                .then_with(|| b.rate.total_cmp(&a.rate))
        });
        let mut slope = entering.reduced_cost;
        let mut passed = Vec::new();
        for breakpoint in breakpoints {
            match breakpoint.slope_increase {
                Some(increase) if slope + increase < 0.0 => {
                    slope += increase;
                    passed.push(breakpoint.position);
                }
                _ => return Ok((breakpoint.position, breakpoint.length, passed)),
            }
        }
        Err(LpError::DegeneratePivot)
    }

    /// 基底の逆行列と基底の変数の値を、基底の列から作り直す。
    fn refactor(&mut self) -> Result<(), LpError> {
        let k = self.objective.len();
        let mut matrix = Mat::<f64>::zeros(k, k);
        for (position, variable) in self.basis.iter().enumerate() {
            match *variable {
                Variable::Residual(j) => matrix[(j, position)] = 1.0,
                Variable::Multiplier(i) => {
                    for &(j, v) in &self.constraints[i].column {
                        matrix[(j, position)] = v;
                    }
                }
            }
        }
        let inverse = matrix.partial_piv_lu().solve(Mat::<f64>::identity(k, k));
        for i in 0..k {
            for j in 0..k {
                let v = inverse[(i, j)];
                if !v.is_finite() {
                    return Err(LpError::DegeneratePivot);
                }
                self.inverse[i * k + j] = v;
            }
        }
        for position in 0..k {
            let value: f64 = self.inverse[position * k..(position + 1) * k]
                .iter()
                .zip(&self.objective)
                .map(|(a, c)| a * c)
                .sum();
            self.values[position] = value;
            if matches!(self.basis[position], Variable::Residual(_)) && value.abs() > SIGN_TOLERANCE
            {
                self.signs[position] = value.signum();
            }
        }
        self.pivots_since_refactor = 0;
        Ok(())
    }
}

/// 目的関数の第`j`成分に足す微小摂動（`1e-9`〜`2e-9`）。
fn objective_perturbation(j: usize) -> f64 {
    // 右辺の摂動とは別の無理数（プラスチック数の逆数）でばらつかせる（決定的）。
    let frac = (j as f64 * 0.754_877_666_246_692_7).fract();
    OBJECTIVE_PERTURBATION * (1.0 + frac)
}

/// 制約`i`の右辺に足す微小摂動（`1e-11`〜`2e-11`）。右辺が全て0の錐制約は強く退化するので、
/// 行ごとに異なる微小値を足して退化を解く。解は元の問題の制約を`2e-11`（`bound`に対する相対）
/// 以内でしか破らない。呼び出し側の違反判定の許容幅はこれより十分大きくとること。
fn rhs_perturbation(i: usize) -> f64 {
    // 黄金比の小数部で行ごとにばらつかせる（決定的）。
    let frac = (i as f64 * 0.618_033_988_749_894_9).fract();
    RHS_PERTURBATION * (1.0 + frac)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};
    use faer::linalg::solvers::Solve;

    fn solve(objective: &[f64], rows: &[Vec<f64>], rhs: &[f64], bound: f64) -> Vec<f64> {
        let mut program = DualSimplex::new(objective, bound).unwrap();
        for (row, &b) in rows.iter().zip(rhs) {
            program.add_constraint(row, b).unwrap();
        }
        program.maximize().unwrap()
    }

    // 単体法は退化を避けるため右辺に`2e-11`以下の摂動を足す（`rhs_perturbation`）ので、
    // 解は厳密な値から最大でこの程度ずれる。以下のアサーションの許容幅`1e-9`はそれに合わせた値。
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn without_constraints_the_solution_is_the_box_corner_matching_the_objective_signs() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "without_constraints_the_solution_is_the_box_corner_matching_the_objective_signs",
            || {
                let x = solve(&[2.0, -3.0, 0.5], &[], &[], 1.0);
                assert_eq!(x, vec![1.0, -1.0, 1.0]);
            },
        );
    }

    #[test]
    fn respects_the_bound_value() {
        within_timeout(NUMERIC_TEST_LIMIT, "respects_the_bound_value", || {
            let x = solve(&[1.0, -1.0], &[], &[], 2.5);
            assert_eq!(x, vec![2.5, -2.5]);
        });
    }

    /// 摂動と同じ桁（`1e-12`）の違いを見分けること。制約は`6x <= 0`・`7.47x <= 0`（右辺は摂動で
    /// `1e-11`級になる）で、許される`x`の上限は約`1.67e-12`と`2.17e-12`。制約の許容幅
    /// （`CONSTRAINT_TOLERANCE`）が摂動と同じ桁だと、緩い方の制約だけで終わる。
    #[test]
    fn resolves_constraints_that_differ_at_the_perturbation_scale() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "resolves_constraints_that_differ_at_the_perturbation_scale",
            || {
                let expected = rhs_perturbation(0) / 6.0;
                // どちらを先に足しても同じ。右辺の摂動は足した順で決まるので、期待値も変わる。
                let x = solve(&[1.0], &[vec![6.0], vec![7.47]], &[0.0, 0.0], 1.0);
                assert!((x[0] - expected).abs() < 1e-13, "x={:e}", x[0]);
                let x = solve(&[1.0], &[vec![7.47], vec![6.0]], &[0.0, 0.0], 1.0);
                let expected = (rhs_perturbation(0) / 7.47).min(rhs_perturbation(1) / 6.0);
                assert!((x[0] - expected).abs() < 1e-13, "x={:e}", x[0]);
            },
        );
    }

    #[test]
    fn solves_a_simple_constrained_problem() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "solves_a_simple_constrained_problem",
            || {
                // max x + y  s.t. x + y <= 1.5, |x|,|y| <= 1  → 最適値1.5
                let x = solve(&[1.0, 1.0], &[vec![1.0, 1.0]], &[1.5], 1.0);
                assert!((dot(&[1.0, 1.0], &x) - 1.5).abs() < 1e-9);
                assert!(x.iter().all(|v| v.abs() <= 1.0 + 1e-9));
            },
        );
    }

    #[test]
    fn solves_a_degenerate_cone_problem_without_cycling() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "solves_a_degenerate_cone_problem_without_cycling",
            || {
                // 錐制約（右辺が全て0）: -x <= 0, -y <= 0, x - y <= 0 → 0 <= x <= y <= 1。
                // max x の最適解は x = y = 1。
                let rows = vec![vec![-1.0, 0.0], vec![0.0, -1.0], vec![1.0, -1.0]];
                let x = solve(&[1.0, 0.0], &rows, &[0.0, 0.0, 0.0], 1.0);
                assert!((x[0] - 1.0).abs() < 1e-9);
                assert!((x[1] - 1.0).abs() < 1e-9);
            },
        );
    }

    #[test]
    fn returns_the_origin_when_the_cone_contains_only_the_origin() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "returns_the_origin_when_the_cone_contains_only_the_origin",
            || {
                // x <= 0 かつ -x <= 0 のとき x = 0 のみが許容。
                let x = solve(&[1.0], &[vec![1.0], vec![-1.0]], &[0.0, 0.0], 1.0);
                assert!(x[0].abs() < 1e-9);
            },
        );
    }

    #[test]
    fn handles_duplicate_constraint_rows() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "handles_duplicate_constraint_rows",
            || {
                let rows = vec![vec![1.0, 1.0]; 5];
                let x = solve(&[1.0, 1.0], &rows, &[1.0; 5], 1.0);
                assert!((dot(&[1.0, 1.0], &x) - 1.0).abs() < 1e-9);
            },
        );
    }

    #[test]
    fn returns_an_empty_solution_for_zero_variables() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "returns_an_empty_solution_for_zero_variables",
            || {
                let x = solve(&[], &[], &[], 1.0);
                assert!(x.is_empty());
            },
        );
    }

    #[test]
    fn rejects_a_negative_right_hand_side() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "rejects_a_negative_right_hand_side",
            || {
                let mut program = DualSimplex::new(&[1.0], 1.0).unwrap();
                let err = program.add_constraint(&[1.0], -1.0).unwrap_err();
                assert_eq!(err, LpError::OriginInfeasible);
            },
        );
    }

    #[test]
    fn rejects_inconsistent_dimensions() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "rejects_inconsistent_dimensions",
            || {
                let mut program = DualSimplex::new(&[1.0, 1.0], 1.0).unwrap();
                let err = program.add_constraint(&[1.0], 0.0).unwrap_err();
                assert_eq!(err, LpError::DimensionMismatch);
            },
        );
    }

    #[test]
    fn rejects_non_finite_input_and_invalid_bound() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "rejects_non_finite_input_and_invalid_bound",
            || {
                for (objective, bound) in [
                    (f64::NAN, 1.0),
                    (1.0, f64::INFINITY),
                    (1.0, 0.0),
                    (1.0, -1.0),
                ] {
                    let err = DualSimplex::new(&[objective], bound).unwrap_err();
                    assert_eq!(err, LpError::InvalidInput);
                }
                let mut program = DualSimplex::new(&[1.0], 1.0).unwrap();
                for (row, rhs) in [(f64::NAN, 0.0), (1.0, f64::INFINITY)] {
                    let err = program.add_constraint(&[row], rhs).unwrap_err();
                    assert_eq!(err, LpError::InvalidInput);
                }
            },
        );
    }

    /// 頂点列挙による全探索（`k`個の有効な制約を選んで連立方程式を解き、許容解のうち目的関数最大のもの）。
    fn brute_force_optimum(objective: &[f64], rows: &[Vec<f64>], rhs: &[f64], bound: f64) -> f64 {
        let k = objective.len();
        // 制約を `a'x <= b` の形に統一（箱制約も `±x_j <= bound` として加える）。
        let mut all_rows: Vec<(Vec<f64>, f64)> =
            rows.iter().cloned().zip(rhs.iter().copied()).collect();
        for j in 0..k {
            let mut up = vec![0.0; k];
            up[j] = 1.0;
            all_rows.push((up.clone(), bound));
            up[j] = -1.0;
            all_rows.push((up, bound));
        }
        let mut best = f64::NEG_INFINITY;
        let total = all_rows.len();
        // `total`本から`k`本を選ぶ全ての組合せ（添字の昇順）を順に調べる。
        let mut chosen: Vec<usize> = (0..k).collect();
        loop {
            let a = faer::Mat::from_fn(k, k, |i, j| all_rows[chosen[i]].0[j]);
            let b = faer::Mat::from_fn(k, 1, |i, _| all_rows[chosen[i]].1);
            let x = a.full_piv_lu().solve(&b);
            let x: Vec<f64> = (0..k).map(|i| *x.get(i, 0)).collect();
            if x.iter().all(|v| v.is_finite())
                && all_rows.iter().all(|(row, rhs)| dot(row, &x) <= rhs + 1e-9)
            {
                best = best.max(dot(objective, &x));
            }
            // 次の組合せへ（最後の位置から繰り上げる）。
            let Some(pos) = (0..k).rev().find(|&p| chosen[p] < total - (k - p)) else {
                break;
            };
            chosen[pos] += 1;
            for p in pos + 1..k {
                chosen[p] = chosen[p - 1] + 1;
            }
        }
        best
    }

    /// 簡易な線形合同法（テストの再現性のため外部の乱数に依存しない）。
    struct Lcg(u64);
    impl Lcg {
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    #[test]
    fn matches_brute_force_vertex_enumeration_on_random_problems() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "matches_brute_force_vertex_enumeration_on_random_problems",
            || {
                let mut rng = Lcg(12345);
                for trial in 0..200 {
                    let k = 2 + trial % 2; // 2または3変数
                    let m = 3 + trial % 5;
                    let objective: Vec<f64> = (0..k).map(|_| rng.next_unit()).collect();
                    let rows: Vec<Vec<f64>> = (0..m)
                        .map(|_| (0..k).map(|_| rng.next_unit()).collect())
                        .collect();
                    // 半分は右辺が全て0の錐制約（退化）、残りは非負の乱数。
                    let rhs: Vec<f64> = (0..m)
                        .map(|_| {
                            if trial % 2 == 0 {
                                0.0
                            } else {
                                rng.next_unit().abs()
                            }
                        })
                        .collect();
                    let x = solve(&objective, &rows, &rhs, 1.0);
                    let got = dot(&objective, &x);
                    let want = brute_force_optimum(&objective, &rows, &rhs, 1.0);
                    assert!(
                        (got - want).abs() < 1e-8,
                        "trial {trial}: simplex {got} vs brute force {want}"
                    );
                    // 返った解自体も許容解であること。
                    for (row, &b) in rows.iter().zip(&rhs) {
                        assert!(
                            dot(row, &x) <= b + 1e-9,
                            "trial {trial}: constraint violated"
                        );
                    }
                    assert!(x.iter().all(|v| v.abs() <= 1.0 + 1e-9));
                }
            },
        );
    }

    #[test]
    fn adding_constraints_after_solving_matches_brute_force_at_every_step() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "adding_constraints_after_solving_matches_brute_force_at_every_step",
            || {
                let mut rng = Lcg(31);
                for trial in 0..100 {
                    let k = 1 + trial % 4;
                    // 半分の試行は第1成分以外を0にする（厳密な当てはまりのLPの形）。
                    let objective: Vec<f64> = (0..k)
                        .map(|j| {
                            let v = rng.next_unit();
                            if trial % 8 < 4 || j == 0 { v } else { 0.0 }
                        })
                        .collect();
                    let mut program = DualSimplex::new(&objective, 1.0).unwrap();
                    let mut rows: Vec<Vec<f64>> = Vec::new();
                    let mut rhs: Vec<f64> = Vec::new();
                    for step in 0..8 {
                        let row: Vec<f64> = (0..k).map(|_| rng.next_unit()).collect();
                        // 右辺0（錐の制約）と正の値を混ぜる。
                        let b = if step % 2 == 0 {
                            0.0
                        } else {
                            rng.next_unit().abs()
                        };
                        program.add_constraint(&row, b).unwrap();
                        rows.push(row);
                        rhs.push(b);
                        let x = program.maximize().unwrap();
                        let best = brute_force_optimum(&objective, &rows, &rhs, 1.0);
                        assert!(
                            (dot(&objective, &x) - best).abs() < 1e-7,
                            "trial {trial}, step {step}: {} vs {best}",
                            dot(&objective, &x)
                        );
                    }
                }
            },
        );
    }

    /// 目的関数の成分がほとんど0の錐のLPは、最初の基底が強く退化する。目的関数の摂動が無いと
    /// ピボット上限に達する（時間切れで失敗する）。許される`θ`は原点だけ。
    #[test]
    fn finishes_when_most_of_the_objective_is_zero() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "finishes_when_most_of_the_objective_is_zero",
            || {
                let k = 100;
                let mut rng = Lcg(2);
                let mut objective = vec![0.0; k];
                objective[k - 1] = 1.0;
                let mut program = DualSimplex::new(&objective, 1.0).unwrap();
                for _ in 0..10 * k {
                    let row: Vec<f64> = (0..k).map(|_| rng.next_unit()).collect();
                    program.add_constraint(&row, 0.0).unwrap();
                }
                let x = program.maximize().unwrap();
                assert!(x[k - 1].abs() < 1e-9, "{:e}", x[k - 1]);
            },
        );
    }

    /// `maximize`は、最適と判定した基底に負の`λ`があれば解を返さない。
    #[test]
    fn maximize_rejects_an_optimal_looking_basis_with_a_negative_multiplier() {
        let mut program = DualSimplex::new(&[1.0], 1.0).unwrap();
        program.add_constraint(&[1.0], 0.0).unwrap();
        // 残差を`λ`に入れ替えた基底（簡約費用はどれも負でない）で、`λ`が負になった状態を作る。
        program.basis[0] = Variable::Multiplier(0);
        program.residual_in_basis[0] = false;
        program.multiplier_in_basis[0] = true;
        program.values[0] = -1.0;
        assert_eq!(program.maximize(), Err(LpError::DegeneratePivot));
    }

    #[test]
    fn a_basis_with_a_negative_multiplier_is_not_feasible() {
        let mut program = DualSimplex::new(&[1.0], 1.0).unwrap();
        program.add_constraint(&[1.0], 0.0).unwrap();
        assert!(program.multipliers_are_nonnegative());
        // 基底の残差を`λ`に入れ替え、丸め誤差で負になった状態を作る。
        program.basis[0] = Variable::Multiplier(0);
        for (value, feasible) in [(0.5, true), (-1e-9, true), (-1.0, false), (f64::NAN, false)] {
            program.values[0] = value;
            assert_eq!(
                program.multipliers_are_nonnegative(),
                feasible,
                "value={value}"
            );
        }
    }
}
