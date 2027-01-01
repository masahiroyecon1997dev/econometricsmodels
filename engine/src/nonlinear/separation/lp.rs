//! 分離の有無を決める線形計画（制約生成）と、その閾値。
//!
//! LPの解き方は2通りある。2値・順序モデル・Tobitは、毎回作業集合の全行を
//! [`LinearProgramSolver`]（`DenseSimplex`）で解き直す。多項ロジットは、行を足しながら前の基底から
//! 解き続ける`DualSimplex`（`dual_simplex.rs`）で解き、数値的に完了しなければ`DenseSimplex`で
//! 解き直す（[`detect_multinomial_separation`]）。どちらも[`CuttingPlaneLp`]として同じループを通る。

use faer::Mat;

use super::SeparationVerdict;
use super::dual_simplex::DualSimplex;
use super::rows::{BLOCK_ROWS, SeparationRows, SignedRows};
use crate::nonlinear::common::{ColumnScale, MleError};
use crate::shared::linear_program::{BoxBoundedLp, DenseSimplex, LinearProgramSolver, LpError};

/// LPの解が制約を破っているとみなす閾値（単位長にそろえた行との余弦）。
const VIOLATION_TOLERANCE: f64 = 1e-9;

/// 作業集合内の行が`VIOLATION_TOLERANCE`を超えて違反していても、この値以内なら単体法の
/// 数値誤差とみなして許容する。これを超えたら数値的な異常として扱う。
const WORKING_SET_NOISE_TOLERANCE: f64 = 1e-6;

/// LPの解の最大マージンがこれを超えたら分離ありとする。正常なデータでは解は原点（雑音を
/// 含めても`1e-12`程度）で、分離があれば分離した観測に`O(1)`のマージンが付く。
const SEPARATION_MARGIN_THRESHOLD: f64 = 1e-6;

/// 厳密な当てはまりのLPで、同次化の尺度`t`（箱の上限1まで）の最大値がこれを超えたら退化とする。
/// 退化していなければ`t`は0（摂動の`1e-11`級の雑音を残差で割った値）で、していれば当てはまる係数の大きさの逆数
/// （標準化した空間で通常`O(1)`〜`1e-3`）になる。閾値は、`σ`が`y`の尺度の`1e-5`倍のデータ
/// （`tests/nonlinear/test_tobit_validation.py`の極小ノイズのケース）を退化と誤判定しない値。
const EXACT_FIT_SCALE_THRESHOLD: f64 = 1e-4;

/// 制約生成の1ラウンドで作業集合に足す、違反の大きい制約の最大本数。
const ROWS_ADDED_PER_ROUND: usize = 64;

/// 最初の作業集合にする、等間隔に取った観測の行の本数の目安（[`seed_rows`]）。増やすとLPが
/// 重くなり、カテゴリの多い順序モデルは速くなるが、変数の多い2値モデルなどは遅くなる。
const SEED_ROWS: usize = 128;

/// 作業集合の行数の上限（単体法のタブローが`行数×(2·変数+行数)`に膨らむため）。実測の
/// 作業集合は数百本以下。到達したら数値的な異常として扱う。
const MAX_WORKING_ROWS: usize = 2000;

/// 制約生成のラウンド数の上限（実測は分離が無ければ5回以下、分離があれば12回以下。到達したら
/// 数値的な異常として扱う）。
const MAX_ROUNDS: usize = 200;

/// 多項ロジットで、`DualSimplex`が失敗したときに`DenseSimplex`で解き直す変数の数の上限。実測では
/// 144変数までは解き直しが全て成功し（最大46秒）、180・288変数は解き直しも失敗して、失敗するまでに
/// 2分〜16分かかった（比検定に同点の許容幅`1e-15`を置いていた時点の実測で、厳密比較では
/// 測り直していない）。
const MAX_VARIABLES_FOR_RESOLVE: usize = 150;

/// 多項ロジットの最初の作業集合の行数の下限と、1ラウンドに足す行数の下限。
const MULTINOMIAL_MIN_SEED_ROWS: usize = 256;
const MULTINOMIAL_MIN_ROWS_ADDED_PER_ROUND: usize = 64;

/// 制約生成の作業集合の大きさ。
#[derive(Debug, Clone, Copy)]
struct Schedule {
    /// 最初の作業集合の行数の目安（[`seed_rows`]）。
    seed_rows: usize,
    /// 1ラウンドに足す行の最大本数。
    rows_added_per_round: usize,
    /// 作業集合の行数の上限。
    max_working_rows: usize,
}

impl Schedule {
    /// 作業集合の全行を毎回解き直す`DenseSimplex`向け（2値・順序モデル・Tobit）。
    const RESOLVED: Self = Self {
        seed_rows: SEED_ROWS,
        rows_added_per_round: ROWS_ADDED_PER_ROUND,
        max_working_rows: MAX_WORKING_ROWS,
    };

    /// 多項ロジット向け。作業集合は変数の数`p`の何倍にもなるので、`p`に比例させる。行数の上限は
    /// 無い（`DualSimplex`の作業領域は行数に依らず`p×p`で、行数は[`MAX_ROUNDS`]で抑えられる）。
    fn multinomial(n_variables: usize) -> Self {
        Self {
            seed_rows: MULTINOMIAL_MIN_SEED_ROWS.max(4 * n_variables),
            rows_added_per_round: MULTINOMIAL_MIN_ROWS_ADDED_PER_ROUND.max(n_variables),
            max_working_rows: usize::MAX,
        }
    }
}

/// 作業集合の行を足しながら解くLP（`max c'θ s.t. 足した行の row'θ ≤ 0, |θⱼ| ≤ 1`）。目的関数と
/// 箱は作るときに決める。
trait CuttingPlaneLp {
    /// 制約`row'θ ≤ 0`を足す。
    fn add_row(&mut self, row: Vec<f64>) -> Result<(), LpError>;

    /// 今の行での最適解。1本以上足してから呼ぶ。
    fn solve(&mut self) -> Result<Vec<f64>, LpError>;
}

/// [`LinearProgramSolver`]で、毎回それまでの全行を解き直すLP。
struct Resolved<'a, S> {
    solver: &'a S,
    objective: Vec<f64>,
    rows: Vec<Vec<f64>>,
}

impl<S: LinearProgramSolver> CuttingPlaneLp for Resolved<'_, S> {
    fn add_row(&mut self, row: Vec<f64>) -> Result<(), LpError> {
        self.rows.push(row);
        Ok(())
    }

    fn solve(&mut self) -> Result<Vec<f64>, LpError> {
        let rhs = vec![0.0; self.rows.len()];
        self.solver.maximize(&BoxBoundedLp {
            objective: &self.objective,
            constraint_rows: &self.rows,
            rhs: &rhs,
            bound: 1.0,
        })
    }
}

impl CuttingPlaneLp for DualSimplex {
    fn add_row(&mut self, row: Vec<f64>) -> Result<(), LpError> {
        self.add_constraint(&row, 0.0)
    }

    fn solve(&mut self) -> Result<Vec<f64>, LpError> {
        self.maximize()
    }
}

/// 分離の有無を厳密に判定する（制約生成によるLP、`separation.rs`のモジュールdocコメント参照）。
pub(super) fn detect_separation<S: LinearProgramSolver>(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    solver: &S,
) -> Result<SeparationVerdict, MleError> {
    detect_separation_in_rows(&SignedRows::new(x, scale, y), solver)
}

/// 厳密な当てはまり（Tobitの`σ→0`の退化）の有無を判定する。`rows`は最後の変数が尺度`t`の同次化した
/// 制約で、目的関数は`t`。`t`が[`EXACT_FIT_SCALE_THRESHOLD`]を超えれば退化している。
pub(super) fn detect_exact_fit<R: SeparationRows, S: LinearProgramSolver>(
    rows: &R,
    solver: &S,
) -> Result<bool, MleError> {
    solve_by_constraint_generation(rows, solver, |_, theta| {
        theta.last().is_some_and(|&t| t > EXACT_FIT_SCALE_THRESHOLD)
    })
}

/// 制約の行（2値・順序モデル）から分離の有無を判定する。
pub(super) fn detect_separation_in_rows<R: SeparationRows, S: LinearProgramSolver>(
    rows: &R,
    solver: &S,
) -> Result<SeparationVerdict, MleError> {
    if lp_finds_separation(rows, solver)? {
        Ok(SeparationVerdict::Separated)
    } else {
        Ok(SeparationVerdict::NotSeparated)
    }
}

fn numerical_failure(detail: &str) -> MleError {
    MleError::SeparationCheckFailed {
        detail: detail.to_string(),
    }
}

/// 多項ロジットの行から分離の有無を判定する。[`DualSimplex`]で解き、数値的に完了しなければ、
/// 変数が[`MAX_VARIABLES_FOR_RESOLVE`]個以下のときだけ`DenseSimplex`で最初から解き直す。
///
/// `DualSimplex`は変数が多くても速いが、ほぼ同じ列があるデータでは`DenseSimplex`より失敗が多い。
pub(super) fn detect_multinomial_separation<R: SeparationRows>(
    rows: &R,
) -> Result<SeparationVerdict, MleError> {
    resolve_on_failure(
        detect_separation_with_dual_simplex(rows),
        rows.objective().len(),
        || detect_separation_in_rows(rows, &DenseSimplex),
    )
}

/// `first`が失敗し、変数の数が[`MAX_VARIABLES_FOR_RESOLVE`]以下のときだけ`second`を実行する。
/// 解き直さない場合は`first`の失敗を返し、解き直した場合は`second`の結果を返す。
fn resolve_on_failure(
    first: Result<SeparationVerdict, MleError>,
    n_variables: usize,
    second: impl FnOnce() -> Result<SeparationVerdict, MleError>,
) -> Result<SeparationVerdict, MleError> {
    first.or_else(|failure| {
        if n_variables <= MAX_VARIABLES_FOR_RESOLVE {
            second()
        } else {
            Err(failure)
        }
    })
}

/// 多項ロジットの行から分離の有無を判定する（LPは[`DualSimplex`]）。
pub(super) fn detect_separation_with_dual_simplex<R: SeparationRows>(
    rows: &R,
) -> Result<SeparationVerdict, MleError> {
    let found = solve_by_cutting_planes(
        rows,
        Schedule::multinomial(rows.objective().len()),
        |objective| DualSimplex::new(&objective, 1.0),
        |scan, _| scan.max_margin > SEPARATION_MARGIN_THRESHOLD,
    )?;
    Ok(if found {
        SeparationVerdict::Separated
    } else {
        SeparationVerdict::NotSeparated
    })
}

/// 最初の作業集合にする行。観測を等間隔に取り、その有効な行を全て返す（行の番号で等間隔に
/// 取ると、観測ごとに2行ある順序モデルで片側の行だけになりうる）。
///
/// 一部の行だけを制約にした錐は全行の錐を含むので、どこから始めても判定は変わらない。分離の
/// 無いデータは標本の錐がすでに原点だけになることが多く、LPと全行の走査が1回で終わる。
fn seed_rows<R: SeparationRows>(rows: &R, n_seed: usize) -> impl Iterator<Item = usize> + '_ {
    let per_observation = rows.rows_per_observation();
    let n_observations = rows.n_rows() / per_observation;
    let sampled = n_observations.min(n_seed / per_observation);
    (0..sampled)
        .flat_map(move |t| {
            let first = t * n_observations / sampled * per_observation;
            first..first + per_observation
        })
        .filter(|&r| rows.is_active(r))
}

/// 作業集合の外で違反した行のうち、違反の大きい順（同じなら番号の小さい順）に
/// `limit`本を選ぶ。違反行は全体の半分近くになることがあるので、全ては持たない。
struct WorstViolations {
    limit: usize,
    kept: Vec<(f64, usize)>,
    /// この値より小さいマージンだけが候補になる。
    cutoff: f64,
}

impl WorstViolations {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            kept: Vec::with_capacity(2 * limit),
            cutoff: -VIOLATION_TOLERANCE,
        }
    }

    /// 行の番号の昇順に呼ぶ（`cutoff`と同じマージンの後の行を捨ててよい前提）。
    fn offer(&mut self, margin: f64, row: usize) {
        if margin < self.cutoff {
            self.kept.push((margin, row));
            if self.kept.len() == 2 * self.limit {
                self.shrink();
            }
        }
    }

    fn shrink(&mut self) {
        if self.kept.len() > self.limit {
            self.kept.select_nth_unstable_by(self.limit - 1, |a, b| {
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
            });
            self.kept.truncate(self.limit);
            self.cutoff = self.kept[self.limit - 1].0;
        }
    }

    fn into_rows(mut self) -> Vec<usize> {
        self.shrink();
        self.kept.into_iter().map(|(_, row)| row).collect()
    }
}

/// LPの解`θ`に対する、全行の走査の結果。
struct MarginScan {
    /// 有効な行の`uᵣ'θ`の最大値。
    max_margin: f64,
    /// 作業集合内の違反行のマージンの最小値（違反が無ければ`0.0`）。
    worst_in_set: f64,
    /// 作業集合に足す行（作業集合の外の違反行。空なら`θ`は全ての制約を満たす）。
    new_rows: Vec<usize>,
}

fn scan_margins<R: SeparationRows>(
    rows: &R,
    theta: &[f64],
    in_working_set: &[bool],
    rows_added_per_round: usize,
) -> MarginScan {
    let n_rows = rows.n_rows();
    let mut buffer = vec![0.0_f64; BLOCK_ROWS.min(n_rows)];
    let mut max_margin = f64::NEG_INFINITY;
    let mut worst_in_set = 0.0_f64;
    let mut violations = WorstViolations::new(rows_added_per_round);
    for start in (0..n_rows).step_by(BLOCK_ROWS) {
        let block = &mut buffer[..BLOCK_ROWS.min(n_rows - start)];
        rows.margins_into(theta, start, block);
        for (r, &m) in (start..).zip(block.iter()) {
            if !rows.is_active(r) {
                continue;
            }
            max_margin = max_margin.max(m);
            if m < -VIOLATION_TOLERANCE {
                if in_working_set[r] {
                    worst_in_set = worst_in_set.min(m);
                } else {
                    violations.offer(m, r);
                }
            }
        }
    }
    MarginScan {
        max_margin,
        worst_in_set,
        new_rows: violations.into_rows(),
    }
}

/// 制約生成の作業集合。行そのものはLPが持つ。
struct WorkingSet {
    /// 行ごとの、作業集合に入っているか。
    contains: Vec<bool>,
    /// 入っている行の数。
    len: usize,
}

impl WorkingSet {
    fn new(n_rows: usize) -> Self {
        Self {
            contains: vec![false; n_rows],
            len: 0,
        }
    }

    /// 行`r`の制約`uᵣ'θ ≥ 0`を、`-uᵣ'θ ≤ 0`の形でLPに足す。
    fn add<R: SeparationRows, L: CuttingPlaneLp>(
        &mut self,
        rows: &R,
        r: usize,
        lp: &mut L,
    ) -> Result<(), MleError> {
        self.contains[r] = true;
        self.len += 1;
        lp.add_row(rows.unit_row(r).into_iter().map(|v| -v).collect())
            .map_err(lp_failure)
    }
}

fn lp_failure(error: LpError) -> MleError {
    numerical_failure(&error.to_string())
}

/// 制約生成でLPを解き、分離がある（解の最大マージンが閾値超）かを返す。
fn lp_finds_separation<R: SeparationRows, S: LinearProgramSolver>(
    rows: &R,
    solver: &S,
) -> Result<bool, MleError> {
    solve_by_constraint_generation(rows, solver, |scan, _| {
        scan.max_margin > SEPARATION_MARGIN_THRESHOLD
    })
}

/// [`LinearProgramSolver`]で解き直す制約生成。引数と戻り値は[`solve_by_cutting_planes`]と同じ。
fn solve_by_constraint_generation<R: SeparationRows, S: LinearProgramSolver>(
    rows: &R,
    solver: &S,
    decide: impl Fn(&MarginScan, &[f64]) -> bool,
) -> Result<bool, MleError> {
    solve_by_cutting_planes(
        rows,
        Schedule::RESOLVED,
        |objective| {
            Ok(Resolved {
                solver,
                objective,
                rows: Vec::new(),
            })
        },
        decide,
    )
}

/// 制約生成でLPを解き、全ての制約を満たした解`θ`について`decide`が返す値を返す。`start`は目的関数
/// （絶対値の最大を1にそろえたもの）からLPを作り、`decide`は最終の走査の結果と`θ`を受け取る。
fn solve_by_cutting_planes<R: SeparationRows, L: CuttingPlaneLp>(
    rows: &R,
    schedule: Schedule,
    start: impl FnOnce(Vec<f64>) -> Result<L, LpError>,
    decide: impl Fn(&MarginScan, &[f64]) -> bool,
) -> Result<bool, MleError> {
    let c = rows.objective();
    let c_scale = c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if c_scale == 0.0 {
        // `Σuᵢ = 0`。分離があれば`c'θ = Σ uᵢ'θ > 0`となるはずなので、分離は無い。
        return Ok(false);
    }
    let scaled_c: Vec<f64> = c.iter().map(|v| v / c_scale).collect();
    // 制約が無いときの最適解は、目的関数の符号に沿った箱の頂点。
    let corner: Vec<f64> = scaled_c
        .iter()
        .map(|v| v.signum() * f64::from(*v != 0.0))
        .collect();

    let mut lp = start(scaled_c).map_err(lp_failure)?;
    let mut working = WorkingSet::new(rows.n_rows());
    for r in seed_rows(rows, schedule.seed_rows) {
        working.add(rows, r, &mut lp)?;
    }

    for _ in 0..MAX_ROUNDS {
        let theta = if working.len == 0 {
            corner.clone()
        } else {
            lp.solve().map_err(lp_failure)?
        };

        let scan = scan_margins(
            rows,
            &theta,
            &working.contains,
            schedule.rows_added_per_round,
        );
        if scan.new_rows.is_empty() {
            // 作業集合内の行が許容を大きく超えて違反しているのは、単体法の数値的な異常。
            if scan.worst_in_set < -WORKING_SET_NOISE_TOLERANCE {
                return Err(numerical_failure(
                    "the linear program solution violates its own constraints",
                ));
            }
            return Ok(decide(&scan, &theta));
        }
        if working.len + scan.new_rows.len() > schedule.max_working_rows {
            return Err(numerical_failure("the working set grew too large"));
        }
        for r in scan.new_rows {
            working.add(rows, r, &mut lp)?;
        }
    }
    Err(numerical_failure(
        "the constraint generation did not converge",
    ))
}

#[cfg(test)]
mod tests {
    use super::super::ordered::OrderedRows;
    use super::super::test_support::*;

    use super::*;
    use std::cell::Cell;

    use crate::nonlinear::common::standardize_columns;

    use crate::shared::linear_program::DenseSimplex;
    use crate::shared::linear_program::LpError;

    fn verdict(x: &Mat<f64>, y: &Mat<f64>, has_intercept: bool) -> SeparationVerdict {
        let (_, scale) = standardize_columns(x, has_intercept);
        detect_separation(x, &scale, y, &DenseSimplex).unwrap()
    }

    fn is_separated(x: &Mat<f64>, y: &Mat<f64>) -> bool {
        verdict(x, y, true) == SeparationVerdict::Separated
    }

    /// `k`変数の連続変数（切片込みで`k+1`列）で、`y = 1[Σxⱼ > 0]`の完全分離データ。
    fn complete_separation_data(n: usize, k: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
        let mut rng = Lcg(seed);
        let cols: Vec<Vec<f64>> = (0..k)
            .map(|_| (0..n).map(|_| rng.next_unit()).collect())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(cols.iter().map(|c| c[i]).sum::<f64>() > 0.0))
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        (design(&refs), response(&y))
    }

    /// 上のデータに、各変数について「同じ`x`で`y=0`と`y=1`の両方」を足して分離を壊す。どの方向
    /// `θ`でも`θ`と`-θ`の両方の符号条件を課されるため、許容解は原点だけ（分離なし、確実）。
    fn broken_separation_data(n: usize, k: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
        let (x, y) = complete_separation_data(n, k, seed);
        let extra = 2 * k;
        let total = n + extra;
        // 追加行: 切片1、軸`e_j`上の点（`j`番目の傾き列だけ1）。
        let xx = Mat::from_fn(total, k + 1, |i, j| {
            if i < n {
                *x.get(i, j)
            } else {
                f64::from(j == 0 || (i - n) / 2 == j - 1)
            }
        });
        let yy = Mat::from_fn(total, 1, |i, _| {
            if i < n {
                *y.get(i, 0)
            } else {
                f64::from((i - n).is_multiple_of(2))
            }
        });
        (xx, yy)
    }

    #[test]
    fn detects_complete_separation() {
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0]]);
        let y = response(&[0.0, 0.0, 1.0, 1.0]);
        assert!(is_separated(&x, &y));
    }

    #[test]
    fn does_not_flag_overlapping_data() {
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0, 0.5, -0.5]]);
        let y = response(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
        assert!(!is_separated(&x, &y));
    }

    #[test]
    fn detects_quasi_complete_separation_from_a_dummy_regressor() {
        let (x, y) = quasi_complete_dummy_data(60);
        assert!(is_separated(&x, &y));
    }

    #[test]
    fn detects_separation_caused_by_a_single_observation_at_large_n() {
        // 1観測だけが d=1 で y=1。他は d=0 で y が混在する。nが大きくても検出できる。
        // `at=0`は最初の作業集合の標本に入り、`at=1`は入らない（`seed_rows`）。`at=4999`は
        // 標本に入らず、走査の末尾の短いブロックにある。
        for (n, at) in [(300, 0), (300, 1), (5000, 0), (5000, 1), (5000, 4999)] {
            let d: Vec<f64> = (0..n).map(|i| f64::from(i == at)).collect();
            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 37 % 101) as f64) / 50.0 - 1.0)
                .collect();
            let y: Vec<f64> = (0..n).map(|i| f64::from(i == at || i % 2 == 0)).collect();
            assert!(
                is_separated(&design(&[&d, &x]), &response(&y)),
                "n={n}, at={at}"
            );
        }
    }

    #[test]
    fn does_not_flag_a_dummy_that_has_both_outcomes() {
        let n = 60;
        let d: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 37 % 101) as f64) / 50.0 - 1.0)
            .collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
        assert!(!is_separated(&design(&[&d, &x]), &response(&y)));
    }

    /// 完全分離データ（`x`が`±0.01〜±1.00`の0.01刻み、`x>0`なら`y=1`）に、`y=1`の観測を1つ
    /// `x=-0.01-overlap`に足す。`y=0`で最も`x=0`に近い観測（`x=-0.01`）より左に`y=1`が
    /// 1つあるため、`overlap>0`ならちょうど1観測が分離を壊す（有限のMLEが存在する）。
    fn single_overlap_data(overlap: f64) -> (Mat<f64>, Mat<f64>) {
        let grid: Vec<f64> = (1..=100).map(|i| 0.01 * f64::from(i)).collect();
        let mut x: Vec<f64> = grid.iter().map(|g| -g).collect();
        x.extend(grid.iter().copied());
        x.push(-0.01 - overlap);
        let mut y = vec![0.0; 100];
        y.extend(vec![1.0; 101]);
        (design(&[&x]), response(&y))
    }

    /// 1観測だけが分離を壊す境界の両側。重なりが大きければ分離とみなさず（有限のMLEが
    /// 存在し推定が進む）、`1e-6`未満のマージンしか持たないほど小さければ分離とみなす
    /// （`SEPARATION_MARGIN_THRESHOLD`）。実測した境界はこのデータで重なり`1e-5`〜`3e-5`の間
    /// （標準化後の幾何に依存するためデータごとに変わる）。境界そのものではなく、
    /// 明らかに両側にある値を固定する。
    #[test]
    fn single_overlapping_observation_is_flagged_only_when_the_overlap_is_tiny() {
        for overlap in [1e-1, 1e-2, 1e-3, 1e-4] {
            let (x, y) = single_overlap_data(overlap);
            assert!(!is_separated(&x, &y), "overlap={overlap}");
        }
        for overlap in [1e-7, 1e-9, 1e-12] {
            let (x, y) = single_overlap_data(overlap);
            assert!(is_separated(&x, &y), "overlap={overlap}");
        }
    }

    /// 分離方向が複数ある（錐の次元が2以上）準完全分離。d0・d2が1なら必ず`y=1`、d1が1なら
    /// 必ず`y=0`。かつては情報行列の最小固有ベクトルを使う事前スクリーニングが、錐の外を向いて
    /// 取りこぼすことがあった（lbfgsで実測）。常にLPで確かめるのでこの構成でも検出できる。
    #[test]
    fn detects_quasi_complete_separation_with_several_dummies() {
        let n = 600;
        let mut rng = Lcg(7);
        let d0: Vec<f64> = (0..n).map(|_| f64::from(rng.next_unit() > 0.8)).collect();
        let d1: Vec<f64> = (0..n).map(|_| f64::from(rng.next_unit() > 0.8)).collect();
        let d2: Vec<f64> = (0..n).map(|_| f64::from(rng.next_unit() > 0.9)).collect();
        let c: Vec<Vec<f64>> = (0..5)
            .map(|_| (0..n).map(|_| rng.next_unit()).collect())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if d0[i] == 1.0 || d2[i] == 1.0 {
                    1.0
                } else if d1[i] == 1.0 {
                    0.0
                } else {
                    f64::from(rng.next_unit() + c[0][i] > 0.0)
                }
            })
            .collect();
        let mut cols: Vec<&[f64]> = vec![&d0, &d1, &d2];
        cols.extend(c.iter().map(|v| v.as_slice()));
        assert!(is_separated(&design(&cols), &response(&y)));
    }

    #[test]
    fn handles_many_regressors_without_numerical_failure() {
        // 変数が多いと単体法が退化して失敗した（Bland規則のみの旧実装でk>=10）。順序モデルの
        // 変数（傾き＋閾値、カテゴリ数の上限30で約50）まで確かめる。
        for k in [10, 20, 30, 40, 50] {
            for seed in 1..=3 {
                let (x, y) = complete_separation_data(2000, k, seed);
                assert!(
                    is_separated(&x, &y),
                    "complete separation: k={k}, seed={seed}"
                );
                let (x, y) = broken_separation_data(2000, k, seed);
                assert!(
                    !is_separated(&x, &y),
                    "broken separation must not be flagged: k={k}, seed={seed}"
                );
            }
        }
    }

    /// 平均が標準偏差より大きい列（年齢・金融資産のような正の量）を含む混合スケールの説明変数
    /// `k`列で、`y`は重なりのある二値（分離しない）。
    fn mixed_scale_overlapping_data(n: usize, k: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
        let mut rng = Lcg(seed);
        // 近似的に標準正規（一様4個の和を基準化）。
        let mut normal =
            move || (0..4).map(|_| rng.next_unit()).sum::<f64>() * 3.0_f64.sqrt() / 2.0;
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut z: Vec<Vec<f64>> = Vec::with_capacity(k);
        for j in 0..k {
            let (mean, sd) = (10.0 + 7.0 * j as f64, 1.0 + 2.0 * (j % 5) as f64);
            let zj: Vec<f64> = (0..n).map(|_| normal()).collect();
            let xj: Vec<f64> = zj
                .iter()
                .map(|&v| match j % 4 {
                    0 => mean + sd * v,
                    1 => (0.5 * v).exp() * mean,
                    2 => f64::from(v > 0.5),
                    _ => (mean + sd * v).abs(),
                })
                .collect();
            cols.push(xj);
            z.push(zj);
        }
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let index: f64 = z.iter().map(|zj| 0.3 * zj[i]).sum::<f64>() / (k as f64).sqrt();
                f64::from(index + 1.5 * normal() - 0.8 > 0.0)
            })
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        (design(&refs), response(&y))
    }

    /// 分離のない混合スケールのデータは、変数が多くても単体法が数値的に失敗せず、分離なしになる。
    /// この種のLPは許容領域が原点だけで、右辺の摂動（`1e-11`級）が領域の大きさそのものになる。
    #[test]
    fn does_not_fail_on_mixed_scale_data_without_separation() {
        // 変数が約50になる順序モデルに備えて`k=48`まで見る。
        for k in [14, 20, 24, 36, 48] {
            for seed in 1..=4 {
                let (x, y) = mixed_scale_overlapping_data(3000, k, seed);
                let (_, scale) = standardize_columns(&x, true);
                let result = detect_separation(&x, &scale, &y, &DenseSimplex);
                assert_eq!(
                    result.as_ref().map_err(|e| e.to_string()),
                    Ok(&SeparationVerdict::NotSeparated),
                    "k={k}, seed={seed}"
                );
            }
        }
    }

    /// 半分の列が残りの列とほぼ同じ（差が`1e-6`倍）で、`y`は`x`と無関係な二値（分離しない）。
    /// 単体法の比検定に同点の許容幅を置くと、許容幅が`1e-15`でも、この種のデータでピボット上限まで
    /// 終わらなかった。
    #[test]
    fn does_not_fail_on_near_duplicate_columns_without_separation() {
        let (n, half) = (1000, 32);
        for seed in [4, 13] {
            let mut rng = Lcg(seed);
            let mut cols: Vec<Vec<f64>> = (0..half)
                .map(|_| (0..n).map(|_| rng.next_unit()).collect())
                .collect();
            for j in 0..half {
                let copy = cols[j].iter().map(|v| v + 1e-6 * rng.next_unit()).collect();
                cols.push(copy);
            }
            let y: Vec<f64> = (0..n).map(|_| f64::from(rng.next_unit() > 0.0)).collect();
            let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
            let x = design(&refs);
            let (_, scale) = standardize_columns(&x, true);
            let result = detect_separation(&x, &scale, &response(&y), &DenseSimplex);
            assert_eq!(
                result.as_ref().map_err(|e| e.to_string()),
                Ok(&SeparationVerdict::NotSeparated),
                "seed={seed}"
            );
        }
    }

    /// 切片があれば列に定数を足しても同じモデルなので、判定は変わらない。平均を引かずに行を作ると、
    /// 平均が標準偏差に比べて大きい列があるときに行が互いにほぼ平行になり、分離のマージンが
    /// 閾値を下回って見逃した。分離させる列と、分離と無関係な列の両方で確かめる。
    #[test]
    fn a_large_column_mean_does_not_change_the_verdict() {
        let (x, y) = complete_separation_data(400, 2, 3);
        let (dummy_x, dummy_y) = quasi_complete_dummy_data(60);
        let (broken_x, broken_y) = broken_separation_data(400, 2, 3);
        let shifted = |x: &Mat<f64>, column: usize, offset: f64| {
            Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
                *x.get(i, j) + if j == column { offset } else { 0.0 }
            })
        };
        for offset in [1e4, 1e9] {
            assert!(
                is_separated(&shifted(&x, 1, offset), &y),
                "complete separation, offset={offset}"
            );
            assert!(
                is_separated(&shifted(&dummy_x, 2, offset), &dummy_y),
                "separation by a dummy beside the shifted column, offset={offset}"
            );
            assert!(
                !is_separated(&shifted(&broken_x, 1, offset), &broken_y),
                "overlapping data, offset={offset}"
            );
        }
    }

    /// 切片なしでは列の平均を引かない（吸収する切片が無いので、引くと別のモデルになる）。
    /// `x`が全て正で`y`が`x`の大小で分かれるデータは、原点を通る直線では分離できず、有限の
    /// 最尤推定量がある。平均を引くと分離と判定される。
    #[test]
    fn without_an_intercept_the_column_mean_is_not_subtracted() {
        let x = Mat::from_fn(4, 1, |i, _| [1.0, 2.0, 3.0, 4.0][i]);
        let y = response(&[0.0, 0.0, 1.0, 1.0]);
        assert_eq!(verdict(&x, &y, false), SeparationVerdict::NotSeparated);
    }

    #[test]
    fn works_without_an_intercept() {
        let x = Mat::from_fn(6, 1, |i, _| [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0][i]);
        let y = response(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(verdict(&x, &y, false), SeparationVerdict::Separated);
        let y_mixed = response(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        assert_eq!(
            verdict(&x, &y_mixed, false),
            SeparationVerdict::NotSeparated
        );
    }

    #[test]
    fn works_with_a_single_regressor() {
        // k=1（切片のみ）: 全て同じ`y`なら切片だけで完全に予測できる（分離）、混在なら分離なし。
        let x = Mat::from_fn(5, 1, |_, _| 1.0);
        assert!(is_separated(&x, &response(&[1.0; 5])));
        assert!(!is_separated(&x, &response(&[1.0, 0.0, 1.0, 0.0, 1.0])));
    }

    #[test]
    fn ignores_all_zero_rows() {
        // 切片なしで x=0 の行は制約にならない。残りは重なっているので分離なし。
        let x = Mat::from_fn(5, 1, |i, _| [0.0, 1.0, -1.0, 2.0, -2.0][i]);
        let y = response(&[1.0, 1.0, 1.0, 0.0, 0.0]);
        let (_, scale) = standardize_columns(&x, false);
        let rows = SignedRows::new(&x, &scale, &y);
        assert!(!rows.is_active(0));
        assert!(!lp_finds_separation(&rows, &DenseSimplex).unwrap());
    }

    /// 呼ばれた回数を数えて`DenseSimplex`に委譲する。
    struct CountingSolver(Cell<usize>);

    impl LinearProgramSolver for CountingSolver {
        fn maximize(&self, lp: &BoxBoundedLp<'_>) -> Result<Vec<f64>, LpError> {
            self.0.set(self.0.get() + 1);
            DenseSimplex.maximize(lp)
        }
    }

    /// 制約生成（作業集合を段階的に増やす）の判定が、全行を最初から制約に入れて一度に解いた
    /// 判定と一致すること。最初の標本行だけでは足りず、行を足して解き直すデータを含める。
    #[test]
    fn constraint_generation_matches_solving_with_all_rows_at_once() {
        let mut rng = Lcg(99);
        let mut most_solves = 0;
        for trial in 0..12 {
            let n = 400;
            let k = 3 + trial % 4;
            // 半分は完全分離に近づけ（ラベルを少数反転）、残りは混在させる。
            let (x, y) = complete_separation_data(n, k, 100 + trial as u64);
            let flips = if trial % 2 == 0 { 0 } else { 5 };
            let y = Mat::from_fn(n, 1, |i, _| {
                let v = *y.get(i, 0);
                if i < flips { 1.0 - v } else { v }
            });
            let _ = rng.next_unit();
            let (_, scale) = standardize_columns(&x, true);
            let rows = SignedRows::new(&x, &scale, &y);
            let solver = CountingSolver(Cell::new(0));
            let by_generation = lp_finds_separation(&rows, &solver).unwrap();
            most_solves = most_solves.max(solver.0.get());

            // 全行を一度に制約に入れて解く。
            let all_rows: Vec<Vec<f64>> = (0..n)
                .filter(|&i| rows.is_active(i))
                .map(|i| rows.unit_row(i).into_iter().map(|v| -v).collect())
                .collect();
            let c = rows.objective();
            let c_scale = c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let scaled: Vec<f64> = c.iter().map(|v| v / c_scale).collect();
            let rhs = vec![0.0; all_rows.len()];
            let theta = DenseSimplex
                .maximize(&BoxBoundedLp {
                    objective: &scaled,
                    constraint_rows: &all_rows,
                    rhs: &rhs,
                    bound: 1.0,
                })
                .unwrap();
            let max_margin = rows
                .margins(&theta)
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max);
            let all_at_once = max_margin > SEPARATION_MARGIN_THRESHOLD;
            assert_eq!(by_generation, all_at_once, "trial {trial} (k={k})");
        }
        assert!(most_solves > 1, "no trial needed to add rows");
    }

    #[test]
    fn seed_rows_samples_observations_evenly() {
        // 観測が少なければ全ての有効な行。
        let (x, y) = quasi_complete_dummy_data(60);
        let (_, scale) = standardize_columns(&x, true);
        let rows = SignedRows::new(&x, &scale, &y);
        assert_eq!(
            seed_rows(&rows, SEED_ROWS).collect::<Vec<_>>(),
            (0..60).collect::<Vec<_>>()
        );

        // 多ければ`SEED_ROWS`本を、全体に散らして取る。
        let (x, y) = quasi_complete_dummy_data(10_000);
        let (_, scale) = standardize_columns(&x, true);
        let rows = SignedRows::new(&x, &scale, &y);
        let seeds: Vec<usize> = seed_rows(&rows, SEED_ROWS).collect();
        assert_eq!(seeds.len(), SEED_ROWS);
        assert_eq!(seeds[0], 0);
        assert!(seeds.windows(2).all(|p| p[1] - p[0] <= 79));
        assert!(*seeds.last().unwrap() >= 9_900);
    }

    #[test]
    fn seed_rows_takes_both_rows_of_each_sampled_observation() {
        // 順序モデルは観測ごとに2行。行の番号を等間隔に取ると上側の行（偶数）だけになる。
        let n = 6400;
        let x = Mat::from_fn(n, 1, |i, _| ((i * 37 % 101) as f64) / 50.0 - 1.0);
        let y = Mat::from_fn(n, 1, |i, _| (i % 3) as f64);
        let rows = OrderedRows::new(&x, &[0.0], &[1.0], &y, &[0, 1, 2]);
        let seeds: Vec<usize> = seed_rows(&rows, SEED_ROWS).collect();
        // 観測`100t`（`SEED_ROWS / 2`個）の有効な行の全て。カテゴリ`100t % 3`が中央（1）なら
        // 2行、下端（0）なら上側だけ、上端（2）なら下側だけ。
        let expected: Vec<usize> = (0..SEED_ROWS / 2)
            .flat_map(|t| {
                let i = 100 * t;
                match i % 3 {
                    0 => vec![2 * i],
                    1 => vec![2 * i, 2 * i + 1],
                    _ => vec![2 * i + 1],
                }
            })
            .collect();
        assert_eq!(seeds, expected);
    }

    /// 切片なしで、偶数番目の観測の`x`が全て0（制約にならない行）。標本は偶数番目だけを取るので
    /// 作業集合が空になり、制約なしの解から始まる。分離ありはその解が全ての制約を満たすので
    /// LPを呼ばず、分離なしは違反した行を足してLPを解く。
    #[test]
    fn starts_from_the_unconstrained_solution_when_every_seed_row_is_inactive() {
        let n = 2 * SEED_ROWS;
        let x = Mat::from_fn(n, 1, |i, _| {
            if i.is_multiple_of(2) {
                0.0
            } else if i % 4 == 1 {
                1.0
            } else {
                -1.0
            }
        });
        let (_, scale) = standardize_columns(&x, false);
        // `x>0`なら1（分離）と、そこから1観測だけを反転したもの（分離なし）。反転が少ないので
        // 目的関数`Σuᵢ`は0にならない（0だとLPに入らず終わる）。
        let separated = Mat::from_fn(n, 1, |i, _| f64::from(i % 4 == 1));
        let overlapping = Mat::from_fn(n, 1, |i, _| f64::from(i % 4 == 1 && i != 1));
        for (y, expected) in [(separated, true), (overlapping, false)] {
            let rows = SignedRows::new(&x, &scale, &y);
            assert_eq!(seed_rows(&rows, SEED_ROWS).count(), 0);
            assert!(rows.objective()[0] > 0.0);
            let solver = CountingSolver(Cell::new(0));
            assert_eq!(lp_finds_separation(&rows, &solver).unwrap(), expected);
            assert_eq!(solver.0.get() > 0, !expected, "separated={expected}");
        }
    }

    #[test]
    fn worst_violations_keeps_the_most_violated_rows_with_ties_by_row_number() {
        // 途中で何度も絞り込みが起きる本数で、同じマージンの行を多く含める。
        let margins: Vec<f64> = (0..1000).map(|i| -f64::from((i * 7919 % 23) + 1)).collect();
        let mut violations = WorstViolations::new(ROWS_ADDED_PER_ROUND);
        for (r, &m) in margins.iter().enumerate() {
            violations.offer(m, r);
        }
        let mut kept = violations.into_rows();
        kept.sort_unstable();

        let mut order: Vec<usize> = (0..margins.len()).collect();
        order.sort_by(|&a, &b| margins[a].total_cmp(&margins[b]).then(a.cmp(&b)));
        let mut expected = order[..ROWS_ADDED_PER_ROUND].to_vec();
        expected.sort_unstable();
        assert_eq!(kept, expected);
    }

    #[test]
    fn worst_violations_ignores_margins_within_the_tolerance() {
        let mut violations = WorstViolations::new(ROWS_ADDED_PER_ROUND);
        for (r, &m) in [1.0, 0.0, -VIOLATION_TOLERANCE, -2.0 * VIOLATION_TOLERANCE]
            .iter()
            .enumerate()
        {
            violations.offer(m, r);
        }
        assert_eq!(violations.into_rows(), vec![3]);
    }

    /// 作業集合の行だけが違反している（他の行は違反なし）数値状況の挙動。
    /// ソルバーが制約を大きく破った解を返したら、違反なしと誤判定せず数値的な異常として扱う。
    struct ViolatingSolver;

    impl LinearProgramSolver for ViolatingSolver {
        fn maximize(&self, lp: &BoxBoundedLp<'_>) -> Result<Vec<f64>, LpError> {
            // 目的関数と逆向きの解（作業集合の制約を必ず破る）を返す。
            Ok(lp.objective.iter().map(|v| -v.signum()).collect())
        }
    }

    #[test]
    fn a_solver_that_violates_its_own_constraints_is_a_numerical_failure() {
        let (x, y) = quasi_complete_dummy_data(60);
        let (_, scale) = standardize_columns(&x, true);
        let rows = SignedRows::new(&x, &scale, &y);
        let err = lp_finds_separation(&rows, &ViolatingSolver).unwrap_err();
        assert!(matches!(err, MleError::SeparationCheckFailed { .. }));
    }

    #[test]
    fn the_second_check_runs_only_after_a_failure_with_few_enough_variables() {
        let ran = Cell::new(false);
        let second = || {
            ran.set(true);
            Ok(SeparationVerdict::NotSeparated)
        };
        let failure = || Err(numerical_failure("first"));
        assert_eq!(
            resolve_on_failure(Ok(SeparationVerdict::Separated), 3, second),
            Ok(SeparationVerdict::Separated)
        );
        assert_eq!(
            resolve_on_failure(failure(), MAX_VARIABLES_FOR_RESOLVE + 1, second),
            failure()
        );
        assert!(!ran.get());
        assert_eq!(
            resolve_on_failure(failure(), MAX_VARIABLES_FOR_RESOLVE, second),
            Ok(SeparationVerdict::NotSeparated)
        );
        assert!(ran.get());
        assert_eq!(
            resolve_on_failure(failure(), 3, || Err(numerical_failure("second"))),
            Err(numerical_failure("second"))
        );
    }

    #[test]
    fn lp_failure_is_reported_as_a_computation_error_that_says_separation_was_not_ruled_out() {
        let (x, y) = quasi_complete_dummy_data(60);
        let (_, scale) = standardize_columns(&x, true);
        let err = detect_separation(&x, &scale, &y, &FailingSolver).unwrap_err();
        match err {
            MleError::SeparationCheckFailed { detail } => {
                assert!(!detail.is_empty());
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
