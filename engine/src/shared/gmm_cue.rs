//! 連続更新GMM（CUE。`GmmType::Cue`）の点推定。IVのGMMが使い、固定効果つきのGMMも同じ核を使えるよう、
//! 行列だけを受け取り`IvInput`・系統のエラー型には依存しない。
//!
//! 推定量は `β̂ = argmin J(β)`、`J(β) = m(β)'S(β)⁻¹m(β)`（`m(β) = Z'e(β)`、`e(β) = y − Xβ`、`S(β)`は
//! `gmm_weight_type`の重み。`n`で割らない生の和で、Hansen Jと同じ尺度）。2段階GMMの推定値を開始点に、
//! 解析的な勾配つきのL-BFGS（argmin）で最小化する。非凸で局所解がありうるが、大域探索はしない。
//!
//! **計算は`β`ごとの白色化した座標`Z̃ = Z L⁻ᵀ`（`S(β) = LL'`）で行い、`S⁻¹`を作らない**。`m̃ = Z̃'e`として
//! `J = ‖m̃‖²`、勾配は
//!
//! ```text
//! ∂J/∂β_j = −2 (Ĝ'm̃)_j − m̃'(∂S̃/∂β_j)m̃        （Ĝ = Z̃'X、∂S̃ = L⁻¹(∂S)L⁻ᵀ）
//! ```
//!
//! 第2項の`(∂S̃/∂β_j)m̃`は、Windmeijer補正と同じ`moment_covariance_derivative_products`をそのまま使う。
//! `Classical`は`S = σ̂²(β)Z'Z`（`σ̂² = e'e/n`）で`J = ‖Q'e‖²/σ̂²`、勾配は閉形式（そのヘルパーの対象外）。
//!
//! 最適化の変数は`u = R(β − β̂₂)`（`R'R = Ĝ'Ĝ`、`Ĝ = Z̃'X`は2段階GMMの白色化した座標での`Z'X`）に
//! 直す。`J`の`β`に関するHessianは最適点の近くで`2Ĝ'Ĝ`に近く、`u`では`2I`に近い。係数の単位・`n`・
//! 説明変数の相関（`exper`と`expersq`のように相関の高い列）に左右されず、L-BFGSが少ない反復で
//! 収束する（標準誤差で割るだけの対角のスケーリングでは、相関の高い列で100反復では収束しなかった）。
//!
//! 収束は、最適化が反復の上限で止まったのでも`Err`で終わったのでもなく、**かつ**勾配の判定を
//! 満たしたときだけとする。勾配の判定は`‖∇_u J‖₂ / 2 ≤ tol`（`u`ではHessianが`2I`に近いので、Newtonステップの長さ、
//! つまり最適点までの距離を2段階GMMの標準誤差の単位で測った値。`n`・`y`・説明変数の単位に依らない）。
//! `β`での勾配を係数の大きさで重みづけするような判定は、`β`の尺度が大きいと、`J`の丸め誤差で
//! 届かない精度を要求して止まらなくなる。係数の変化（ステップ幅）は判定に使わない。目的関数が最適点の
//! 近くで平坦だと、ステップ幅の判定は最適点の手前で満たされる。なお、argminのL-BFGSは状態に1つ前の
//! 点を残さない（`prev_param`は常に`None`）。
//!
//! 試行点で`S(β)`の白色化が失敗したとき（`NearSingularMatrix`）や、直線探索が進めないときは、argminの
//! L-BFGSは直線探索の`Err`を`Ok`（`TerminationReason::SolverExit`）にして終了する
//! （`MoreThuenteLineSearch`は非有限のコストを棄却せず失敗する）。この失敗そのものは未収束の理由にせず、
//! それまでに評価した中で`J`が最小の点を勾配の判定にかける（満たさなければ、`J`が下がった限り最良の点
//! から再開する）。直線探索の外の失敗はargminが`Err`を返し、未収束とする。開始点（2段階GMMの解）で
//! 失敗するときは通常のエラー。
//!
//! 推定量を通すテストは`iv/gmm/fit/tests/`にある（`IvInput`・`GmmEstimator`が要るため）。

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use argmin::core::observers::{Observe, ObserverMode};
use argmin::core::{
    CostFunction, Error as OptimizerError, Executor, Gradient, IterState, KV, State,
    TerminationReason,
};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::quasinewton::LBFGS;
use faer::Mat;

use super::covariance::ResolvedHac;
use super::error::{CommonError, MatrixKind};
use super::gmm::gmm_solve;
use super::gmm_iteration::{GmmIteration, gmm_whiten_for_weight};
use super::gmm_weight::WeightType;
use super::gmm_windmeijer::moment_covariance_derivative_products;
use super::group_codes::GroupCodes;
use super::orthonormal::solve_upper;

/// L-BFGSが保持する直近のsecantペアの数（`nonlinear`の自前L-BFGSと同じ）。
const LBFGS_HISTORY_SIZE: usize = 7;

/// L-BFGSを最良の点から再開する回数の上限。
const MAX_RESTARTS: usize = 10;

/// 再開で`J`が相対でこれ以上下がらなければ、再開を打ち切る。
const RESTART_MIN_PROGRESS: f64 = 1e-14;

/// argminの勾配ノルムによる停止は、判定の閾値の`tol`よりこの倍率だけ厳しくする（argminが
/// 止まった時点で判定の勾配の条件に余裕を残す）。
const ARGMIN_TOLERANCE_MARGIN: f64 = 0.1;

/// CUEの目的関数・勾配を評価するのに要るもの（`GmmType`の重みと、`gmm_iterate`が用意する前処理済みの設定）。
pub(crate) struct CueModel<'a> {
    pub(crate) weight_type: &'a WeightType,
    pub(crate) cluster: Option<&'a GroupCodes>,
    pub(crate) hac: Option<&'a ResolvedHac>,
    pub(crate) z: &'a Mat<f64>,
    pub(crate) x: &'a Mat<f64>,
    pub(crate) y: &'a Mat<f64>,
    pub(crate) ztz: &'a Mat<f64>,
    /// `Classical`の白色化した操作変数`Z̃ = Q`（`Z`のQR）。`β`に依らないので最初の評価で一度だけ作る。
    pub(crate) classical_z_tilde: std::cell::OnceCell<Mat<f64>>,
}

/// ある`β`での`J(β)`と、その`β`による勾配（`n`で割らない）。
struct Evaluation {
    j: f64,
    gradient: Vec<f64>,
}

fn singular_weight() -> CommonError {
    CommonError::NearSingularMatrix {
        matrix: MatrixKind::GmmWeight,
    }
}

impl CueModel<'_> {
    /// `β`での`J(β)`だけ（C統計量が、別の制約のもとの最小値の上限を評価するのに使う）。
    ///
    /// # Errors
    /// [`Self::evaluate`]と同じ。
    pub(crate) fn objective(&self, beta: &[f64]) -> Result<f64, CommonError> {
        Ok(self.evaluate(beta)?.j)
    }

    /// `β`での`J(β)`と`∂J/∂β`。
    ///
    /// # Errors
    /// `β`が非有限、`S(β)`の白色化の失敗（`NearSingularMatrix`、`GMM_WEIGHT`）、完全フィット
    /// （`Classical`で`σ̂² = 0`）、`J`・勾配が非有限。
    fn evaluate(&self, beta: &[f64]) -> Result<Evaluation, CommonError> {
        let (n, k) = (self.x.nrows(), self.x.ncols());
        if beta.iter().any(|b| !b.is_finite()) {
            return Err(singular_weight());
        }
        let b = Mat::from_fn(k, 1, |i, _| beta[i]);
        let e = self.y - self.x * &b;
        let whitened;
        let z_tilde: &Mat<f64> = if matches!(self.weight_type, WeightType::Classical) {
            if self.classical_z_tilde.get().is_none() {
                let (whitening, _s) = gmm_whiten_for_weight(
                    self.weight_type,
                    self.cluster,
                    self.hac,
                    self.z,
                    self.ztz,
                    &e,
                )?;
                // 先に`set`した場合は何もしない（`β`に依らない同じ値）。
                let _ = self.classical_z_tilde.set(whitening.z_tilde().clone());
            }
            self.classical_z_tilde.get().ok_or_else(singular_weight)?
        } else {
            let (whitening, _s) = gmm_whiten_for_weight(
                self.weight_type,
                self.cluster,
                self.hac,
                self.z,
                self.ztz,
                &e,
            )?;
            whitened = whitening;
            whitened.z_tilde()
        };
        let m = z_tilde.transpose() * &e; // l×1
        let g_hat = z_tilde.transpose() * self.x; // l×k
        let m_sq: f64 = (0..m.nrows()).map(|a| m.get(a, 0).powi(2)).sum();
        let gtm = g_hat.transpose() * &m; // k×1

        let (j, gradient) = if matches!(self.weight_type, WeightType::Classical) {
            // S = σ̂²Z'Z（`Z̃`は`Z`のQRの`Q`なので`S̃ = σ̂²I`）。J = ‖Q'e‖²/σ̂²。
            let sigma2: f64 = (0..n).map(|i| e.get(i, 0).powi(2)).sum::<f64>() / (n as f64);
            if !(sigma2.is_finite() && sigma2 > 0.0) {
                return Err(singular_weight());
            }
            let xte = self.x.transpose() * &e; // k×1
            let gradient: Vec<f64> = (0..k)
                .map(|j| {
                    -2.0 * *gtm.get(j, 0) / sigma2
                        + 2.0 * m_sq * (*xte.get(j, 0) / (n as f64)) / (sigma2 * sigma2)
                })
                .collect();
            (m_sq / sigma2, gradient)
        } else {
            let products = moment_covariance_derivative_products(
                self.weight_type,
                self.cluster,
                self.hac,
                z_tilde,
                &e,
                self.x,
                &m,
            )?;
            let ptm = products.transpose() * &m; // k×1
            let gradient: Vec<f64> = (0..k)
                .map(|j| -2.0 * *gtm.get(j, 0) - *ptm.get(j, 0))
                .collect();
            (m_sq, gradient)
        };
        if !j.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
            return Err(singular_weight());
        }
        Ok(Evaluation { j, gradient })
    }
}

/// 評価した中で`J`が最小の点（開始点で初期化する）。argminが`Err`で終わっても、ここまでの最良点が残る。
struct Best {
    j: f64,
    beta: Vec<f64>,
    gradient: Vec<f64>,
}

/// argminの`CostFunction`・`Gradient`。変数は`u = R(β − β₀)`で、コストと勾配の評価は
/// 同じ点で続けて呼ばれるので直近の評価を持ち回る。
struct CueProblem<'a> {
    model: &'a CueModel<'a>,
    beta0: Vec<f64>,
    /// `R⁻¹`（k×k、上三角）。`β = β₀ + R⁻¹u`。
    r_inverse: Mat<f64>,
    cache: RefCell<Option<(Vec<f64>, Rc<Evaluation>)>>,
    best: Rc<RefCell<Best>>,
}

impl CueProblem<'_> {
    fn beta_at(&self, u: &[f64]) -> Vec<f64> {
        beta_from_u(&self.beta0, &self.r_inverse, u)
    }

    fn evaluation(&self, u: &[f64]) -> Result<Rc<Evaluation>, OptimizerError> {
        if let Some((cached_u, evaluation)) = self.cache.borrow().as_ref()
            && cached_u.as_slice() == u
        {
            return Ok(Rc::clone(evaluation));
        }
        let beta = self.beta_at(u);
        let evaluation = Rc::new(self.model.evaluate(&beta).map_err(OptimizerError::from)?);
        {
            let mut best = self.best.borrow_mut();
            if evaluation.j < best.j {
                *best = Best {
                    j: evaluation.j,
                    beta,
                    gradient: evaluation.gradient.clone(),
                };
            }
        }
        *self.cache.borrow_mut() = Some((u.to_vec(), Rc::clone(&evaluation)));
        Ok(evaluation)
    }
}

impl CostFunction for CueProblem<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, u: &Self::Param) -> Result<Self::Output, OptimizerError> {
        Ok(self.evaluation(u)?.j)
    }
}

impl Gradient for CueProblem<'_> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    fn gradient(&self, u: &Self::Param) -> Result<Self::Gradient, OptimizerError> {
        // ∇_u = R⁻ᵀ ∇_β。
        let evaluation = self.evaluation(u)?;
        let k = u.len();
        Ok((0..k)
            .map(|a| {
                (0..k)
                    .map(|j| *self.r_inverse.get(j, a) * evaluation.gradient[j])
                    .sum()
            })
            .collect())
    }
}

/// argminの反復回数を、`Err`で終わった場合にも読めるよう、実行の外に出す。
struct IterationCounter(Arc<AtomicU64>);

impl Observe<IterState<Vec<f64>, Vec<f64>, (), (), (), f64>> for IterationCounter {
    fn observe_iter(
        &mut self,
        state: &IterState<Vec<f64>, Vec<f64>, (), (), (), f64>,
        _kv: &KV,
    ) -> Result<(), OptimizerError> {
        // argminはobserverを反復番号を進める前に呼ぶので、終えた反復の数は`get_iter() + 1`。
        self.0.store(state.get_iter() + 1, Ordering::Relaxed);
        Ok(())
    }
}

/// `β = β₀ + R⁻¹u`。
fn beta_from_u(beta0: &[f64], r_inverse: &Mat<f64>, u: &[f64]) -> Vec<f64> {
    (0..u.len())
        .map(|j| {
            beta0[j]
                + (0..u.len())
                    .map(|a| *r_inverse.get(j, a) * u[a])
                    .sum::<f64>()
        })
        .collect()
}

/// 勾配の判定量: `‖R⁻ᵀ∇_β J‖₂ / 2`（Newtonステップの長さ。`R⁻¹`は`r_inverse`）。
fn newton_step_length(gradient: &[f64], r_inverse: &Mat<f64>) -> f64 {
    let k = gradient.len();
    let squared: f64 = (0..k)
        .map(|a| {
            (0..k)
                .map(|j| *r_inverse.get(j, a) * gradient[j])
                .sum::<f64>()
                .powi(2)
        })
        .sum();
    0.5 * squared.sqrt()
}

/// 2段階GMMの結果`two_step`を開始点に、`J(β)`を最小化したCUEの結果を返す。`max_iter`はargminの反復の
/// 上限、`tol`は収束判定の閾値（モジュールdoc）。丁度識別（`l == k`）は、解が2SLSで`J = 0`なので
/// 最適化せず`two_step`を返す（`n_iter = 2`、`converged = true`）。
///
/// # Errors
/// 開始点（`β̂₂`）での`S(β)`の白色化の失敗（`NearSingularMatrix`、`GMM_WEIGHT`）、最終点の`Ĝ`の分解の
/// 失敗（`GMM_BREAD`）。最適化の途中の失敗はエラーにせず、評価した中の最良の点を返す（収束の判定は
/// モジュールdoc）。
pub(crate) fn gmm_cue_refine(
    model: &CueModel<'_>,
    two_step: GmmIteration,
    max_iter: i64,
    tol: f64,
) -> Result<GmmIteration, CommonError> {
    let (n, k, l) = (model.x.nrows(), model.x.ncols(), model.z.ncols());
    if l == k {
        // `two_step`は`Cue`の2段階目まで回した解で、`converged`は最適化が済むまで`false`のまま。
        return Ok(GmmIteration {
            n_iter: 2,
            converged: true,
            ..two_step
        });
    }
    let beta0: Vec<f64> = (0..k).map(|j| *two_step.beta.get(j, 0)).collect();
    // 開始点の評価。ここでの失敗は通常のエラー。
    let start = model.evaluate(&beta0)?;

    // u = R(β − β₀)（モジュールdoc）。`R`は2段階GMMの`Ĝ = Z̃'X`のQR分解の上三角で、特異でない
    // （`gmm_solve`が`Ĝ`のランク落ち・悪条件を弾いている）。
    let r = two_step.solution.r_factor();
    let r_inverse = solve_upper(r, Mat::<f64>::identity(k, k).as_ref());

    let best = Rc::new(RefCell::new(Best {
        j: start.j,
        beta: beta0.clone(),
        gradient: start.gradient.clone(),
    }));
    // argminの勾配ノルムの停止（`‖∇_u‖₂`）を、判定（`‖∇_u‖₂ / 2 ≤ tol`）より厳しくする。
    let tolerance_grad = ARGMIN_TOLERANCE_MARGIN * 2.0 * tol;
    // L-BFGSを、判定を満たすか、反復の上限か、`J`が下がらなくなるまで、最良の点から再開して回す。
    // argminはコストの変化が小さい・直線探索が進まないと、勾配がまだ大きくても止まる（古い曲率の
    // 履歴のため）。その場合に履歴を捨てて最良の点から再開すると、最適点まで進めることが多い。
    let mut used: u64 = 0;
    let mut converged = false;
    for _ in 0..=MAX_RESTARTS {
        let remaining = (max_iter as u64).saturating_sub(used);
        if remaining == 0 {
            break;
        }
        let j_before = best.borrow().j;
        let u_start: Vec<f64> = {
            let b = best.borrow();
            (0..k)
                .map(|a| (0..k).map(|j| *r.get(a, j) * (b.beta[j] - beta0[j])).sum())
                .collect()
        };
        let problem = CueProblem {
            model,
            beta0: beta0.clone(),
            r_inverse: r_inverse.clone(),
            cache: RefCell::new(None),
            best: Rc::clone(&best),
        };
        let solver = LBFGS::new(MoreThuenteLineSearch::new(), LBFGS_HISTORY_SIZE)
            .with_tolerance_grad(tolerance_grad)
            .map_err(|e| CommonError::internal(e.to_string()))?;
        let iterations = Arc::new(AtomicU64::new(0));
        let run = Executor::new(problem, solver)
            .configure(|state| state.param(u_start).max_iters(remaining))
            .add_observer(
                IterationCounter(Arc::clone(&iterations)),
                ObserverMode::Always,
            )
            .run();
        used += iterations.load(Ordering::Relaxed).max(1);

        // 反復の上限で止まった実行と`Err`で終わった実行は、勾配の判定を満たしても収束としない。直線探索の
        // 失敗はargminが`Ok`（`SolverExit`）で返すので、勾配の判定だけで決まる。
        let finished = match run {
            Ok(result) => !matches!(
                result.state().get_termination_reason(),
                Some(TerminationReason::MaxItersReached)
            ),
            // 直線探索の外で起きた`S(β)`の特異と、argmin自身の失敗は未収束として扱う。それ以外の
            // `CommonError`（列の欠落・内部エラー等）は不具合・入力の不整合なので隠さず返す。
            Err(error) => match error.downcast::<CommonError>() {
                Ok(CommonError::NearSingularMatrix { .. }) | Err(_) => false,
                Ok(other) => return Err(other),
            },
        };
        let (gradient_settled, j_after) = {
            let b = best.borrow();
            (newton_step_length(&b.gradient, &r_inverse) <= tol, b.j)
        };
        if finished && gradient_settled {
            converged = true;
            break;
        }
        // `J`が下がらなかった（相対`RESTART_MIN_PROGRESS`未満）なら、再開しても進まない。
        if j_after >= j_before - RESTART_MIN_PROGRESS * j_before.abs() {
            break;
        }
    }
    let n_iter = used as i64;
    let best = best.borrow();

    // 最終点で、`S(β̂)`の白色化と`Ĝ`の分解をやり直し（共分散・Waldの座標とHansen Jの元）、
    // 係数だけを最適化の解に置き換える。
    let beta = Mat::from_fn(k, 1, |j, _| best.beta[j]);
    let residuals = model.y - model.x * &beta;
    let (whitening, s_used) = gmm_whiten_for_weight(
        model.weight_type,
        model.cluster,
        model.hac,
        model.z,
        model.ztz,
        &residuals,
    )?;
    let mut solution = gmm_solve(model.x, model.y, whitening)?.with_coefficients(beta.clone());
    if matches!(model.weight_type, WeightType::Classical) {
        let sigma2: f64 = (0..n).map(|i| residuals.get(i, 0).powi(2)).sum::<f64>() / (n as f64);
        solution = solution.with_weight_scale(sigma2);
    }
    Ok(GmmIteration {
        beta,
        solution,
        residuals,
        s_used,
        n_iter,
        converged,
        hac_used: two_step.hac_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::gmm_iteration::{GmmType, gmm_initial_step, gmm_iterate};
    use crate::shared::kernel::HacKernel;

    const N: usize = 80;

    /// 決定的な擬似乱数（[-1, 1)）。
    fn noise(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// 定数・外生変数・操作変数（`l - 1 - (k - 2)`本）、内生変数1つ。不均一分散・自己相関のある誤差。
    /// 返り値は`(Z, X, y)`。`X = [定数, 外生変数…, 内生変数]`。
    fn data(l: usize, k: usize) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let mut rng = noise(21);
        let first_instrument = k - 1;
        let mut previous = 0.0;
        let rows: Vec<(Vec<f64>, f64, f64)> = (0..N)
            .map(|_| {
                let mut z = vec![1.0];
                z.extend((1..l).map(|_| rng()));
                let v = rng();
                let endog = 0.8 * z[first_instrument]
                    + 0.5 * z.get(first_instrument + 1).copied().unwrap_or(0.0)
                    + 0.3 * z.get(first_instrument + 2).copied().unwrap_or(0.0)
                    + v;
                let e =
                    (0.6 + 0.5 * z[first_instrument].abs()) * (0.7 * v + rng()) + 0.3 * previous;
                previous = e;
                let exog: f64 = (1..first_instrument).map(|a| z[a]).sum();
                (z, endog, 1.0 + 2.0 * endog + exog + e)
            })
            .collect();
        let z = Mat::from_fn(N, l, |i, a| rows[i].0[a]);
        let x = Mat::from_fn(
            N,
            k,
            |i, a| {
                if a + 1 == k { rows[i].1 } else { rows[i].0[a] }
            },
        );
        let y = Mat::from_fn(N, 1, |i, _| rows[i].2);
        (z, x, y)
    }

    /// Bartlettの解決済みの設定。
    fn resolved(lags: usize, order: Vec<usize>) -> ResolvedHac {
        ResolvedHac {
            kernel: HacKernel::Bartlett,
            bandwidth: lags as f64,
            order,
        }
    }

    type Case = (WeightType, Option<GroupCodes>, Option<ResolvedHac>);

    /// 古典的・ロバスト・クラスター・HAC（Bartlettのラグ3、時系列順が行順と逆のラグ2、Parzen、非整数のQS）。
    fn cases() -> Vec<Case> {
        let labels: Vec<String> = (0..N).map(|i| format!("g{}", i % 10)).collect();
        let codes = GroupCodes::from_labels_without_keys(&labels);
        let hac = |lags: usize, reversed: bool| WeightType::Hac {
            kernel: HacKernel::Bartlett,
            bandwidth: Some(lags as f64),
            time_order: (0..N)
                .map(|i| if reversed { (N - i) as f64 } else { i as f64 })
                .collect(),
        };
        vec![
            (WeightType::Classical, None, None),
            (WeightType::Robust, None, None),
            (
                WeightType::Cluster {
                    groups: Some(codes.clone()),
                },
                Some(codes),
                None,
            ),
            (hac(3, false), None, Some(resolved(3, (0..N).collect()))),
            (
                hac(2, true),
                None,
                Some(resolved(2, (0..N).rev().collect())),
            ),
            kernel_case(HacKernel::Parzen, 3.0),
            kernel_case(HacKernel::QuadraticSpectral, 2.5),
        ]
    }

    fn kernel_case(kernel: HacKernel, bandwidth: f64) -> Case {
        let time_order: Vec<f64> = (0..N).map(|i| i as f64).collect();
        let resolved = ResolvedHac::new(kernel, Some(bandwidth), &time_order, N).unwrap();
        let weight = WeightType::Hac {
            kernel,
            bandwidth: Some(bandwidth),
            time_order,
        };
        (weight, None, Some(resolved))
    }

    /// 試行点の評価が失敗する経路: 非有限の`β`、古典的な重みでの完全フィット（`σ̂² = 0`）は
    /// どちらも`NearSingularMatrix`（`GMM_WEIGHT`）。
    #[test]
    fn evaluate_reports_a_singular_weight_for_non_finite_beta_and_a_perfect_fit() {
        let (z, x, y) = data(4, 2);
        let ztz = z.transpose() * &z;
        let model = |weight: &'static WeightType| CueModel {
            classical_z_tilde: std::cell::OnceCell::new(),
            weight_type: weight,
            cluster: None,
            hac: None,
            z: &z,
            x: &x,
            y: &y,
            ztz: &ztz,
        };
        let singular = || CommonError::NearSingularMatrix {
            matrix: MatrixKind::GmmWeight,
        };
        let m = model(&WeightType::Robust);
        assert_eq!(m.evaluate(&[f64::NAN, 1.0]).err(), Some(singular()));
        assert_eq!(m.evaluate(&[f64::INFINITY, 1.0]).err(), Some(singular()));

        // `y = Xβ`で完全に当てはまる（残差が0）。
        let beta = [1.5, -0.5];
        let exact = Mat::from_fn(N, 1, |i, _| beta[0] * x[(i, 0)] + beta[1] * x[(i, 1)]);
        let perfect = CueModel {
            classical_z_tilde: std::cell::OnceCell::new(),
            weight_type: &WeightType::Classical,
            cluster: None,
            hac: None,
            z: &z,
            x: &x,
            y: &exact,
            ztz: &ztz,
        };
        assert_eq!(perfect.evaluate(&beta).err(), Some(singular()));
    }

    /// 勾配の解析式が、`J`の中心差分と一致する（古典的・ロバスト・クラスター・HAC）。
    #[test]
    fn analytic_gradient_matches_finite_differences_for_every_weight_type() {
        for (l, k) in [(4, 2), (5, 3)] {
            let (z, x, y) = data(l, k);
            let ztz = z.transpose() * &z;
            for (weight, cluster, hac) in cases() {
                let model = CueModel {
                    classical_z_tilde: std::cell::OnceCell::new(),
                    weight_type: &weight,
                    cluster: cluster.as_ref(),
                    hac: hac.as_ref(),
                    z: &z,
                    x: &x,
                    y: &y,
                    ztz: &ztz,
                };
                let beta: Vec<f64> = (0..k).map(|j| 1.4 + 0.5 * j as f64).collect();
                let analytic = model.evaluate(&beta).unwrap().gradient;
                for j in 0..k {
                    let h = 1e-6 * (1.0 + beta[j].abs());
                    let at = |shift: f64| {
                        let mut b = beta.clone();
                        b[j] += shift;
                        model.evaluate(&b).unwrap().j
                    };
                    let numeric = (at(h) - at(-h)) / (2.0 * h);
                    let scale = analytic[j].abs().max(1.0);
                    assert!(
                        (numeric - analytic[j]).abs() <= 1e-6 * scale,
                        "{weight:?} l={l} k={k} j={j}: {numeric} vs {}",
                        analytic[j]
                    );
                }
            }
        }
    }

    /// `(2段階GMMの解, CUEの解)`と、それぞれの`J`。
    fn run(
        weight: &WeightType,
        cluster: Option<&GroupCodes>,
        z: &Mat<f64>,
        x: &Mat<f64>,
        y: &Mat<f64>,
        max_iter: i64,
    ) -> (GmmIteration, GmmIteration) {
        let step = gmm_initial_step(z, x, y).unwrap();
        let go = |gmm_type: &GmmType| {
            let step = gmm_initial_step(z, x, y).unwrap();
            gmm_iterate(
                gmm_type,
                Some(weight),
                cluster,
                z,
                x,
                y,
                &step.ztz,
                step.solution,
                step.beta,
                step.residuals,
                step.classical_s,
            )
            .unwrap()
        };
        drop(step);
        let two = go(&GmmType::TwoStep {
            weight: weight.clone(),
        });
        let cue = go(&GmmType::Cue {
            weight: weight.clone(),
            max_iter,
            tol: 1e-6,
        });
        (two, cue)
    }

    fn j_of(
        weight: &WeightType,
        cluster: Option<&GroupCodes>,
        z: &Mat<f64>,
        x: &Mat<f64>,
        y: &Mat<f64>,
        beta: &Mat<f64>,
    ) -> f64 {
        let ztz = z.transpose() * z;
        let hac = match weight {
            WeightType::Hac {
                kernel,
                bandwidth,
                time_order,
            } => Some(ResolvedHac::new(*kernel, *bandwidth, time_order, z.nrows()).unwrap()),
            _ => None,
        };
        let model = CueModel {
            classical_z_tilde: std::cell::OnceCell::new(),
            weight_type: weight,
            cluster,
            hac: hac.as_ref(),
            z,
            x,
            y,
            ztz: &ztz,
        };
        let b: Vec<f64> = (0..beta.nrows()).map(|j| *beta.get(j, 0)).collect();
        model.evaluate(&b).unwrap().j
    }

    /// CUEの`J`は2段階GMMの解の`J`以下で、収束し、最適点の勾配が小さい。
    #[test]
    fn cue_does_not_increase_j_and_converges() {
        for (l, k) in [(4, 2), (5, 3)] {
            let (z, x, y) = data(l, k);
            for (weight, cluster, _) in cases() {
                let (two, cue) = run(&weight, cluster.as_ref(), &z, &x, &y, 100);
                let j_two = j_of(&weight, cluster.as_ref(), &z, &x, &y, &two.beta);
                let j_cue = j_of(&weight, cluster.as_ref(), &z, &x, &y, &cue.beta);
                assert!(j_cue <= j_two + 1e-9, "{weight:?}: {j_cue} > {j_two}");
                assert!(cue.converged, "{weight:?} l={l} k={k} did not converge");
                assert!(cue.n_iter >= 1);
            }
        }
    }

    /// 丁度識別では最適化せず、2段階GMM（2SLS）の解を`n_iter = 2`・収束で返す。
    #[test]
    fn cue_returns_the_two_step_solution_when_just_identified() {
        let (z, x, y) = data(3, 3);
        let (two, cue) = run(&WeightType::Robust, None, &z, &x, &y, 100);
        for j in 0..3 {
            assert_eq!(cue.beta.get(j, 0), two.beta.get(j, 0));
        }
        assert_eq!(cue.n_iter, 2);
        assert!(cue.converged);
    }

    /// `max_iter`が小さすぎると`converged = false`（打ち切り）で、`J`は2段階GMM以下のまま。
    #[test]
    fn cue_reports_non_convergence_when_the_iteration_limit_is_hit() {
        let (z, x, y) = data(5, 3);
        let (two, cue) = run(&WeightType::Robust, None, &z, &x, &y, 3);
        assert!(!cue.converged);
        assert!(cue.n_iter <= 3);
        let j_two = j_of(&WeightType::Robust, None, &z, &x, &y, &two.beta);
        let j_cue = j_of(&WeightType::Robust, None, &z, &x, &y, &cue.beta);
        assert!(j_cue <= j_two + 1e-9);
    }

    /// 返す点が勾配の判定を満たしていても、反復の上限で止まった結果は収束と報告しない。`tol`は、
    /// 上限の3反復で返る点の勾配の判定量が閾値の約1/3になる値（argminの勾配の停止条件は閾値の1/10
    /// なので、argminは収束ではなく上限で止まる）。上限に余裕があれば、同じ`tol`で収束する。
    #[test]
    fn cue_is_not_converged_at_the_iteration_limit_even_if_the_gradient_condition_holds() {
        let (z, x, y) = data(4, 2);
        let tol = 5e-3;
        let run_with = |max_iter: i64| {
            let step = gmm_initial_step(&z, &x, &y).unwrap();
            gmm_iterate(
                &GmmType::Cue {
                    weight: WeightType::Robust,
                    max_iter,
                    tol,
                },
                Some(&WeightType::Robust),
                None,
                &z,
                &x,
                &y,
                &step.ztz,
                step.solution,
                step.beta,
                step.residuals,
                step.classical_s,
            )
            .unwrap()
        };
        let limited = run_with(3);
        assert_eq!(limited.n_iter, 3);
        let ztz = z.transpose() * &z;
        let model = CueModel {
            classical_z_tilde: std::cell::OnceCell::new(),
            weight_type: &WeightType::Robust,
            cluster: None,
            hac: None,
            z: &z,
            x: &x,
            y: &y,
            ztz: &ztz,
        };
        let beta: Vec<f64> = (0..2).map(|j| *limited.beta.get(j, 0)).collect();
        let gradient = model.evaluate(&beta).unwrap().gradient;
        let r_inverse = solve_upper(
            limited.solution.r_factor(),
            Mat::<f64>::identity(2, 2).as_ref(),
        );
        assert!(newton_step_length(&gradient, &r_inverse) <= tol);
        assert!(!limited.converged);
        assert!(run_with(100).converged);
    }

    /// `IterationCounter`が数える反復回数は、argminが実際に回した回数（`Ok`で終わったときの
    /// 最終状態の反復番号）と一致する。observerは反復番号を進める前に呼ばれる。
    #[test]
    fn iteration_counter_counts_every_iteration_that_argmin_ran() {
        let (z, x, y) = data(5, 3);
        let ztz = z.transpose() * &z;
        let model = CueModel {
            classical_z_tilde: std::cell::OnceCell::new(),
            weight_type: &WeightType::Robust,
            cluster: None,
            hac: None,
            z: &z,
            x: &x,
            y: &y,
            ztz: &ztz,
        };
        let beta0 = vec![0.0; 3];
        for max_iters in [1, 3, 100] {
            let start = model.evaluate(&beta0).unwrap();
            let problem = CueProblem {
                model: &model,
                beta0: beta0.clone(),
                r_inverse: Mat::identity(3, 3),
                cache: RefCell::new(None),
                best: Rc::new(RefCell::new(Best {
                    j: start.j,
                    beta: beta0.clone(),
                    gradient: start.gradient,
                })),
            };
            let solver = LBFGS::new(MoreThuenteLineSearch::new(), LBFGS_HISTORY_SIZE);
            let iterations = Arc::new(AtomicU64::new(0));
            let result = Executor::new(problem, solver)
                .configure(|state| state.param(vec![0.0; 3]).max_iters(max_iters))
                .add_observer(
                    IterationCounter(Arc::clone(&iterations)),
                    ObserverMode::Always,
                )
                .run()
                .unwrap();
            let ran = result.state().get_iter();
            assert!(ran >= 1);
            assert_eq!(iterations.load(Ordering::Relaxed), ran, "{max_iters}");
        }
    }

    /// `y`と`X`の外生でない列を定数倍しても、CUEの係数は同じだけ変わるだけ（`J`は単位に依らない）。
    #[test]
    fn cue_coefficients_scale_with_the_outcome() {
        let (z, x, y) = data(5, 3);
        let scaled = Mat::from_fn(N, 1, |i, _| 1000.0 * *y.get(i, 0));
        for weight in [WeightType::Robust, WeightType::Classical] {
            let (_, base) = run(&weight, None, &z, &x, &y, 100);
            let (_, big) = run(&weight, None, &z, &x, &scaled, 100);
            assert!(big.converged);
            for j in 0..3 {
                let expected = 1000.0 * *base.beta.get(j, 0);
                assert!(
                    (*big.beta.get(j, 0) - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "{weight:?} j={j}: {} vs {expected}",
                    big.beta.get(j, 0)
                );
            }
        }
    }

    /// 収束と報告された点では、Newtonステップの長さ（最適点までの距離を標準誤差の単位で測った値）が
    /// 小さい（勾配の判定の回帰ガード）。勾配は独立にその点で評価し直す。
    #[test]
    fn converged_points_satisfy_the_gradient_condition() {
        for (l, k) in [(4, 2), (5, 3)] {
            let (z, x, y) = data(l, k);
            let ztz = z.transpose() * &z;
            for (weight, cluster, hac) in cases() {
                let (_, cue) = run(&weight, cluster.as_ref(), &z, &x, &y, 100);
                assert!(cue.converged);
                let model = CueModel {
                    classical_z_tilde: std::cell::OnceCell::new(),
                    weight_type: &weight,
                    cluster: cluster.as_ref(),
                    hac: hac.as_ref(),
                    z: &z,
                    x: &x,
                    y: &y,
                    ztz: &ztz,
                };
                let beta: Vec<f64> = (0..k).map(|j| *cue.beta.get(j, 0)).collect();
                let gradient = model.evaluate(&beta).unwrap().gradient;
                let r_inverse =
                    solve_upper(cue.solution.r_factor(), Mat::<f64>::identity(k, k).as_ref());
                assert!(
                    newton_step_length(&gradient, &r_inverse) <= 1e-5,
                    "{weight:?} l={l} k={k}"
                );
            }
        }
    }

    /// 判定量は`R⁻ᵀ∇J / 2`の長さ。`R = 2I`（`R⁻¹ = I/2`）なら`‖∇J‖₂ / 4`。
    #[test]
    fn newton_step_length_is_half_the_norm_in_the_whitened_coordinates() {
        let r_inverse = Mat::from_fn(2, 2, |i, j| if i == j { 0.5 } else { 0.0 });
        // ∇_u = R⁻ᵀ∇_β = (3, 4)/2 → ノルム 2.5 → 1.25。
        assert_eq!(newton_step_length(&[3.0, 4.0], &r_inverse), 1.25);
    }
}
