//! `HeckmanEstimator::fit_mle`の本体。入力検証 → 直交座標・分離の判定 → two-stepの初期値 →
//! 同時尤度の最適化 → `cov_type`別の共分散 → 元の尺度への変換 → 推論統計量。
//!
//! # 座標
//!
//! 最適化と共分散は、両方の式の設計行列を標準化して直交座標（`common`の
//! `scaled_orthonormal_design`）に移し、アウトカム式の`y`を2の冪に丸めた標準偏差`c`で割った
//! 座標`(b_γ, b_β, atanh ρ, ln σ̃)`で行う（`b = (R/s)θ̃`、`σ̃ = σ/c`）。最尤推定値では、観測情報行列・
//! OPG・サンドイッチはパラメータの変換に対して同じ値になるので、元の尺度の共分散は
//! `J V Jᵀ`（`J`はデルタ法のヤコビアン）で得られる。
//!
//! テストは`fit_mle/tests.rs`と`fit_mle/tests/`にテーマ別で置く。

use faer::Mat;

use super::fit::{
    second_step, selected_rows, validate_exclusion_restriction, validate_selected_outcome,
    values_on_rows,
};
use super::fitted::{HeckmanEstimatorKind, HeckmanFitted};
use super::input::HeckmanInput;
use super::problem::{HeckmanProblem, HeckmanScoreRows};
use super::{HeckmanEstimator, Likelihood};
use crate::nonlinear::common::{
    ColumnScale, CovType, MAX_DISTANCE_TO_MAXIMUM, MleError, MleFitOptions, ScaledDesign,
    ScoreRows, SolverOutput, SolverType, cost_hessian_is_positive_definite, cov_params_for_type,
    destandardize_params, power_of_two_scale, run_solver_keeping_problem,
    run_solver_keeping_problem_avoiding_saddles, scaled_orthonormal_design, scores_needed,
    validate_cluster_cov_type, validate_mle_options, validate_sufficient_observations,
};
use crate::nonlinear::probit::{ProbitEstimator, ProbitFitted, ProbitInput};
use crate::nonlinear::separation::{SeparationCheck, check_separation};
use crate::shared::error::CommonError;
use crate::shared::error_catalog::Stage;
use crate::shared::inference::inference_table;
use crate::shared::linear_program::{DenseSimplex, LinearProgramSolver};
use crate::shared::normal::{StandardNormal, normal_sf};
use crate::shared::orthonormal::{covariance_from_factor, solve_upper};
use crate::shared::wald::wald_chi2_test;

/// 初期値の選択式Probitの反復回数の上限（非線形モデルの既定値）。
const INITIAL_MAX_ITER: i64 = 35;
/// 初期値の選択式Probitの収束判定閾値（`newton`の既定値）。
const INITIAL_TOL: f64 = 1e-6;
/// two-stepの`ρ̂`を初期値に使うときの絶対値の上限。`±1`では`atanh ρ`が無限大になる。
const INITIAL_RHO_BOUND: f64 = 0.99;
/// `|atanh ρ̂|`がこれを超えたら境界解（`|ρ̂| > 0.9999998`）とする。模擬データの実測では、収束した
/// 内点の解は全て`6`未満で、`newton`で境界に向かって止まった点はほぼ全て`10`以上だった。
const BOUNDARY_ATANH_RHO: f64 = 8.0;

/// [`HeckmanEstimator::fit_mle`]の本体。契約（エラー条件を含む）は`fit_mle`のdocコメント参照。
pub(super) fn fit_heckman_mle(
    input: HeckmanInput,
    options: MleFitOptions,
) -> Result<HeckmanEstimator, MleError> {
    fit_with_lp_solver(input, options, &DenseSimplex)
}

/// [`fit_heckman_mle`]の、分離の判定のLPソルバーを注入できる版（LP失敗時の扱いをテストするため）。
fn fit_with_lp_solver<S: LinearProgramSolver>(
    input: HeckmanInput,
    options: MleFitOptions,
    lp_solver: &S,
) -> Result<HeckmanEstimator, MleError> {
    let MleFitOptions {
        solver,
        max_iter,
        tol,
        raise_on_non_convergence,
        cov_type,
        confidence_level,
    } = options;

    // faer のグローバル並列度を Par::Seq に固定する（`crate::shared::parallelism`）。
    crate::shared::parallelism::ensure_serial();
    let n_clusters = cov_type.n_clusters();

    validate_mle_options(confidence_level, max_iter, tol)?;
    validate_exclusion_restriction(&input)?;
    let rows = selected_rows(&input.selected, &input.selected_name)?;

    let HeckmanInput {
        y,
        x_columns,
        x_names,
        selected,
        x_select_columns,
        x_select_names,
        include_intercept,
        dep_var_name,
        selected_name,
    } = input;

    let n_obs = selected.len();
    let n_selected = rows.len();
    let k_constant = usize::from(include_intercept);
    let k_x = x_names.len() + k_constant;
    let k_z = x_select_names.len() + k_constant;
    // 初期値の2段目（`[X, λ]`）が推定できる行数。
    if n_selected <= k_x + 1 {
        return Err(MleError::from(CommonError::InsufficientObservations {
            n: n_selected,
            k: k_x + 1,
        })
        .in_stage(Stage::OutcomeEquation));
    }
    let p = k_x + k_z + 2;
    let df_model = k_x - k_constant;
    validate_sufficient_observations(n_obs, p)?;
    validate_cluster_cov_type(&cov_type, n_obs, df_model)?;

    let outcome_values = values_on_rows(&y, &rows)?;
    let x_selected = x_columns
        .iter()
        .map(|column| values_on_rows(column, &rows))
        .collect::<Result<Vec<_>, _>>()?;
    validate_selected_outcome(&outcome_values, &dep_var_name, include_intercept)?;

    // 選択式の座標。ランク落ちはここで列名つきで報告する。
    let selection_input = ProbitInput::from_columns(
        &selected,
        &x_select_columns,
        x_select_names,
        include_intercept,
        selected_name,
    )?;
    drop((selected, x_select_columns, y));
    let z_scale = ColumnScale::fit(selection_input.x(), include_intercept);
    let z_design = scaled_orthonormal_design(
        z_scale.standardize(selection_input.x()),
        selection_input.x(),
        selection_input.param_names(),
    )
    .map_err(|err| err.in_stage(Stage::SelectionEquation))?;
    // 選択が分離していると有限の最尤推定量が無い。推定値に依らない判定なので最適化の前に行う
    // （ランクの確認の後）。
    let separation = check_separation(
        selection_input.x(),
        &z_scale,
        selection_input.y(),
        raise_on_non_convergence,
        lp_solver,
    )
    .map_err(|err| err.in_stage(Stage::SelectionEquation))?;
    let separated = separation == SeparationCheck::Detected;
    // `raise_on_non_convergence=false`で続行すると、後の計算が失敗することがある。分離を検出していれば
    // 原因は分離（発散した点では計算できない）なのでそう知らせ、分離の判定が完了しなかったときは
    // そのことを知らせる（分離とは断定しない）。
    let or_separation = |err: MleError| match &separation {
        SeparationCheck::Absent => err,
        SeparationCheck::Detected => {
            MleError::SeparationDetected.in_stage(Stage::SelectionEquation)
        }
        SeparationCheck::Incomplete(failure) => failure.clone().in_stage(Stage::SelectionEquation),
    };

    // アウトカム式の座標（選択された行）。
    let x_matrix = Mat::from_fn(n_selected, k_x, |i, j| {
        if j < k_constant {
            1.0
        } else {
            x_selected[j - k_constant][i]
        }
    });
    let mut x_param_names = Vec::with_capacity(k_x);
    if include_intercept {
        x_param_names.push("const".to_string());
    }
    x_param_names.extend(x_names.iter().cloned());
    let x_scale = ColumnScale::fit(&x_matrix, include_intercept);
    let x_design =
        scaled_orthonormal_design(x_scale.standardize(&x_matrix), &x_matrix, &x_param_names)
            .map_err(|err| err.in_stage(Stage::OutcomeEquation))?;
    drop(x_matrix);
    let y_scale = power_of_two_scale(outcome_values.iter().copied());

    // 初期値: two-stepの推定値。Probitは非収束でも打ち切り点を初期値に使う。
    let probit = ProbitEstimator::fit(
        selection_input,
        MleFitOptions {
            solver: SolverType::Newton,
            max_iter: INITIAL_MAX_ITER,
            tol: INITIAL_TOL,
            raise_on_non_convergence: false,
            cov_type: CovType::Classical,
            confidence_level,
        },
    )
    .map_err(|err| or_separation(err.in_stage(Stage::SelectionEquation)))?
    .into_fitted();
    // 2段目の中間結果（直交座標の行列・残差など）は、初期値を作ったらすぐ手放す。
    let (initial_params, outcome_param_names) = {
        let initial = second_step(
            probit.input().x(),
            probit.params(),
            &rows,
            &outcome_values,
            x_selected,
            x_names,
            include_intercept,
        )
        .map_err(or_separation)?;
        // two-stepの2段目の列`[const, λ, 傾き]`から`λ`を除いて`β`にする。
        let beta: Vec<f64> = (0..=k_x)
            .filter(|&j| j != k_constant)
            .map(|j| *initial.coefficients.get(j, 0) / y_scale)
            .collect();
        let rho = initial.rho.clamp(-INITIAL_RHO_BOUND, INITIAL_RHO_BOUND);
        let mut params = to_coordinates(&z_design, &z_scale.standardize_params(probit.params()));
        params.extend(to_coordinates(
            &x_design,
            &x_scale.standardize_params(&beta),
        ));
        params.push(rho.atanh());
        params.push((initial.sigma / y_scale).ln());
        (params, initial.outcome_param_names)
    };
    let ScaledDesign { q: z_q, r: z_r, .. } = z_design;
    let ScaledDesign { q: x_q, r: x_r, .. } = x_design;
    let y_std = outcome_values.iter().map(|v| v / y_scale).collect();
    drop(outcome_values);
    let problem = HeckmanProblem::new(z_q, x_q, y_std, &rows);

    // 非収束は、境界解かどうかを見てから扱う。ソルバー自体が失敗したとき（`bfgs`・`lbfgs`のline
    // searchなど）は停止点が無いので、境界解かどうかは判定できない。
    let optimum = optimize_likelihood(
        &problem,
        initial_params,
        OptimizeSettings {
            solver,
            max_iter: max_iter as u64,
            tol,
            n_obs,
            // 分離は初期値と尤度の発散の原因で、やり直しても解けない。
            retry_allowed: !separated,
            alpha_index: k_z + k_x,
        },
    )
    .map_err(or_separation)?;
    let at_bound = optimum.at_bound;
    // 勾配だけの収束判定は鞍点でも通るので、極大の2階条件（コストHessianの正定値）も満たして
    // 収束とする。
    let converged = optimum.output.converged && optimum.positive_definite;
    let output = optimum.output;
    let (alpha, log_sigma) = (output.params[k_z + k_x], output.params[k_z + k_x + 1]);
    let boundary_error = || MleError::SelectionCorrelationAtBound { rho: alpha.tanh() };
    if raise_on_non_convergence {
        if at_bound {
            return Err(boundary_error());
        }
        if !converged {
            return Err(MleError::NonConvergence {
                n_iter: output.n_iter,
            });
        }
    }
    let converged = output.require_near_maximum(converged, raise_on_non_convergence)?;
    // 続行した発散点で共分散などが計算できないときは、原因（分離・境界解）を知らせる。境界解は停止点で
    // 確かめた事実なので、分離の判定が完了しなかったことより先に知らせる。
    let or_cause = |err: MleError| {
        if at_bound && !separated {
            boundary_error()
        } else {
            or_separation(err)
        }
    };
    // 元の尺度の対数尤度は、`y`を割った分だけ選択された行の密度がずれる。
    let log_likelihood = problem.log_likelihood(&output.params) - n_selected as f64 * y_scale.ln();
    let kept_problem = if scores_needed(&cov_type) {
        Some(problem)
    } else {
        drop(problem);
        None
    };

    let hessian = Mat::from_fn(p, p, |i, j| output.hessian[i][j]);
    let score_rows = kept_problem.as_ref().map(|problem| HeckmanScoreRows {
        problem,
        params: &output.params,
    });
    let cov_coordinates = cov_params_for_type(
        &cov_type,
        &hessian,
        score_rows.as_ref().map(|rows| rows as &dyn ScoreRows),
        n_obs,
        p,
    )
    .map_err(or_cause)?;
    drop(kept_problem);

    let gamma = destandardize_params(&solve_block(&z_r, &output.params[..k_z]), &z_scale);
    let beta: Vec<f64> =
        destandardize_params(&solve_block(&x_r, &output.params[k_z..k_z + k_x]), &x_scale)
            .into_iter()
            .map(|b| y_scale * b)
            .collect();
    let rho = alpha.tanh();
    let sigma = y_scale * log_sigma.exp();

    // 座標の共分散 → 標準化空間`(γ̃, β̃, α, ln σ̃)` → 元の尺度`(β, γ, ρ, σ)`。
    let factor = Mat::from_fn(p, p, |i, j| {
        if i < k_z && j < k_z {
            *z_r.get(i, j)
        } else if (k_z..k_z + k_x).contains(&i) && (k_z..k_z + k_x).contains(&j) {
            *x_r.get(i - k_z, j - k_z)
        } else if i >= k_z + k_x && i == j {
            1.0
        } else {
            0.0
        }
    });
    let cov_all_standardized = covariance_from_factor(&factor, &cov_coordinates);
    let (z_jacobian, x_jacobian) = (z_scale.param_jacobian(), x_scale.param_jacobian());
    // `dρ/dα = 1/cosh²α`（`1 - ρ²`は`ρ`が1に近いと桁落ちする）。
    let rho_derivative = alpha.cosh().powi(2).recip();
    // `z_block`は`γ`の行のヤコビアン（`γ̃`についての微分）。
    let back_transform = |z_block: &Mat<f64>| {
        let jacobian = Mat::from_fn(p, p, |i, j| {
            if i < k_x {
                if (k_z..k_z + k_x).contains(&j) {
                    y_scale * *x_jacobian.get(i, j - k_z)
                } else {
                    0.0
                }
            } else if i < k_x + k_z {
                if j < k_z {
                    *z_block.get(i - k_x, j)
                } else {
                    0.0
                }
            } else if i == j {
                if i == k_x + k_z {
                    rho_derivative
                } else {
                    sigma
                }
            } else {
                0.0
            }
        });
        &jacobian * &cov_all_standardized * jacobian.transpose()
    };
    let cov_params = back_transform(&z_jacobian);
    // `γ`だけ標準化した座標に残したもの。限界効果で使う。
    let identity = Mat::from_fn(k_z, k_z, |i, j| if i == j { 1.0 } else { 0.0 });
    let cov_selection_standardized = back_transform(&identity);

    let params: Vec<f64> = beta
        .iter()
        .chain(&gamma)
        .copied()
        .chain([rho, sigma])
        .collect();
    let params_matrix = Mat::from_fn(p, 1, |i, _| params[i]);
    let table = inference_table(
        &params_matrix,
        &cov_params,
        &StandardNormal,
        confidence_level,
    );
    let column = |m: &Mat<f64>| (0..p).map(|i| *m.get(i, 0)).collect::<Vec<_>>();

    // 全体のWald検定はアウトカム式の傾き。座標の`b_β`は`R`が上三角で傾きが末尾なので、末尾の
    // 統計量が元の尺度の傾きの統計量と一致する。
    let (wald_statistic, wald_p_value) = if df_model == 0 {
        (f64::NAN, f64::NAN)
    } else {
        let coordinates = Mat::from_fn(p, 1, |i, _| output.params[i]);
        wald_chi2_test(&coordinates, &cov_coordinates, k_z + k_constant, df_model)
            .map_err(|err| or_cause(MleError::from(err).in_stage(Stage::OutcomeEquation)))?
    };
    // 選択バイアスの検定は`α = atanh ρ`のWald検定。
    let selection_bias_statistic = alpha / cov_coordinates.get(k_z + k_x, k_z + k_x).sqrt();
    let selection_bias_p_value = 2.0 * normal_sf(selection_bias_statistic.abs());

    // 的中表は推定した`γ`で作る。`V_γ`には`cov_params`の`γ`のブロックを持つ。
    let gamma_block = |cov: &Mat<f64>| Mat::from_fn(k_z, k_z, |i, j| *cov.get(k_x + i, k_x + j));
    let selection = ProbitFitted::from_parts(
        probit.into_input(),
        gamma,
        gamma_block(&cov_params),
        gamma_block(&cov_selection_standardized),
    )?;

    Ok(HeckmanEstimator {
        n_clusters,
        std_errors: column(&table.std_errors),
        test_stats: column(&table.test_stats),
        p_values: column(&table.p_values),
        conf_lower: column(&table.conf_lower),
        conf_upper: column(&table.conf_upper),
        fitted: HeckmanFitted {
            kind: HeckmanEstimatorKind::Mle,
            selection,
            x_columns,
            outcome_param_names,
            params,
            cov_params,
            cov_standardized: cov_selection_standardized,
            include_intercept,
        },
        sigma,
        rho,
        rho_truncated: false,
        wald_statistic,
        wald_p_value,
        converged: converged && separation == SeparationCheck::Absent && !at_bound,
        n_iter: output.n_iter,
        n_obs,
        n_selected,
        df_model,
        selection_bias_statistic,
        selection_bias_p_value,
        likelihood: Some(Likelihood {
            log_likelihood,
            aic: -2.0 * log_likelihood + 2.0 * p as f64,
            bic: -2.0 * log_likelihood + (n_obs as f64).ln() * p as f64,
            df_resid: n_obs as i64 - p as i64,
        }),
    })
}

/// [`optimize_likelihood`]の設定。
#[derive(Clone, Copy)]
struct OptimizeSettings {
    solver: SolverType,
    max_iter: u64,
    tol: f64,
    n_obs: usize,
    /// 内点の極大に着かないとき、やり直してよいか。
    retry_allowed: bool,
    /// パラメータの中の`atanh ρ`の位置。
    alpha_index: usize,
}

/// 同時尤度の最適化が停止した点。
struct Optimum {
    output: SolverOutput,
    /// コストHessianが正定値か（停留点なら極大）。
    positive_definite: bool,
    /// `ρ`が境界に達しているか。
    at_bound: bool,
}

impl Optimum {
    fn new(output: SolverOutput, alpha_index: usize) -> Self {
        let cost_hessian: Vec<Vec<f64>> = output
            .hessian
            .iter()
            .map(|row| row.iter().map(|v| -v).collect())
            .collect();
        Self {
            positive_definite: cost_hessian_is_positive_definite(&cost_hessian),
            at_bound: output.params[alpha_index].abs() > BOUNDARY_ATANH_RHO,
            output,
        }
    }

    fn is_interior_maximum(&self) -> bool {
        self.output.converged
            && self.positive_definite
            && !self.at_bound
            && self
                .output
                .distance_to_maximum
                .is_some_and(|distance| distance <= MAX_DISTANCE_TO_MAXIMUM)
    }

    /// 勾配の判定は通ったが、極大ではない内点。
    fn is_saddle(&self) -> bool {
        self.output.converged && !self.positive_definite && !self.at_bound
    }
}

/// 同時尤度を最適化する。尤度は大域凹でなく、`newton`の生のステップは鞍点や境界へ向かうことが
/// あるので、内点の極大に着かなければ、同じ初期値から正定値にしたステップ
/// （[`run_solver_keeping_problem_avoiding_saddles`]）でやり直す。生のステップで解ける標本の
/// 結果は変わらない。やり直しが内点の極大でなければ最初の結果を返す（最初の結果が鞍点のときは、
/// 境界解などのやり直しの結果の方が状況を表すのでそちらを返す）。やり直しがエラーで終わったときは、
/// 最初の結果を返す。
fn optimize_likelihood(
    problem: &HeckmanProblem,
    initial_params: Vec<f64>,
    settings: OptimizeSettings,
) -> Result<Optimum, MleError> {
    let OptimizeSettings {
        solver,
        max_iter,
        tol,
        n_obs,
        retry_allowed,
        alpha_index,
    } = settings;
    let first = run_solver_keeping_problem(
        problem,
        solver,
        initial_params.clone(),
        max_iter,
        tol,
        n_obs,
        false,
    )
    .map(|(output, _)| Optimum::new(output, alpha_index));
    let done = matches!(&first, Ok(optimum) if optimum.is_interior_maximum());
    if done || !retry_allowed || solver != SolverType::Newton {
        return first;
    }
    let retry = run_solver_keeping_problem_avoiding_saddles(
        problem,
        solver,
        initial_params,
        max_iter,
        tol,
        n_obs,
        false,
    )
    .map(|(output, _)| Optimum::new(output, alpha_index));
    select_run(first, retry)
}

/// 最初の結果`first`とやり直しの結果`retry`のどちらを返すか（[`optimize_likelihood`]）。
/// やり直しがエラーで終わったときは、最初の結果（停止点があるならその点）を返す。
fn select_run(
    first: Result<Optimum, MleError>,
    retry: Result<Optimum, MleError>,
) -> Result<Optimum, MleError> {
    match (first, retry) {
        (_, Ok(retry)) if retry.is_interior_maximum() => Ok(retry),
        (Ok(first), Ok(retry)) if first.is_saddle() => Ok(retry),
        (first, _) => first,
    }
}

/// 標準化空間の係数`θ̃`を座標`b = (R/s)θ̃`に移す。
fn to_coordinates(design: &ScaledDesign, params: &[f64]) -> Vec<f64> {
    let k = design.r.nrows();
    (0..k)
        .map(|i| (i..k).map(|j| *design.r.get(i, j) * params[j]).sum())
        .collect()
}

/// 座標`b`を標準化空間の係数`θ̃ = (R/s)⁻¹b`に戻す。
fn solve_block(r: &Mat<f64>, b: &[f64]) -> Vec<f64> {
    let b = Mat::from_fn(b.len(), 1, |i, _| b[i]);
    let solved = solve_upper(r, b.as_ref());
    (0..solved.nrows()).map(|i| *solved.get(i, 0)).collect()
}

#[cfg(test)]
mod tests;
