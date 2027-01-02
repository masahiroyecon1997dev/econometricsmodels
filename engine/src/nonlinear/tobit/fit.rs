//! `TobitEstimator::fit`の本体。検証 → 標準化 → 初期値 → 最適化 → `cov_type`別の共分散 →
//! 推論統計量 → 適合度統計量の組み立て。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く（`basic`・`reference`・`cov_type`・`validation`・`proptests`等）。

use super::TobitEstimator;
use super::coordinates::DesignCoordinates;
use super::fitted::TobitFitted;
use super::input::TobitInput;
use super::problem::{TobitProblem, TobitScoreRows};
use super::scaling::TobitScaling;
use super::statistics::{log_likelihood, validate_has_uncensored_observations};
use crate::nonlinear::common::{
    ColumnScale, MleError, MleFitOptions, ScoreRows, cov_params_for_type,
    run_solver_keeping_problem, scores_needed, validate_cluster_cov_type, validate_mle_options,
    validate_observations_for_cov_type, validate_outcome_not_constant,
    validate_sufficient_observations,
};
use crate::nonlinear::separation::{
    SeparationCheck, check_censoring_separation, check_exact_fit_degeneracy,
};
use crate::shared::inference::{InferenceColumns, inference_columns};
use crate::shared::linear_program::{DenseSimplex, LinearProgramSolver};
use crate::shared::normal::StandardNormal;
use crate::shared::wald::wald_chi2_test;
use faer::Mat;

/// [`TobitEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_tobit(
    input: TobitInput,
    options: MleFitOptions,
) -> Result<TobitEstimator, MleError> {
    fit_with_lp_solver(input, options, &DenseSimplex)
}

/// [`fit_tobit`]の、分離・退化の判定のLPソルバーを注入できる版（LP失敗時の扱いをテストするため）。
fn fit_with_lp_solver<S: LinearProgramSolver>(
    input: TobitInput,
    options: MleFitOptions,
    lp_solver: &S,
) -> Result<TobitEstimator, MleError> {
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
    // 打ち切り境界自体と、`y`と境界の整合性（`TobitInput::from_columns`は次元だけを検証する）。
    input.validate_censoring_bounds()?;

    let n = input.nobs();
    let k = input.k();
    validate_sufficient_observations(n, k)?;
    validate_observations_for_cov_type(&cov_type, n, k + 1)?;
    validate_cluster_cov_type(&cov_type, n, k - usize::from(input.has_intercept()))?;
    validate_has_uncensored_observations(input.y(), input.lower(), input.upper())?;
    // 非打ち切り観測がある（全行が境界に一致する場合は上で`NoUncensoredObservations`になる）うえで、
    // 切片ありなのに`y`が全行で同じ値だと`σ→0`に退化して`NOT_CONVERGED`になるため、先に弾く。
    validate_outcome_not_constant(input.y(), input.dep_var_name(), input.has_intercept())?;

    // `x`（切片ありなら列を平均センタリング＋スケーリング、切片なしはスケーリング
    // のみ）と`y`（と打ち切り境界、`y`の母集団標準偏差を2の冪に丸めた値で一律
    // スケーリング）を標準化してから最適化する（`TobitScaling`のdocコメント・
    // `fit`のdocコメント「標準化空間」節参照）。
    let scaling = TobitScaling::fit(input.x(), input.y(), input.has_intercept());
    let x_std = scaling.standardize_x(input.x());
    let y_std = scaling.standardize_y(input.y());
    let lower_std = scaling.standardize_bound(input.lower());
    let upper_std = scaling.standardize_bound(input.upper());
    // 標準化した設計行列を直交座標`Q = X̃R⁻¹`に移し、`Q`の座標`b = Rβ̃`で最適化する
    // （`DesignCoordinates`のdocコメント）。ランク判定と条件数のガードもここで行う。
    let (coordinates, mut q) = DesignCoordinates::new(x_std, input.x(), input.param_names())?;
    // 切片なしでは下の判定が`Q`の行を使うので、先頭の行を行ごとに正確な値にする。
    if !input.has_intercept() {
        let leading = Mat::from_fn(k, k, |i, j| *input.x().get(i, j) / scaling.x.stds()[j]);
        coordinates.solve_leading_rows(&mut q, &leading);
    }
    let initial_params = coordinates.initial_params(&q, &y_std);
    // 分離と`σ→0`の退化の判定（下の2つ）は、説明変数の列の線形変換で結果が変わらないので、行を作る
    // 座標は数値の都合で選ぶ。切片ありは平均を引いた列で作る。切片なしは平均を引けず、平均の大きい列が
    // あると単位長の行がその列に支配されて見逃すので、直交座標`Q`の行で作る。
    let identity = ColumnScale::identity(k);
    let (check_x, check_scale) = if input.has_intercept() {
        (input.x(), &scaling.x)
    } else {
        (&q, &identity)
    };
    // 打ち切りの有無が説明変数で（準）完全に分離していると有限の最尤推定量は存在しない。推定値に
    // 依らない厳密な判定なので最適化の前に行う（`bfgs`・`lbfgs`の原因不明の`NonConvergence`や、
    // `newton`の誤った収束報告を避ける）。分離なら`raise_on_non_convergence`に応じてエラー、または
    // 最適化の結果によらず`converged=false`で続行する。ランクの確認（上の`DesignCoordinates::new`）の後。
    let separation = check_censoring_separation(
        check_x,
        check_scale,
        input.y(),
        input.lower(),
        input.upper(),
        raise_on_non_convergence,
        lp_solver,
    )?;
    // 非打ち切りの観測を厳密に当てはめられ、打ち切りの観測がそれと矛盾しないと`σ→0`で尤度が
    // 非有界になる。分離と同じく推定値に依らない判定なので最適化の前に行い、同じ方針で扱う。
    let degeneracy = check_exact_fit_degeneracy(
        check_x,
        check_scale,
        input.y(),
        input.lower(),
        input.upper(),
        &y_std,
        lower_std,
        upper_std,
        raise_on_non_convergence,
        lp_solver,
    )?;
    let problem = TobitProblem::from_standardized(q, y_std, lower_std, upper_std);

    let (output, problem) = run_solver_keeping_problem(
        problem,
        solver,
        initial_params,
        max_iter as u64,
        tol,
        n,
        raise_on_non_convergence,
    )?;
    // `cov_type`がスコアを使う場合（`scores_needed`）、収束点でのスコア評価に標準化空間の問題が
    // 要る。`run_solver_keeping_problem`が返す問題をそのまま使い（最適化の前に複製しない）、
    // スコアは`n×(k+1)`の行列にせず行ブロックごとに供給する（`TobitScoreRows`）ので、共分散を求めるまで持つ。
    // classicalでは使わないので、ここで手放す。
    let kept_problem = if scores_needed(&cov_type) {
        Some(problem)
    } else {
        drop(problem);
        None
    };
    // 全件打ち切りは`σ→0`の退化として現れるので`validate_has_uncensored_observations`
    // （`NoUncensoredObservations`）で先に弾き、それ以外の分離は上の
    // `check_censoring_separation`で判定済み。

    // `Q`の座標の最適解`(b, logσ̃)`を標準化空間`(β̃, s̃)`（`β̃ = R⁻¹b`）に戻し、元のスケールの
    // `(β, logσ)`へ逆変換する（`TobitScaling`のdocコメントの式）。
    let params_std = coordinates.standardized_params(&output.params);
    let params_full = scaling.destandardize_params(&params_std);
    let sigma = params_full[k].exp();
    let params = params_full[..k].to_vec();

    let converged = output.require_near_maximum(
        output.converged
            && separation == SeparationCheck::Absent
            && degeneracy == SeparationCheck::Absent,
        raise_on_non_convergence,
    )?;

    // `cov_type`別の共分散は`Q`の座標（`H`・スコアが良条件）で求め、`R⁻¹`で標準化空間に戻す。
    let hessian_q = Mat::from_fn(k + 1, k + 1, |i, j| output.hessian[i][j]);
    let score_rows = kept_problem.as_ref().map(|problem| TobitScoreRows {
        problem,
        params: &output.params,
    });
    let cov_q = cov_params_for_type(
        &cov_type,
        &hessian_q,
        score_rows.as_ref().map(|rows| rows as &dyn ScoreRows),
        n,
        k + 1,
    )
    .map_err(|e| covariance_failure(&separation, &degeneracy, e))?;
    drop(kept_problem);
    let cov_params_std = coordinates.standardized_covariance(&cov_q);
    // 標準化空間`(β̃, s̃)`の分散共分散行列を、元のスケール`(β, σ)`空間へ
    // `Cov(β,σ) = J·Cov(β̃,s̃)·Jᵀ`で変換する（`J`は`TobitScaling::param_jacobian`。
    // `x`の列標準化・センタリングの解除と、`s̃→σ=c·exp(s̃)`のデルタ法`∂σ/∂s̃=σ`を
    // 1本のヤコビアンに合成済み。`cov_type`の種類に依存しない共通の後処理、
    // `tobit.rs`の`TobitEstimator::fit`のdocコメント「標準化空間」「σのSE」節参照）。
    let cov_params = scaling.destandardize_cov_params(&cov_params_std, sigma);
    let cov_standardized = scaling.standardized_x_cov_params(&cov_params_std, sigma);

    // 表の並びは`(β, σ)`。`cov_params`も同じ並び。
    let coefs: Vec<f64> = params.iter().copied().chain([sigma]).collect();
    let InferenceColumns {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_columns(&coefs, &cov_params, &StandardNormal, confidence_level);

    let llf = log_likelihood(
        input.x(),
        input.y(),
        input.lower(),
        input.upper(),
        &params_full,
    );
    // `σ`は推定されるパラメータなので、`aic`/`bic`の罰則と`df_resid`はそれを含む総パラメータ数
    // `k+1`を使う。一方`df_model`（下）はWald検定の対象となる傾き係数の数で、`σ`は検定対象
    // ではないため`k - k_constant`になる（両者は意図的に別の数え方。
    // `docs/spec/tobit-spec.md`「適合度統計量」参照）。
    let aic = -2.0 * llf + 2.0 * ((k + 1) as f64);
    let bic = -2.0 * llf + (n as f64).ln() * ((k + 1) as f64);
    let df_resid = n as i64 - (k as i64 + 1);

    let k_constant = usize::from(input.has_intercept());
    let df_model = k - k_constant;
    let (wald_statistic, wald_p_value) = if df_model == 0 {
        // 検定対象の傾き係数が存在しない（切片のみ、または切片も無いモデル）。
        // OLSの`f_p_value`・Logit/Probitの`lr_p_value`と同じ扱いでNaNを返す
        // （0除算・自由度0のカイ二乗分布の構築を避ける）。
        (f64::NAN, f64::NAN)
    } else {
        // 検定対象は`β`の傾き係数で、`σ`は含まれない。`Q`の座標`b = Rβ̃`は`R`が上三角で、先頭が
        // 切片・末尾が傾きなので、末尾`df_model`個の傾きの統計量は`b_S'V_b,SS⁻¹b_S`（`V_b`は
        // `Q`の座標の共分散）。標準化は傾きを対角行列で変換するだけなので、元のスケールの
        // `β_S'V_SS⁻¹β_S`と同じ値になる。この等価性は、`R`が上三角で、傾きが末尾に並び、切片列が
        // 標準化後も先頭で傾きと混ざらない（切片列は平均を引かない）ことに依る。列の並びや切片の
        // 標準化の扱いを変えるときは、ここも見直す。
        let b = Mat::from_fn(k, 1, |i, _| output.params[i]);
        wald_chi2_test(&b, &cov_q, k_constant, df_model)?
    };

    Ok(TobitEstimator {
        n_clusters,
        fitted: TobitFitted {
            input,
            params,
            sigma,
            cov_params,
            cov_standardized,
        },
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        log_likelihood: llf,
        aic,
        bic,
        n_obs: n,
        df_model,
        df_resid,
        wald_statistic,
        wald_p_value,
        converged,
        n_iter: output.n_iter,
    })
}

/// 共分散の計算の失敗`error`を、分離・`σ→0`の退化の確認の結果に応じて置き換える。
///
/// `raise_on_non_convergence=false`で続行すると、発散した点では共分散が計算できないことがある
/// （Hessian・OPG行列が特異）。分離・退化を検出していれば原因は行列の特異性ではないので、そう知らせる
/// （両方のときは分離）。どちらも検出せず、判定が完了しなかったものがあれば、そのことを知らせる。
fn covariance_failure(
    separation: &SeparationCheck,
    degeneracy: &SeparationCheck,
    error: MleError,
) -> MleError {
    match (separation, degeneracy) {
        (SeparationCheck::Detected, _) => MleError::CensoringSeparationDetected,
        (_, SeparationCheck::Detected) => MleError::LikelihoodUnbounded,
        (SeparationCheck::Incomplete(failure), _) | (_, SeparationCheck::Incomplete(failure)) => {
            failure.clone()
        }
        (SeparationCheck::Absent, SeparationCheck::Absent) => error,
    }
}

#[cfg(test)]
mod tests;
