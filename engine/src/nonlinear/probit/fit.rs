//! `ProbitEstimator::fit`の本体。検証 → 標準化 → 初期値 → 最適化 → 分離検出 → `cov_type`別の
//! 共分散 → 推論統計量 → 適合度統計量の組み立て。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く（`basic`・`reference`・`cov_type`・`validation`・`proptests`等）。

use super::ProbitEstimator;
use super::fitted::ProbitFitted;
use super::input::ProbitInput;
use super::model::log_likelihood;
use super::problem::{ProbitProblem, ProbitScoreRows};
use crate::nonlinear::common::{
    ColumnScale, GoodnessOfFit, MleError, MleFitOptions, ScoreRows, cov_params_for_type,
    destandardize_cov_params, destandardize_params, goodness_of_fit, log_likelihood_null,
    ols_based_initial_params, run_solver_keeping_problem, scores_needed, standardize_columns,
    validate_fit_preconditions,
};
use crate::nonlinear::separation::verify_no_separation;
use crate::shared::inference::{InferenceColumns, inference_columns};
use crate::shared::normal::{StandardNormal, normal_pdf};
use faer::Mat;
use statrs::distribution::{ContinuousCDF, Normal};

/// 標準化した設計行列の座標での推定値と、その座標の取り方。共分散は同じ座標の
/// [`ProbitFitted::cov_standardized`]。元の尺度の`params`・`cov_params`は、ここから
/// `destandardize_params`・`destandardize_cov_params`で作る。
///
/// Probitの共分散を使って別の量の分散を作る呼び出し側（Heckmanの2段目）は、この座標を使う。元の尺度の
/// 切片の分散は説明変数の平均の2乗で大きくなるので、平均が標準偏差より桁違いに大きい列があると、
/// 元の尺度の共分散との2次形式は桁落ちする。
#[derive(Debug, Clone)]
pub(crate) struct StandardizedEstimate {
    /// 標準化に使った列ごとの平均・標準偏差。
    pub(crate) scale: ColumnScale,
    /// 係数（標準化した座標）。
    pub(crate) params: Vec<f64>,
}

/// [`ProbitEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_probit(
    input: ProbitInput,
    options: MleFitOptions,
) -> Result<ProbitEstimator, MleError> {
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

    let n = input.nobs();
    let k = input.k();
    validate_fit_preconditions(
        confidence_level,
        max_iter,
        tol,
        input.y(),
        input.dep_var_name(),
        k,
        input.has_intercept(),
        &cov_type,
    )?;

    let (x_std, scale) = standardize_columns(input.x(), input.has_intercept());
    // `solver`に関わらず、標準化空間でLPMのIRLS 1ステップ相当を初期値（warm start）に
    // する（`ols_based_initial_params`）。前段の列ピボットQRランクチェックにより、
    // 完全な多重共線性は`solver`によらず単一経路で`SingularDesignMatrix`として検出される
    // （Logitと同じ経緯・同じ設計）。
    let initial_params = {
        let normal = Normal::standard();
        ols_based_initial_params(
            x_std,
            input.x(),
            input.y(),
            input.has_intercept(),
            input.param_names(),
            // probit: IRLS重み `w = φ(Φ⁻¹(p̄))`、リンク値 `η₀ = Φ⁻¹(p̄)`。
            |p_bar| {
                let eta0 = normal.inverse_cdf(p_bar);
                (normal_pdf(eta0), eta0)
            },
        )?
    };
    // 初期値の計算が`x_std`をその場でQR分解して壊すので、最適化に使う標準化済みの設計行列は元の`x`から
    // 作り直す（`n·k`の複製を、初期値のためだけに持たないため）。
    let (x_std, _) = standardize_columns(input.x(), input.has_intercept());
    let problem = ProbitProblem::from_standardized(x_std, input.y().clone());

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
    // スコアは`n×k`の行列にせず行ブロックごとに供給する（`ProbitScoreRows`）ので、共分散を求めるまで持つ。
    // classicalでは使わないので、ここで手放す。
    let kept_problem = if scores_needed(&cov_type) {
        Some(problem)
    } else {
        drop(problem);
        None
    };

    let params = destandardize_params(&output.params, &scale);

    let hessian_std = Mat::from_fn(k, k, |i, j| output.hessian[i][j]);
    // 収束後に完全分離・準完全分離を厳密に判定する（`nonlinear::separation`）。
    // 分離なら`raise_on_non_convergence`に応じてエラー、または`converged=false`で続行する。
    let converged = verify_no_separation(
        input.x(),
        &scale,
        input.y(),
        output.converged,
        raise_on_non_convergence,
    )?;
    let converged = output.require_near_maximum(converged, raise_on_non_convergence)?;
    let score_rows = kept_problem.as_ref().map(|problem| ProbitScoreRows {
        problem,
        params: &output.params,
    });
    let cov_params_std = cov_params_for_type(
        &cov_type,
        &hessian_std,
        score_rows.as_ref().map(|rows| rows as &dyn ScoreRows),
        n,
        k,
    )?;
    drop(kept_problem);
    let cov_params = destandardize_cov_params(&cov_params_std, &scale);

    let InferenceColumns {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_columns(&params, &cov_params, &StandardNormal, confidence_level);

    let llf = log_likelihood(input.x(), input.y(), &params);
    // 切片のみモデルの対数尤度: `ȳ=n1/n`の閉じた形の解析解（`fit`の再帰呼び出しは
    // 経由しない）。この式はリンク関数（標準正規CDF）に依存しないため、
    // `nonlinear/common/goodness_of_fit.rs`の`log_likelihood_null`（Logitと共通）をそのまま使う。
    let llnull = log_likelihood_null(input.y());
    let gof = goodness_of_fit(llf, llnull, n, k)?;
    let GoodnessOfFit {
        lr_statistic,
        lr_p_value,
        pseudo_r_squared,
        aic,
        bic,
        df_model,
        df_resid,
    } = gof;

    Ok(ProbitEstimator {
        n_clusters,
        fitted: ProbitFitted {
            input,
            params,
            cov_params,
            cov_standardized: cov_params_std,
        },
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        converged,
        n_iter: output.n_iter,
        log_likelihood: llf,
        log_likelihood_null: llnull,
        lr_statistic,
        lr_p_value,
        pseudo_r_squared,
        aic,
        bic,
        df_model,
        df_resid,
        standardized: StandardizedEstimate {
            scale,
            params: output.params,
        },
    })
}

#[cfg(test)]
mod tests;
