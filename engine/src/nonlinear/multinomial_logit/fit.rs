//! `MultinomialLogitEstimator::fit`の本体。検証 → 標準化とランクチェック → 初期値 → 最適化 →
//! 分離検出 →
//! `cov_type`別の共分散 → 推論統計量 → 適合度統計量の組み立て。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く。

use super::MultinomialLogitEstimator;
use super::fitted::MultinomialLogitFitted;
use super::input::MultinomialLogitInput;
use super::model::{equation_of, log_likelihood};
use super::problem::{MultinomialLogitProblem, MultinomialScoreRows};
use crate::nonlinear::common::{
    ColumnScale, GoodnessOfFit, MleError, MleFitOptions, ScoreRows, cov_params_for_type,
    destandardize_params, goodness_of_fit_with_df_model, log_likelihood_null_from_counts,
    run_solver_keeping_problem, scores_needed, standardize_columns, validate_cluster_cov_type,
    validate_full_rank, validate_has_regressors, validate_mle_options,
    validate_observations_for_cov_type, validate_sufficient_observations,
};
use crate::nonlinear::separation::verify_no_multinomial_separation;
use crate::shared::error::CommonError;
use crate::shared::inference;
use crate::shared::normal::StandardNormal;
use faer::Mat;

/// [`MultinomialLogitEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_multinomial_logit(
    input: MultinomialLogitInput,
    options: MleFitOptions,
) -> Result<MultinomialLogitEstimator, MleError> {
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

    let n = input.nobs();
    let k = input.k();

    // 1. 設定値（`confidence_level` → `max_iter` → `tol`）。
    validate_mle_options(confidence_level, max_iter, tol)?;
    // 2. `y`の形: 整数 → カテゴリ数（値が1種類なら対象外）→ 欠番 → 基準カテゴリ。
    let (categories, base_index) = input.categories_and_base()?;
    // 3. 説明変数の有無・観測数・クラスター数。空の`y`ではカテゴリが無いので`saturating_sub`で作る。
    validate_has_regressors(n, k)?;
    let n_equations = categories.len().saturating_sub(1);
    let n_params = n_equations * k;
    validate_sufficient_observations(n, k)?;
    validate_observations_for_cov_type(&cov_type, n, n_params)?;
    let n_slopes = n_equations * (k - usize::from(input.has_intercept()));
    validate_cluster_cov_type(&cov_type, n, n_slopes)?;
    // 4. 定数の`y`（切片の有無に依らない）。相対閾値ではなくカテゴリの数で判定する
    //    （コードの絶対値が大きいと3カテゴリ以上の`y`も定数とみなされるため）。
    if categories.len() == 1 {
        return Err(CommonError::OutcomeConstant {
            column: input.dep_var_name().to_string(),
        }
        .into());
    }
    // 5. ランクチェック。分解が`x_std`を壊すので、最適化に使う行列は元の`x`から作り直す。
    let (x_std, _) = standardize_columns(input.x(), input.has_intercept());
    validate_full_rank(x_std, input.x(), input.param_names())?;
    let (x_std, scale) = standardize_columns(input.x(), input.has_intercept());

    let outcome = equation_indices(input.y(), &categories, base_index);
    let counts = category_counts(&outcome, n_equations);
    let initial_params = initial_params(&counts, k, input.has_intercept());

    let problem = MultinomialLogitProblem::new(x_std, outcome, n_equations);
    let (output, problem) = run_solver_keeping_problem(
        problem,
        solver,
        initial_params,
        max_iter as u64,
        tol,
        n,
        raise_on_non_convergence,
    )?;
    // スコアを使う`cov_type`は、収束点の問題から行ブロックごとにスコアを作る（`n×mk`の行列は持たない）。
    let score_rows = scores_needed(&cov_type).then(|| MultinomialScoreRows {
        problem: &problem,
        params: &output.params,
    });
    let hessian_std = Mat::from_fn(n_params, n_params, |i, j| output.hessian[i][j]);
    let cov_params_std = cov_params_for_type(
        &cov_type,
        &hessian_std,
        score_rows.as_ref().map(|rows| rows as &dyn ScoreRows),
        n,
        n_params,
    );
    let outcome = problem.into_outcome();
    // 収束後に完全分離・準完全分離をLPで判定する（`nonlinear::separation`）。分離したデータでは
    // 共分散が作れないこともあるので、共分散のエラーより先に報告する。
    let converged = verify_no_multinomial_separation(
        input.x(),
        &scale,
        &outcome,
        n_equations,
        output.converged,
        raise_on_non_convergence,
    )?;

    let params: Vec<f64> = output
        .params
        .chunks(k)
        .flat_map(|equation| destandardize_params(equation, &scale))
        .collect();
    let cov_params = destandardize_cov_blocks(&cov_params_std?, &scale);

    let normal = StandardNormal;
    let z_crit = inference::critical_value(&normal, confidence_level);
    let mut std_errors = vec![0.0; n_params];
    let mut test_stats = vec![0.0; n_params];
    let mut p_values = vec![0.0; n_params];
    let mut conf_lower = vec![0.0; n_params];
    let mut conf_upper = vec![0.0; n_params];
    for j in 0..n_params {
        let se = (*cov_params.get(j, j)).sqrt();
        let stat = inference::compute_inference_stat(&normal, params[j], se, z_crit);
        std_errors[j] = se;
        test_stats[j] = stat.stat;
        p_values[j] = stat.p_value;
        conf_lower[j] = stat.conf_low;
        conf_upper[j] = stat.conf_high;
    }

    // 対数尤度は元のスケールで評価し直す（Logitと同じ）。帰無モデル（切片だけ）は閉形式。
    let llf = log_likelihood(input.x(), &outcome, &params);
    let llnull = log_likelihood_null_from_counts(&counts);
    // LRの自由度は傾きの数`(J-1)(k-1)`（帰無モデルにも切片`J-1`個が残る）。`include_intercept=false`でも
    // 同じ式（Logitと同じ。帰無モデルは入れ子にならない）。AIC・BIC・`df_resid`は総パラメータ数。
    let df_model = n_equations * k.saturating_sub(1);
    let GoodnessOfFit {
        lr_statistic,
        lr_p_value,
        pseudo_r_squared,
        aic,
        bic,
        df_model,
        df_resid,
    } = goodness_of_fit_with_df_model(llf, llnull, n, n_params, df_model)?;

    Ok(MultinomialLogitEstimator {
        fitted: MultinomialLogitFitted::new_unchecked(
            input, categories, base_index, params, cov_params,
        ),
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
    })
}

/// 観測ごとのカテゴリを方程式の番号にする（[`equation_of`]）。
fn equation_indices(y: &Mat<f64>, categories: &[i64], base_index: usize) -> Vec<usize> {
    let n_equations = categories.len() - 1;
    let lowest = categories[0];
    (0..y.nrows())
        .map(|i| {
            // `y`は検査済みの整数で、`lowest`以上・最大のコード以下（欠番なし）。
            let position = (*y.get(i, 0) as i64 - lowest) as usize;
            equation_of(position, base_index, n_equations)
        })
        .collect()
}

/// カテゴリ（方程式の番号。基準は`n_equations`）ごとの観測数。
fn category_counts(outcome: &[usize], n_equations: usize) -> Vec<usize> {
    let mut counts = vec![0_usize; n_equations + 1];
    for &j in outcome {
        counts[j] += 1;
    }
    counts
}

/// 初期値: 傾きは0、切片は`ln(n_j / n_base)`（切片だけのモデルの厳密解）。切片なしは全て0。
/// 傾きが0なので、標準化空間でも同じ値。`counts`は[`category_counts`]（最後が基準）。
fn initial_params(counts: &[usize], k: usize, has_intercept: bool) -> Vec<f64> {
    let n_equations = counts.len() - 1;
    let mut params = vec![0.0; n_equations * k];
    if has_intercept {
        // 欠番は検査済みなので、どのカテゴリにも観測がある。
        let base = counts[n_equations] as f64;
        for (j, &count) in counts[..n_equations].iter().enumerate() {
            params[j * k] = (count as f64 / base).ln();
        }
    }
    params
}

/// 標準化空間の共分散行列を元のスケールへ戻す。変換は方程式ごとに同じ`J`（`θ = Jθ̃`）なので、
/// ブロック`(a, b)`が`J Σ̃_ab J'`になる。
fn destandardize_cov_blocks(cov_std: &Mat<f64>, scale: &ColumnScale) -> Mat<f64> {
    let jacobian = scale.param_jacobian();
    let k = jacobian.nrows();
    let p = cov_std.nrows();
    let mut cov = Mat::<f64>::zeros(p, p);
    for a in 0..p / k {
        for b in 0..p / k {
            let block =
                &jacobian * cov_std.as_ref().submatrix(a * k, b * k, k, k) * jacobian.transpose();
            cov.as_mut()
                .submatrix_mut(a * k, b * k, k, k)
                .copy_from(&block);
        }
    }
    cov
}

#[cfg(test)]
mod tests;
