//! `OrderedProbitEstimator::fit`の本体。検証 → 標準化（中心化）とランクチェック → 初期値 → 最適化 →
//! 分離検出 → `cov_type`別の共分散 → 推論統計量 → 適合度統計量の組み立て。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く。

use super::OrderedProbitEstimator;
use super::fitted::OrderedProbitFitted;
use super::input::OrderedProbitInput;
use crate::nonlinear::common::{
    CenteredScale, FeasibleRegion, GoodnessOfFit, MleError, MleFitOptions, NormalLink,
    ORDERED_MAX_CATEGORIES, ORDERED_MIN_CATEGORIES, OrderedProblem, ScoreRows, cov_params_for_type,
    cutpoint_names, goodness_of_fit_with_df_model, log_likelihood_null_from_counts,
    ordered_log_likelihood, run_solver_keeping_problem_in_region, scores_needed,
    validate_categorical_y, validate_cluster_cov_type, validate_consecutive_categories,
    validate_full_rank_with_cutpoints, validate_has_regressors, validate_mle_options,
    validate_no_constant_regressors, validate_no_cutpoint_name_collision,
    validate_observations_for_cov_type, validate_sufficient_observations,
};
use crate::nonlinear::separation::verify_no_ordered_separation;
use crate::shared::error::CommonError;
use crate::shared::inference;
use crate::shared::normal::StandardNormal;
use faer::Mat;
use statrs::distribution::ContinuousCDF;

/// [`OrderedProbitEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_ordered_probit(
    input: OrderedProbitInput,
    options: MleFitOptions,
) -> Result<OrderedProbitEstimator, MleError> {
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
    let dep_var_name = input.dep_var_name();

    // 1. 設定値（`confidence_level` → `max_iter` → `tol`）。
    validate_mle_options(confidence_level, max_iter, tol)?;
    // 2. `y`の形: 整数 → カテゴリ数（値が1種類なら対象外）→ 欠番 → 閾値名と`x`の列名の衝突。
    let categories = validate_categorical_y(
        input.y(),
        dep_var_name,
        ORDERED_MIN_CATEGORIES,
        ORDERED_MAX_CATEGORIES,
    )?;
    validate_consecutive_categories(&categories, dep_var_name)?;
    let cutpoint_names = cutpoint_names(&categories);
    validate_no_cutpoint_name_collision(input.x_names(), &cutpoint_names)?;
    // 3. 説明変数の有無・観測数（総パラメータ数`k + K - 1`）・クラスター数（傾きの数`k`）。
    //    空の`y`ではカテゴリが無いので、`K - 1`は`saturating_sub`で作る。
    validate_has_regressors(n, k)?;
    let n_cutpoints = categories.len().saturating_sub(1);
    let n_params = k + n_cutpoints;
    // `n<=k`は、暗黙の切片を加えた設計`[1 | x]`（`n×(k+1)`）が必ずランク落ちになる必要条件の違反。
    validate_sufficient_observations(n, k)?;
    validate_observations_for_cov_type(&cov_type, n, n_params)?;
    validate_cluster_cov_type(&cov_type, n, k)?;
    // 4. 定数の`y`（閾値が切片の役割をするので常に対象）。相対閾値の`has_no_variation`ではなく
    //    カテゴリの数で判定する（コードの絶対値が大きいと3カテゴリ以上の`y`も定数とみなされるため）。
    if categories.len() == 1 {
        return Err(CommonError::OutcomeConstant {
            column: dep_var_name.to_string(),
        }
        .into());
    }
    // 5. 定数列（閾値と共線）→ 6. 中心化した`x`のランクチェック（暗黙の切片を加えた`[1 | x̃]`）。
    validate_no_constant_regressors(input.x(), input.x_names())?;
    let scale = CenteredScale::fit(input.x());
    validate_full_rank_with_cutpoints(input.x(), &scale, input.x_names())?;

    let lowest = categories[0];
    // `y`は検査済みの整数で、`lowest`以上・最大のコード以下（欠番なし）。
    let category: Vec<usize> = (0..n)
        .map(|i| (*input.y().get(i, 0) as i64 - lowest) as usize)
        .collect();
    let mut counts = vec![0_usize; categories.len()];
    for &r in &category {
        counts[r] += 1;
    }

    // 初期値: 閾値だけのモデルの厳密解（`β = 0`、`τ_j = Φ⁻¹(累積比率_j)`）。各カテゴリに観測が
    // あるので累積比率は`(0, 1)`の狭義単調増加で、閾値は有限の狭義単調増加（実行可能領域の中）。
    // `β = 0`では中心化の平行移動`x̄'β`が0なので、標準化空間でも同じ値。
    let initial_params = initial_params(k, &counts, n);

    let problem =
        OrderedProblem::<NormalLink>::new(scale.standardize(input.x()), category, n_cutpoints);
    let (output, problem) = run_solver_keeping_problem_in_region(
        problem,
        FeasibleRegion::IncreasingFrom(k),
        solver,
        initial_params,
        max_iter as u64,
        tol,
        n,
        raise_on_non_convergence,
    )?;
    // `cov_type`がスコアを使う場合、`run_solver_keeping_problem_in_region`が返す問題で収束点の
    // スコアを評価し、すぐ手放す（最適化の前に複製しない）。
    let scores = if scores_needed(&cov_type) {
        Some(
            problem
                .scores(&output.params)
                .map_err(|e| CommonError::internal(e.to_string()))?,
        )
    } else {
        None
    };
    let category = problem.into_category();

    let params = scale.destandardize_params(&output.params);
    let hessian_std = Mat::from_fn(n_params, n_params, |i, j| output.hessian[i][j]);
    // 収束後に完全分離・準完全分離をLPで判定する（`nonlinear::separation`）。行は中心化・標準化した
    // `x`から都度作る。
    let converged = verify_no_ordered_separation(
        input.x(),
        scale.means(),
        scale.stds(),
        input.y(),
        &categories,
        output.converged,
        raise_on_non_convergence,
    )?;
    let cov_params_std = cov_params_for_type(
        &cov_type,
        &hessian_std,
        scores.as_ref().map(|s| s as &dyn ScoreRows),
        n,
        n_params,
    )?;
    let cov_params = scale.destandardize_cov_params(&cov_params_std);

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

    // 対数尤度は元のスケールで評価し直す（OrderedLogitと同じ）。帰無モデル（閾値だけ）は閉形式。
    let llf = ordered_log_likelihood::<NormalLink>(input.x(), &category, &params);
    let llnull = log_likelihood_null_from_counts(&counts);
    // LRの自由度は傾きの数（帰無モデルにも閾値`K-1`個が残る）。AIC・BIC・`df_resid`は総パラメータ数。
    let GoodnessOfFit {
        lr_statistic,
        lr_p_value,
        pseudo_r_squared,
        aic,
        bic,
        df_model,
        df_resid,
    } = goodness_of_fit_with_df_model(llf, llnull, n, n_params, k)?;

    Ok(OrderedProbitEstimator {
        fitted: OrderedProbitFitted::new_unchecked(input, categories, params, cov_params),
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

/// 閾値だけのモデルの最尤推定値を初期値にする: 傾き`k`個は0、閾値は累積比率`p = Σ_{m≤j} nₘ/n`の
/// `Φ⁻¹(p)`。`p > ½`では`-Φ⁻¹(1-p)`（`1-p`を件数から直接作り、`1`に近い`p`の丸めで桁を失わない）。
/// 分岐の両側で符号が分かれる（`p ≤ ½`で`≤ 0`、`p > ½`で`> 0`）ので、狭義単調増加は保たれる。
fn initial_params(k: usize, counts: &[usize], n: usize) -> Vec<f64> {
    let normal = StandardNormal;
    let mut params = vec![0.0; k];
    let mut cumulative = 0;
    for &count in &counts[..counts.len() - 1] {
        cumulative += count;
        let below = cumulative as f64 / n as f64;
        let above = (n - cumulative) as f64 / n as f64;
        params.push(if below <= 0.5 {
            normal.inverse_cdf(below)
        } else {
            -normal.inverse_cdf(above)
        });
    }
    params
}

#[cfg(test)]
mod tests;
