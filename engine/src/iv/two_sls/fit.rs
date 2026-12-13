//! `TwoSlsEstimator::fit`の本体（第一段階・第二段階・共分散・検定をつなぐオーケストレーション）。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く（`basic`・`reference`・`cov_type`・`validation`・`proptests`等）。

use super::TwoSlsEstimator;
use super::cov::{CovStage, covariance_stage};
use super::overid::overid_test;
use crate::iv::common::{
    IvError, IvInput, compute_first_stage_with, hcat, mat_column_to_vec, validate_iv_fit_inputs,
    wu_hausman_test,
};
use crate::linear::common::LeastSquaresError;
use crate::linear::ols::CovType;
use crate::shared::error::CommonError;
use crate::shared::goodness_of_fit::{
    is_perfect_fit, scaled_total_sum_of_squares, total_sum_of_squares,
};
use crate::shared::inference::{InferenceTable, inference_table};
use crate::shared::instrumental_variables::{TwoSlsPointEstimate, two_sls_point_estimate};
use crate::shared::large_df::StudentT;
use crate::shared::orthonormal::OrthonormalDesign;
use crate::shared::validation::validate_has_regressors;
use crate::shared::wald::{name_unit_leverage_cause, wald_f_test};
use faer::Mat;

/// 第二段階の設計行列が回帰変数を持つかを検査する。`OlsEstimator::fit`が回帰の前に行う検査（回帰変数の有無）と
/// 同じ条件で、失敗は`SecondStageFailed`にする。`confidence_level`の範囲は`validate_iv_fit_inputs`が
/// 先頭で検査済み。観測数は`validate_iv_fit_inputs`が`n > k`を検証済み。
fn validate_second_stage(n: usize, k: usize) -> Result<(), IvError> {
    validate_has_regressors(n, k).map_err(|source| IvError::SecondStageFailed {
        source: source.into(),
    })
}

/// [`TwoSlsEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_two_sls(
    input: IvInput,
    cov_type: CovType,
    confidence_level: f64,
) -> Result<TwoSlsEstimator, IvError> {
    // faer のグローバル並列度を Par::Seq に固定する（`crate::shared::parallelism`）。
    crate::shared::parallelism::ensure_serial();

    // 識別の順序条件、観測数`n`が構造方程式の係数の数`k`・第一段階の回帰変数の数`l`以下の入力、
    // `cov_type=Cluster`でクラスター数`g`が構造方程式の傾き係数の数`q`以下の入力、
    // 被説明変数が定数の入力を、第一段階の`OlsEstimator::fit`
    // （`FirstStageFailed`にラップされ、`k`・`q`も構造方程式のものと食い違う）より先に弾く（`compute_first_stage`より前）。
    validate_iv_fit_inputs(&input, &cov_type, confidence_level, None)?;

    // 第一段階回帰・弱操作変数診断（部分F統計量、docs/spec/iv-spec.md 3.4節）は
    // 2SLS/GMM間で共有するロジック（`common::compute_first_stage`、`docs/spec/iv-spec.md`
    // 3.7節参照——GMM自体は第一段階回帰を必要としないが、
    // `engine_pybind`が`estimator="gmm"`でも同じ診断情報を独立に提供するために使う）。
    //
    // 第一段階の`OlsEstimator`（設計行列を持つ）は、内生変数ごとに当てはめ値と残差の列だけを取り出して
    // 手放す。第二段階の`X̂`には当てはめ値、Wu-Hausmanの拡張回帰には残差だけが要り、推定量を
    // 最後まで保持するとピークメモリが内生変数の数だけ増える。
    let (first_stage, weak_instrument_f_statistics) =
        compute_first_stage_with(&input, &cov_type, confidence_level, |_, estimator| {
            (
                estimator.fitted_values(),
                mat_column_to_vec(estimator.residuals(), 0),
            )
        })?;
    let (fitted_columns, first_stage_residuals): (Vec<Mat<f64>>, Vec<Vec<f64>>) =
        first_stage.into_iter().map(|(_, columns)| columns).unzip();

    // 第二段階: y ~ x_exog + x̂_endog。係数と構造残差は行列版の点推定
    // （`shared::instrumental_variables::two_sls_point_estimate`）で求める。
    // `X = [x_exog, x_endog]`（実際の内生変数、推定値ではない）と`X̂ = [x_exog, x̂_endog]`は
    // 同じ列の並び。`x_exog`は定数項込み（`IvInput::x_exog`）。
    let n = input.nobs();
    let y = input.y().col_as_slice(0);
    // `fitted_values()`は呼ぶたびに`n×1`を計算するので、列ごとに1回だけ呼ぶ（上のクロージャ）。
    let k_exog = input.x_exog().ncols();
    let x_hat = Mat::from_fn(n, k_exog + input.k_endog(), |i, j| {
        if j < k_exog {
            *input.x_exog().get(i, j)
        } else {
            *fitted_columns[j - k_exog].get(i, 0)
        }
    });
    drop(fitted_columns);
    let k = x_hat.ncols();
    let mut param_names: Vec<String> = input.x_exog_names().to_vec();
    param_names.extend(input.x_endog_names().iter().cloned());

    validate_second_stage(n, k)?;
    // `X̂ = QR`（ピボットなしQR）1本から、係数（`β̂ = R⁻¹Q'y`）・構造残差・共分散・全体Fを求める。
    // ランク落ちと悪条件は`new_checked`が判定する（`shared::orthonormal`）。
    let design =
        OrthonormalDesign::new_checked(&x_hat).map_err(|err| IvError::SecondStageFailed {
            source: LeastSquaresError::from_rank_deficient(err, &x_hat, &param_names),
        })?;
    // `Q`ができたので、`X̂`は共分散の計算の間も持たない（`X`も点推定の後は使わない）。
    drop(x_hat);
    let x_structural = hcat(input.x_exog(), input.x_endog());
    let TwoSlsPointEstimate {
        params: beta,
        residuals,
        ssr,
        coordinates,
    } = two_sls_point_estimate(&design, &x_structural, input.y());
    drop(x_structural);

    let df_resid = n - k;

    // 構造残差が丸め誤差の範囲で0なら、標準誤差とそれを使う検定統計量は定義できない。
    // 第二段階回帰の残差ではなく構造残差で判定する（第二段階は`X̂`への回帰で別の量）。
    // 重みありの`y`は`sqrt(w)`倍済みなので、`SST`は元の`y`の重み付き平均で中心化した
    // `Σw(y-ȳ_w)²`（スケール後の値から`Σ(ỹ-ȳ_w√w)²`で求める）。`ssr`はスケール後の`Σwe²`で、同じ尺度。
    let sst = match input.sqrt_weights() {
        Some(sqrt_weights) => scaled_total_sum_of_squares(y, sqrt_weights, input.has_intercept()),
        None => total_sum_of_squares(y, None, input.has_intercept()),
    };
    if is_perfect_fit(ssr, sst, k) {
        return Err(CommonError::PerfectFit.into());
    }

    // 標準誤差の種別ごとの係数共分散行列と、t検定・信頼区間・F検定の自由度。
    // `X̂ = QR`の直交座標（`b̃ = Q'y`、構造残差のミート`M̃`）で求める。`V = B M B`
    // （`B = (X̂'X̂)⁻¹`）を作ってから反転すると、傾きの相関が極端に高いときに`B`の明示的な逆行列で
    // 桁落ちする。`M̃`は`x = Q`・`xtx_inv = 単位行列`で`covariance_stage`を呼んで得て、
    // `V = R⁻¹ M̃ R⁻ᵀ`と統計量`b̃_S' M̃_SS⁻¹ b̃_S`の両方に使う（`shared::orthonormal`）。
    // `β = (X̂'X̂)⁻¹X̂'y`なので`Rβ = Q'y`（点推定が返す`coordinates`）。`Q`は共分散の計算後に捨てる。
    let CovStage {
        cov_params: meat,
        df_inference,
        hac_lags_used,
        n_clusters,
    } = covariance_stage(
        &cov_type,
        design.q(),
        &residuals,
        &design.identity(),
        ssr,
        df_resid,
    )?;
    let cov_params = design.coefficient_covariance(&meat);

    // 全体Wald/F検定。傾きの共分散が特異で失敗したときだけ、原因がレバレッジ1の行かを`Q`から調べるので、
    // `Q`を手放す前に試す（成功する推定はレバレッジを求めない）。
    let k_constant = usize::from(input.has_intercept());
    let df_model = k - k_constant;
    let (wald_statistic, wald_p_value) = if df_model == 0 {
        // 説明変数が定数項のみ（傾き係数が無い）モデル。検定対象が存在しないため`None`
        // （バインディングは`x_endog`の空を拒否するので、Pythonからは届かない）。
        (None, None)
    } else {
        let (statistic, p_value) =
            wald_f_test(&coordinates, &meat, k_constant, df_model, df_inference)
                .map_err(|err| name_unit_leverage_cause(err, || Some(design.row_leverages())))?;
        (Some(statistic), Some(p_value))
    };
    drop(design);
    let t_dist =
        StudentT::new(df_inference as f64).map_err(|e| CommonError::internal(e.to_string()))?;
    let InferenceTable {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_table(&beta, &cov_params, &t_dist, confidence_level);

    let r_squared = 1.0 - ssr / sst;
    let adj_r_squared = 1.0 - ((n - k_constant) as f64 / df_resid as f64) * (1.0 - r_squared);

    let residual_columns: Vec<&[f64]> = first_stage_residuals.iter().map(Vec::as_slice).collect();
    let wu_hausman = wu_hausman_test(&input, &residual_columns, &cov_type, confidence_level)?;
    let overid = overid_test(&input, &cov_type, hac_lags_used, &residuals, ssr)?;
    // 公開する残差は元の尺度（`ε = ε̃/√w`。WLSの`residuals`と同じ。重みなしは`residuals`と同じ値）。
    // 共分散・Wald・過剰識別は上でスケール後の残差を使い終えている。
    let original_scale_residuals = match input.sqrt_weights() {
        Some(_) => {
            let original = input.to_original_scale(residuals.col_as_slice(0));
            Mat::from_fn(n, 1, |i, _| original[i])
        }
        None => residuals,
    };

    Ok(TwoSlsEstimator {
        weak_instrument_f_statistics,
        params: beta,
        param_names,
        dep_var_name: input.dep_var_name().to_string(),
        cov_type,
        residuals: original_scale_residuals,
        std_errors,
        cov_params,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        df_resid,
        df_inference,
        hac_lags_used,
        n_clusters,
        df_model,
        r_squared,
        adj_r_squared,
        wald_statistic,
        wald_p_value,
        wu_hausman_statistic: wu_hausman.as_ref().map(|t| t.statistic),
        wu_hausman_p_value: wu_hausman.as_ref().map(|t| t.p_value),
        wu_hausman_df: wu_hausman.as_ref().map(|t| t.df),
        overid_kind: overid.as_ref().map(|t| t.kind),
        overid_statistic: overid.as_ref().map(|t| t.statistic),
        overid_p_value: overid.as_ref().map(|t| t.p_value),
        overid_df: overid.as_ref().map(|t| t.df),
    })
}

#[cfg(test)]
mod tests;
