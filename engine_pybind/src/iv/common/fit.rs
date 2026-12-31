//! Python境界の`fit`: `build_iv_input`の後にエンジンを呼び、`IVResult`を組み立てる。

use crate::linear::ols::ols_estimator_to_result;
use crate::linear::wls::wls_estimator_to_result_from_scaled;
use crate::shared::column_extraction::SelectedData;
use crate::shared::errors::internal_error;
use crate::shared::hac_kernel::kernel_name;
use crate::shared::mat_conversion::{mat_to_rows, mat_to_vec};
use engine::iv::common::{IvEstimate, compute_first_stage_with, validate_iv_fit_inputs};
use engine::iv::gmm::GmmEstimator;
use engine::iv::k_class::KClassEstimator;
use engine::iv::two_sls::TwoSlsEstimator;
use polars::prelude::DataFrame;
use pyo3::prelude::*;
use std::collections::HashMap;

use super::error::iv_error_to_pyerr;
use super::input::{BuiltIvInput, build_iv_input};
use super::options::IVOptions;
use super::result::{FirstStageResult, IVResult};

/// Pythonから渡された `data` / `y` / `x_exog` / `x_endog` / `instruments` / `options` を
/// 検証し、`build_iv_input`で構築した`IvInput`に対して`estimator`に応じた推定
/// （`TwoSlsEstimator::fit`または`GmmEstimator::fit`）を呼び出し、`IVResult`として返す。
///
/// `first_stage`/`weak_instrument_f_statistics`は`estimator`によらず`engine::iv::common::
/// compute_first_stage`（`IVResult`のdocコメント・モジュールdocコメント「`first_stage()`/
/// `weak_instrument_f_statistics`は`estimator`に依存しない共通ロジック」参照）から構築する。
/// `overid_statistic`/`overid_p_value`は`estimator="2sls"`では`TwoSlsEstimator::
/// overid_statistic()`/`overid_p_value()`（`cov_type`に追従する。classicalはSargan、それ以外は
/// ロバストなHansen J）、`estimator="gmm"`では
/// `GmmEstimator::hansen_j_statistic()`/`hansen_j_p_value()`（Hansen J検定）から構築する。
/// `wu_hausman_statistic`/`wu_hausman_p_value`は`TwoSlsEstimator::wu_hausman_statistic()`/
/// `wu_hausman_p_value()`・`GmmEstimator::wu_hausman_statistic()`/`wu_hausman_p_value()`から構築する
/// （`cov_type`に従い、GMMの重みには依らない。同じデータ・`cov_type`なら両推定量で同じ値）。GMMには
/// 上の第一段階の残差を渡して、補助回帰のために第一段階を二重に回さない。
///
/// # Errors
/// - `confidence_level`が`(0, 1)`の範囲外、または`gmm_type`が`"iterated"`・`"cue"`で`gmm_max_iter`・`gmm_tol`が
///   範囲外: `ValidationError`（`validate_iv_fit_inputs`。この順に、他のどの検査より先に行う）
/// - 観測数が構造方程式の係数の数以下、または第一段階の回帰変数の数以下:
///   `ValidationError`（`validate_iv_fit_inputs`、`compute_first_stage`より前）
/// - `cov_type="cluster"`でクラスター数が構造方程式の傾き係数の数以下（または2未満）:
///   `ValidationError`（同上）
/// - 切片があり`y`が全行で同じ値: `ValidationError`（同上）
/// - `build_iv_input`が返すエラー（列抽出・y/x_exog/x_endog/instrumentsの重複・
///   `"const"`列衝突・`estimator`/`cov_type`文字列の検証等）は`ValidationError`
/// - `gmm_type`/`gmm_weight_type`の文字列が不正（使われないオプションでも）、または使われない
///   オプションの指定: `ValidationError`（`build_iv_input`が`parse_iv_option_values`/
///   `check_iv_options`で報告する）
/// - `TwoSlsEstimator::fit`/`GmmEstimator::fit`/`compute_first_stage`が返す
///   `engine::iv::common::IvError`（識別の順序条件・第一段階回帰の失敗・`cov_type`起因の
///   エラー・GMM固有のエラー等）は`iv_error_to_pyerr`で変換
pub(crate) fn fit(
    py: Python<'_>,
    data: SelectedData,
    y: String,
    x_exog: Vec<String>,
    x_endog: Vec<String>,
    instruments: Vec<String>,
    options: &IVOptions,
) -> PyResult<IVResult> {
    // 取り込み済みの`frame`以降はPythonオブジェクトに触れないので、GILを手放して走らせる
    // （他のPythonスレッドを止めず、複数のfitをスレッドで並行できる）。`source`は結果に持たせる。
    let SelectedData { source, frame } = data;
    let mut result = py.detach(|| fit_frame(&frame, y, x_exog, x_endog, instruments, options))?;
    // 診断のメソッドが`IvInput`を作り直すための元のデータとオプション（GILを持って付ける）。
    // 第一段階の各結果にも同じデータへの参照を付ける（`augment()`と事後診断のため）。
    result.retain_source(py, source, options.clone());
    Ok(result)
}

/// [`fit`]の純Rust部分（GILを手放した状態で走る）。`PyErr`は遅延生成でGILを要求しない
/// ので、ここで`?`により返してよい。
fn fit_frame(
    df: &DataFrame,
    y: String,
    x_exog: Vec<String>,
    x_endog: Vec<String>,
    instruments: Vec<String>,
    options: &IVOptions,
) -> PyResult<IVResult> {
    let names = RetainedNames {
        x_exog: x_exog.clone(),
        x_endog: x_endog.clone(),
        instruments: instruments.clone(),
    };
    let mut built = build_iv_input(df, y, x_exog, x_endog, instruments, options)?;
    let cov_type = built.take_cov_type()?;
    let BuiltIvInput {
        input,
        cov_type_name,
        plan,
        ..
    } = built;

    // `confidence_level`の範囲・GMMの反復設定（`gmm_max_iter`・`gmm_tol`）に続けて、
    // 識別の順序条件（過小識別な入力で無駄な第一段階回帰を走らせない。この時点で
    // `build_iv_input`の`validate_role_non_empty("x_endog"/"instruments", ...)`を通過しており
    // `k_endog`/`k_instruments`はともに1以上なので、「両方指定されているが数が足りない」
    // ケースのみを扱う）・観測数`n`（構造方程式の`n <= k`を先に、次に第一段階の`n <= l`）・`cov_type=Cluster`の
    // 構造方程式の`G <= q`・被説明変数が定数、のチェック（`TwoSlsEstimator::fit`/
    // `GmmEstimator::fit`冒頭と同じ実装）を`compute_first_stage`より先に行う。第一段階の
    // 回帰変数・傾き係数の数は識別条件により構造方程式以上のため、先に第一段階を走らせると
    // 構造方程式側のチェックが`FirstStageFailed`（第一段階の`k`・`g`・`q`）に隠れ、
    // エンジン側のチェックがPythonから到達不能になる。
    validate_iv_fit_inputs(
        &input,
        &cov_type,
        options.confidence_level,
        plan.gmm.as_ref().map(|gmm| &gmm.gmm_type),
        plan.k_class.as_ref(),
    )
    .map_err(iv_error_to_pyerr)?;

    // 第一段階回帰・弱操作変数診断は`estimator`によらず共通（モジュールdocコメント参照）。
    // `input`は下でestimatorごとの推定器に移動するため、参照のみで済むこの呼び出しを先に行う。
    //
    // 第一段階の推定量（設計行列を持つ）は、内生変数ごとに結果へ変えてすぐ手放す（内生変数の数だけ
    // 設計行列を同時に持たない）。`IVResult`が持つのは結果だけで、`first_stage()`の戻り値にも、
    // pickleの状態にもそのまま使える。
    let (first_stage_with_df, weak_instrument_f_statistics) = compute_first_stage_with(
        &input,
        &cov_type,
        options.confidence_level,
        |_, estimator| {
            let df_resid = estimator.df_resid();
            // 第一段階も構造方程式と同じ`cov_type`・`cluster`で推定する（列名は
            // `n_clusters`が`Some`のときだけ結果に出る）。重みありなら、`sqrt(w)`倍済みの列で推定した
            // 推定量から、元の尺度の残差・重み付きのR²を持つ`WLSResult`にする。
            let result = match input.sqrt_weights() {
                Some(sqrt_weights) => FirstStageResult::Wls(wls_estimator_to_result_from_scaled(
                    &estimator,
                    sqrt_weights,
                    cov_type_name.clone(),
                    options.cluster.clone(),
                    options.weight.clone(),
                    options.confidence_level,
                )),
                None => FirstStageResult::Ols(ols_estimator_to_result(
                    &estimator,
                    cov_type_name.clone(),
                    options.cluster.clone(),
                    options.confidence_level,
                )),
            };
            (result, df_resid)
        },
    )
    .map_err(iv_error_to_pyerr)?;
    let weak_instrument_f_df = first_stage_with_df
        .first()
        .map(|(_, (_, df_resid))| (input.k_instruments(), *df_resid));
    let first_stage: Vec<(String, FirstStageResult)> = first_stage_with_df
        .into_iter()
        .map(|(name, (result, _))| (name, result))
        .collect();

    let shared = SharedFit {
        cov_type: cov_type_name,
        cluster: options.cluster.clone(),
        estimator: plan.estimator.name().to_string(),
        weak_instrument_f_statistics: weak_instrument_f_statistics.into_iter().collect(),
        weak_instrument_f_df,
        first_stage,
        names,
    };

    if let Some(gmm) = plan.gmm {
        // GMMのWu-Hausmanが使う第一段階の残差は、`first_stage`の`OLSResult`が持つ残差を借りる
        // （`IVResult`が保持するものと別に複製しない。補助回帰が終わると借用は終わる）。
        let first_stage_residuals: Vec<&[f64]> = shared
            .first_stage
            .iter()
            .map(|(_, result)| result.residuals())
            .collect();
        let estimator = GmmEstimator::fit_with_first_stage_residuals(
            input,
            gmm.gmm_type,
            options.raise_on_non_convergence.unwrap_or(true),
            cov_type,
            options.confidence_level,
            &first_stage_residuals,
            options.windmeijer,
        )
        .map_err(iv_error_to_pyerr)?;

        let specific = EstimatorSpecific {
            converged: estimator.converged(),
            n_iter: estimator.n_iter(),
            gmm_weight_type: gmm.weight_type_name,
            gmm_type: Some(gmm.gmm_type_name),
            windmeijer: estimator.windmeijer(),
            wald_dist: "chi2",
            wald_df_num: estimator.wald_df(),
            wald_df_denom: None,
            overid_test: estimator
                .hansen_j_kind()
                .map(|kind| kind.as_str().to_owned()),
            overid_statistic: estimator.hansen_j_statistic(),
            overid_p_value: estimator.hansen_j_p_value(),
            overid_df: estimator.hansen_j_df(),
            wu_hausman_statistic: estimator.wu_hausman_statistic(),
            wu_hausman_p_value: estimator.wu_hausman_p_value(),
            wu_hausman_df_num: estimator.wu_hausman_df().map(|(num, _)| num),
            wu_hausman_df_denom: estimator.wu_hausman_df().map(|(_, denom)| denom),
            kappa: None,
        };
        return build_result(&estimator, shared, specific);
    }

    if let Some(spec) = plan.k_class {
        let estimator = KClassEstimator::fit(input, spec, cov_type, options.confidence_level)
            .map_err(iv_error_to_pyerr)?;
        let specific = EstimatorSpecific {
            // 閉形式・非反復（2SLSと同じ）。
            converged: true,
            n_iter: 1,
            gmm_weight_type: None,
            gmm_type: None,
            windmeijer: false,
            wald_dist: "f",
            wald_df_num: estimator.wald_df().map(|(num, _)| num),
            wald_df_denom: estimator.wald_df().map(|(_, denom)| denom),
            overid_test: estimator.overid_kind().map(|kind| kind.as_str().to_owned()),
            overid_statistic: estimator.overid_statistic(),
            overid_p_value: estimator.overid_p_value(),
            overid_df: estimator.overid_df(),
            wu_hausman_statistic: estimator.wu_hausman_statistic(),
            wu_hausman_p_value: estimator.wu_hausman_p_value(),
            wu_hausman_df_num: estimator.wu_hausman_df().map(|(num, _)| num),
            wu_hausman_df_denom: estimator.wu_hausman_df().map(|(_, denom)| denom),
            kappa: Some(estimator.kappa()),
        };
        return build_result(&estimator, shared, specific);
    }

    let estimator = TwoSlsEstimator::fit(input, cov_type, options.confidence_level)
        .map_err(iv_error_to_pyerr)?;

    let specific = EstimatorSpecific {
        // 2SLSは閉形式・非反復のため常に`converged=true`・`n_iter=1`
        // （`IVResult.converged`のdocコメント参照）。
        converged: true,
        n_iter: 1,
        // `gmm_weight_type`/`gmm_type`はGMM専用の概念のため`estimator="2sls"`では常に`None`
        // （`IVResult.gmm_weight_type`のdocコメント参照）。
        gmm_weight_type: None,
        gmm_type: None,
        windmeijer: false,
        wald_dist: "f",
        wald_df_num: estimator.wald_df().map(|(num, _)| num),
        wald_df_denom: estimator.wald_df().map(|(_, denom)| denom),
        overid_test: estimator.overid_kind().map(|kind| kind.as_str().to_owned()),
        overid_statistic: estimator.overid_statistic(),
        overid_p_value: estimator.overid_p_value(),
        overid_df: estimator.overid_df(),
        wu_hausman_statistic: estimator.wu_hausman_statistic(),
        wu_hausman_p_value: estimator.wu_hausman_p_value(),
        wu_hausman_df_num: estimator.wu_hausman_df().map(|(num, _)| num),
        wu_hausman_df_denom: estimator.wu_hausman_df().map(|(_, denom)| denom),
        kappa: None,
    };
    build_result(&estimator, shared, specific)
}

/// `estimator`によらず同じ手順で決まる`IVResult`のフィールドのうち、推定量の読み出し口
/// （[`IvEstimate`]）から読まないもの。
struct SharedFit {
    cov_type: String,
    /// `IVOptions.cluster`（クラスターを使うときだけ`IVResult.cluster_used`に出す）。
    cluster: Option<String>,
    estimator: String,
    weak_instrument_f_statistics: HashMap<String, f64>,
    weak_instrument_f_df: Option<(usize, usize)>,
    first_stage: Vec<(String, FirstStageResult)>,
    names: RetainedNames,
}

/// 診断のメソッドが`IvInput`を作り直すために結果が保持する列名（`y`は`dep_var_name`）。
struct RetainedNames {
    x_exog: Vec<String>,
    x_endog: Vec<String>,
    instruments: Vec<String>,
}

/// `IVResult`のフィールドのうち、`estimator`によって値の出どころや意味が変わるもの
/// （収束・反復、GMM専用の設定、Wald検定の分布、過剰識別検定、Wu-Hausman検定）。
///
/// `Default`は実装しない。推定量ごとの全ての分岐で全フィールドを明示することで、
/// 新しいフィールドを足したときにどれかの分岐だけ書き忘れるとビルドエラーになる。
struct EstimatorSpecific {
    converged: bool,
    n_iter: i64,
    gmm_weight_type: Option<String>,
    gmm_type: Option<String>,
    windmeijer: bool,
    wald_dist: &'static str,
    wald_df_num: Option<usize>,
    wald_df_denom: Option<usize>,
    overid_test: Option<String>,
    overid_statistic: Option<f64>,
    overid_p_value: Option<f64>,
    overid_df: Option<usize>,
    wu_hausman_statistic: Option<f64>,
    wu_hausman_p_value: Option<f64>,
    wu_hausman_df_num: Option<usize>,
    wu_hausman_df_denom: Option<usize>,
    kappa: Option<f64>,
}

/// `IVResult`を組み立てる。推定量の読み出し口（[`IvEstimate`]）から読める共通のフィールドは
/// ここで一度だけ詰め、2SLSとGMMで食い違わないようにする。
fn build_result<E: IvEstimate>(
    estimator: &E,
    shared: SharedFit,
    specific: EstimatorSpecific,
) -> PyResult<IVResult> {
    // `x_endog`の空は入力の検査が拒否するので、全体検定は必ずある。
    let (wald_statistic, wald_p_value) =
        estimator
            .wald_statistic()
            .zip(estimator.wald_p_value())
            .ok_or_else(|| internal_error("the joint test of an IV fit is missing"))?;
    Ok(IVResult {
        cov_rank_bound: estimator.cov_rank_bound(),
        params: mat_to_vec(estimator.params()),
        std_errors: mat_to_vec(estimator.std_errors()),
        cov_params: mat_to_rows(estimator.cov_params()),
        test_stats: mat_to_vec(estimator.test_stats()),
        stat_dist: estimator.stat_dist().name().to_string(),
        stat_df: estimator.stat_dist().df().map(|df| df as i64),
        p_values: mat_to_vec(estimator.p_values()),
        conf_lower: mat_to_vec(estimator.conf_lower()),
        conf_upper: mat_to_vec(estimator.conf_upper()),
        param_names: estimator.param_names().to_vec(),
        residuals: mat_to_vec(estimator.residuals()),
        dep_var_name: estimator.dep_var_name().to_string(),
        n_obs: estimator.nobs(),
        df_resid: estimator.df_resid(),
        df_model: estimator.df_model(),
        converged: specific.converged,
        n_iter: specific.n_iter,
        cov_type: shared.cov_type,
        hac_bandwidth_used: estimator.hac_bandwidth_used(),
        hac_kernel_used: estimator
            .hac_kernel_used()
            .map(|kernel| kernel_name(kernel).to_string()),
        n_clusters: estimator.n_clusters().map(|g| g as i64),
        // `cluster`は`cov_type`か`gmm_weight_type`がクラスターのときにしか指定できない（検証済み）ので、
        // `n_clusters`が`Some`のときだけ列名を返す。
        cluster_used: estimator.n_clusters().and_then(|_| shared.cluster.clone()),
        estimator: shared.estimator,
        gmm_weight_type: specific.gmm_weight_type,
        gmm_type: specific.gmm_type,
        windmeijer: specific.windmeijer,
        kappa: specific.kappa,
        wald_statistic,
        wald_p_value,
        wald_dist: specific.wald_dist.to_string(),
        wald_df_num: specific.wald_df_num,
        wald_df_denom: specific.wald_df_denom,
        r_squared: estimator.r_squared(),
        adj_r_squared: estimator.adj_r_squared(),
        weak_instrument_f_statistics: shared.weak_instrument_f_statistics,
        overid_test: specific.overid_test,
        overid_statistic: specific.overid_statistic,
        overid_p_value: specific.overid_p_value,
        overid_df: specific.overid_df,
        wu_hausman_statistic: specific.wu_hausman_statistic,
        wu_hausman_p_value: specific.wu_hausman_p_value,
        wu_hausman_df_num: specific.wu_hausman_df_num,
        wu_hausman_df_denom: specific.wu_hausman_df_denom,
        weak_instrument_f_df_num: shared.weak_instrument_f_df.map(|(num, _)| num),
        weak_instrument_f_df_denom: shared.weak_instrument_f_df.map(|(_, denom)| denom),
        first_stage: shared.first_stage,
        source_data: None,
        options: None,
        x_exog: shared.names.x_exog,
        x_endog: shared.names.x_endog,
        instruments: shared.names.instruments,
    })
}
