//! `ReEstimator::fit`の本体。分散成分の推定 → θ計算・準偏差変換 → `OlsEstimator::fit_auxiliary`への
//! 委譲 → `cov_type`別の共分散・F統計量・パネル固有R²・ハウスマン検定の組み立て。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く（`basic`・`reference`・`cov_type`・`validation`・`proptests`等）。

use crate::shared::large_df::StudentT;

use super::ReEstimator;
use super::hausman::re_hausman_test;
use super::input::{ReCovType, ReEffects, ReInput};
use super::r_squared::re_r_squared;
use super::symmetric_root::symmetric_root_two_way;
use super::transform::{
    compute_theta, compute_two_way_theta, quasi_demean_transform, quasi_demean_transform_two_way,
};
use super::variance::VarianceComponents;
use super::variance_method::{VarianceMethod, variance_components};
use crate::linear::common::LeastSquaresError;
use crate::linear::ols::{CovType, OlsEstimator, OlsInput};
use crate::panel::common::{
    CovRequirements, PanelCov, PanelCovInput, PanelDimension, PanelError, PanelStructure,
    check_cov_requirements, panel_cov_params, quasi_demean_column, quasi_demean_two_way,
    validate_confidence_level,
};
use crate::panel::fe::{FeAbsorption, FeEffects};
use crate::shared::error::{CommonError, ErrorInfo};
use crate::shared::error_catalog::{ErrorCode, Stage};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::{InferenceTable, inference_table};
use crate::shared::orthonormal::OrthonormalDesign;
use crate::shared::wald::{name_unit_leverage_cause, wald_f_test};

/// 水準が1つだけの効果（個体、2-wayは時点も）を拒否する（その効果の分散は識別できない）。
///
/// between回帰を持たないWallace-Hussain・Amemiyaは、検査しないとバランスの形は分散0を、不均衡の
/// 2-wayの連立は丸め誤差だけの行を解いた値を返す。
///
/// # Errors
/// 該当すれば`PanelError::EffectGroupsTooFew`（個体を先に調べる）。
fn ensure_effect_variances_identified(
    input: &ReInput,
    effects: ReEffects,
) -> Result<(), PanelError> {
    let time = match effects {
        ReEffects::OneWay => None,
        ReEffects::TwoWay => input.time_codes(),
    };
    let dimensions = [
        (Some(input.entity_codes()), PanelDimension::ENTITY),
        (time, PanelDimension::TIME),
    ];
    for (groups, dimension) in dimensions {
        if groups.is_some_and(|groups| groups.n_groups() == 1) {
            return Err(PanelError::EffectGroupsTooFew {
                column: input.effect_names().get(dimension).to_string(),
            });
        }
    }
    Ok(())
}

/// [`ReEstimator::fit_with_variance_method`]の本体。契約（エラー条件を含む）は`fit_with_variance_method`と
/// `fit`のdocコメント参照。
pub(super) fn fit_re(
    input: ReInput,
    effects: ReEffects,
    cov_type: ReCovType,
    variance_method: VarianceMethod,
    confidence_level: f64,
    absorption: &FeAbsorption,
) -> Result<ReEstimator, PanelError> {
    // faerのグローバル並列度をPar::Seqに固定する（`crate::shared::parallelism`。
    // 委譲先の`FeEstimator::fit`/`OlsEstimator::fit_auxiliary`自身も呼ぶが、`cargo test -p engine`
    // で`ReEstimator::fit`を直接叩く経路との統一のためここでも呼ぶ、
    // `.claude/rules/rust-style.md`「パフォーマンス」参照）。
    crate::shared::parallelism::ensure_serial();

    // 設定値の検査は、分散成分の推定（内部のFEが行うsingleton・自由度などのデータを見る検査）より先に行う。
    validate_confidence_level(confidence_level)?;
    absorption.validate()?;
    // `ReInput`は`FeInput`と同じ型なので、3次元以上の入力は型では防げない。黙って捨てずに弾く。
    if input.n_effects() > 2 {
        return Err(CommonError::internal("random effects use at most two dimensions").into());
    }
    // 分散成分の推定より前に調べる。内部のFEのsingleton検出が先だと、2-wayで水準が1つのパネルは
    // 相手の次元の全ての群がsingletonになり、案内どおりに行を除くとデータが無くなる。
    ensure_effect_variances_identified(&input, effects)?;

    // `cov_type`の要件の検査。分散成分の推定の内部の回帰が持つ検査（singleton・定数の`y`・自由度）より後、
    // 特異行列・完全適合より先に報告する。
    let check_requirements = || {
        let n_slopes = input.x().len();
        check_cov_requirements(
            &cov_type,
            CovRequirements {
                n: input.nobs(),
                df_model: n_slopes + 1,
                n_slopes,
                tests_slopes: true,
                entity_name: input.effect_names().get(PanelDimension::ENTITY),
                structure: PanelStructure::RandomEffects,
                overall_test: Stage::OverallFTest,
            },
        )
    };
    let VarianceComponents {
        sigma2_eps,
        sigma2_u,
        sigma2_lambda,
        fe: fe_for_sigma2_eps,
        means: entity_means,
        time_varying,
        two_way_balanced,
    } = variance_components(
        &input,
        effects,
        variance_method,
        absorption,
        confidence_level,
    )
    .map_err(|err| {
        // 内部の回帰が特異行列・完全適合で止まったときだけ、先に要件を調べる。
        if matches!(
            err.report().code(),
            ErrorCode::DesignMatrixSingular | ErrorCode::MatrixNearSingular | ErrorCode::PerfectFit
        ) && let Err(requirement) = check_requirements()
        {
            return requirement;
        }
        err
    })?;
    check_requirements()?;
    debug_assert_eq!(fe_for_sigma2_eps.input().x().len(), time_varying.len());
    // 内部FEはRE本体と同じ個体効果構造（within R²・ハウスマン検定がその within 変換を再利用する前提）。
    debug_assert_eq!(
        fe_for_sigma2_eps.effects(),
        match effects {
            ReEffects::OneWay => FeEffects::OneWay,
            ReEffects::TwoWay => FeEffects::TwoWay,
        }
    );

    // 切片復元用の定数列（すべて1.0）を、y/xと同じθで変換する
    // （`re.rs`のモジュールdoc「`ReEstimator::fit`のパイプライン」参照。`OlsInput::from_columns`の
    // `include_intercept=true`は使えない——それだと変換されない生の`1.0`列に
    // なってしまう）。2-wayでは定数列が`1 - θ₁ - θ₂ + θ₃`倍になる。
    let const_column = vec![1.0; input.nobs()];
    let (y, x, const_transformed, theta_by_entity, theta_by_time) = match effects {
        ReEffects::OneWay => {
            let (theta, y, x) = quasi_demean_transform(&input, sigma2_eps, sigma2_u);
            let c = quasi_demean_column(&const_column, input.entity_codes(), &theta);
            (y, x, c, theta, None)
        }
        ReEffects::TwoWay => {
            let time = input.time_codes().ok_or(PanelError::TwoWayRequiresTime)?;
            // バランスは3つの重みの閉形式、不均衡は対称平方根の数値積分。
            let (y, x, c) = if two_way_balanced {
                let theta = compute_two_way_theta(
                    sigma2_eps,
                    sigma2_u,
                    sigma2_lambda,
                    input.n_entities(),
                    time.n_groups(),
                );
                let (y, x) = quasi_demean_transform_two_way(&input, theta)?;
                let c = quasi_demean_two_way(&const_column, input.entity_codes(), time, theta);
                (y, x, c)
            } else {
                unbalanced_two_way_transform(
                    &input,
                    &const_column,
                    time,
                    (sigma2_eps, sigma2_u, sigma2_lambda),
                )?
            };
            // 公開する重みは方向ごとの`θ`。バランスでは閉形式の`θ₁`・`θ₂`と同じ値で、不均衡では
            // 水準ごとの縮小の程度を表すだけで、変換はこの重みからは作れない。
            let by_entity = compute_theta(input.entity_codes(), sigma2_eps, sigma2_u);
            let by_time = compute_theta(time, sigma2_eps, sigma2_lambda);
            (y, x, c, by_entity, Some(by_time))
        }
    };

    let mut x_all = Vec::with_capacity(x.len() + 1);
    x_all.push(const_transformed);
    x_all.extend(x);

    let mut param_names = Vec::with_capacity(input.x_names().len() + 1);
    param_names.push("const".to_string());
    param_names.extend(input.x_names().iter().cloned());

    // `OlsInput::from_columns`が返しうる`LeastSquaresError::Common(DimensionMismatch)`は
    // ここでは理論上到達不能: `y`/`x_all`はどちらも`quasi_demean_column`が
    // `input.y()`/`input.x()`（`ReInput::from_group_codes`が既に同じ長さであることを
    // 検証済み）と`const_column`（`input.nobs()`で長さを揃えている）から1対1で
    // 生成した同じ長さの列であり、この関数内で長さがずれる操作をしていない
    // （`FeEstimator::fit`の同種のコメントと同じ判断）。
    let ols_input = OlsInput::from_columns(
        &y,
        &x_all,
        param_names.clone(),
        false,
        input.dep_var_name().to_string(),
    )
    .map_err(|source| PanelError::QuasiDemeanedRegressionFailed { source })?;
    // 準偏差変換後の列は`OlsInput`が行列として持つので、`Vec`の列は解放する（以降の最終回帰・共分散・
    // ハウスマン検定は`estimator.input()`の列を借りる。同じ列を二重に持たない）。
    drop(y);
    drop(x_all);
    let estimator = OlsEstimator::fit_auxiliary(ols_input, CovType::Classical, confidence_level)
        .map_err(|source| PanelError::QuasiDemeanedRegressionFailed { source })?;

    let n = estimator.input().nobs();
    let df_model = estimator.input().k();
    let df_resid = n - df_model;

    // `cov_type`別の共分散行列の計算に使う共通の材料。`estimator`の共分散は`Classical`固定なので、
    // 変換済みの設計行列（`estimator.input().x()`）と残差から`cov_type`の共分散を計算し直す。
    let x_mat = estimator.input().x();
    let residuals: Vec<f64> = (0..n).map(|i| *estimator.residuals().get(i, 0)).collect();

    // `cov_type`別の共分散行列と、t検定・信頼区間の自由度`df_inference`（`Cluster`は`G-1`、
    // `Dk`は`t_periods-1`、それ以外は`df_resid`）。REの変換済み設計行列には省略された固定効果
    // ダミーが無いため、FEのような補正（フルレバレッジ・fixest流のK）は不要
    // （`PanelStructure::RandomEffects`、`re.rs`のモジュールdoc「自由度・標準誤差・F統計量」参照）。
    // 検定対象の傾きの数`q`は`df_model - 1`（`ols::fit`の`k - k_constant`と同じ規約）。
    //
    // 係数の共分散と全体F検定は、変換済み設計行列`X* = QR`の直交座標（`b̃ = Q'y*`、ミート`M̃`）で
    // 求める。`V = B M B`（`B = (X*'X*)⁻¹`）を作ってから反転すると、傾きの相関が極端に高いときに
    // `B`の明示的な逆行列で桁落ちする。`M̃`は`x = Q`・`xtx_inv = 単位行列`で`panel_cov_params`を
    // 呼んで得て、`V = R⁻¹ M̃ R⁻ᵀ`と統計量の両方に使う（`shared::orthonormal`）。`Q`はこの窓の中だけで使う。
    let design =
        OrthonormalDesign::new(x_mat).map_err(|err| PanelError::QuasiDemeanedRegressionFailed {
            source: LeastSquaresError::from_rank_deficient(
                err,
                x_mat,
                estimator.input().param_names(),
            ),
        })?;
    let coordinates = design.coordinates(estimator.input().y());
    let PanelCov {
        cov_params: meat,
        df_inference,
        dk_bandwidth_used,
        n_clusters,
    } = panel_cov_params(
        &cov_type,
        &PanelCovInput {
            x: design.q(),
            residuals: &residuals,
            xtx_inv: &design.identity(),
            df_resid,
            df_model,
            n_slopes: df_model - 1,
            tests_slopes: true,
            entity_name: input.effect_names().get(PanelDimension::ENTITY),
            structure: PanelStructure::RandomEffects,
        },
    )?;
    let cov_params = design.coefficient_covariance(&meat);

    // F統計量（`panel-common.md`2.1節）: 傾き係数`df_model - 1`個（定数項を除く）が同時にゼロという
    // 帰無仮説のWald F検定（`β'V⁻¹β/q`、`plm::pwaldtest(test="F", vcov=...)`と同じ二次形式）。
    // FEの`FeEstimator::fit`と同じく、`cov_type`別に計算し直した`cov_params`
    // （上で計算済み）・`df_inference`（`Cluster`のとき`G-1`、`Dk`のとき`t_periods-1`、
    // それ以外は`df_resid`）を`wald_f_test`に渡す（サンドイッチ計算を複製しない）。
    // `estimator().f_statistic()`/`wald_test_last_columns`は`CovType::Classical`の
    // 内部OLSの共分散・`df_resid`ベースのため、RE自身の`cov_type`を反映できず使わない。
    // 先頭列が変換済み定数項なので`k_constant=1`、検定対象は傾き`df_model - 1`個。
    // Wald二次形式（`V`が正定値）のため負値にならない
    // （`linearmodels`のSST/SSR方式は極端な不均衡パネルで負値になる、`re.rs`のモジュールdoc
    // 「自由度・標準誤差・F統計量」参照）。
    let f_test = if df_model == 1 {
        // 傾き係数が無い（定数項のみ）モデル。検定対象が存在しないため`OlsEstimator::fit`
        // 自身の`df_model==0`分岐と同様定義なし（`None`）。
        None
    } else {
        // 傾きの共分散が特異で失敗したときだけ、原因がレバレッジ1の行かを調べる（HC2/HC3と同じ素の
        // レバレッジ）ので、`Q`を手放す前に試す。成功する推定はレバレッジを求めない。
        Some(
            wald_f_test(&coordinates, &meat, 1, df_model - 1, df_inference).map_err(|source| {
                PanelError::FTestFailed {
                    source: name_unit_leverage_cause(source, || Some(design.row_leverages()))
                        .into(),
                }
            })?,
        )
    };

    drop(design);

    // `StudentT::new`は自由度が正でない場合に失敗するが、`df_inference`は
    // `df_resid >= 1`（`OlsEstimator::fit_auxiliary`成功時点で保証済み）・
    // `n_groups - 1 >= 1`（`validate_cluster_count_covers_slopes`が保証）・
    // `t_periods - 1 >= 1`（`resolve_dk_bandwidth`が`PanelError::
    // InsufficientDkPeriods`で`t_periods<2`を拒否済み、`fe/fit.rs`と同じ保証）の
    // いずれかであり理論上到達不能（`FeEstimator::fit`と同じ「保証済みの不変
    // 条件に対する防御的`Result`化」、`.claude/rules/rust-style.md`「テスト」参照）。
    let t_dist =
        StudentT::new(df_inference as f64).map_err(|e| CommonError::internal(e.to_string()))?;
    let InferenceTable {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_table(estimator.params(), &cov_params, &t_dist, confidence_level);

    // パネル固有R²（`panel-common.md`2.3節）。`input`はこの後`Self`に格納するため、
    // ムーブ前にここで計算する。
    //
    // 2-wayでも、`fe_for_sigma2_eps`はRE本体と同じ個体効果構造（2-way）の内部FE推定量で、
    // within R²のwithin変換済みデータ・ハウスマン検定の`X̃`はその`within_input()`から取る
    // （`entity_means`は個体平均で、between/overall R²は1-wayと同じ定義、`re-spec.md`3.6節）。
    let (r_squared_within, r_squared_between, r_squared_overall) = re_r_squared(
        &input,
        &fe_for_sigma2_eps,
        &time_varying,
        &entity_means,
        estimator.params(),
        df_model,
    );

    // ハウスマン検定（`re-spec.md`3.7節、`re.rs`のモジュールdoc「ハウスマン検定」参照）。
    // 比較用の内部FEは、分散成分の推定（`variance_components`）が返すFE推定量（RE本体と同じ
    // 個体効果構造、1-wayはentity、2-wayはentity+time）を再利用する。
    let transformed = estimator.input();
    let hausman_x: Vec<&[f64]> = (1..transformed.k())
        .map(|j| transformed.x().col_as_slice(j))
        .collect();
    let hausman_result = re_hausman_test(
        &fe_for_sigma2_eps,
        &time_varying,
        transformed.y().col_as_slice(0),
        &hausman_x,
        &param_names[1..],
        input.dep_var_name(),
        &cov_type,
        confidence_level,
    )?;
    let (hausman_statistic, hausman_df, hausman_p_value) = match hausman_result {
        Some((stat, df, p_value)) => (Some(stat), Some(df), Some(p_value)),
        None => (None, None, None),
    };
    let n_periods = match effects {
        ReEffects::OneWay => None,
        ReEffects::TwoWay => input.time_codes().map(GroupCodes::n_groups),
    };
    // 級内相関は定義が1つに定まる場合（説明変数の無い1-way）だけ。分母は正: 個体内で`y`が
    // 一定の入力（`σ_ε² = 0`）は内部FEの分散ゼロの検査が先に拒否する。
    let icc = (input.x().is_empty() && effects == ReEffects::OneWay)
        .then(|| sigma2_u / (sigma2_u + sigma2_eps));

    Ok(ReEstimator {
        input,
        estimator,
        cov_type,
        std_errors,
        cov_params,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        df_inference,
        effects,
        variance_method,
        sigma2_eps,
        sigma2_u,
        sigma2_lambda: match effects {
            ReEffects::OneWay => None,
            ReEffects::TwoWay => Some(sigma2_lambda),
        },
        icc,
        theta_by_entity,
        theta_by_time,
        n_periods,
        dk_bandwidth_used,
        n_clusters,
        df_resid,
        df_model,
        f_test,
        r_squared_within,
        r_squared_between,
        r_squared_overall,
        hausman_statistic,
        hausman_p_value,
        hausman_df,
    })
}

/// 変換後の`y`・各`x`列・定数列。
type Transformed = (Vec<f64>, Vec<Vec<f64>>, Vec<f64>);

/// 不均衡パネルの2-wayのGLS変換（`symmetric_root_two_way`）を`y`・`x`・定数列に適用する。
fn unbalanced_two_way_transform(
    input: &ReInput,
    const_column: &[f64],
    time: &GroupCodes,
    (sigma2_eps, sigma2_u, sigma2_lambda): (f64, f64, f64),
) -> Result<Transformed, PanelError> {
    let columns: Vec<&[f64]> = std::iter::once(input.y())
        .chain(input.x().iter().map(Vec::as_slice))
        .chain(std::iter::once(const_column))
        .collect();
    let mut transformed = symmetric_root_two_way(
        &columns,
        input.entity_codes(),
        time,
        sigma2_eps,
        sigma2_u,
        sigma2_lambda,
    )
    .map_err(|_| PanelError::TwoWayTransformSingular {
        variance_ratio: sigma2_u.max(sigma2_lambda) / sigma2_eps,
    })?;
    // 列の順は`y`・`x`・定数列で、入力と同じ本数が返る契約。足りなければ実装の誤り。
    let missing =
        || CommonError::internal("the symmetric root returned fewer columns than it was given");
    let c = transformed.pop().ok_or_else(missing)?;
    if transformed.is_empty() {
        return Err(missing().into());
    }
    let x = transformed.split_off(1);
    let y = transformed.pop().ok_or_else(missing)?;
    Ok((y, x, c))
}

#[cfg(test)]
mod tests;
