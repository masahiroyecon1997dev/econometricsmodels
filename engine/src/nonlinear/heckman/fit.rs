//! `HeckmanEstimator::fit`の本体。入力検証 → 選択式のProbit → 逆ミルズ比 → アウトカム式の最小二乗 →
//! `σ`・`ρ` → 共分散（`cov_type`で分岐）→ 推論統計量。
//!
//! テストは`fit/tests.rs`と`fit/tests/`にテーマ別で置く。

use faer::Mat;
use statrs::distribution::Normal;

use super::cov::{
    Sandwich, SandwichInput, TwoStepCovariance, classical_covariance, sandwich_covariance,
};
use super::fitted::HeckmanFitted;
use super::input::HeckmanInput;
use super::options::{HeckmanCovType, HeckmanFitOptions};
use super::{HeckmanEstimator, INVERSE_MILLS_RATIO_NAME};
use crate::nonlinear::common::{
    CovType, MleError, MleFitOptions, clamped_pdf_cdf, inverse_mills_ratio_and_gap,
    linear_predictor, validate_mle_options, validate_outcome_not_constant,
    validate_sufficient_observations,
};
use crate::nonlinear::probit::{ProbitEstimator, ProbitInput};
use crate::shared::error::{ClusterSetting, CommonError, MatrixKind};
use crate::shared::error_catalog::Stage;
use crate::shared::goodness_of_fit::{is_perfect_fit, total_sum_of_squares};
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::inference_table;
use crate::shared::linear_algebra::{RankDeficient, collinear_columns, column_names};
use crate::shared::normal::StandardNormal;
use crate::shared::orthonormal::OrthonormalDesign;
use crate::shared::validation::{validate_cluster_count_covers_slopes, validate_cluster_groups};
use crate::shared::wald::wald_chi2_test;

/// [`HeckmanEstimator::fit`]の本体。契約（エラー条件を含む）は`fit`のdocコメント参照。
pub(super) fn fit_heckman(
    input: HeckmanInput,
    options: HeckmanFitOptions,
) -> Result<HeckmanEstimator, MleError> {
    let HeckmanFitOptions {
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
    // 2段目の列数（`X`と`λ`）
    let k_w = k_x + 1;
    if n_selected <= k_w {
        return Err(MleError::from(CommonError::InsufficientObservations {
            n: n_selected,
            k: k_w,
        })
        .in_stage(Stage::OutcomeEquation));
    }
    let k_z = x_select_names.len() + k_constant;
    let df_model = k_x - k_constant;
    validate_robust_cov_type(&cov_type, n_obs, k_w + k_z, df_model)?;

    let outcome_values = values_on_rows(&y, &rows)?;
    let x_selected = x_columns
        .iter()
        .map(|column| values_on_rows(column, &rows))
        .collect::<Result<Vec<_>, _>>()?;
    let outcome = Mat::from_fn(n_selected, 1, |i, _| outcome_values[i]);
    validate_outcome_not_constant(&outcome, &dep_var_name, include_intercept)
        .map_err(|err| err.in_stage(Stage::OutcomeEquation))?;

    // 1段目: 選択式のProbit（全行）。
    let selection_input = ProbitInput::from_columns(
        &selected,
        &x_select_columns,
        x_select_names,
        include_intercept,
        selected_name,
    )?;
    drop((selected, x_select_columns, y));
    let probit = ProbitEstimator::fit(
        selection_input,
        MleFitOptions {
            solver,
            max_iter,
            tol,
            raise_on_non_convergence,
            cov_type: CovType::Classical,
            confidence_level,
        },
    )
    .map_err(|err| err.in_stage(Stage::SelectionEquation))?;
    let converged = probit.converged();
    let n_iter = probit.n_iter();
    let selection = probit.into_fitted();

    // 逆ミルズ比`λ = φ(η)/Φ(η)`と`δ = λ(λ+η)`。`a = -η`と置くと`λ`は右裾のハザード率で、
    // `λ + η = λ - a`は超過分として引き算せずに得られる（裾で桁落ちしない）。
    let z_all = selection.input().x();
    let z = Mat::from_fn(n_selected, k_z, |i, j| *z_all.get(rows[i], j));
    let normal = Normal::new(0.0, 1.0).map_err(|e| CommonError::internal(e.to_string()))?;
    let mut mills = Vec::with_capacity(n_selected);
    let mut delta = Vec::with_capacity(n_selected);
    for i in 0..n_selected {
        let eta = linear_predictor(&z, i, selection.params());
        let (lambda, gap) = inverse_mills_ratio_and_gap(&normal, -eta);
        mills.push(lambda);
        delta.push(lambda * gap);
    }

    // 2段目の列は`[const, λ, xの傾き]`の順にする（全体のWald検定の対象を末尾に置くため）。
    let w = Mat::from_fn(n_selected, k_w, |i, j| {
        if j < k_constant {
            1.0
        } else if j == k_constant {
            mills[i]
        } else {
            x_selected[j - k_constant - 1][i]
        }
    });
    drop((mills, x_selected));
    let mut outcome_param_names = Vec::with_capacity(k_x);
    if include_intercept {
        outcome_param_names.push("const".to_string());
    }
    outcome_param_names.extend(x_names);
    let mut w_names = outcome_param_names.clone();
    w_names.insert(k_constant, INVERSE_MILLS_RATIO_NAME.to_string());

    let design = OrthonormalDesign::new_checked_owned(w).map_err(|err| {
        let error = match err.kind {
            RankDeficient::Columns => MleError::SingularDesignMatrix {
                columns: column_names(&collinear_columns(&err.x), &w_names),
            },
            RankDeficient::GramMatrix => CommonError::NearSingularMatrix {
                matrix: MatrixKind::DesignGram,
            }
            .into(),
        };
        error.in_stage(Stage::OutcomeEquation)
    })?;
    let coordinates = design.coordinates(&outcome);
    let coefficients = design.coefficients(&coordinates);
    let residuals = design.residuals(&outcome, &coordinates);
    let ssr: f64 = (0..n_selected).map(|i| residuals.get(i, 0).powi(2)).sum();
    let sst = total_sum_of_squares(&outcome_values, None, include_intercept);
    if is_perfect_fit(ssr, sst, k_w) {
        return Err(MleError::from(CommonError::PerfectFit).in_stage(Stage::OutcomeEquation));
    }

    let mills_coefficient = *coefficients.get(k_constant, 0);
    let mean_delta = delta.iter().sum::<f64>() / n_selected as f64;
    let variance = ssr / n_selected as f64 + mills_coefficient.powi(2) * mean_delta;
    let sigma = variance.sqrt();
    let rho = mills_coefficient / sigma;
    // `|ρ̂| > 1`は±1に丸め、`σ̂ = |β̂_λ|`にして`β_λ = ρσ`を保つ。
    let rho_truncated = rho.abs() > 1.0;
    let (sigma, rho, variance) = if rho_truncated {
        (
            mills_coefficient.abs(),
            mills_coefficient.signum(),
            mills_coefficient.powi(2),
        )
    } else {
        (sigma, rho, variance)
    };

    let variant = match &cov_type {
        HeckmanCovType::Classical => None,
        HeckmanCovType::Hc0 => Some(Sandwich::Hc0),
        HeckmanCovType::Hc1 => Some(Sandwich::Hc1),
        HeckmanCovType::Cluster { groups } => Some(Sandwich::Cluster(required_groups(groups)?)),
    };
    let TwoStepCovariance {
        meat,
        outcome: outcome_cov,
        cross,
        selection: selection_cov,
    } = match variant {
        None => classical_covariance(
            &design,
            &z,
            &delta,
            selection.cov_params(),
            variance,
            mills_coefficient,
        ),
        Some(variant) => {
            // 一般化残差はProbitの`hc0`と同じ式（クランプを含む）で作る。
            let y_selection = selection.input().y();
            let probit_residuals: Vec<f64> = (0..n_obs)
                .map(|i| {
                    let q = 2.0 * *y_selection.get(i, 0) - 1.0;
                    let u = q * linear_predictor(z_all, i, selection.params());
                    let (phi, big_phi) = clamped_pdf_cdf(&normal, u);
                    q * phi / big_phi
                })
                .collect();
            sandwich_covariance(
                SandwichInput {
                    design: &design,
                    rows: &rows,
                    z: z_all,
                    probit_residuals: &probit_residuals,
                    delta: &delta,
                    residuals: &residuals,
                    selection_cov: selection.cov_params(),
                    mills_coefficient,
                    mills_column: k_constant,
                },
                variant,
            )
        }
    };

    let (wald_statistic, wald_p_value) = if df_model == 0 {
        (f64::NAN, f64::NAN)
    } else {
        // 検定する傾きは列の末尾。先頭の`const`と`λ`は対象外。
        wald_chi2_test(&coordinates, &meat, k_constant + 1, df_model)
            .map_err(|err| MleError::from(err).in_stage(Stage::OutcomeEquation))?
    };

    // 2段目の列の順`[const, λ, 傾き]`から、公開の並び`[β, γ, β_λ]`へ組み替える。
    let layout = ParamLayout {
        k_x,
        k_z,
        k_constant,
    };
    let p = k_x + k_z + 1;
    let params = Mat::from_fn(p, 1, |i, _| match layout.source(i) {
        Source::Outcome(j) => *coefficients.get(j, 0),
        Source::Selection(j) => selection.params()[j],
    });
    let cov_params = Mat::from_fn(p, p, |i, j| match (layout.source(i), layout.source(j)) {
        (Source::Outcome(a), Source::Outcome(b)) => *outcome_cov.get(a, b),
        (Source::Selection(a), Source::Selection(b)) => *selection_cov.get(a, b),
        (Source::Outcome(a), Source::Selection(b)) => *cross.get(a, b),
        (Source::Selection(a), Source::Outcome(b)) => *cross.get(b, a),
    });
    let table = inference_table(&params, &cov_params, &StandardNormal, confidence_level);
    let column = |m: &Mat<f64>| (0..p).map(|i| *m.get(i, 0)).collect::<Vec<_>>();

    Ok(HeckmanEstimator {
        n_clusters,
        std_errors: column(&table.std_errors),
        test_stats: column(&table.test_stats),
        p_values: column(&table.p_values),
        conf_lower: column(&table.conf_lower),
        conf_upper: column(&table.conf_upper),
        fitted: HeckmanFitted {
            selection,
            x_columns,
            outcome_param_names,
            params: column(&params),
            cov_params,
            include_intercept,
        },
        sigma,
        rho,
        rho_truncated,
        wald_statistic,
        wald_p_value,
        converged,
        n_iter,
        n_obs,
        n_selected,
        df_model,
    })
}

/// 除外制約: 選択式の説明変数に、アウトカム式に無い列が1つ以上必要（切片は数えない）。
fn validate_exclusion_restriction(input: &HeckmanInput) -> Result<(), MleError> {
    if input
        .x_select_names
        .iter()
        .all(|name| input.x_names.contains(name))
    {
        return Err(MleError::ExclusionRestrictionMissing);
    }
    Ok(())
}

/// `hc1`・`cluster`の前提: 全行数が全パラメータ数`p`より多いこと。`cluster`はさらに、クラスターが
/// 指定されていて、その数が2以上かつアウトカム式の傾きの数`n_slopes`より多いこと。
fn validate_robust_cov_type(
    cov_type: &HeckmanCovType,
    n: usize,
    p: usize,
    n_slopes: usize,
) -> Result<(), MleError> {
    match cov_type {
        HeckmanCovType::Classical | HeckmanCovType::Hc0 => {}
        HeckmanCovType::Hc1 => validate_sufficient_observations(n, p)?,
        HeckmanCovType::Cluster { groups } => {
            validate_sufficient_observations(n, p)?;
            let groups = required_groups(groups)?;
            let g = validate_cluster_groups(groups, n, ClusterSetting::CovType)?;
            validate_cluster_count_covers_slopes(g, n_slopes)?;
        }
    }
    Ok(())
}

/// `cov_type=Cluster`のグループ。未指定はエラー。
fn required_groups(groups: &Option<GroupCodes>) -> Result<&GroupCodes, CommonError> {
    groups.as_ref().ok_or(CommonError::MissingClusterColumn {
        setting: ClusterSetting::CovType,
    })
}

/// 選択された行の番号。`selected`が0/1でない、または全行で同じ値ならエラー。
fn selected_rows(selected: &[f64], name: &str) -> Result<Vec<usize>, MleError> {
    let mut rows = Vec::new();
    for (row, &value) in selected.iter().enumerate() {
        if value == 1.0 {
            rows.push(row);
        } else if value != 0.0 {
            return Err(MleError::InvalidSelectionIndicator {
                column: name.to_string(),
                row,
                value,
            });
        }
    }
    if rows.is_empty() || rows.len() == selected.len() {
        return Err(MleError::SelectionIndicatorConstant {
            column: name.to_string(),
        });
    }
    Ok(rows)
}

/// `rows`の値。選択された行の欠損は`engine_pybind`が先に弾くので、ここで欠けていれば内部エラー。
fn values_on_rows(column: &[Option<f64>], rows: &[usize]) -> Result<Vec<f64>, CommonError> {
    rows.iter()
        .map(|&row| {
            column[row].ok_or_else(|| {
                CommonError::internal(
                    "y or x is missing on a selected row although it was validated",
                )
            })
        })
        .collect()
}

/// 公開の係数の並び`[β, γ, β_λ]`。
struct ParamLayout {
    k_x: usize,
    k_z: usize,
    k_constant: usize,
}

/// 係数の出どころ（2段目の列、または選択式の列の番号）。
#[derive(Clone, Copy)]
enum Source {
    Outcome(usize),
    Selection(usize),
}

impl ParamLayout {
    fn source(&self, index: usize) -> Source {
        if index < self.k_constant {
            Source::Outcome(index)
        } else if index < self.k_x {
            // 2段目の列は、切片の直後に`λ`が入る分だけ後ろにずれる。
            Source::Outcome(index + 1)
        } else if index < self.k_x + self.k_z {
            Source::Selection(index - self.k_x)
        } else {
            Source::Outcome(self.k_constant)
        }
    }
}

#[cfg(test)]
mod tests;
