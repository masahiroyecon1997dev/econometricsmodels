//! nonlinear系統（Logit/Probit/Tobit/順序モデル/多項ロジット）で共有する部品（エラー型・検証・オプション・適合度・限界効果・
//! 予測・ソルバー・初期値・標準化・共分散）。以下は、エラー型`MleError`の方針。
//!
//! OLSは1手法1エラー型（`LeastSquaresError`、旧`OlsError`）だったが、nonlinear系統は`raise_on_non_convergence`
//! 未収束・観測数不足・`confidence_level`範囲外等、3手法でほぼ共通のバリアントが多いため、
//! `<系統>/common.rs`に共有型として定義する（`.claude/rules/rust-style.md`「ファイル・
//! ディレクトリ構成」参照）。Tobit専用のバリアント（`CensoringBoundsMissing`等）も、別のenumに
//! 分離せず同じ`MleError`に含める（Logit/Probitの`fit()`はそのバリアントを構築しないだけで、
//! 型を分ける必要はない。OLSの`CovType::Hac`/`CovType::Cluster`がフィールド付きバリアントとして
//! 共存しているのと同じ考え方）。
//!
//! バリアント一覧・Python例外との対応表は`docs/spec/nonlinear-common.md`2章
//! 「エラー型（`MleError`、共有）」を参照。
//!
//! `DimensionMismatch`/`InsufficientObservations`/`InvalidConfidenceLevel`/
//! `MissingClusterColumn`/`InsufficientClusters`等は、linear系統の`LeastSquaresError`と
//! 文言まで完全に重複していたため`engine::shared::error::CommonError`に切り出し、
//! `Common`バリアント経由で保持する（数値的なほぼ特異性は`CommonError::NearSingularMatrix`）。
//!
//! # ファイル構成
//!
//! このファイルは公開する面（再エクスポート）だけを持つ。ロジックは子モジュールに置き、
//! テストは各ロジックと同じファイルの`mod tests`に置く。
//!
//! - `error.rs`: `MleError`
//! - `validation.rs`: `fit()`冒頭の入力検証
//! - `options.rs`: `SolverType`・`CovType`・`MleFitOptions`
//! - `goodness_of_fit.rs`: 適合度統計量
//! - `marginal_effects.rs`: 限界効果とデルタ法
//! - `predict.rs`: 線形予測子・予測確率・的中表
//! - `normal.rs`: 標準正規分布の`φ`・`Φ`の評価（クランプ）
//! - `mills.rs`: 逆ミルズ比・`Φ(x)-1/2`（裾で安定。クランプなし）
//! - `ordered.rs`＋`ordered/`: 順序モデルのリンクと尤度・勾配・Hessianの骨格・限界効果
//! - `numerics.rs`: 補償和・ノルム・小さな密行列演算
//! - `solver.rs`: `run_solver`と`BudgetedProblem`
//! - `line_search.rs`: line searchの定数と停滞の判定
//! - `newton.rs`: `FaerNewton`
//! - `bfgs.rs`: `FaerBfgs`
//! - `lbfgs.rs`: `FaerLbfgs`
//! - `initial.rs`: 設計行列のランクチェックと初期値
//! - `standardize.rs`: 列の標準化と逆変換
//! - `cov.rs`: `cov_type`別の共分散行列と、`CovType`からの振り分け
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

mod bfgs;
mod cov;
mod error;
mod goodness_of_fit;
mod initial;
mod lbfgs;
mod line_search;
mod marginal_effects;
mod mills;
mod newton;
mod normal;
mod numerics;
mod options;
mod ordered;
mod predict;
mod scaled_design;
mod solver;
mod standardize;
#[cfg(test)]
pub(crate) mod test_support;
mod validation;

#[cfg(test)]
pub(crate) use cov::cluster_cov_params;
pub use cov::{
    SandwichVariant, observed_information_cov_params, opg_cov_params, sandwich_cov_params,
};
pub(crate) use cov::{ScoreRows, cov_params_for_type, scores_needed};
pub use error::MleError;
pub use goodness_of_fit::{GoodnessOfFit, goodness_of_fit, log_likelihood_null};
pub(crate) use goodness_of_fit::{goodness_of_fit_with_df_model, log_likelihood_null_from_counts};
pub use initial::ols_based_initial_params;
pub(crate) use initial::{validate_full_rank, validate_full_rank_with_cutpoints};
pub(crate) use line_search::FeasibleRegion;
pub use marginal_effects::{
    CategoryMarginalEffects, FittedModelForMarginalEffects, MarginalEffects, MarginalEffectsAt,
    column_means, column_medians, dydx_and_jacobian, marginal_effects_from_w_s,
};
pub(crate) use marginal_effects::{delta_method_cov, marginal_effects_from_jacobian};
pub(crate) use mills::{
    MILLS_CONTINUED_FRACTION_DEPTH, MILLS_CONTINUED_FRACTION_THRESHOLD,
    inverse_mills_ratio_and_gap, normal_cdf_minus_half,
};
pub use normal::{U_CLAMP, clamped_pdf_cdf};
pub(crate) use numerics::{compensated_sum, cost_hessian_is_positive_definite};
pub use options::{CovType, MleFitOptions, SolverType};
pub(crate) use ordered::{
    LogisticLink, NormalLink, OrderedFittedForMarginalEffects, OrderedProblem,
    category_probabilities, cutpoints_increasing, ordered_log_likelihood, ordered_marginal_effects,
};
pub(crate) use predict::{category_pred_table, linear_predictor, linear_predictor_range};
pub use predict::{pred_table, predict_from_link, predict_new_data};
pub(crate) use scaled_design::{ScaledDesign, scaled_orthonormal_design};
pub use solver::{SolverOutput, run_solver, run_solver_keeping_problem};
pub(crate) use solver::{
    run_solver_keeping_problem_avoiding_saddles, run_solver_keeping_problem_in_region,
};
pub(crate) use standardize::{CenteredScale, power_of_two_scale};
pub use standardize::{
    ColumnScale, destandardize_cov_params, destandardize_params, standardize_columns,
};
pub(crate) use validation::{
    ORDERED_MAX_CATEGORIES, ORDERED_MIN_CATEGORIES, cutpoint_names, validate_categorical_y,
    validate_cluster_cov_type, validate_consecutive_categories, validate_fit_preconditions,
    validate_no_constant_regressors, validate_no_cutpoint_name_collision,
    validate_outcome_not_constant,
};
pub use validation::{
    validate_binary_y, validate_confidence_level, validate_has_regressors, validate_mle_options,
    validate_observations_for_cov_type, validate_sufficient_observations,
};
