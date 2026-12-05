"""OrderedProbit の成功パスの構造・API・オプション反映・`predict()`/`augment()`/
`pred_table()`/`marginal_effects()` の検証。

結果型・辞書キー（係数の列名の後に閾値の`"<下のコード>|<上のコード>"`）・
`categories`/`cutpoints`/`cutpoint_names`の対応と、`OrderedProbitOptions` の各フィールドが
engine_pybind 経由で反映されることを確認する。`ValidationError`/`ComputationError` パスは
`test_ordered_probit_validation.py`、主リファレンス（statsmodels）との数値照合は
`test_ordered_probit_reference.py`、R クロスチェックは `test_ordered_probit_crosscheck.py`。

テストの本体は OrderedLogit・OrderedProbit で共通なので`_ordered_choice_checks.py`に置き、
このファイルは手法（`MODEL`）を渡す薄いラッパーにする。`ordered_dataset` フィクスチャ
（共有`dataset`の y を四分位で 1〜4 にしたもの、`cluster`列は 10 グループ）は conftest.py の定義。
"""

from __future__ import annotations

import _ordered_choice_checks as _ordered
import pytest
from _helpers import CASE_SPELLINGS
from econometricsmodels import (
    OrderedProbit,
    OrderedProbitOptions,
    OrderedProbitResults,
)

from benchmark.nonlinear.constants import (
    MARGEFF_AT,
    MLE_COV_TYPES,
    MLE_SOLVERS,
)

MODEL = _ordered.OrderedChoiceModel(
    link="probit",
    estimator_cls=OrderedProbit,
    options_cls=OrderedProbitOptions,
    results_cls=OrderedProbitResults,
)


# ── 成功パス・結果型 ──────────────────────────────────────────────────


def test_fit_succeeds_and_returns_ordered_probit_results(ordered_dataset):
    _ordered.check_fit_succeeds_and_returns_results(MODEL, ordered_dataset)


def test_default_options_use_classical_and_converge(ordered_dataset):
    _ordered.check_default_options_use_classical_and_converge(
        MODEL, ordered_dataset
    )


# ── API構造 ───────────────────────────────────────────────────────────


def test_param_names_list_slopes_then_cutpoints(ordered_dataset):
    _ordered.check_param_names_list_slopes_then_cutpoints(
        MODEL, ordered_dataset
    )


def test_params_table_structure(ordered_dataset):
    _ordered.check_params_table_structure(MODEL, ordered_dataset)


def test_conf_int_structure(ordered_dataset):
    _ordered.check_conf_int_structure(MODEL, ordered_dataset)


def test_params_std_errors_test_stats_p_values_share_keys(ordered_dataset):
    _ordered.check_params_std_errors_test_stats_p_values_share_keys(
        MODEL, ordered_dataset
    )


def test_n_obs_and_dep_var_name(ordered_dataset):
    _ordered.check_n_obs_and_dep_var_name(MODEL, ordered_dataset)


def test_categories_cutpoints_and_cutpoint_names_correspond(ordered_dataset):
    _ordered.check_categories_cutpoints_and_cutpoint_names_correspond(
        MODEL, ordered_dataset
    )


def test_df_model_and_df_resid_count_cutpoints(ordered_dataset):
    _ordered.check_df_model_and_df_resid_count_cutpoints(
        MODEL, ordered_dataset
    )


@pytest.mark.parametrize("offset", [-1, -2, 10])
def test_shifted_codes_rename_cutpoints_and_keep_estimates(
    ordered_dataset, offset
):
    _ordered.check_shifted_codes_rename_cutpoints_and_keep_estimates(
        MODEL, ordered_dataset, offset
    )


# ── オプションの反映 ──────────────────────────────────────────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", MLE_COV_TYPES)
def test_cov_type_is_case_insensitive(ordered_dataset, cov_type, spelling):
    _ordered.check_cov_type_is_case_insensitive(
        MODEL, ordered_dataset, cov_type, spelling
    )


def test_confidence_level_changes_interval_width(ordered_dataset):
    _ordered.check_confidence_level_changes_interval_width(
        MODEL, ordered_dataset
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_solver_option_converges(ordered_dataset, solver):
    _ordered.check_solver_option_converges(MODEL, ordered_dataset, solver)


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_solver_is_case_insensitive(ordered_dataset, solver, spelling):
    _ordered.check_solver_is_case_insensitive(
        MODEL, ordered_dataset, solver, spelling
    )


@pytest.mark.parametrize("cov_type", MLE_COV_TYPES)
def test_raise_on_non_convergence_false_returns_result_without_raising(
    ordered_dataset, cov_type
):
    _ordered.check_raise_on_non_convergence_false_returns_result_without_raising(
        MODEL, ordered_dataset, cov_type
    )


# ── predict() ─────────────────────────────────────────────────────────


def test_predict_returns_category_probabilities(ordered_dataset):
    _ordered.check_predict_returns_category_probabilities(
        MODEL, ordered_dataset
    )


def test_predict_new_data_with_training_rows_matches_in_sample(
    ordered_dataset,
):
    _ordered.check_predict_new_data_with_training_rows_matches_in_sample(
        MODEL, ordered_dataset
    )


def test_predict_new_data_returns_probabilities_for_new_rows(
    ordered_dataset,
):
    _ordered.check_predict_new_data_returns_probabilities_for_new_rows(
        MODEL, ordered_dataset
    )


def test_predict_new_data_at_an_extreme_linear_predictor(ordered_dataset):
    _ordered.check_predict_new_data_at_an_extreme_linear_predictor(
        MODEL, ordered_dataset
    )


# ── augment() ─────────────────────────────────────────────────────────


def test_augment_none_returns_training_data_with_probability_columns(
    ordered_dataset,
):
    _ordered.check_augment_none_returns_training_data_with_probability_columns(
        MODEL, ordered_dataset
    )


def test_augment_new_data_returns_new_data_with_probability_columns(
    ordered_dataset,
):
    _ordered.check_augment_new_data_returns_new_data_with_probability_columns(
        MODEL, ordered_dataset
    )


def test_augment_column_names_follow_shifted_codes(ordered_dataset):
    _ordered.check_augment_column_names_follow_shifted_codes(
        MODEL, ordered_dataset
    )


# ── pred_table() ──────────────────────────────────────────────────────


def test_pred_table_rows_and_columns_follow_categories(ordered_dataset):
    _ordered.check_pred_table_rows_and_columns_follow_categories(
        MODEL, ordered_dataset
    )


def test_pred_table_classifies_by_highest_probability(ordered_dataset):
    _ordered.check_pred_table_classifies_by_highest_probability(
        MODEL, ordered_dataset
    )


# ── marginal_effects() ────────────────────────────────────────────────


def test_marginal_effects_rows_follow_regressors_then_categories(
    ordered_dataset,
):
    _ordered.check_marginal_effects_rows_follow_regressors_then_categories(
        MODEL, ordered_dataset
    )


def test_marginal_effects_sum_to_zero_over_categories(ordered_dataset):
    _ordered.check_marginal_effects_sum_to_zero_over_categories(
        MODEL, ordered_dataset
    )


def test_marginal_effects_mean_and_median_differ_from_overall(
    ordered_dataset,
):
    _ordered.check_marginal_effects_mean_and_median_differ_from_overall(
        MODEL, ordered_dataset
    )


@pytest.mark.parametrize("at", MARGEFF_AT)
@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
def test_marginal_effects_at_is_case_insensitive(
    ordered_dataset, at, spelling
):
    _ordered.check_marginal_effects_at_is_case_insensitive(
        MODEL, ordered_dataset, at, spelling
    )


def test_marginal_effects_confidence_level_is_independent_of_fit(
    ordered_dataset,
):
    _ordered.check_marginal_effects_confidence_level_is_independent_of_fit(
        MODEL, ordered_dataset
    )
