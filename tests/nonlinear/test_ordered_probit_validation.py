"""OrderedProbit の入力・オプションのバリデーション（`ValidationError` パス）と
計算過程の失敗（`ComputationError` パス）の検証。

想定した`code`と`params`で例外が送出されることを確認する（数値比較はしない、
`.claude/rules/testing-policy.md`「テストの3系統」）。成功パスの構造・API・
オプション反映は `test_ordered_probit_api.py`、数値照合は
`test_ordered_probit_reference.py`・`test_ordered_probit_crosscheck.py`。

Logit/Probit と同じ形の検査（列の指定・欠損・dtype・オプションの値・クラスター）は
`_choice_validation_checks.py` の関数を `ordered_dataset`（`y` は 1〜4）に当てて再利用する。
順序モデル固有の検査（`y`の整数性・カテゴリ数・欠番、閾値名との衝突、定数列、
`augment()`の複数列の衝突、順序モデルの分離）の本体は`_ordered_choice_checks.py`
（OrderedLogit・OrderedProbit で共通）。
"""

from __future__ import annotations

import _choice_validation_checks as _validation
import _ordered_choice_checks as _ordered
import pytest
from econometricsmodels import (
    OrderedProbit,
    OrderedProbitOptions,
    OrderedProbitResults,
)

from benchmark.nonlinear.constants import MLE_SOLVERS
from benchmark.nonlinear.datasets import ORDERED_K_MAX

MODEL = _ordered.OrderedChoiceModel(
    link="probit",
    estimator_cls=OrderedProbit,
    options_cls=OrderedProbitOptions,
    results_cls=OrderedProbitResults,
)

SEPARATION_SCENARIOS = ["complete_separation", "quasi_complete_separation"]


# ── ValidationError（入力データ） ─────────────────────────────────────


def test_y_in_x_raises(ordered_dataset):
    _validation.check_y_in_x_raises(ordered_dataset, OrderedProbit)


def test_y_empty_string_raises(ordered_dataset):
    _validation.check_y_empty_string_raises(ordered_dataset, OrderedProbit)


def test_duplicate_x_column_raises(ordered_dataset):
    _validation.check_duplicate_x_column_raises(ordered_dataset, OrderedProbit)


def test_empty_x_raises(ordered_dataset):
    _validation.check_empty_x_raises(ordered_dataset, OrderedProbit)


def test_missing_column_raises(ordered_dataset):
    _validation.check_missing_column_raises(ordered_dataset, OrderedProbit)


def test_missing_y_column_raises(ordered_dataset):
    _validation.check_missing_y_column_raises(ordered_dataset, OrderedProbit)


def test_data_not_polars_raises(ordered_dataset):
    _validation.check_data_not_polars_raises(ordered_dataset, OrderedProbit)


def test_null_values_raise():
    _validation.check_null_values_raise(OrderedProbit)


def test_non_finite_values_raise():
    _validation.check_non_finite_values_raise(OrderedProbit)


def test_non_numeric_dtype_raises():
    _validation.check_non_numeric_dtype_raises(OrderedProbit)


@pytest.mark.parametrize(("row", "value"), [(0, 1.5), (3, -0.25)])
def test_non_integer_y_raises(ordered_dataset, row, value):
    _ordered.check_non_integer_y_raises(MODEL, ordered_dataset, row, value)


@pytest.mark.parametrize("n_categories", [2, ORDERED_K_MAX + 1])
def test_category_count_out_of_range_raises(ordered_dataset, n_categories):
    _ordered.check_category_count_out_of_range_raises(
        MODEL, ordered_dataset, n_categories
    )


def test_category_count_at_bounds_succeeds(ordered_dataset):
    _ordered.check_category_count_at_bounds_succeeds(MODEL, ordered_dataset)


def test_non_consecutive_categories_raise(ordered_dataset):
    _ordered.check_non_consecutive_categories_raise(MODEL, ordered_dataset)


def test_constant_y_raises(ordered_dataset):
    _ordered.check_constant_y_raises(MODEL, ordered_dataset)


def test_constant_regressors_raise_with_all_columns(ordered_dataset):
    _ordered.check_constant_regressors_raise_with_all_columns(
        MODEL, ordered_dataset
    )


def test_column_named_like_a_cutpoint_raises(ordered_dataset):
    _ordered.check_column_named_like_a_cutpoint_raises(MODEL, ordered_dataset)


def test_column_named_like_a_non_existent_cutpoint_succeeds(ordered_dataset):
    _ordered.check_column_named_like_a_non_existent_cutpoint_succeeds(
        MODEL, ordered_dataset
    )


def test_insufficient_observations_raises(ordered_dataset):
    _ordered.check_insufficient_observations_raises(MODEL, ordered_dataset)


def test_observations_not_above_slopes_raises(ordered_dataset):
    _ordered.check_observations_not_above_slopes_raises(MODEL, ordered_dataset)


def test_opg_and_cluster_need_more_observations_than_parameters(
    ordered_dataset,
):
    _ordered.check_opg_and_cluster_need_more_observations_than_parameters(
        MODEL, ordered_dataset
    )


def test_fewer_observations_than_parameters_is_reported_by_the_fit(
    ordered_dataset,
):
    _ordered.check_fewer_observations_than_parameters_is_reported_by_the_fit(
        MODEL, ordered_dataset
    )


def test_boundary_df1_succeeds():
    _ordered.check_boundary_df1_succeeds(MODEL)


# ── ValidationError（predict()のnew_data） ────────────────────────────


def test_predict_missing_column_raises(ordered_dataset):
    _validation.check_predict_missing_column_raises(
        ordered_dataset, OrderedProbit
    )


def test_predict_non_numeric_dtype_raises(ordered_dataset):
    _validation.check_predict_non_numeric_dtype_raises(
        ordered_dataset, OrderedProbit
    )


def test_predict_null_or_non_finite_values_raise(ordered_dataset):
    _validation.check_predict_null_or_non_finite_values_raise(
        ordered_dataset, OrderedProbit
    )


# ── ValidationError（augment()） ──────────────────────────────────────


def test_augment_column_collision_raises(ordered_dataset):
    _ordered.check_augment_column_collision_raises(MODEL, ordered_dataset)


def test_augment_multiple_collisions_report_first_and_add_no_columns(
    ordered_dataset,
):
    _ordered.check_augment_multiple_collisions_report_first_and_add_no_columns(
        MODEL, ordered_dataset
    )


def test_augment_missing_column_raises(ordered_dataset):
    _validation.check_augment_missing_column_raises(
        ordered_dataset, OrderedProbit
    )


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["bogus", ""])
def test_unknown_cov_type_raises(ordered_dataset, cov_type):
    _validation.check_unknown_cov_type_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions, cov_type
    )


@pytest.mark.parametrize("cov_type", ["nonrobust", "NONROBUST"])
def test_nonrobust_is_rejected(ordered_dataset, cov_type):
    _validation.check_nonrobust_is_rejected(
        ordered_dataset, OrderedProbit, OrderedProbitOptions, cov_type
    )


@pytest.mark.parametrize("solver", ["bogus", ""])
def test_unknown_solver_raises(ordered_dataset, solver):
    _validation.check_unknown_method_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions, solver
    )


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.1, 1.5])
def test_invalid_confidence_level_raises(ordered_dataset, confidence_level):
    _validation.check_invalid_confidence_level_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions, confidence_level
    )


@pytest.mark.parametrize("tol", [0.0, -1e-6])
def test_non_positive_tol_raises(ordered_dataset, tol):
    _validation.check_non_positive_tol_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions, tol
    )


@pytest.mark.parametrize("max_iter", [0, -1])
def test_non_positive_max_iter_raises(ordered_dataset, max_iter):
    _validation.check_non_positive_max_iter_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions, max_iter
    )


def test_cluster_cov_type_requires_at_least_two_groups():
    _ordered.check_cluster_cov_type_requires_at_least_two_groups(MODEL)


@pytest.mark.parametrize("n_groups", [2, 3])
def test_cluster_count_at_most_slopes_raises_validation_error(n_groups):
    _ordered.check_cluster_count_at_most_slopes_raises_validation_error(
        MODEL, n_groups
    )


def test_cluster_count_just_above_slopes_succeeds():
    _ordered.check_cluster_count_just_above_slopes_succeeds(MODEL)


def test_cluster_without_col_raises(ordered_dataset):
    _validation.check_cluster_without_col_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions
    )


def test_cluster_nonexistent_column_raises(ordered_dataset):
    _validation.check_cluster_nonexistent_column_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions
    )


def test_cluster_unused_by_cov_type_raises(ordered_dataset):
    _validation.check_cluster_unused_by_cov_type_raises(
        ordered_dataset, OrderedProbit, OrderedProbitOptions
    )


# ── ComputationError ──────────────────────────────────────────────────


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_perfect_multicollinearity_raises_computation_error(solver):
    _ordered.check_perfect_multicollinearity_raises_computation_error(
        MODEL, solver
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
@pytest.mark.parametrize("scenario", SEPARATION_SCENARIOS)
def test_separation_raises_computation_error(scenario, solver):
    _ordered.check_separation_raises_computation_error(MODEL, scenario, solver)


def test_lowest_category_dummy_separation_raises_computation_error():
    _ordered.check_lowest_category_dummy_separation_raises_computation_error(
        MODEL
    )


def test_dummy_overlapping_by_one_observation_is_not_flagged_as_separation():
    _ordered.check_dummy_overlapping_by_one_observation_is_not_flagged_as_separation(
        MODEL
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_middle_cutpoint_dummy_separation_raises_computation_error(solver):
    _ordered.check_middle_cutpoint_dummy_separation_raises_computation_error(
        MODEL, solver
    )


def test_middle_cutpoint_dummy_overlapping_by_one_observation_converges():
    _ordered.check_middle_cutpoint_dummy_overlapping_by_one_observation_converges(
        MODEL
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
@pytest.mark.parametrize("scenario", SEPARATION_SCENARIOS)
def test_separation_with_raise_on_non_convergence_false(scenario, solver):
    _ordered.check_separation_with_raise_on_non_convergence_false(
        MODEL, scenario, solver
    )


@pytest.mark.parametrize("scenario", SEPARATION_SCENARIOS)
def test_separation_returns_unconverged_result_for_newton(scenario):
    _ordered.check_separation_returns_unconverged_result_for_newton(
        MODEL, scenario
    )


def test_beauty_with_derived_dummy_raises_separation():
    _ordered.check_beauty_with_derived_dummy_raises_separation(MODEL)


def test_separation_verdict_matches_independent_lp():
    _ordered.check_separation_verdict_matches_independent_lp(MODEL)


def test_non_convergence_raises_computation_error_with_tiny_max_iter(
    ordered_dataset,
):
    _validation.check_non_convergence_raises_computation_error_with_tiny_max_iter(
        ordered_dataset, OrderedProbit, OrderedProbitOptions
    )


# ── marginal_effects() ────────────────────────────────────────────────


def test_marginal_effects_unknown_at_raises(ordered_dataset):
    _ordered.check_marginal_effects_unknown_at_raises(MODEL, ordered_dataset)


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_marginal_effects_confidence_level_out_of_range_raises(
    ordered_dataset, confidence_level
):
    _ordered.check_marginal_effects_confidence_level_out_of_range_raises(
        MODEL, ordered_dataset, confidence_level
    )
