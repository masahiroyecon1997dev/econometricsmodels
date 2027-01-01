"""Probit の入力・オプションのバリデーション（`ValidationError` パス）と
計算過程の失敗（`ComputationError` パス）の検証。

想定した例外クラスが送出されることのみを確認する（数値比較はしない、
`.claude/rules/testing-policy.md`「テストの3系統」、`test_logit_validation.py`
と同型）。成功パスの構造・API・オプション反映は `test_probit_api.py`、
主リファレンス（statsmodels）との数値照合は `test_probit_reference.py`、
R クロスチェックは `test_probit_crosscheck.py`（OLS/WLS の
`test_<手法>_validation.py` 等と同じ4分割）。

テスト本体は `Logit`/`Probit` で完全に重複するため
`_binary_choice_checks.py`（順序モデルとも共通の検査は
`_choice_validation_checks.py`）に集約し、このファイルは薄いラッパーに保つ。
"""

from __future__ import annotations

import _binary_choice_checks as _checks
import _choice_validation_checks as _validation
import pytest
from econometricsmodels import Probit, ProbitOptions

from benchmark.nonlinear.constants import MLE_SOLVERS

# ── ValidationError（入力データ） ─────────────────────────────────────


def test_y_in_x_raises(binary_dataset):
    _validation.check_y_in_x_raises(binary_dataset, Probit)


def test_y_empty_string_raises(binary_dataset):
    _validation.check_y_empty_string_raises(binary_dataset, Probit)


def test_duplicate_x_column_raises(binary_dataset):
    _validation.check_duplicate_x_column_raises(binary_dataset, Probit)


def test_const_collision_with_include_intercept_raises():
    _checks.check_const_collision_with_include_intercept_raises(Probit)


def test_empty_x_raises(binary_dataset):
    _validation.check_empty_x_raises(binary_dataset, Probit)


def test_missing_column_raises(binary_dataset):
    _validation.check_missing_column_raises(binary_dataset, Probit)


def test_missing_y_column_raises(binary_dataset):
    _validation.check_missing_y_column_raises(binary_dataset, Probit)


def test_data_not_polars_raises(binary_dataset):
    _validation.check_data_not_polars_raises(binary_dataset, Probit)


def test_null_values_raise():
    _validation.check_null_values_raise(Probit)


def test_non_finite_values_raise():
    _validation.check_non_finite_values_raise(Probit)


def test_non_numeric_dtype_raises():
    _validation.check_non_numeric_dtype_raises(Probit)


@pytest.mark.parametrize("bad_value", [0.5, 2.0, -1.0])
def test_non_binary_y_raises(binary_dataset, bad_value):
    _checks.check_non_binary_y_raises(binary_dataset, Probit, bad_value)


def test_insufficient_observations_raises(binary_dataset):
    _checks.check_insufficient_observations_raises(binary_dataset, Probit)


# ── ValidationError（predict()のnew_data） ────────────────────────────


def test_predict_missing_column_raises(binary_dataset):
    _validation.check_predict_missing_column_raises(binary_dataset, Probit)


def test_predict_non_numeric_dtype_raises(binary_dataset):
    _validation.check_predict_non_numeric_dtype_raises(binary_dataset, Probit)


def test_predict_null_or_non_finite_values_raise(binary_dataset):
    _validation.check_predict_null_or_non_finite_values_raise(
        binary_dataset, Probit
    )


# ── ValidationError（augment()） ──────────────────────────────────────


def test_augment_column_collision_raises(binary_dataset):
    _checks.check_augment_column_collision_raises(binary_dataset, Probit)


def test_augment_missing_column_raises(binary_dataset):
    _validation.check_augment_missing_column_raises(binary_dataset, Probit)


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["bogus", ""])
def test_unknown_cov_type_raises(binary_dataset, cov_type):
    _validation.check_unknown_cov_type_raises(
        binary_dataset, Probit, ProbitOptions, cov_type
    )


@pytest.mark.parametrize("cov_type", ["nonrobust", "NONROBUST", "NonRobust"])
def test_nonrobust_is_rejected(binary_dataset, cov_type):
    _validation.check_nonrobust_is_rejected(
        binary_dataset, Probit, ProbitOptions, cov_type
    )


@pytest.mark.parametrize("solver", ["bogus", ""])
def test_unknown_solver_raises(binary_dataset, solver):
    _validation.check_unknown_method_raises(
        binary_dataset, Probit, ProbitOptions, solver
    )


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_invalid_confidence_level_raises(binary_dataset, confidence_level):
    _validation.check_invalid_confidence_level_raises(
        binary_dataset, Probit, ProbitOptions, confidence_level
    )


@pytest.mark.parametrize("tol", [0.0, -1.0])
def test_non_positive_tol_raises(binary_dataset, tol):
    _validation.check_non_positive_tol_raises(
        binary_dataset, Probit, ProbitOptions, tol
    )


@pytest.mark.parametrize("max_iter", [0, -1])
def test_non_positive_max_iter_raises(binary_dataset, max_iter):
    _validation.check_non_positive_max_iter_raises(
        binary_dataset, Probit, ProbitOptions, max_iter
    )


def test_cluster_cov_type_requires_at_least_two_groups():
    _checks.check_cluster_cov_type_requires_at_least_two_groups(
        Probit, ProbitOptions
    )


def test_cluster_count_at_most_slopes_raises_validation_error(binary_dataset):
    _checks.check_cluster_count_at_most_slopes_raises_validation_error(
        binary_dataset, Probit, ProbitOptions
    )


@pytest.mark.parametrize("n_groups", [2, 3])
def test_cluster_count_at_most_slopes_on_baseline_raises_validation_error(
    n_groups,
):
    _checks.check_cluster_count_at_most_slopes_on_baseline_raises_validation_error(
        Probit, "probit", ProbitOptions, n_groups
    )


def test_cluster_count_just_above_slopes_succeeds():
    _checks.check_cluster_count_just_above_slopes_succeeds(
        Probit, "probit", ProbitOptions
    )


def test_mroz_cluster_cov_type_raises_validation_error():
    _checks.check_mroz_cluster_cov_type_raises_validation_error(
        Probit, ProbitOptions
    )


def test_cluster_without_col_raises(binary_dataset):
    _validation.check_cluster_without_col_raises(
        binary_dataset, Probit, ProbitOptions
    )


def test_cluster_nonexistent_column_raises(binary_dataset):
    _validation.check_cluster_nonexistent_column_raises(
        binary_dataset, Probit, ProbitOptions
    )


# ── ValidationError（marginal_effects()） ─────────────────────────────


def test_marginal_effects_unknown_at_raises(binary_dataset):
    _checks.check_marginal_effects_unknown_at_raises(binary_dataset, Probit)


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_marginal_effects_confidence_level_out_of_range_raises(
    binary_dataset, confidence_level
):
    _checks.check_marginal_effects_confidence_level_out_of_range_raises(
        binary_dataset, Probit, confidence_level
    )


# ── ComputationError ──────────────────────────────────────────────────


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_perfect_multicollinearity_raises_computation_error(solver):
    _checks.check_perfect_multicollinearity_raises_computation_error(
        Probit, "probit", ProbitOptions, solver
    )


_SEPARATION_SCENARIOS = ["complete_separation", "quasi_complete_separation"]


@pytest.mark.parametrize("scenario", _SEPARATION_SCENARIOS)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_separation_raises_computation_error(solver, scenario):
    _checks.check_separation_raises_computation_error(
        Probit, "probit", ProbitOptions, solver, scenario
    )


@pytest.mark.parametrize("scenario", _SEPARATION_SCENARIOS)
def test_separation_is_reported_as_separation_by_newton(scenario):
    _checks.check_separation_is_reported_as_separation_by_newton(
        Probit, "probit", ProbitOptions, scenario
    )


@pytest.mark.parametrize("scenario", _SEPARATION_SCENARIOS)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_separation_with_raise_on_non_convergence_false(solver, scenario):
    _checks.check_separation_with_raise_on_non_convergence_false(
        Probit, "probit", ProbitOptions, solver, scenario
    )


@pytest.mark.parametrize("scenario", _SEPARATION_SCENARIOS)
def test_separation_returns_unconverged_result_for_newton(scenario):
    _checks.check_separation_returns_unconverged_result_for_newton(
        Probit, "probit", ProbitOptions, scenario
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_small_sample_separation_is_not_reported_as_success(solver):
    _checks.check_small_sample_separation_is_not_reported_as_success(
        Probit, ProbitOptions, solver
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_multiple_dummy_separation_raises_computation_error(solver):
    _checks.check_multiple_dummy_separation_raises_computation_error(
        Probit, ProbitOptions, solver
    )


@pytest.mark.parametrize("overlap", _checks.OVERLAP_ABOVE_BOUNDARY)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_single_overlap_above_boundary_is_not_flagged_as_separation(
    solver, overlap
):
    _checks.check_single_overlap_above_boundary_is_not_flagged_as_separation(
        Probit, ProbitOptions, solver, overlap, min_slope=150.0
    )


@pytest.mark.parametrize("overlap", _checks.OVERLAP_BELOW_BOUNDARY)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_single_overlap_below_boundary_is_flagged_as_separation(
    solver, overlap
):
    _checks.check_single_overlap_below_boundary_is_flagged_as_separation(
        Probit, ProbitOptions, solver, overlap
    )


def test_separation_without_intercept_raises_computation_error():
    _checks.check_separation_without_intercept_raises_computation_error(
        Probit, ProbitOptions
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_strongly_collinear_regressors_are_not_rejected_as_separation(solver):
    _checks.check_strongly_collinear_regressors_are_not_rejected_as_separation(
        Probit, ProbitOptions, "probit", solver
    )


@pytest.mark.parametrize("n_regressors", [14, 24])
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_mixed_scale_regressors_are_not_rejected_as_separation(
    solver, seed, n_regressors
):
    _checks.check_mixed_scale_regressors_are_not_rejected_as_separation(
        Probit, ProbitOptions, "probit", solver, seed, n_regressors
    )


def test_non_convergence_raises_computation_error_with_tiny_max_iter(
    binary_dataset,
):
    _validation.check_non_convergence_raises_computation_error_with_tiny_max_iter(
        binary_dataset, Probit, ProbitOptions
    )


def test_separated_data_raises_computation_error():
    _checks.check_separated_data_raises_computation_error(Probit)


def test_cluster_unused_by_cov_type_raises(binary_dataset):
    _validation.check_cluster_unused_by_cov_type_raises(
        binary_dataset, Probit, ProbitOptions
    )
