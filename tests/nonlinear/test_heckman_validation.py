"""Heckman の`ValidationError`・`ComputationError`の境界。"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _errors import raises_error
from _nonlinear_helpers import heckman_bound_dataset, heckman_dataset
from econometricsmodels import (
    ErrorCode,
    Heckman,
    HeckmanOptions,
)


def _fit(data: pl.DataFrame, x=None, x_select=None, y="y", **options):
    return Heckman(
        data,
        y,
        ["x1", "x2"] if x is None else x,
        "s",
        ["x1", "z1"] if x_select is None else x_select,
        options=HeckmanOptions(**options),
    ).fit()


def _first_rows(data: pl.DataFrame, selected: bool) -> pl.Expr:
    """`selected`が`selected`の最初の行だけ真になる式。"""
    row = data["s"].to_list().index(selected)
    return pl.int_range(pl.len()) == row


# ── ValidationError（入力データ） ─────────────────────────────────────


@pytest.mark.parametrize("value", [None, float("nan")])
def test_y_must_be_present_on_selected_rows(value: float | None) -> None:
    data = heckman_dataset()
    bad = data.with_columns(
        y=pl.when(_first_rows(data, True))
        .then(pl.lit(value, dtype=pl.Float64))
        .otherwise(pl.col("y"))
    )
    if value is None:
        with raises_error(
            ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS,
            column="y",
            argument="y",
            selected="s",
            count=1,
        ):
            _fit(bad)
    else:
        with raises_error(ErrorCode.COLUMN_NON_FINITE, column="y", count=1):
            _fit(bad)


@pytest.mark.parametrize("value", [1.0, float("nan")])
def test_y_must_be_null_on_unselected_rows(value: float) -> None:
    data = heckman_dataset()
    row = data["s"].to_list().index(False)
    bad = data.with_columns(
        y=pl.when(_first_rows(data, False)).then(value).otherwise(pl.col("y"))
    )
    with raises_error(
        ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS,
        column="y",
        selected="s",
        count=1,
        row=row,
    ):
        _fit(bad)


def test_x_must_be_present_on_selected_rows() -> None:
    data = heckman_dataset()
    bad = data.with_columns(
        x2=pl.when(_first_rows(data, True)).then(None).otherwise(pl.col("x2"))
    )
    with raises_error(
        ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS,
        column="x2",
        argument="x",
        count=1,
    ):
        _fit(bad)


def test_shared_column_missing_on_a_selected_row_names_selected_rows() -> None:
    """両方の式にある`x1`の欠損も、選択された行なら専用のエラーになる。"""
    data = heckman_dataset()
    bad = data.with_columns(
        x1=pl.when(_first_rows(data, True)).then(None).otherwise(pl.col("x1"))
    )
    with raises_error(
        ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS, column="x1", argument="x"
    ):
        _fit(bad)


def test_non_finite_x_is_rejected_even_on_unselected_rows() -> None:
    data = heckman_dataset()
    bad = data.with_columns(
        x2=pl.when(_first_rows(data, False))
        .then(float("inf"))
        .otherwise(pl.col("x2"))
    )
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="x2", argument="x"):
        _fit(bad)


@pytest.mark.parametrize("column", ["s", "z1"])
def test_selection_columns_must_have_no_nulls(column: str) -> None:
    data = heckman_dataset()
    bad = data.with_columns(
        pl.when(_first_rows(data, False))
        .then(None)
        .otherwise(pl.col(column))
        .alias(column)
    )
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column=column,
        argument="selected" if column == "s" else "x_select",
    ):
        _fit(bad)


def test_selection_indicator_values_are_checked() -> None:
    data = heckman_dataset().with_columns(pl.col("s").cast(pl.Float64))
    two = data.with_columns(
        s=pl.when(pl.int_range(pl.len()) == 0).then(2.0).otherwise(pl.col("s"))
    )
    with raises_error(
        ErrorCode.OUTCOME_NOT_BINARY,
        column="s",
        argument="selected",
        value=2.0,
    ):
        _fit(two)
    # `y`の欠損が指示と矛盾しないデータで、全行が同じ値の場合を確かめる。
    all_selected = data.with_columns(s=pl.lit(1.0), y=pl.col("y").fill_null(0))
    none_selected = data.with_columns(
        s=pl.lit(0.0), y=pl.lit(None, dtype=pl.Float64)
    )
    for constant in (all_selected, none_selected):
        with raises_error(
            ErrorCode.SELECTION_INDICATOR_CONSTANT,
            column="s",
            argument="selected",
        ):
            _fit(constant)
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="s"):
        _fit(data.with_columns(pl.col("s").cast(pl.String)))


def test_exclusion_restriction_is_required() -> None:
    with raises_error(
        ErrorCode.EXCLUSION_RESTRICTION_MISSING,
        argument="x_select",
        other_argument="x",
    ):
        _fit(heckman_dataset(), x_select=["x2", "x1"])


@pytest.mark.parametrize(
    ("kwargs", "argument"),
    [({"x": []}, "x"), ({"x_select": []}, "x_select")],
)
def test_regressor_lists_must_not_be_empty(
    kwargs: dict, argument: str
) -> None:
    with raises_error(ErrorCode.ROLE_EMPTY, argument=argument):
        _fit(heckman_dataset(), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "column"),
    [
        ({"x": ["x1", "y"]}, "y"),
        ({"x_select": ["z1", "y"]}, "y"),
        ({"y": "s"}, "s"),
        ({"x": ["s"]}, "s"),
        ({"x_select": ["z1", "s"]}, "s"),
    ],
)
def test_roles_must_not_overlap(kwargs: dict, column: str) -> None:
    with raises_error(ErrorCode.ROLE_COLUMN_OVERLAP, column=column):
        _fit(heckman_dataset(), **kwargs)


def test_role_names_are_checked_within_each_list() -> None:
    with raises_error(ErrorCode.ROLE_DUPLICATE_COLUMN, argument="x_select"):
        _fit(heckman_dataset(), x_select=["z1", "z1"])
    const = heckman_dataset().with_columns(const=pl.lit(1.0))
    with raises_error(ErrorCode.INTERCEPT_NAME_COLLISION, argument="x_select"):
        _fit(const, x_select=["const", "z1"])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_selection_indicator_must_be_finite(value: float) -> None:
    data = heckman_dataset().with_columns(pl.col("s").cast(pl.Float64))
    bad = data.with_columns(
        s=pl.when(pl.int_range(pl.len()) == 0)
        .then(value)
        .otherwise(pl.col("s"))
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE, column="s", argument="selected"
    ):
        _fit(bad)


def test_constant_outcome_on_the_selected_rows() -> None:
    data = heckman_dataset().with_columns(
        wage=pl.when(pl.col("s")).then(pl.lit(2.0))
    )
    with raises_error(
        ErrorCode.OUTCOME_CONSTANT,
        column="wage",
        argument="y",
        stage="OUTCOME_EQUATION",
    ):
        _fit(data, y="wage")


def _keep_selected(data: pl.DataFrame, n_selected: int) -> pl.DataFrame:
    """選択された行のうち、先頭の`n_selected`行だけを選択されたままにする。"""
    rows = np.flatnonzero(data["s"].to_numpy())[:n_selected].tolist()
    keep = pl.int_range(pl.len()).is_in(rows)
    return data.with_columns(s=keep, y=pl.when(keep).then(pl.col("y")))


def test_too_few_selected_rows_for_the_outcome_equation() -> None:
    """選択された行数は、`X`の列と逆ミルズ比の数（4）より多いことが要る。"""
    data = heckman_dataset()
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=4,
        n_params=4,
        stage="OUTCOME_EQUATION",
    ):
        _fit(_keep_selected(data, 4))
    assert _fit(_keep_selected(data, 5)).n_selected == 5


# ── ValidationError（predict()のnew_data） ───────────────────────────


def test_new_data_columns_are_checked() -> None:
    data = heckman_dataset()
    result = _fit(data)
    with raises_error(ErrorCode.COLUMN_NOT_FOUND, argument="x_select"):
        result.predict(new_data=data.drop("z1"), target="prob_selected")
    missing = data.with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL, argument="x", data_argument="new_data"
    ):
        result.predict(new_data=missing)
    with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option="target"):
        result.predict(target="expected_observed")


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
@pytest.mark.parametrize(
    ("target", "column", "argument"),
    [
        ("prob_selected", "z1", "x_select"),
        ("expected_selected", "z1", "x_select"),
        ("prob_selected", "x1", "x_select"),
        # 両方の式にある列は、`x`として先に読む。
        ("expected_selected", "x1", "x"),
        ("expected_selected", "x2", "x"),
    ],
)
def test_bad_values_in_new_data_name_the_argument(
    bad: float | None, target: str, column: str, argument: str
) -> None:
    data = heckman_dataset()
    result = _fit(data)
    broken = data.with_columns(
        pl.when(pl.int_range(pl.len()) == 1)
        .then(pl.lit(bad, dtype=pl.Float64))
        .otherwise(pl.col(column))
        .alias(column)
    )
    code = (
        ErrorCode.COLUMN_CONTAINS_NULL
        if bad is None
        else ErrorCode.COLUMN_NON_FINITE
    )
    for method in (result.predict, result.augment):
        with raises_error(
            code, column=column, argument=argument, data_argument="new_data"
        ):
            method(new_data=broken, target=target)


@pytest.mark.parametrize("target", ["expected_latent", "expected_selected"])
def test_new_data_must_have_the_outcome_columns(target: str) -> None:
    data = heckman_dataset()
    result = _fit(data)
    for method in (result.predict, result.augment):
        with raises_error(
            ErrorCode.COLUMN_NOT_FOUND,
            column="x2",
            argument="x",
            data_argument="new_data",
        ):
            method(new_data=data.drop("x2"), target=target)


# ── ValidationError（augment()） ─────────────────────────────────────


def test_augment_refuses_to_overwrite_a_column() -> None:
    data = heckman_dataset().with_columns(predicted_prob_selected=pl.lit(0.0))
    result = _fit(data)
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_prob_selected"
    ):
        result.augment(target="prob_selected")
    assert result.augment().columns[-1] == "predicted_expected_latent"


# ── ValidationError（オプション） ────────────────────────────────────


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("estimator", "twostep"),
        ("cov_type", "opg"),
        ("cov_type", "hac"),
    ],
)
def test_unavailable_option_values_are_rejected(
    option: str, value: str
) -> None:
    with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option=option):
        _fit(heckman_dataset(), **{option: value})


def test_opg_is_only_available_for_maximum_likelihood() -> None:
    data = heckman_dataset()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value="opg",
        allowed=["classical", "hc0", "hc1", "cluster"],
    ):
        _fit(data, cov_type="opg")
    assert _fit(data, estimator="mle", cov_type="opg").cov_type == "opg"


def test_cluster_options() -> None:
    data = heckman_dataset().with_columns(g=pl.int_range(pl.len()) % 15)
    result = _fit(data, cov_type="cluster", cluster="g")
    assert result.cov_type == "cluster"
    with raises_error(ErrorCode.CLUSTER_REQUIRED, setting="cov_type"):
        _fit(data, cov_type="cluster")
    with raises_error(ErrorCode.OPTION_UNUSED, option="cluster"):
        _fit(data, cluster="g")


def test_cluster_count_must_exceed_the_outcome_slopes() -> None:
    """アウトカム式の傾きは2個なので、クラスターは3個から。"""
    data = heckman_dataset()
    one = data.with_columns(g=pl.lit(0))
    with raises_error(ErrorCode.CLUSTER_COUNT_TOO_SMALL):
        _fit(one, cov_type="cluster", cluster="g")
    two = data.with_columns(g=pl.int_range(pl.len()) % 2)
    with raises_error(ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES):
        _fit(two, cov_type="cluster", cluster="g")
    three = data.with_columns(g=pl.int_range(pl.len()) % 3)
    assert _fit(three, cov_type="cluster", cluster="g").cov_type == "cluster"


# ── ValidationError（marginal_effects()） ─────────────────────────────


def test_marginal_effects_arguments_are_checked() -> None:
    result = _fit(heckman_dataset())
    for method in (result.marginal_effects, result.marginal_effects_cov):
        with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option="at"):
            method(at="bogus")
        with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option="target"):
            method(target="bogus")
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=1.0):
        result.marginal_effects(confidence_level=1.0)


# ── ComputationError ─────────────────────────────────────────────────


def test_an_unconverged_first_stage_raises() -> None:
    with raises_error(ErrorCode.NOT_CONVERGED, stage="SELECTION_EQUATION"):
        _fit(heckman_dataset(), max_iter=1)


def test_a_correlation_running_to_its_bound_raises() -> None:
    result = Heckman(
        heckman_bound_dataset(),
        "y",
        ["x1"],
        "s",
        ["x1", "z1"],
        options=HeckmanOptions(estimator="mle"),
    )
    with raises_error(ErrorCode.SELECTION_CORRELATION_AT_BOUND):
        result.fit()


def test_a_separated_selection_equation_raises() -> None:
    data = heckman_dataset()
    s = data["z1"] > 0
    separated = data.with_columns(
        s=s, y=pl.when(pl.lit(s)).then(pl.col("y").fill_null(1.0))
    ).with_columns(y=pl.when(pl.col("s")).then(pl.col("y") + pl.col("x1")))
    with raises_error(
        ErrorCode.SEPARATION_DETECTED, stage="SELECTION_EQUATION"
    ):
        _fit(separated)


@pytest.mark.parametrize(
    ("x", "x_select", "columns", "stage"),
    [
        (["x1", "x1_copy"], ["z1"], ["x1", "x1_copy"], "OUTCOME_EQUATION"),
        (
            ["x2"],
            ["x1", "x1_copy", "z1"],
            ["x1", "x1_copy"],
            "SELECTION_EQUATION",
        ),
    ],
    ids=["outcome", "selection"],
)
def test_collinear_columns_name_the_equation(
    x, x_select, columns, stage
) -> None:
    data = heckman_dataset().with_columns(x1_copy=pl.col("x1"))
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, columns=columns, stage=stage
    ):
        _fit(data, x=x, x_select=x_select)


def test_a_perfectly_fitted_outcome_equation_raises() -> None:
    """`y`が`x`の正確な線形関数（逆ミルズ比の係数は0）。"""
    data = heckman_dataset().with_columns(
        y=pl.when(pl.col("s")).then(1.0 + 2.0 * pl.col("x1") - pl.col("x2"))
    )
    with raises_error(ErrorCode.PERFECT_FIT, stage="OUTCOME_EQUATION"):
        _fit(data)
