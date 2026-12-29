"""Heckman の入力検証と、バインディングの基本の振る舞い。

Python のラッパーができるまでは`_lib`を直接呼ぶ。参照実装との数値照合は含まない。
"""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest
from _errors import raises_error
from econometricsmodels import ErrorCode, _lib

TARGETS = ["expected_latent", "expected_selected", "prob_selected"]


def _frame(n: int = 200) -> pl.DataFrame:
    """選択されない行の`y`がnullのデータ。`s`は`Boolean`。"""
    rng = np.random.default_rng(3)
    x1, x2, z1, u, v = (rng.standard_normal(n) for _ in range(5))
    s = 0.3 + 0.5 * x1 + 0.8 * z1 + u > 0
    y = 1 + 0.7 * x1 - 0.4 * x2 + 0.6 * u + 0.8 * v
    return pl.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "z1": z1, "s": s}
    ).with_columns(y=pl.when(pl.col("s")).then(pl.col("y")))


def _fit(data: pl.DataFrame, x=None, x_select=None, y="y", **options):
    return _lib.fit_heckman(
        data,
        y,
        ["x1", "x2"] if x is None else x,
        "s",
        ["x1", "z1"] if x_select is None else x_select,
        _lib.HeckmanOptions(**options),
    )


def _first_rows(data: pl.DataFrame, selected: bool) -> pl.Expr:
    """`selected`が`selected`の最初の行だけ真になる式。"""
    row = data["s"].to_list().index(selected)
    return pl.int_range(pl.len()) == row


def test_result_lays_out_outcome_then_selection_then_mills() -> None:
    result = _fit(_frame())
    assert result.outcome_param_names == ["const", "x1", "x2"]
    assert result.selection_param_names == ["const", "x1", "z1"]
    assert len(result.params) == 7
    assert len(result.cov_params) == 7
    assert result.n_obs == 200
    assert result.n_selected == _frame()["s"].sum()
    assert result.df_model == 2
    assert result.df_resid is None
    assert result.log_likelihood is None
    assert result.stat_dist == "normal"
    assert result.estimator == "two_step"
    assert result.selection_bias_statistic == result.test_stats[6]


def test_zero_one_selection_indicator_equals_boolean() -> None:
    data = _frame()
    as_int = data.with_columns(pl.col("s").cast(pl.Int32))
    assert _fit(as_int).params == _fit(data).params


def test_x_may_be_null_on_unselected_rows() -> None:
    """アウトカム式だけの`x2`は、選択されない行でnullでよい。"""
    data = _frame()
    sparse = data.with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    result = _fit(sparse)
    assert result.params == _fit(data).params

    n_unselected = data.height - result.n_selected
    for target in TARGETS:
        predicted = result.predict(target=target)
        assert predicted.name == f"predicted_{target}"
        expected = 0 if target == "prob_selected" else n_unselected
        assert predicted.null_count() == expected, target
    augmented = result.augment(target="expected_selected")
    assert augmented.columns[-1] == "predicted_expected_selected"
    assert augmented.height == data.height


def test_new_data_predictions_match_training_predictions() -> None:
    data = _frame()
    result = _fit(data)
    for target in TARGETS:
        trained = result.predict(target=target).to_numpy()
        new = result.predict(data, target).to_numpy()
        np.testing.assert_allclose(new, trained, rtol=1e-12)
    # 使わない列は無くてよい。
    assert result.predict(data.drop("z1"), "expected_latent").len() == 200
    assert result.predict(data.drop("x2"), "prob_selected").len() == 200


def test_new_data_columns_are_checked() -> None:
    data = _frame()
    result = _fit(data)
    with raises_error(ErrorCode.COLUMN_NOT_FOUND, argument="x_select"):
        result.predict(data.drop("z1"), "prob_selected")
    missing = data.with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL, argument="x", data_argument="new_data"
    ):
        result.predict(missing, "expected_latent")
    with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option="target"):
        result.predict(target="expected_observed")


def test_pred_table_counts_every_row() -> None:
    result = _fit(_frame())
    table = result.pred_table()
    assert sum(sum(row) for row in table) == result.n_obs
    assert sum(table[1]) == result.n_selected


@pytest.mark.parametrize("at", ["overall", "mean", "median"])
def test_marginal_effect_rows_follow_the_target(at: str) -> None:
    result = _fit(_frame())
    names = {
        target: result.marginal_effects(at, target).param_names
        for target in TARGETS
    }
    assert names == {
        "expected_latent": ["x1", "x2"],
        "expected_selected": ["x1", "x2", "z1"],
        "prob_selected": ["x1", "z1"],
    }
    cov_names, cov = result.marginal_effects_cov(at, "expected_selected")
    assert cov_names == names["expected_selected"]
    assert len(cov) == 3


@pytest.mark.parametrize("value", [None, float("nan")])
def test_y_must_be_present_on_selected_rows(value: float | None) -> None:
    data = _frame()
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
    data = _frame()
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
    data = _frame()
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
    data = _frame()
    bad = data.with_columns(
        x1=pl.when(_first_rows(data, True)).then(None).otherwise(pl.col("x1"))
    )
    with raises_error(
        ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS, column="x1", argument="x"
    ):
        _fit(bad)


def test_non_finite_x_is_rejected_even_on_unselected_rows() -> None:
    data = _frame()
    bad = data.with_columns(
        x2=pl.when(_first_rows(data, False))
        .then(float("inf"))
        .otherwise(pl.col("x2"))
    )
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="x2", argument="x"):
        _fit(bad)


@pytest.mark.parametrize("column", ["s", "z1"])
def test_selection_columns_must_have_no_nulls(column: str) -> None:
    data = _frame()
    bad = data.with_columns(
        pl.when(_first_rows(data, False))
        .then(None)
        .otherwise(pl.col(column))
        .alias(column)
    )
    with raises_error(ErrorCode.COLUMN_CONTAINS_NULL, column=column):
        _fit(bad)


def test_selection_indicator_values_are_checked() -> None:
    data = _frame().with_columns(pl.col("s").cast(pl.Float64))
    two = data.with_columns(
        s=pl.when(pl.int_range(pl.len()) == 0).then(2.0).otherwise(pl.col("s"))
    )
    with raises_error(ErrorCode.OUTCOME_NOT_BINARY, column="s", value=2.0):
        _fit(two)
    # `y`の欠損が指示と矛盾しないデータで、全行が同じ値の場合を確かめる。
    all_selected = data.with_columns(s=pl.lit(1.0), y=pl.col("y").fill_null(0))
    none_selected = data.with_columns(
        s=pl.lit(0.0), y=pl.lit(None, dtype=pl.Float64)
    )
    for constant in (all_selected, none_selected):
        with raises_error(ErrorCode.SELECTION_INDICATOR_CONSTANT, column="s"):
            _fit(constant)
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="s"):
        _fit(data.with_columns(pl.col("s").cast(pl.String)))


def test_exclusion_restriction_is_required() -> None:
    with raises_error(
        ErrorCode.EXCLUSION_RESTRICTION_MISSING,
        argument="x_select",
        other_argument="x",
    ):
        _fit(_frame(), x_select=["x2", "x1"])


@pytest.mark.parametrize(
    ("kwargs", "argument"),
    [({"x": []}, "x"), ({"x_select": []}, "x_select")],
)
def test_regressor_lists_must_not_be_empty(
    kwargs: dict, argument: str
) -> None:
    with raises_error(ErrorCode.ROLE_EMPTY, argument=argument):
        _fit(_frame(), **kwargs)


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
        _fit(_frame(), **kwargs)


def test_role_names_are_checked_within_each_list() -> None:
    with raises_error(ErrorCode.ROLE_DUPLICATE_COLUMN, argument="x_select"):
        _fit(_frame(), x_select=["z1", "z1"])
    const = _frame().with_columns(const=pl.lit(1.0))
    with raises_error(ErrorCode.INTERCEPT_NAME_COLLISION, argument="x_select"):
        _fit(const, x_select=["const", "z1"])


@pytest.mark.parametrize(
    ("option", "value"),
    [("estimator", "mle"), ("cov_type", "opg"), ("cov_type", "hac")],
)
def test_unavailable_option_values_are_rejected(
    option: str, value: str
) -> None:
    with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option=option):
        _fit(_frame(), **{option: value})


def test_cluster_options() -> None:
    data = _frame().with_columns(g=pl.int_range(pl.len()) % 15)
    result = _fit(data, cov_type="cluster", cluster="g")
    assert result.cov_type == "cluster"
    with raises_error(ErrorCode.CLUSTER_REQUIRED, setting="cov_type"):
        _fit(data, cov_type="cluster")
    with raises_error(ErrorCode.OPTION_UNUSED, option="cluster"):
        _fit(data, cluster="g")


@pytest.mark.parametrize("include_intercept", [True, False])
@pytest.mark.parametrize("cov_type", ["classical", "hc0"])
def test_restored_result_behaves_like_the_original(
    include_intercept: bool, cov_type: str
) -> None:
    """復元は`x`・`selected`・`x_select`を作り直すので、メソッドの値で比べる。"""
    data = _frame().with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    result = _fit(data, include_intercept=include_intercept, cov_type=cov_type)
    restored = pickle.loads(pickle.dumps(result))
    new_data = _frame()
    assert restored.pred_table() == result.pred_table()
    for target in TARGETS:
        assert restored.predict(target=target).equals(
            result.predict(target=target)
        )
        assert restored.predict(new_data, target).equals(
            result.predict(new_data, target)
        )
        for at in ["overall", "median"]:
            a = restored.marginal_effects(at, target)
            b = result.marginal_effects(at, target)
            assert a.effect == b.effect
            assert a.std_errors == b.std_errors


def test_an_empty_column_name_survives_pickling() -> None:
    data = _frame().rename({"x2": ""})
    result = _fit(data, x=["x1", ""])
    restored = pickle.loads(pickle.dumps(result))
    assert restored.predict().equals(result.predict())


def test_cov_type_and_intercept_options_reach_the_estimator() -> None:
    data = _frame()
    classical, hc0, hc1 = (
        _fit(data, cov_type=c) for c in ["classical", "hc0", "hc1"]
    )
    assert hc0.std_errors != classical.std_errors
    np.testing.assert_allclose(
        np.array(hc1.cov_params),
        np.array(hc0.cov_params) * 200 / (200 - 7),
        rtol=1e-12,
    )
    bare = _fit(data, include_intercept=False)
    assert bare.outcome_param_names == ["x1", "x2"]
    assert bare.selection_param_names == ["x1", "z1"]


def test_an_unconverged_first_stage_can_be_accepted() -> None:
    result = _fit(_frame(), max_iter=1, raise_on_non_convergence=False)
    assert result.converged is False
    assert result.n_iter == 1
    with raises_error(ErrorCode.NOT_CONVERGED, stage="SELECTION_EQUATION"):
        _fit(_frame(), max_iter=1)


def test_options_can_be_reassigned() -> None:
    options = _lib.HeckmanOptions()
    options.cov_type = "cluster"
    options.cluster = "g"
    options.include_intercept = False
    options.confidence_level = 0.9
    options.solver = "bfgs"
    options.max_iter = 50
    options.tol = 1e-7
    options.raise_on_non_convergence = False
    options.estimator = "TWO_STEP"
    assert repr(options) == (
        'HeckmanOptions(estimator="TWO_STEP", cov_type="cluster", '
        "include_intercept=False, confidence_level=0.9, "
        'cluster="g", solver="bfgs", max_iter=50, tol=1e-7, '
        "raise_on_non_convergence=False)"
    )
    with pytest.raises(TypeError):
        options.max_iter = True
