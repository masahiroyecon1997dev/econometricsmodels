"""MultinomialLogitの`ValidationError`・`ComputationError`の境界。

全手法に共通の列・オプションの検査は`tests/cross_method/`が確かめるので、ここには多項ロジット
固有の被説明変数・基準カテゴリ・分離を置く。
"""

from __future__ import annotations

import _error_expectations as msgs
import polars as pl
import pytest
from _constants import DATA_DIR
from _errors import ErrorCode, raises_error
from econometricsmodels import MultinomialLogit, MultinomialLogitOptions

from benchmark.nonlinear.constants import MLE_SOLVERS

_Y = {"column": "y", "argument": "y", "data_argument": "data"}


def _frame(y: list) -> pl.DataFrame:
    n = len(y)
    return pl.DataFrame(
        {"y": y, "x1": [float(i * 37 % 101) / 50.0 - 1.0 for i in range(n)]}
    )


def _fit(data: pl.DataFrame, **options):
    return MultinomialLogit(
        data, "y", ["x1"], options=MultinomialLogitOptions(**options)
    ).fit()


# ── ValidationError（入力データ） ────────────────────────────────


def test_non_integer_outcome_is_rejected():
    data = _frame([0.0, 1.0, 2.5, 0.0, 1.0, 2.0])
    with raises_error(ErrorCode.OUTCOME_NOT_INTEGER, **_Y, row=2, value=2.5):
        _fit(data)


@pytest.mark.parametrize("n_categories", [2, 11])
def test_category_count_outside_3_to_10_is_rejected(n_categories):
    data = _frame([i % n_categories for i in range(5 * n_categories)])
    with raises_error(
        ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
        **_Y,
        n_categories=n_categories,
        min_categories=3,
        max_categories=10,
    ):
        _fit(data)


@pytest.mark.parametrize("n_categories", [3, 10])
def test_category_count_at_the_limits_is_accepted(n_categories):
    data = _frame([i % n_categories for i in range(60 * n_categories)])

    assert len(_fit(data).categories) == n_categories


def test_gap_in_the_codes_is_rejected():
    data = _frame([1, 2, 4] * 5)
    with raises_error(
        ErrorCode.OUTCOME_CATEGORIES_NOT_CONSECUTIVE,
        **_Y,
        missing=3,
        lowest=1,
        highest=4,
    ):
        _fit(data)


@pytest.mark.parametrize(
    "values",
    [
        ["a", "b", "c"] * 4,
        pl.Series(["a", "b", "c"] * 4, dtype=pl.Categorical),
    ],
    ids=["String", "Categorical"],
)
def test_string_outcome_is_rejected(values):
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="y"):
        _fit(_frame(values))


# ── ValidationError（predict()のnew_data） ──────────────────────


@pytest.mark.parametrize("method", ["predict", "augment"])
def test_new_data_without_a_regressor_is_rejected(method):
    res = _fit(_frame([0, 1, 2] * 20))
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x1",
        argument="x",
        data_argument="new_data",
    ):
        getattr(res, method)(new_data=pl.DataFrame({"z": [1.0]}))


# ── ValidationError（augment()） ─────────────────────────────────


def test_augment_reports_the_first_existing_column_and_adds_nothing():
    res = _fit(_frame([0, 1, 2] * 20))
    new_data = pl.DataFrame(
        {
            "x1": [0.5],
            "predicted_probability_2": [0.0],
            "predicted_probability_1": [0.0],
        }
    )
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_1"
    ):
        res.augment(new_data=new_data)


# ── ValidationError（オプション） ────────────────────────────────


@pytest.mark.parametrize("base_category", [-1, 3, 2**70])
def test_base_category_that_does_not_occur_is_rejected(base_category):
    data = _frame([0, 1, 2] * 10)
    with raises_error(
        ErrorCode.BASE_CATEGORY_NOT_IN_OUTCOME, **_Y, lowest=0, highest=2
    ):
        _fit(data, base_category=base_category)


def test_clusters_must_outnumber_the_slopes_of_every_category():
    """傾きは`(J-1) × 説明変数の数`。3カテゴリ・2列なら4なので、4グループは拒否し5グループは通る。"""
    n = 120
    data = _frame([i % 3 for i in range(n)]).with_columns(
        x2=pl.Series([float(i * 53 % 97) / 40.0 for i in range(n)]),
        g4=pl.Series([f"g{i % 4}" for i in range(n)]),
        g5=pl.Series([f"g{i % 5}" for i in range(n)]),
        g1=pl.lit("a"),
    )

    def fit(cluster: str):
        options = MultinomialLogitOptions(cov_type="cluster", cluster=cluster)
        return MultinomialLogit(data, "y", ["x1", "x2"], options=options).fit()

    with raises_error(ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES):
        fit("g4")
    assert fit("g5").cov_type == "cluster"
    with raises_error(ErrorCode.CLUSTER_COUNT_TOO_SMALL):
        fit("g1")


# ── ValidationError（marginal_effects()） ────────────────────────


def test_marginal_effects_unknown_at_is_rejected():
    res = _fit(_frame([0, 1, 1, 2, 0, 2] * 10))
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="at",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_AT,
    ):
        res.marginal_effects(at="bogus")


@pytest.mark.parametrize(
    ("confidence_level", "reported"),
    [(0.0, 0.0), (1.0, 1.0), (-0.1, -0.1), (float("nan"), "nan")],
)
def test_marginal_effects_confidence_level_out_of_range_is_rejected(
    confidence_level, reported
):
    """非有限の値は`params`では文字列になる。"""
    res = _fit(_frame([0, 1, 1, 2, 0, 2] * 10))
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=reported):
        res.marginal_effects(confidence_level=confidence_level)


# ── ComputationError ─────────────────────────────────────────────


def test_non_convergence_raises_or_returns_the_last_iterate():
    data = _frame([0, 1, 1, 2, 0, 2] * 10)
    with raises_error(
        ErrorCode.NOT_CONVERGED, n_iter=1, iter_option="max_iter"
    ):
        _fit(data, max_iter=1)

    res = _fit(data, max_iter=1, raise_on_non_convergence=False)

    assert (res.converged, res.n_iter) == (False, 1)


def _separated() -> pl.DataFrame:
    """`x1`の区間でカテゴリが決まる（完全分離）。"""
    x1 = [i / 10 for i in range(60)]
    return pl.DataFrame({"y": [i // 20 for i in range(60)], "x1": x1})


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_complete_separation_is_reported(solver):
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        _fit(_separated(), solver=solver, max_iter=200)


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_collinear_columns_are_reported_with_every_solver(solver):
    data = _frame([0, 1, 2] * 20).with_columns(x2=pl.col("x1"))
    options = MultinomialLogitOptions(solver=solver)
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x2"]):
        MultinomialLogit(data, "y", ["x1", "x2"], options=options).fit()


def test_separation_returns_unconverged_results_when_not_raising():
    res = _fit(_separated(), raise_on_non_convergence=False, max_iter=100)

    assert not res.converged


def test_quasi_complete_separation_is_reported_and_a_near_miss_is_not():
    """ダミーが1の行が1つのカテゴリだけなら推定できず、別のカテゴリが1件ずつあれば推定できる。"""
    n = 90
    dummy = [float(i < 9) for i in range(n)]
    y = [2 if i < 9 else i % 3 for i in range(n)]
    data = _frame(y).with_columns(d=pl.Series(dummy))
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        MultinomialLogit(data, "y", ["d", "x1"]).fit()

    near_miss = data.with_columns(y=pl.Series([0, 1, *y[2:]]))
    assert MultinomialLogit(near_miss, "y", ["d", "x1"]).fit().converged


@pytest.mark.parametrize(
    ("scenario", "code"),
    [
        ("perfect_multicollinearity", ErrorCode.DESIGN_MATRIX_SINGULAR),
        ("complete_separation", ErrorCode.SEPARATION_DETECTED),
        ("quasi_complete_separation", ErrorCode.SEPARATION_DETECTED),
    ],
)
def test_frozen_error_scenarios_raise(scenario, code):
    """参照値との照合に使わない凍結データは、想定したエラーになる。"""
    data = pl.read_csv(DATA_DIR / f"multinomial_logit_{scenario}.csv")
    x = [c for c in data.columns if c != "y"]
    with raises_error(code):
        MultinomialLogit(data, "y", x).fit()
