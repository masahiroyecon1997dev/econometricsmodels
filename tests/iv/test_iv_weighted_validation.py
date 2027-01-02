"""重み付き2SLS（`IVOptions.weight`）の入力・オプションの検証（`ValidationError`）。

成功パスと重みの定義から導かれる性質は`test_iv_weighted_api.py`。
"""

from __future__ import annotations

import polars as pl
import pytest
from _errors import raises_error
from _iv_weighted_helpers import (
    INSTRUMENTS,
    X_ENDOG,
    X_EXOG,
    fit_weighted_iv,
    weighted_iv_data,
)
from econometricsmodels import (
    IV,
    ErrorCode,
    IVOptions,
)


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    return weighted_iv_data()


# ── ValidationError（入力データ: 重み列） ────────────


def test_unknown_weight_column_is_rejected(data):
    with raises_error(ErrorCode.COLUMN_NOT_FOUND, column="nope"):
        fit_weighted_iv(data, weight="nope")


def test_non_numeric_weight_is_rejected(data):
    frame = data.with_columns(pl.Series("w", ["a", "b"] * (data.height // 2)))
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="w"):
        fit_weighted_iv(frame, weight="w")


def test_null_weight_is_rejected(data):
    n = data.height
    frame = data.with_columns(pl.Series("w", [1.0] * (n - 1) + [None]))
    with raises_error(ErrorCode.COLUMN_CONTAINS_NULL, column="w"):
        fit_weighted_iv(frame, weight="w")


def test_nan_weight_is_rejected(data):
    n = data.height
    frame = data.with_columns(pl.Series("w", [1.0] * (n - 1) + [float("nan")]))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="w"):
        fit_weighted_iv(frame, weight="w")


def test_infinite_weight_is_rejected(data):
    n = data.height
    frame = data.with_columns(pl.Series("w", [1.0] * (n - 1) + [float("inf")]))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="w"):
        fit_weighted_iv(frame, weight="w")


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_weight_is_rejected(data, bad):
    n = data.height
    frame = data.with_columns(
        pl.Series("w", [1.0] * (n - 1) + [bad]),
    )
    with raises_error(
        ErrorCode.WEIGHT_NOT_POSITIVE,
        column="w",
        argument="weight",
        data_argument="data",
        row=n - 1,
        value=bad,
    ):
        fit_weighted_iv(frame, weight="w")


def test_weight_equal_to_y_is_rejected(data):
    with raises_error(ErrorCode.ROLE_COLUMN_OVERLAP, column="y"):
        fit_weighted_iv(data, weight="y")


def test_weight_may_be_one_of_the_regressors(data):
    result = IV(
        data,
        "y",
        [*X_EXOG, "w"],
        X_ENDOG,
        INSTRUMENTS,
        options=IVOptions(weight="w"),
    ).fit()
    assert "w" in result.params


# ── ValidationError（入力データ: 観測数） ────────────


def test_smallest_weighted_sample_and_one_observation_fewer(data):
    # x_exogなし・切片あり・内生変数1個・操作変数1個なら、構造方程式は3係数ではなく2係数
    # （`const`・`q1`）、第一段階は2係数で、n=3が最小（残差の自由度が1）。
    tiny = data.select(["y", "q1", "z1", "w"]).head(3)

    def fit(frame: pl.DataFrame):
        return IV(
            frame, "y", [], ["q1"], ["z1"], options=IVOptions(weight="w")
        ).fit()

    assert fit(tiny).df_resid == 1
    with raises_error(ErrorCode.INSUFFICIENT_OBSERVATIONS):
        fit(tiny.head(2))


# ── ValidationError（オプション） ──────────────────────


@pytest.mark.parametrize("gmm_type", [None, "one_step", "iterated"])
def test_weight_with_gmm_is_rejected(data, gmm_type):
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="weight",
        condition='estimator in ("2sls", "liml", "kclass")',
    ):
        fit_weighted_iv(data, estimator="gmm", gmm_type=gmm_type, weight="w")


# ── ValidationError（c_stat()） ────────────────


def test_c_stat_is_rejected_for_a_weighted_fit(data):
    result = fit_weighted_iv(data, weight="w")
    with raises_error(ErrorCode.C_STATISTIC_WEIGHT_NOT_SUPPORTED):
        result.c_stat(variables=["q1"])
