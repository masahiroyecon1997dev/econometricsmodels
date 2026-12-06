"""`augment()`が付ける`residuals`の列。

- OLS・WLS: 学習データ（`new_data=None`）では`predicted`の後ろに`residuals`を付ける。`new_data`を
  指定したときは付けない（`new_data`に`y`があっても同じ）。
- IV・FEIV・FE・RE: `residuals`だけを付ける（予測値が無い）。
- どの手法も、元データに`residuals`の列があれば黙って上書きせず`ValidationError`にする。
- FE・REは`augment()`のために元データを保持するので、pickleの往復の後も使える。
"""

from __future__ import annotations

import copy
import pickle

import polars as pl
import pytest
from _dtype_helpers import make_frame
from _errors import raises_error
from econometricsmodels import FE, FEIV, IV, OLS, RE, WLS
from econometricsmodels.error_codes import ErrorCode

X = ["x1", "x2"]

# 学習データの`augment()`が`residuals`だけを付ける手法。
RESIDUALS_ONLY = {
    "IV": lambda d: IV(
        d, "y", x_endog=["x1"], x_exog=["x2"], instruments=["z", "z2"]
    ).fit(),
    "FE": lambda d: FE(d, "y", X, ["entity"]).fit(),
    "FEIV": lambda d: FEIV(
        d,
        "y",
        x_endog=["x1"],
        x_exog=["x2"],
        instruments=["z", "z2"],
        effects=["entity"],
    ).fit(),
    "RE": lambda d: RE(d, "y", X, ["entity"]).fit(),
}

# `predicted`の後ろに`residuals`を付ける手法。
WITH_PREDICTED = {
    "OLS": lambda d: OLS(d, "y", X).fit(),
    "WLS": lambda d: WLS(d, "y", X, "w").fit(),
}

ALL = {**RESIDUALS_ONLY, **WITH_PREDICTED}


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return make_frame()


@pytest.mark.parametrize("method", list(RESIDUALS_ONLY))
def test_augment_appends_only_the_residuals(frame, method):
    res = RESIDUALS_ONLY[method](frame)
    augmented = res.augment()
    assert augmented.columns == [*frame.columns, "residuals"]
    assert augmented.select(frame.columns).equals(frame)
    assert augmented["residuals"].equals(res.residuals)
    assert augmented["residuals"].dtype == pl.Float64


@pytest.mark.parametrize("method", list(WITH_PREDICTED))
def test_ols_and_wls_append_residuals_after_the_prediction(frame, method):
    res = WITH_PREDICTED[method](frame)
    augmented = res.augment()
    assert augmented.columns == [*frame.columns, "predicted", "residuals"]
    assert augmented["predicted"].equals(res.predict())
    assert augmented["residuals"].equals(res.residuals)
    # `y = predicted + residuals`（OLSとWLSの残差は元のスケール）。
    assert (augmented["predicted"] + augmented["residuals"]).to_list() == (
        pytest.approx(frame["y"].to_list(), rel=1e-10)
    )


@pytest.mark.parametrize("method", list(WITH_PREDICTED))
def test_no_residuals_column_with_new_data_even_if_it_has_y(frame, method):
    res = WITH_PREDICTED[method](frame)
    new_data = frame.select("y", *X).head(7)
    augmented = res.augment(new_data=new_data)
    assert augmented.columns == [*new_data.columns, "predicted"]
    assert augmented["predicted"].equals(res.predict(new_data=new_data))


@pytest.mark.parametrize("method", list(WITH_PREDICTED))
def test_a_residuals_column_in_new_data_is_left_alone(frame, method):
    """`new_data`では`residuals`を足さないので、同じ名前の列があっても衝突しない。"""
    res = WITH_PREDICTED[method](frame)
    new_data = frame.select(*X).head(5).with_columns(residuals=pl.lit(1.0))
    augmented = res.augment(new_data=new_data)
    assert augmented["residuals"].to_list() == [1.0] * 5


@pytest.mark.parametrize("method", list(ALL))
def test_source_column_named_residuals_is_rejected(frame, method):
    colliding = frame.with_columns(residuals=pl.lit(0.0))
    res = ALL[method](colliding)
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="residuals"):
        res.augment()


@pytest.mark.parametrize("method", ["FE", "RE", "FEIV", "IV"])
def test_augment_survives_pickle_and_copy(frame, method):
    res = RESIDUALS_ONLY[method](frame)
    for clone in (pickle.loads(pickle.dumps(res)), copy.deepcopy(res)):
        assert clone.augment().equals(res.augment())


def test_feiv_first_stage_results_can_be_augmented(frame):
    res = RESIDUALS_ONLY["FEIV"](frame)
    first_stage = res.first_stage()["x1"]
    augmented = first_stage.augment()
    assert augmented.columns == [*frame.columns, "residuals"]
    assert augmented["residuals"].equals(first_stage.residuals)
    # 複製した第一段階もpickleの往復の後に使える。
    clone = pickle.loads(pickle.dumps(res))
    assert clone.first_stage()["x1"].augment().equals(augmented)
