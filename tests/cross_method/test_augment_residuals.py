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
from _assertions import assert_dict_close, indexed
from _dtype_helpers import make_frame
from _errors import raises_error
from _tolerances import TOLERANCES
from econometricsmodels import (
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    Heckman,
    Logit,
    MultinomialLogit,
    OrderedLogit,
    OrderedProbit,
    Probit,
    Tobit,
)
from econometricsmodels.error_codes import ErrorCode

_TOL = TOLERANCES["augment_residuals"]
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

# `predicted`の前に`residuals`を付ける手法。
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
def test_ols_and_wls_prepend_residuals_to_the_prediction(frame, method):
    res = WITH_PREDICTED[method](frame)
    augmented = res.augment()
    assert augmented.columns == [*frame.columns, "residuals", "predicted"]
    assert augmented["predicted"].equals(res.predict())
    assert augmented["residuals"].equals(res.residuals)
    # `y = predicted + residuals`（OLSとWLSの残差は元のスケール）。
    # `y`が0に近い行でも比べられるよう、絶対誤差も許す（丸め誤差の大きさは`y`のスケール程度）。
    assert_dict_close(
        indexed(augmented["predicted"] + augmented["residuals"]),
        indexed(frame["y"]),
        "predicted + residuals",
        rtol=_TOL["rtol"],
        atol=_TOL["atol"],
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


# 残差の列を付けない手法（残差の定義が複数あり、`residuals`プロパティも無い）。
NO_RESIDUALS = {
    "Logit": lambda d: Logit(d, "y01", X).fit(),
    "Probit": lambda d: Probit(d, "y01", X).fit(),
    "Tobit": lambda d: Tobit(d, "yc", X).fit(),
    "Heckman": lambda d: Heckman(d, "ys", X, "s", ["x1", "z"]).fit(),
    "MultinomialLogit": lambda d: MultinomialLogit(d, "yo", X).fit(),
    "OrderedLogit": lambda d: OrderedLogit(d, "yo", X).fit(),
    "OrderedProbit": lambda d: OrderedProbit(d, "yo", X).fit(),
}


@pytest.mark.parametrize("method", list(NO_RESIDUALS))
def test_other_models_do_not_append_residuals(frame, method):
    res = NO_RESIDUALS[method](frame)
    assert "residuals" not in res.augment().columns
    assert not hasattr(res, "residuals")


@pytest.mark.parametrize("method", list(RESIDUALS_ONLY))
def test_residuals_only_models_take_no_new_data(frame, method):
    """予測値が無いので`new_data`を受け取らない（学習データだけに付ける）。"""
    res = RESIDUALS_ONLY[method](frame)
    with pytest.raises(TypeError):
        res.augment(new_data=frame)


def test_iv_first_stage_results_keep_the_source_data(frame):
    """IVの`first_stage()`は`fit()`に渡したデータを保持し、`new_data`なしの`augment()`は
    予測値と残差の列を付ける。`new_data`ありは予測値の列だけを付ける（`new_data`では
    残差を付けない）。
    """
    res = RESIDUALS_ONLY["IV"](frame)
    first_stage = res.first_stage()["x1"]
    own = first_stage.augment()
    assert own.columns[-2:] == ["residuals", "predicted"]
    assert own.select(frame.columns).equals(frame)
    augmented = first_stage.augment(new_data=frame.select("x2", "z", "z2"))
    assert augmented.columns[-1] == "predicted"
    assert "residuals" not in augmented.columns


def test_feiv_first_stage_of_every_endogenous_variable(frame):
    """内生変数が複数なら、第一段階ごとに自分の残差の列を付ける。衝突は拒否する。"""
    res = FEIV(
        frame,
        "y",
        x_exog=[],
        x_endog=["x1", "x2"],
        instruments=["z", "z2"],
        effects=["entity"],
    ).fit()
    first_stage = res.first_stage()
    assert list(first_stage) == ["x1", "x2"]
    augmented = [first_stage[name].augment() for name in first_stage]
    for name, frame_with in zip(first_stage, augmented, strict=True):
        assert frame_with["residuals"].equals(first_stage[name].residuals)
    # 2つの第一段階の残差は別の値
    assert not augmented[0]["residuals"].equals(augmented[1]["residuals"])
    colliding = frame.with_columns(residuals=pl.lit(0.0))
    refit = FEIV(
        colliding,
        "y",
        x_exog=[],
        x_endog=["x1", "x2"],
        instruments=["z", "z2"],
        effects=["entity"],
    ).fit()
    for name in refit.first_stage():
        with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="residuals"):
            refit.first_stage()[name].augment()
