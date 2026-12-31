"""`residuals`と`predict()`は`polars.Series`を返し、名前は`augment()`の列名と同じ。

`list[float]`ではなく`Series`を返すことと、`Series`の名前・dtype・値が`augment()`で足される列と
揃っていることを、全手法で確かめる。
"""

from __future__ import annotations

import polars as pl
import pytest
from _dtype_helpers import make_frame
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

X = ["x1", "x2"]

# `residuals`を持つ手法。
RESIDUALS = {
    "OLS": lambda d: OLS(d, "y", X).fit(),
    "WLS": lambda d: WLS(d, "y", X, "w").fit(),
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

# `predict()`が1つの`Series`を返す手法 → `augment()`の列名。
PREDICTIONS = {
    "OLS": (lambda d: OLS(d, "y", X).fit(), "predicted"),
    "WLS": (lambda d: WLS(d, "y", X, "w").fit(), "predicted"),
    "Logit": (
        lambda d: Logit(d, "y01", X).fit(),
        "predicted_probability",
    ),
    "Probit": (
        lambda d: Probit(d, "y01", X).fit(),
        "predicted_probability",
    ),
    "Tobit": (
        lambda d: Tobit(d, "yc", X).fit(),
        "predicted_expected_observed",
    ),
    "Heckman": (
        lambda d: Heckman(d, "ys", X, "s", ["x1", "z"]).fit(),
        "predicted_expected_latent",
    ),
}

# `predict()`がカテゴリごとの`dict`を返す手法（順序モデル・多項ロジット）。
CATEGORICAL = {
    "MultinomialLogit": lambda d: MultinomialLogit(d, "yo", X).fit(),
    "OrderedLogit": lambda d: OrderedLogit(d, "yo", X).fit(),
    "OrderedProbit": lambda d: OrderedProbit(d, "yo", X).fit(),
}


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return make_frame()


@pytest.mark.parametrize("method", list(RESIDUALS))
def test_residuals_is_a_float_series_named_residuals(frame, method):
    res = RESIDUALS[method](frame)
    assert isinstance(res.residuals, pl.Series)
    assert res.residuals.name == "residuals"
    assert res.residuals.dtype == pl.Float64
    assert res.residuals.len() == res.n_obs == frame.height


@pytest.mark.parametrize("method", list(PREDICTIONS))
def test_predict_is_a_float_series_named_like_the_augment_column(
    frame, method
):
    fit, column = PREDICTIONS[method]
    res = fit(frame)
    new_data = frame.select(X).head(7)
    for predicted in (res.predict(), res.predict(new_data=new_data)):
        assert isinstance(predicted, pl.Series)
        assert predicted.name == column
        assert predicted.dtype == pl.Float64
    assert res.predict().len() == frame.height
    assert res.predict(new_data=new_data).len() == 7
    # `augment()`の列と同じ値・同じ名前。
    assert res.augment()[column].equals(res.predict())


@pytest.mark.parametrize("method", list(CATEGORICAL))
def test_categorical_predict_is_a_dict_of_series_named_like_augment(
    frame, method
):
    res = CATEGORICAL[method](frame)
    predicted = res.predict()
    assert list(predicted) == [str(code) for code in res.categories]
    augmented = res.augment()
    for key, series in predicted.items():
        assert isinstance(series, pl.Series)
        assert series.name == f"predicted_probability_{key}"
        assert series.dtype == pl.Float64
        assert series.len() == frame.height
        assert augmented[series.name].equals(series)
    # `pl.DataFrame(result.predict())`はカテゴリごとの列の表になる。
    assert pl.DataFrame(predicted).columns == list(predicted)


def test_tobit_predict_name_follows_target(frame):
    res = Tobit(frame, "yc", X).fit()
    for target in [
        "expected_latent",
        "prob_uncensored",
        "expected_uncensored",
    ]:
        assert res.predict(target=target).name == f"predicted_{target}"
        assert res.augment(target=target).columns[-1] == f"predicted_{target}"


def test_heckman_predict_name_follows_target(frame):
    res = Heckman(frame, "ys", X, "s", ["x1", "z"]).fit()
    for target in ["expected_selected", "prob_selected"]:
        assert res.predict(target=target).name == f"predicted_{target}"
        assert res.augment(target=target).columns[-1] == f"predicted_{target}"
