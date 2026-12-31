"""新しいデータの`x_j β_j`がオーバーフローしても、`predict()`が正しい値を返す
ことのテスト（`predict()`を持つ全手法）。

新しいデータは有限でさえあれば受け付けるので、2項が`+inf`と`-inf`に溢れて
足すと`NaN`になる行でも、真の`x'β`（有理数で求める）に対応する予測値を返す。
部分和だけが溢れる場合などの足し方の検査は`engine/src/shared/design_matrix.rs`。
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from _tolerances import TOLERANCES
from econometricsmodels import (
    OLS,
    WLS,
    Heckman,
    Logit,
    MultinomialLogit,
    OrderedLogit,
    OrderedProbit,
    Probit,
    Tobit,
)

TOL = TOLERANCES["predict_overflow"]
X = ["a", "c"]
HUGE = 1e308
# 2行は`x'β`の符号が逆になる。
NEW_DATA = pl.DataFrame({"a": [HUGE, -HUGE], "c": [-HUGE, HUGE]})


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    """傾きが2本とも約10になるデータ（`x_j β_j`が溢れ、差は表せる大きさ）。"""
    rng = np.random.default_rng(0)
    a, c = rng.normal(size=900), rng.normal(size=900)
    latent = a + c + rng.logistic(size=900)
    return pl.DataFrame(
        {
            "a": a / 10,
            "c": c / 10,
            "y": latent,
            "binary": (latent > 0).astype(int),
            "censored": np.maximum(latent, 0.0),
            "ordered": np.digitize(latent, [-1.0, 1.0]) + 1,
            "weight": np.ones(900),
        }
    )


def _exact_linear_predictors(params: dict[str, float]) -> list[float]:
    """`NEW_DATA`の各行の`x'β`（有理数で足してから`float`に丸める）。"""
    assert min(params[name] for name in X) > 2.0, (
        "premise: x_j * β_j overflows"
    )
    constant = Fraction(params.get("const", 0.0))
    return [
        float(
            constant
            + sum(Fraction(row[name]) * Fraction(params[name]) for name in X)
        )
        for row in NEW_DATA.iter_rows(named=True)
    ]


@pytest.mark.parametrize(
    ("fit", "predict_options"),
    [
        pytest.param(lambda d: OLS(d, "y", X).fit(), {}, id="OLS"),
        pytest.param(lambda d: WLS(d, "y", X, "weight").fit(), {}, id="WLS"),
        # Tobitの`x'β`そのものは`expected_latent`。
        pytest.param(
            lambda d: Tobit(d, "censored", X).fit(),
            {"target": "expected_latent"},
            id="Tobit",
        ),
    ],
)
def test_linear_prediction_survives_overflowing_terms(
    data: pl.DataFrame, fit: Callable, predict_options: dict[str, str]
) -> None:
    res = fit(data)
    expected = _exact_linear_predictors(res.params)
    predicted = res.predict(new_data=NEW_DATA, **predict_options).to_list()
    np.testing.assert_allclose(predicted, expected, **TOL)


@pytest.mark.parametrize("model", [Logit, Probit])
def test_binary_probability_survives_overflowing_terms(
    data: pl.DataFrame, model: type
) -> None:
    res = model(data, "binary", X).fit()
    expected = [float(v > 0) for v in _exact_linear_predictors(res.params)]
    assert res.predict(new_data=NEW_DATA).to_list() == expected


def test_heckman_latent_prediction_survives_overflowing_terms(
    data: pl.DataFrame,
) -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(size=data.height)
    selected = z + rng.normal(size=data.height) > -0.5
    frame = data.with_columns(
        pl.Series("s", selected), pl.Series("z", z)
    ).with_columns(ys=pl.when(pl.col("s")).then(pl.col("y")))
    res = Heckman(frame, "ys", X, "s", ["a", "z"]).fit()
    expected = _exact_linear_predictors(res.params["outcome"])
    predicted = res.predict(new_data=NEW_DATA).to_list()
    np.testing.assert_allclose(predicted, expected, **TOL)


def test_multinomial_probabilities_survive_overflowing_terms(
    data: pl.DataFrame,
) -> None:
    """線形予測子が`f64`の範囲を超える行は、最大のカテゴリの確率が1（基準は係数0）。"""
    res = MultinomialLogit(data, "ordered", X).fit()
    exact = [_exact_linear_predictors(res.params[code]) for code in res.params]
    base = str(res.base_category)
    codes = list(res.params)
    predicted = res.predict(new_data=NEW_DATA)
    for row in range(NEW_DATA.height):
        values = {base: 0} | {c: exact[i][row] for i, c in enumerate(codes)}
        largest = max(values, key=values.__getitem__)
        for code, series in predicted.items():
            assert series[row] == float(code == largest), (row, code)


@pytest.mark.parametrize("model", [OrderedLogit, OrderedProbit])
def test_category_probabilities_survive_overflowing_terms(
    data: pl.DataFrame, model: type
) -> None:
    res = model(data, "ordered", X).fit()
    positive = [v > 0 for v in _exact_linear_predictors(res.params)]
    assert {
        key: series.to_list()
        for key, series in res.predict(new_data=NEW_DATA).items()
    } == {
        "1": [float(not p) for p in positive],
        "2": [0.0, 0.0],
        "3": [float(p) for p in positive],
    }
