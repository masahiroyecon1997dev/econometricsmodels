"""説明変数の平均が標準偏差より桁違いに大きいときの限界効果（Logit・Probit・Tobit・順序モデル・
多項ロジット・Heckman）、Heckmanの`fit()`の結果、OLS・WLSの`augment(interval=...)`の区間。

切片（順序モデルは閾値）のあるモデルは、説明変数に定数を足しても同じモデルで、限界効果と
その共分散は変わらない。元の尺度の係数の共分散は切片の分散が平均の2乗で大きくなるので、そこから
デルタ法`J V Jᵀ`を作ると桁落ちする（平均が標準偏差の`1e9`倍の列で標準誤差が`nan`になる）。
限界効果を標準化した座標で求めていることを、平均0の列の結果との一致で確かめる。Heckmanのtwo-stepは
`fit()`の共分散にも`γ`の共分散との2次形式があるので、係数の標準誤差とWald統計量も比べる。
OLS・WLSの区間は分散`x0'Vx0`が同じ桁落ちをするので、区間の幅を比べる（定数の列を`x`に入れた
切片なしのモデルも、定数を足しても同じモデル）。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close, assert_cov_params_close
from _tolerances import TOLERANCES
from econometricsmodels import (
    OLS,
    WLS,
    Heckman,
    HeckmanOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    Tobit,
    TobitOptions,
    WLSOptions,
)

from benchmark.nonlinear.constants import MLE_COV_TYPES

N = 500
X = ["x1", "x2"]
TOL = TOLERANCES["large_offset"]
# 説明変数に足す定数と、そのときの許容誤差。
OFFSETS = [(2**20, TOL["rtol_2_20"]), (2**30, TOL["rtol_2_30"])]


def _data() -> pl.DataFrame:
    """`x1`・`x2`は`1/64`の倍数なので、`2**30`以下の整数を足しても丸めが入らない
    （結果の差が、入力の丸めではなく推定と限界効果の計算だけから来る）。"""
    rng = np.random.default_rng(1)
    x1, x2, u = rng.normal(size=(3, N))
    x1, x2 = np.round(x1 * 64) / 64, np.round(x2 * 64) / 64
    latent = 0.3 + 0.6 * x1 + 0.9 * x2 + u
    outcome = 1.0 + 0.7 * x1 + 0.6 * u + 0.8 * rng.normal(size=N)
    return pl.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "binary": (latent > 0).astype(np.int64),
            "censored": np.maximum(latent, 0.0),
            "category": np.digitize(latent, [-0.5, 0.7]),
            "group": np.arange(N) % 25,
            "continuous": latent,
            "one": np.ones(N),
            "time": np.arange(N),
            "weight": 1.0 + np.arange(N) % 4,
            "selected": (latent > 0).astype(np.int64),
            "outcome": np.where(latent > 0, outcome, np.nan),
        }
    ).with_columns(pl.col("outcome").fill_nan(None))


def _options(options_class, cov_type: str):
    cluster = "group" if cov_type == "cluster" else None
    return options_class(cov_type=cov_type, cluster=cluster)


# (手法, 被説明変数, Options, `marginal_effects`の`target`)
MODELS = {
    "logit": (Logit, "binary", LogitOptions, None),
    "probit": (Probit, "binary", ProbitOptions, None),
    "tobit-observed": (Tobit, "censored", TobitOptions, "expected_observed"),
    "tobit-latent": (Tobit, "censored", TobitOptions, "expected_latent"),
    "tobit-uncensored": (
        Tobit,
        "censored",
        TobitOptions,
        "expected_uncensored",
    ),
    "tobit-prob": (Tobit, "censored", TobitOptions, "prob_uncensored"),
    "ordered_logit": (OrderedLogit, "category", OrderedLogitOptions, None),
    "ordered_probit": (OrderedProbit, "category", OrderedProbitOptions, None),
    "multinomial_logit": (
        MultinomialLogit,
        "category",
        MultinomialLogitOptions,
        None,
    ),
}


def _effects(res, at: str, target: str | None):
    kwargs = {"at": at} if target is None else {"at": at, "target": target}
    return res.marginal_effects(**kwargs), res.marginal_effects_cov(**kwargs)


def _assert_same_rows(rows, ref_rows, label: str, rtol: float) -> None:
    assert len(rows) == len(ref_rows) > 0, label
    for row, ref_row in zip(rows, ref_rows):
        assert row["param_name"] == ref_row["param_name"], label
        # p値はz値の2乗倍に誤差が増幅されるので、z値で確かめる。
        for key in ("effect", "std_error", "test_stat"):
            assert_close(
                row[key],
                ref_row[key],
                f"{label}/{key}",
                rtol=rtol,
                atol=0.0,
            )
        # 区間の端は0に近いことがあるので、標準誤差を尺度にする。
        for key in ("conf_lower", "conf_upper"):
            assert_close(
                row[key],
                ref_row[key],
                f"{label}/{key}",
                rtol=0.0,
                atol=rtol * ref_row["std_error"],
            )


def _assert_same_effects(ours, ref, label: str, rtol: float) -> None:
    _assert_same_rows(ours[0], ref[0], label, rtol)
    assert_cov_params_close(ours[1], ref[1], label, rtol=rtol)


# ── 限界効果（Logit・Probit・Tobit・順序モデル・多項ロジット） ──


@pytest.mark.parametrize("cov_type", MLE_COV_TYPES)
@pytest.mark.parametrize("model", list(MODELS))
def test_marginal_effects_do_not_depend_on_the_offset_of_a_regressor(
    model: str, cov_type: str
) -> None:
    cls, y, options_class, target = MODELS[model]
    data = _data()

    def fit(frame: pl.DataFrame):
        options = _options(options_class, cov_type)
        return cls(frame, y, X, options=options).fit()

    reference = fit(data)
    for offset, rtol in OFFSETS:
        shifted = fit(
            data.with_columns(pl.col("x1") - offset, pl.col("x2") + offset)
        )
        for at in ("overall", "mean", "median"):
            _assert_same_effects(
                _effects(shifted, at, target),
                _effects(reference, at, target),
                f"{model}/{cov_type}/{offset}/{at}",
                rtol,
            )


# ── Heckman（`fit()`の結果と限界効果） ──


HECKMAN_TARGETS = ["expected_latent", "expected_selected", "prob_selected"]
# `opg`はMLEだけが受け付ける。
HECKMAN_CASES = [
    (estimator, cov_type)
    for estimator in ("two_step", "mle")
    for cov_type in MLE_COV_TYPES
    if (estimator, cov_type) != ("two_step", "opg")
]


@pytest.mark.parametrize(("estimator", "cov_type"), HECKMAN_CASES)
def test_heckman_does_not_depend_on_the_offset_of_a_regressor(
    estimator: str, cov_type: str
) -> None:
    """選択式だけの`x2`と、両方の式の`x1`に定数を足す。`x1`は`2**20`にとどめる（2段目とMLEの初期値は
    元の尺度の`x`のランクを検査するので、`2**30`を足すと特異として拒否される）。"""
    data = _data()

    def fit(frame: pl.DataFrame):
        cluster = "group" if cov_type == "cluster" else None
        options = HeckmanOptions(
            estimator=estimator, cov_type=cov_type, cluster=cluster
        )
        return Heckman(
            frame, "outcome", ["x1"], "selected", X, options=options
        ).fit()

    def slope_rows(res) -> dict[tuple[str, str], float]:
        return {
            (row["equation"], row["param_name"]): row["std_error"]
            for row in res.params_table()
            if row["param_name"] != "const"
        }

    reference = fit(data)
    for offset, rtol in OFFSETS:
        shifted = fit(
            data.with_columns(pl.col("x2") + offset, pl.col("x1") - 2**20)
        )

        label = f"{estimator}/{cov_type}/{offset}"
        ours, ref = slope_rows(shifted), slope_rows(reference)
        assert ours.keys() == ref.keys(), label
        for key in ref:
            assert_close(
                ours[key], ref[key], f"{label}/{key}", rtol=rtol, atol=0.0
            )
        assert_close(
            shifted.wald_statistic,
            reference.wald_statistic,
            f"{label}/wald",
            rtol=rtol,
            atol=0.0,
        )
        for target in HECKMAN_TARGETS:
            for at in ("overall", "mean", "median"):
                _assert_same_effects(
                    _effects(shifted, at, target),
                    _effects(reference, at, target),
                    f"{label}/{target}/{at}",
                    rtol,
                )


# ── OLS・WLS（`augment(interval=...)`の区間の幅） ──


# `fit()`が受け付ける設計の範囲（列を揃えた条件数`5e7`）に収まる定数。
LINEAR_OFFSETS = [(2**20, TOL["rtol_2_20"]), (2**24, TOL["rtol_2_24"])]
INTERVAL_CASES = [
    ("classical", "confidence"),
    ("classical", "prediction"),
    ("hc1", "confidence"),
    ("hc3", "confidence"),
    ("cluster", "confidence"),
    ("hac", "confidence"),
]


@pytest.mark.parametrize("include_intercept", [True, False])
@pytest.mark.parametrize(("cov_type", "interval"), INTERVAL_CASES)
@pytest.mark.parametrize("model", ["ols", "wls"])
def test_interval_width_does_not_depend_on_the_offset_of_a_regressor(
    model: str, cov_type: str, interval: str, include_intercept: bool
) -> None:
    data = _data()
    x = X if include_intercept else ["one", *X]
    options_class = OLSOptions if model == "ols" else WLSOptions
    options = options_class(
        cov_type=cov_type,
        cluster="group" if cov_type == "cluster" else None,
        hac_time="time" if cov_type == "hac" else None,
        include_intercept=include_intercept,
    )

    def width(frame: pl.DataFrame) -> np.ndarray:
        if model == "ols":
            res = OLS(frame, "continuous", x, options=options).fit()
        else:
            res = WLS(frame, "continuous", x, "weight", options=options).fit()
        columns = res.augment(interval=interval)
        return (columns["upper"] - columns["lower"]).to_numpy()

    reference = width(data)
    for offset, rtol in LINEAR_OFFSETS:
        shifted = width(data.with_columns(pl.col("x2") + offset))
        error = np.max(np.abs(shifted - reference) / reference)
        assert error <= rtol, f"{offset}: relative error {error:.1e}"
