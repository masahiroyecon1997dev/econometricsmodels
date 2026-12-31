"""Windmeijer（2005）補正（`FEIVOptions(windmeijer=True)`）の構造・API・バリデーション。

数値の外部照合は`test_fe_iv_gmm_windmeijer_crosscheck.py`（`plm::pgmm`）が担う。ここは、補正が分散だけを
変えること、丸識別で補正が0になること、within変換した列のnumpyオラクルとの一致、使えない組み合わせが
`ValidationError`になることを確かめる。
"""

from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_dict_differs,
)
from _errors import raises_error
from _tolerances import TOLERANCES
from _windmeijer_oracle import windmeijer_covariance
from econometricsmodels import FEIV, ErrorCode, FEIVOptions

_TOL = TOLERANCES["fe_iv_gmm_windmeijer"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_dict_close = partial(assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

_WINDMEIJER_CONDITION = (
    'estimator="gmm", gmm_type="two_step" and '
    'gmm_weight_type in ("robust", "cluster")'
)

# 補正が定義される（重み, 重みに対応する`cov_type`）と、その共用のオプション。
MATCHING = [
    ("robust", "hc1", {}),
    ("cluster", "cluster", {"cluster": "id"}),
]
MATCHING_IDS = ["robust-hc1", "cluster"]

N_ENTITIES = 25
N_PERIODS = 6


def _panel(seed: int = 11) -> pl.DataFrame:
    """内生変数1個・除外操作変数2本・外生変数1個の不均衡でないパネル（不均一分散の誤差）。"""
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(N_ENTITIES), N_PERIODS)
    n = len(ids)
    alpha = rng.normal(size=N_ENTITIES)[ids]
    z = rng.normal(size=(n, 2)) + 0.5 * alpha[:, None]
    x = rng.normal(size=n) + 0.3 * alpha
    v = rng.normal(size=n)
    endog = z @ [0.8, 0.5] + 0.4 * x + v + alpha
    error = (0.5 + np.abs(z[:, 0])) * (0.6 * v + rng.normal(size=n))
    y = 1.5 * endog + 0.5 * x + alpha + error
    return pl.DataFrame(
        {
            "y": y,
            "x": x,
            "endog": endog,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "id": ids,
        }
    )


def _fit(df: pl.DataFrame, options: FEIVOptions, *, instruments=None):
    return FEIV(
        df,
        y="y",
        x_exog=["x"],
        x_endog=["endog"],
        instruments=instruments or ["z1", "z2"],
        effects=["id"],
        options=options,
    ).fit()


def _options(weight: str, cov_type: str, extra: dict, **kwargs) -> FEIVOptions:
    return FEIVOptions(
        estimator="gmm",
        gmm_type="two_step",
        gmm_weight_type=weight,
        cov_type=cov_type,
        **extra,
        **kwargs,
    )


# ── 成功パス・API ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_changes_only_the_covariance(weight, cov_type, extra):
    df = _panel()
    plain = _fit(df, _options(weight, cov_type, extra))
    corrected = _fit(df, _options(weight, cov_type, extra, windmeijer=True))

    assert plain.windmeijer is False
    assert corrected.windmeijer is True
    assert corrected.params == plain.params
    assert corrected.overid_statistic == plain.overid_statistic
    assert corrected.overid_p_value == plain.overid_p_value
    assert corrected.r_squared_within == plain.r_squared_within
    assert corrected.wu_hausman_statistic == plain.wu_hausman_statistic
    assert corrected.weak_instrument_f_statistics == (
        plain.weak_instrument_f_statistics
    )
    assert corrected.n_clusters == plain.n_clusters
    assert corrected.stat_dist == "normal"
    assert_dict_differs(
        corrected.std_errors,
        plain.std_errors,
        f"{weight}/{cov_type}/std_errors",
        min_rel=_TOL["min_rel_windmeijer_effect"],
    )
    assert corrected.wald_statistic != plain.wald_statistic
    for name in corrected.param_names:
        _close(
            corrected.std_errors[name] ** 2,
            corrected.cov_params[name][name],
            f"{weight}/{cov_type}/{name}",
        )


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_is_zero_when_just_identified(weight, cov_type, extra):
    df = _panel()
    plain = _fit(df, _options(weight, cov_type, extra), instruments=["z1"])
    corrected = _fit(
        df,
        _options(weight, cov_type, extra, windmeijer=True),
        instruments=["z1"],
    )
    _dict_close(corrected.std_errors, plain.std_errors, f"{weight}/{cov_type}")
    assert_cov_params_close(
        corrected.cov_params,
        plain.cov_params,
        f"{weight}/{cov_type}",
        rtol=_TOL["rtol"],
    )
    _close(
        corrected.wald_statistic,
        plain.wald_statistic,
        f"{weight}/{cov_type}/wald",
    )


def test_windmeijer_is_false_for_2sls():
    res = _fit(_panel(), FEIVOptions())
    assert res.windmeijer is False


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_result_survives_pickle(weight, cov_type, extra):
    res = _fit(_panel(), _options(weight, cov_type, extra, windmeijer=True))
    restored = pickle.loads(pickle.dumps(res))
    assert restored.windmeijer is True
    assert restored.std_errors == res.std_errors
    assert restored.c_stat(instruments=["z2"]) == res.c_stat(
        instruments=["z2"]
    )


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_does_not_change_the_c_statistic(weight, cov_type, extra):
    df = _panel()
    plain = _fit(df, _options(weight, cov_type, extra))
    corrected = _fit(df, _options(weight, cov_type, extra, windmeijer=True))
    assert corrected.c_stat(instruments=["z2"]) == plain.c_stat(
        instruments=["z2"]
    )


# ── numpyオラクルとの照合 ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_matches_the_numpy_oracle(weight, cov_type, extra):
    df = _panel()
    res = _fit(df, _options(weight, cov_type, extra, windmeijer=True))

    ids = df["id"].to_numpy()
    values = df.select("y", "x", "endog", "z1", "z2").to_numpy()
    means = np.stack(
        [values[ids == g].mean(axis=0) for g in range(N_ENTITIES)]
    )
    tilde = values - means[ids]
    y, x, z = tilde[:, 0], tilde[:, 1:3], tilde[:, [1, 3, 4]]
    n, k = x.shape
    # オラクルの`hc0`は小標本補正なし、`cluster`はIVの補正`(n-1)/(n-k)`なので、FEIVの定義に直す
    # （個体でクラスターした1-wayの`K`は`k + 1`）。
    if cov_type == "hc1":
        oracle = windmeijer_covariance(y, x, z, weight, "hc0")
        factor = n / (n - k - N_ENTITIES)
    else:
        oracle = windmeijer_covariance(y, x, z, weight, "cluster", groups=ids)
        factor = (n - k) / (n - k - 1)
    expected = {
        a: {b: factor * oracle[i, j] for j, b in enumerate(res.param_names)}
        for i, a in enumerate(res.param_names)
    }
    assert_cov_params_close(
        res.cov_params, expected, cov_type, rtol=_TOL["rtol_oracle"]
    )


# ── ValidationError（オプション） ────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"estimator": "gmm"},
        {"estimator": "gmm", "gmm_type": "one_step"},
        {
            "estimator": "gmm",
            "gmm_type": "iterated",
            "gmm_weight_type": "robust",
            "cov_type": "hc1",
        },
        {
            "estimator": "gmm",
            "gmm_type": "cue",
            "gmm_weight_type": "robust",
            "cov_type": "hc1",
        },
        {"estimator": "gmm", "gmm_weight_type": "classical"},
    ],
    ids=[
        "2sls",
        "default-classical",
        "one-step",
        "iterated",
        "cue",
        "classical",
    ],
)
def test_windmeijer_needs_a_two_step_fit_with_a_weight_estimate(kwargs):
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="windmeijer",
        condition=_WINDMEIJER_CONDITION,
    ):
        _fit(_panel(), FEIVOptions(windmeijer=True, **kwargs))


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra", "allowed"),
    [
        ("robust", "classical", {}, ["hc1"]),
        ("robust", "hc2", {}, ["hc1"]),
        ("robust", "hc3", {}, ["hc1"]),
        ("robust", "cluster", {"cluster": "id"}, ["hc1"]),
        ("robust", "dk", {"dk_time": "t"}, ["hc1"]),
        ("cluster", "classical", {"cluster": "id"}, ["cluster"]),
        ("cluster", "hc1", {"cluster": "id"}, ["cluster"]),
        ("cluster", "hc2", {"cluster": "id"}, ["cluster"]),
        ("cluster", "hc3", {"cluster": "id"}, ["cluster"]),
        ("cluster", "dk", {"cluster": "id", "dk_time": "t"}, ["cluster"]),
    ],
)
def test_windmeijer_needs_cov_type_to_match_the_weight(
    weight, cov_type, extra, allowed
):
    df = _panel().with_columns(t=pl.int_range(pl.len()) % N_PERIODS)
    with raises_error(
        ErrorCode.WINDMEIJER_COV_TYPE_MISMATCH,
        cov_type=cov_type,
        weight_type=weight,
        allowed=allowed,
    ):
        _fit(df, _options(weight, cov_type, extra, windmeijer=True))
