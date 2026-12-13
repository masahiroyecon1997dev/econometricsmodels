"""順序モデルの`cutpoint_identification_check()`の検証。

閾値の標準誤差を線形予測子の幅と比べる事後診断。カテゴリの1つが他から大きく離れ、残りが
わずかに重なるだけのデータ（有限のMLEはあるが、隣の閾値の方向で尤度がほぼ平ら）で旗が立ち、
通常のデータでは立たないこと、値が定義どおり（SE ÷ 線形予測子の幅）であること、`tol`を締めても
旗が消えないことを確認する。"""

from __future__ import annotations

import dataclasses
import math
import pickle

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from econometricsmodels import (
    CutpointIdentificationResult,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
)

MODELS = [
    pytest.param(OrderedLogit, OrderedLogitOptions, id="logit"),
    pytest.param(OrderedProbit, OrderedProbitOptions, id="probit"),
]


def _flat_cutpoint_frame() -> pl.DataFrame:
    """交換ペア（x=±0.01）が傾きと下の閾値を有限に保ち、y=2の群だけが遠いデータ。"""
    x = np.r_[
        np.linspace(-1, -0.1, 10),
        np.linspace(0.1, 1, 10),
        [-0.01, 0.01],
        np.linspace(3, 4, 10),
    ]
    y = np.r_[np.zeros(10), np.ones(10), [1, 0], np.full(10, 2)]
    return pl.DataFrame({"x": x, "y": y})


def _regular_frame() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    y = np.digitize(x + rng.logistic(size=300), [-1.0, 1.0]).astype(float)
    return pl.DataFrame({"x": x, "y": y})


@pytest.mark.parametrize(("model", "options"), MODELS)
def test_flags_the_cutpoint_next_to_a_far_category(model, options):
    result = model(_flat_cutpoint_frame(), "y", ["x"]).fit()
    check = result.cutpoint_identification_check()
    assert isinstance(check, CutpointIdentificationResult)
    assert check.flagged == ["1|2"]
    assert check.is_flagged
    assert check.se_ratio["1|2"] >= 5.0
    assert check.se_ratio["0|1"] < 0.1
    assert check.max_se_ratio == check.se_ratio["1|2"]
    assert check.threshold == 1.0


@pytest.mark.parametrize(("model", "options"), MODELS)
def test_flag_stays_when_tol_is_tightened(model, options):
    """`tol`を締めると閾値もSEも動くが、SEは線形予測子の幅を超えたまま。"""
    for tol in (1e-10, 1e-14):
        result = model(
            _flat_cutpoint_frame(), "y", ["x"], options=options(tol=tol)
        ).fit()
        assert result.cutpoint_identification_check().flagged == ["1|2"]


@pytest.mark.parametrize(("model", "options"), MODELS)
def test_does_not_flag_a_regular_fit(model, options):
    check = model(_regular_frame(), "y", ["x"]).fit()
    check = check.cutpoint_identification_check()
    assert check.flagged == []
    assert not check.is_flagged
    assert check.max_se_ratio < 0.2


@pytest.mark.parametrize(("model", "options"), MODELS)
def test_ratio_is_se_over_the_range_of_the_linear_index(model, options):
    frame = _regular_frame()
    result = model(frame, "y", ["x"]).fit()
    eta = frame["x"].to_numpy() * result.params["x"]
    spread = float(eta.max() - eta.min())
    check = result.cutpoint_identification_check()
    assert list(check.se_ratio) == result.cutpoint_names
    for name, ratio in check.se_ratio.items():
        assert_close(
            ratio,
            result.std_errors[name] / spread,
            f"se_ratio[{name}]",
            rtol=1e-12,
            atol=0.0,
        )


@pytest.mark.parametrize(("model", "options"), MODELS)
def test_result_is_frozen_and_converts_to_dict(model, options):
    check = model(_regular_frame(), "y", ["x"]).fit()
    check = check.cutpoint_identification_check()
    with pytest.raises(dataclasses.FrozenInstanceError):
        check.threshold = 2.0  # type: ignore[misc]
    as_dict = check.to_dict()
    assert set(as_dict) == {
        "se_ratio",
        "max_se_ratio",
        "threshold",
        "flagged",
        "is_flagged",
    }
    assert as_dict["se_ratio"] is not check.se_ratio
    assert all(math.isfinite(v) for v in as_dict["se_ratio"].values())


@pytest.mark.parametrize(("model", "options"), MODELS)
def test_is_computed_after_pickling(model, options):
    result = model(_flat_cutpoint_frame(), "y", ["x"]).fit()
    clone = pickle.loads(pickle.dumps(result))
    assert (
        clone.cutpoint_identification_check()
        == result.cutpoint_identification_check()
    )


# ── 境界値・退化（結果の組み立てを直接検査する）────────────────────────


def test_ratio_equal_to_the_threshold_is_flagged():
    """`se_ratio >= threshold`（等号を含む）で旗が立つ。幅2・SE 2.0とSE 1.999…の境界。"""
    from econometricsmodels._results_utils import (
        cutpoint_identification_result,
    )

    check = cutpoint_identification_result(
        ["0|1", "1|2"],
        {"0|1": 2.0, "1|2": math.nextafter(2.0, 0.0)},
        (-1.0, 1.0),
    )
    assert check.se_ratio["0|1"] == 1.0
    assert check.flagged == ["0|1"]
    assert check.se_ratio["1|2"] < 1.0
    assert check.is_flagged
    assert check.max_se_ratio == 1.0


def test_zero_spread_gives_infinite_ratio_and_flags_every_cutpoint():
    from econometricsmodels._results_utils import (
        cutpoint_identification_result,
    )

    check = cutpoint_identification_result(
        ["0|1", "1|2"], {"0|1": 0.5, "1|2": 0.7}, (3.0, 3.0)
    )
    assert check.se_ratio == {"0|1": math.inf, "1|2": math.inf}
    assert check.flagged == ["0|1", "1|2"]
    assert check.max_se_ratio == math.inf
