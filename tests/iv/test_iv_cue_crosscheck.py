"""連続更新GMM（`gmm_type="cue"`）の、独立実装（R `momentfit`の`gmmFit(type = "cue")`、
`centeredVcov = FALSE`）とのクロスチェック。

`tests/fixtures/benchmarks/iv_cue_crosscheck.json`
（`benchmark/iv/fixtures/generate_iv_cue_crosscheck_fixtures.py`で生成）を読み、
`CUE_BASELINE_COV_TYPES`・`CUE_SCENARIOS`・`CUE_MULTI_ENDOG_SCENARIOS`の各ケースを照合する
とWooldridge card（`CUE_CARD_WEIGHT_COV_TYPES`）を照合する（`CUE_MOMENTFIT_EXCLUDED_WEIGHTS`の重みは
含めない。理由は`docs/guide/verification-details.md`）。主リファレンス（linearmodels）との照合は
`test_iv_cue_reference.py`。目的関数が最適点の近くで平坦で、両方とも数値最適化なので、許容誤差は
基本方針の1e-8より緩い（`tests/support/common/_tolerances_iv.py`の`iv_cue_crosscheck`）。
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_inference_close,
    assert_p_value_close,
)
from _constants import BENCHMARKS_DIR, DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_helpers import ROW_TIME, with_row_time
from _helpers import load_wooldridge_dataset, with_cluster_groups
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions

from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CUE_BASELINE_COV_TYPES,
    CUE_CARD_WEIGHT_COV_TYPES,
    CUE_MOMENTFIT_EXCLUDED_WEIGHTS,
    CUE_MULTI_ENDOG_SCENARIOS,
    CUE_SCENARIOS,
)
from benchmark.iv.datasets import (
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
)

FIXTURE_PATH = BENCHMARKS_DIR / "iv_cue_crosscheck.json"

_TOL = TOLERANCES["iv_cue_crosscheck"]
RTOL = _TOL["rtol"]
ATOL = _TOL["atol"]

_assert_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_assert_dict_close = partial(assert_dict_close, rtol=RTOL, atol=ATOL)


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


def _options(weight_type: str, cov_type: str) -> IVOptions:
    kwargs: dict = {}
    if "cluster" in (weight_type, cov_type):
        kwargs["cluster"] = "cluster_group"
    if "hac" in (weight_type, cov_type):
        kwargs["hac_time"] = ROW_TIME
    return IVOptions(
        estimator="gmm",
        gmm_type="cue",
        gmm_weight_type=weight_type,
        cov_type=cov_type,
        **kwargs,
    )


def _check(res, ref: dict, label: str, *, rtol: float = RTOL) -> None:
    assert res.converged, f"{label}/converged"
    assert_inference_close(res, ref, label, rtol=rtol, atol=ATOL)
    if ref["hansen_j_statistic"] is None:
        assert res.overid_statistic is None, f"{label}/overid_statistic"
    else:
        assert_close(
            res.overid_statistic,
            ref["hansen_j_statistic"],
            f"{label}/overid_statistic",
            rtol=rtol,
            atol=ATOL,
        )
        assert_p_value_close(
            res.overid_p_value,
            ref["hansen_j_p_value"],
            f"{label}/overid_p_value",
            rtol=rtol,
        )
    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    assert res.df_resid == ref["df_resid"], f"{label}/df_resid"


def _cases(weights: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [
        (w, c)
        for w, covs in weights.items()
        if w not in CUE_MOMENTFIT_EXCLUDED_WEIGHTS
        for c in covs
    ]


def _scenario_cases() -> list[tuple[str, str, str]]:
    cases = [("baseline", w, c) for w, c in _cases(CUE_BASELINE_COV_TYPES)]
    for scenario, weights in CUE_SCENARIOS.items():
        cases += [(scenario, w, c) for w, c in _cases(weights)]
    return cases


# ── 凍結フィクスチャとの数値照合（合成データ） ──


@pytest.mark.parametrize(
    ("scenario", "weight_type", "cov_type"),
    _scenario_cases(),
    ids=lambda v: str(v),
)
def test_matches_momentfit_cue(fixtures, scenario, weight_type, cov_type):
    df = with_cluster_groups(pl.read_csv(DATA_DIR / f"iv_{scenario}.csv"), 10)
    res = IV(
        with_row_time(df),
        y="y",
        x_exog=scenario_x_exog(scenario),
        x_endog=["endog1"],
        instruments=scenario_instruments(scenario),
        options=_options(weight_type, cov_type),
    ).fit()
    _check(
        res,
        fixtures["synthetic"][scenario][weight_type][cov_type],
        f"{scenario}/{weight_type}/{cov_type}",
    )


@pytest.mark.parametrize(
    ("scenario", "weight_type", "cov_type"),
    [
        (s, w, c)
        for s, weights in CUE_MULTI_ENDOG_SCENARIOS.items()
        for w, c in _cases(weights)
    ],
    ids=lambda v: str(v),
)
def test_multi_endog_matches_momentfit_cue(
    fixtures, scenario, weight_type, cov_type
):
    df = pl.read_csv(DATA_DIR / f"iv_{scenario}_multi_endog.csv")
    res = IV(
        with_row_time(df),
        y="y",
        x_exog=scenario_x_exog(scenario),
        x_endog=["endog1", "endog2"],
        instruments=multi_endog_instruments(scenario),
        options=_options(weight_type, cov_type),
    ).fit()
    _check(
        res,
        fixtures["synthetic"]["multi_endog"][scenario][weight_type][cov_type],
        f"multi_endog/{scenario}/{weight_type}/{cov_type}",
    )


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge card） ────────────


@pytest.mark.parametrize(
    ("weight_type", "cov_type"), _cases(CUE_CARD_WEIGHT_COV_TYPES)
)
def test_card_matches_momentfit_cue(fixtures, weight_type, cov_type):
    res = IV(
        load_wooldridge_dataset("card"),
        y=CARD_Y,
        x_exog=CARD_X_EXOG,
        x_endog=CARD_X_ENDOG,
        instruments=CARD_INSTRUMENTS,
        options=_options(weight_type, cov_type),
    ).fit()
    _check(
        res,
        fixtures["wooldridge"]["card"][weight_type][cov_type],
        f"card/{weight_type}/{cov_type}",
        rtol=_TOL["rtol_card"],
    )
