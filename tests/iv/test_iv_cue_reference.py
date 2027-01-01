"""連続更新GMM（`gmm_type="cue"`）の主リファレンス（linearmodels `IVGMMCUE`、`center=False`）による
数値比較テスト。

`tests/fixtures/benchmarks/iv_cue.json`（`benchmark/iv/fixtures/generate_iv_cue_fixtures.py`で
生成）を読み、`CUE_BASELINE_COV_TYPES`・`CUE_SCENARIOS`・`CUE_MULTI_ENDOG_SCENARIOS`・
`CUE_CARD_WEIGHT_COV_TYPES`の各ケースを照合する。

目的関数が最適点の近くで平坦で、両方とも数値最適化なので、許容誤差は基本方針の1e-8より緩い相対5e-5・絶対1e-5
（`tests/support/common/_tolerances_iv.py`の`iv_cue_reference`）。`gmm_weight_type="classical"`のケースは
LIML（`IVLIML`の係数。フィクスチャの`liml_params`）とも照合する（CUEは古典的な重みでLIMLに一致）。
独立実装（R `momentfit`）とのクロスチェックは`test_iv_cue_crosscheck.py`。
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

from benchmark.common import imbalanced_cluster_groups
from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CUE_BASELINE_COV_TYPES,
    CUE_CARD_WEIGHT_COV_TYPES,
    CUE_CLUSTER_IMBALANCED,
    CUE_MULTI_ENDOG_SCENARIOS,
    CUE_SCENARIOS,
)
from benchmark.iv.datasets import (
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
)

FIXTURE_PATH = BENCHMARKS_DIR / "iv_cue.json"

_TOL = TOLERANCES["iv_cue_reference"]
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


def _p_values_close(rtol: float):
    """p値を相対誤差だけで比べる`assert_inference_close`の`p_value_check`。"""

    def check(ours: dict, ref: dict, label: str) -> None:
        assert ours.keys() == ref.keys(), f"{label}: keys differ"
        for name, value in ref.items():
            assert_p_value_close(
                ours[name], value, f"{label}/{name}", rtol=rtol
            )

    return check


def _check(
    res,
    ref: dict,
    label: str,
    *,
    rtol: float = RTOL,
    rtol_params: float | None = None,
    rtol_conf_int: float | None = None,
    rtol_p: float | None = None,
    rtol_j: float | None = None,
) -> None:
    """統計量ごとの相対許容誤差を個別に指定できる（`None`は`rtol`）。"""
    assert res.converged, f"{label}/converged"
    assert_inference_close(
        res,
        ref,
        label,
        rtol=rtol,
        atol=ATOL,
        rtol_params=rtol_params,
        rtol_conf_int=rtol_conf_int,
        p_value_check=None if rtol_p is None else _p_values_close(rtol_p),
    )
    rtol_j = rtol if rtol_j is None else rtol_j
    rtol_p = rtol if rtol_p is None else rtol_p
    if ref["hansen_j_statistic"] is None:
        assert res.overid_statistic is None, f"{label}/overid_statistic"
    else:
        assert_close(
            res.overid_statistic,
            ref["hansen_j_statistic"],
            f"{label}/overid_statistic",
            rtol=rtol_j,
            atol=ATOL,
        )
        assert_p_value_close(
            res.overid_p_value,
            ref["hansen_j_p_value"],
            f"{label}/overid_p_value",
            rtol=rtol_p,
        )
    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    assert res.df_resid == ref["df_resid"], f"{label}/df_resid"
    if "liml_params" in ref:
        # `gmm_weight_type="classical"`のCUEはLIMLに一致する。
        assert_dict_close(
            res.params,
            ref["liml_params"],
            f"{label}/liml_params",
            rtol=_TOL["rtol_liml"],
            atol=ATOL,
        )


def _cases(weights: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [(w, c) for w, covs in weights.items() for c in covs]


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
def test_matches_linearmodels_cue(fixtures, scenario, weight_type, cov_type):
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
def test_multi_endog_matches_linearmodels_cue(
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


# ── 凍結フィクスチャとの数値照合（実データ） ──


@pytest.mark.parametrize(
    ("weight_type", "cov_type"),
    _cases(CUE_CLUSTER_IMBALANCED),
    ids=lambda v: str(v),
)
def test_cluster_imbalanced_matches_linearmodels_cue(
    fixtures, weight_type, cov_type
):
    """不均衡なクラスターサイズ（`imbalanced_cluster_groups`）。"""
    df = pl.read_csv(DATA_DIR / "iv_baseline.csv")
    df = df.with_columns(
        pl.Series("cluster_group", imbalanced_cluster_groups(df.height))
    )
    res = IV(
        with_row_time(df),
        y="y",
        x_exog=scenario_x_exog("baseline"),
        x_endog=["endog1"],
        instruments=scenario_instruments("baseline"),
        options=_options(weight_type, cov_type),
    ).fit()
    ref = fixtures["synthetic"]["baseline_cluster_imbalanced"][weight_type][
        cov_type
    ]
    _check(res, ref, f"cluster_imbalanced/{weight_type}/{cov_type}")


@pytest.mark.parametrize(
    ("weight_type", "cov_type"),
    _cases(CUE_CARD_WEIGHT_COV_TYPES),
    ids=lambda v: str(v),
)
def test_card_matches_linearmodels_cue(fixtures, weight_type, cov_type):
    res = IV(
        with_row_time(load_wooldridge_dataset("card")),
        y=CARD_Y,
        x_exog=CARD_X_EXOG,
        x_endog=CARD_X_ENDOG,
        instruments=CARD_INSTRUMENTS,
        options=_options(weight_type, cov_type),
    ).fit()
    ref = fixtures["wooldridge"]["card"][weight_type][cov_type]
    label = f"card/{weight_type}/{cov_type}"
    _check(
        res,
        ref,
        label,
        rtol=_TOL["rtol_card"],
        rtol_params=_TOL["rtol_card_params"],
        rtol_conf_int=_TOL["rtol_card_conf_int"],
        rtol_p=_TOL["rtol_card_p"],
        rtol_j=_TOL["rtol_card_j"],
    )
    # 参照の`J`は本実装より大きい（同じ目的関数の最小化が浅い）。この差の分だけ係数が違うので、
    # 統計量ごとの許容誤差（`_tolerances_iv.py`の`rtol_card_*`）は実測の差に合わせてある。
    assert res.overid_statistic <= ref["hansen_j_statistic"] * (1 + 1e-9), (
        f"{label}: J is not lower than the reference"
    )
