"""IVのHAC（`hac_kernel`の`"parzen"`・`"qs"`）の、主リファレンス（linearmodels）との
数値照合。2SLS・LIML・Fuller・k-classの`cov_type="hac"`と、GMM（2段階・反復・CUE、重みと
共分散の両方か片方がHAC）。

参照値は`tests/fixtures/benchmarks/iv_hac_kernel.json`
（`benchmark/iv/fixtures/generate_iv_hac_kernel_fixtures.py`で生成）。

役割分担:
    - 主リファレンス（linearmodels）: このファイル
    - 独立実装（R: ivreg2r・momentfit）: `test_iv_hac_kernel_crosscheck.py`
    - 弱操作変数の診断（KP・有効F）: `test_iv_hac_kernel_diagnostics.py`

切片なし（`include_intercept=False`）は、凍結せずにlinearmodelsを呼んで比べる。
"""

from __future__ import annotations

import pytest
from _assertions import assert_cov_params_close, assert_dict_close
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_helpers import ROW_TIME, with_row_time
from _hac_kernel import check_compared_statistics, check_iv_case
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions
from linearmodels.iv import IV2SLS

from benchmark.common.reference.extract import cov_frame_to_dict
from benchmark.iv.hac_kernel_cases import (
    INSTRUMENTS,
    X_ENDOG,
    X_EXOG,
    Case,
    Y,
    cases,
    frame,
)

FIXTURE_PATH = BENCHMARKS_DIR / "iv_hac_kernel.json"
_TOL = TOLERANCES["iv_hac_kernel"]

_INFERENCE = {
    "params",
    "std_errors",
    "cov_params",
    "test_stats",
    "p_values",
    "conf_int",
    "wald_statistic",
    "wald_p_value",
    "bandwidth",
}
_OVERID = {"overid_statistic", "overid_p_value"}
_WU_HAUSMAN = {"wu_hausman_statistic", "wu_hausman_p_value"}
_K_CLASS = _INFERENCE | _WU_HAUSMAN | {"kappa"}
_COMPARED = {
    "2sls": _INFERENCE | _WU_HAUSMAN | _OVERID,
    "liml": _K_CLASS,
    "fuller": _K_CLASS,
    "kclass": _K_CLASS,
    **{
        model: _INFERENCE | _OVERID
        for model in (
            "gmm",
            "gmm_one_step",
            "gmm_iterated",
            "cue",
            "gmm_weight_only",
            "gmm_cov_only",
        )
    },
}


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


def test_fixture_holds_the_compared_statistics(reference: dict) -> None:
    check_compared_statistics(reference, cases(), _COMPARED)


@pytest.mark.parametrize("case", cases(), ids=lambda c: c.label)
def test_matches_linearmodels(reference: dict, case: Case) -> None:
    check_iv_case(reference, case)


# ── ライブ linearmodels との照合 ──────────────────────────────────────


@pytest.mark.parametrize(("kernel", "bandwidth"), [("parzen", 4), ("qs", 2.5)])
def test_no_intercept_matches_linearmodels(kernel, bandwidth) -> None:
    df = frame("autocorrelated")
    res = IV(
        with_row_time(df),
        y=Y,
        x_exog=list(X_EXOG),
        x_endog=list(X_ENDOG),
        instruments=list(INSTRUMENTS),
        options=IVOptions(
            cov_type="hac",
            hac_time=ROW_TIME,
            hac_kernel=kernel,
            hac_bandwidth=bandwidth,
            include_intercept=False,
        ),
    ).fit()
    pdf = df.to_pandas()
    ref = IV2SLS(
        pdf[Y],
        pdf[list(X_EXOG)],
        pdf[list(X_ENDOG)],
        pdf[list(INSTRUMENTS)],
    ).fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=False,
    )
    label = f"2sls/{kernel}/no_intercept"
    for name, ours, theirs in (
        ("params", res.params, ref.params),
        ("std_errors", res.std_errors, ref.std_errors),
    ):
        assert_dict_close(
            ours,
            theirs.to_dict(),
            f"{label}/{name}",
            rtol=_TOL["rtol"],
            atol=_TOL["atol"],
        )
    assert_cov_params_close(
        res.cov_params, cov_frame_to_dict(ref.cov), label, rtol=_TOL["rtol"]
    )
