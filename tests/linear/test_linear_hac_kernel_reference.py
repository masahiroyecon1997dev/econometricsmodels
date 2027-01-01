"""OLS・WLSの`cov_type="hac"`のカーネル（`hac_kernel`の`"parzen"`・`"qs"`）の、
主リファレンス（linearmodels）との数値照合。

参照値は`tests/fixtures/benchmarks/hac_kernel.json`
（`benchmark/linear/fixtures/generate_hac_kernel_fixtures.py`で生成）。

役割分担:
    - 主リファレンス（linearmodels）: このファイル
    - 独立実装（R: sandwich）: `test_linear_hac_kernel_crosscheck.py`
    - Bartlett（既定のカーネル）: `test_ols_*.py`・`test_wls_*.py`のHACの照合

切片なし（`include_intercept=False`）は、凍結せずにlinearmodelsを呼んで比べる。
"""

from __future__ import annotations

import pytest
from _assertions import assert_cov_params_close, assert_dict_close
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_helpers import ROW_TIME, with_row_time
from _hac_kernel import check_linear_case
from _tolerances import TOLERANCES
from econometricsmodels import OLS, WLS, OLSOptions, WLSOptions
from linearmodels.iv import IV2SLS

from benchmark.common.reference.extract import cov_frame_to_dict
from benchmark.linear.hac_kernel_cases import (
    PRMINWGE,
    Case,
    cases,
    frame,
    spec,
)

FIXTURE_PATH = BENCHMARKS_DIR / "hac_kernel.json"
_TOL = TOLERANCES["linear_hac_kernel"]


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize(
    "case",
    [c for c in cases() if c.dataset != PRMINWGE],
    ids=lambda c: c.label,
)
def test_matches_linearmodels(reference: dict, case: Case) -> None:
    check_linear_case(reference, case)


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge prminwge） ──────


@pytest.mark.parametrize(
    "case",
    [c for c in cases() if c.dataset == PRMINWGE],
    ids=lambda c: c.label,
)
def test_wooldridge_matches_linearmodels(reference: dict, case: Case) -> None:
    check_linear_case(reference, case)


# ── ライブ linearmodels との照合 ──────────────────────────────────────


@pytest.mark.parametrize(("kernel", "bandwidth"), [("parzen", 4), ("qs", 2.5)])
@pytest.mark.parametrize("model", ["ols", "wls"])
def test_no_intercept_matches_linearmodels(model, kernel, bandwidth) -> None:
    df = frame("autocorrelated")
    columns = spec(model, "autocorrelated")
    options = {
        "cov_type": "hac",
        "hac_time": ROW_TIME,
        "hac_kernel": kernel,
        "hac_bandwidth": bandwidth,
        "include_intercept": False,
    }
    data = with_row_time(df)
    x = list(columns.x)
    if model == "ols":
        res = OLS(data, y=columns.y, x=x, options=OLSOptions(**options)).fit()
        weights = None
    else:
        res = WLS(
            data,
            y=columns.y,
            x=x,
            weight=columns.weight,
            options=WLSOptions(**options),
        ).fit()
        weights = df[columns.weight].to_pandas()
    pdf = df.to_pandas()
    ref = IV2SLS(pdf[columns.y], pdf[x], None, None, weights=weights).fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=False,
    )
    label = f"{model}/{kernel}/no_intercept"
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
