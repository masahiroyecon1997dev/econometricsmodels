"""IVのHAC（`hac_kernel`）での弱操作変数の診断（Kleibergen-Paap・有効F）の照合。

Kleibergen-Paapはlinearmodelsの`first_stage`（`cov_type="kernel"`）と比べる。有効Fはlinearmodelsに
無く、`ivreg2r`は返さないので、numpyのオラクル（`benchmark/iv/references/mop_oracle.py`。
本実装と同じ定義を書き起こしたもので、独立した実装ではない）と比べる。Kleibergen-Paapもオラクル
（`kp_oracle.py`）と比べる。`ivreg2r`はKleibergen-Paapをカーネルによらず
Bartlettで計算するので使わない。Bartlettも同じ組み立てで比べ、Parzen・QSとの違いが重みだけで
あることを確かめる。
"""

from __future__ import annotations

from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _constants import DATA_DIR
from _hac_helpers import ROW_TIME, with_row_time
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions
from linearmodels.iv import IV2SLS

from benchmark.iv.references import mop_oracle as mop
from benchmark.iv.references.kp_oracle import kleibergen_paap

_TOL = TOLERANCES["iv_hac_kernel_diagnostics"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=0.0)

_INSTRUMENTS = ["z1", "z2"]
# カーネルごとのバンド幅。QSは非整数も通す。
_SETTINGS = [
    ("bartlett", 4.0),
    ("parzen", 4.0),
    ("parzen", 11.0),
    ("qs", 4.0),
    ("qs", 2.5),
]


@pytest.fixture(scope="module", params=["baseline", "autocorrelated"])
def data(request) -> pl.DataFrame:
    return pl.read_csv(DATA_DIR / f"iv_{request.param}.csv")


def _fit(df: pl.DataFrame, kernel: str, bandwidth: float):
    options = IVOptions(
        cov_type="hac",
        hac_time=ROW_TIME,
        hac_kernel=kernel,
        hac_bandwidth=bandwidth,
    )
    return IV(
        with_row_time(df),
        y="y",
        x_exog=["x1"],
        x_endog=["endog1"],
        instruments=_INSTRUMENTS,
        options=options,
    ).fit()


def _arrays(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x_exog = np.column_stack([np.ones(df.height), df["x1"].to_numpy()])
    return x_exog, df.select(_INSTRUMENTS).to_numpy()


@pytest.mark.parametrize(("kernel", "bandwidth"), _SETTINGS)
def test_kleibergen_paap_matches_the_oracle(data, kernel, bandwidth) -> None:
    result = _fit(data, kernel, bandwidth).kleibergen_paap()
    x_exog, z = _arrays(data)
    expected = kleibergen_paap(
        data.select("endog1").to_numpy(),
        x_exog,
        z,
        "hac",
        hac=(kernel, bandwidth),
    )

    _close(result.rk_lm_statistic, expected.rk_lm_statistic, label="LM")
    assert result.rk_lm_df == expected.rk_lm_df
    _close(result.rk_lm_p_value, expected.rk_lm_p_value, label="LM p")
    _close(result.rk_wald_f, expected.rk_wald_f, label="Wald F")


def _assert_kleibergen_paap_matches_linearmodels(
    df: pl.DataFrame,
    x_endog: list[str],
    instruments: list[str],
    kernel: str,
    bandwidth: float,
) -> None:
    result = (
        IV(
            with_row_time(df),
            y="y",
            x_exog=["x1"],
            x_endog=x_endog,
            instruments=instruments,
            options=IVOptions(
                cov_type="hac",
                hac_time=ROW_TIME,
                hac_kernel=kernel,
                hac_bandwidth=bandwidth,
            ),
        )
        .fit()
        .kleibergen_paap()
    )
    pdf = df.to_pandas()
    exog = pdf[["x1"]].copy()
    exog.insert(0, "const", 1.0)
    expected = (
        IV2SLS(pdf["y"], exog, pdf[x_endog], pdf[instruments])
        .fit(
            cov_type="kernel",
            kernel=kernel,
            bandwidth=bandwidth,
            debiased=False,
        )
        .first_stage
    )

    _close(
        result.rk_lm_statistic,
        float(expected.kleibergen_paap.stat),
        label="LM",
    )
    _close(
        result.rk_lm_p_value,
        float(expected.kleibergen_paap.pval),
        label="LM p",
    )
    _close(result.rk_wald_f, float(expected.kleibergen_paap_f), label="Wald F")


@pytest.mark.parametrize(("kernel", "bandwidth"), _SETTINGS)
def test_kleibergen_paap_matches_linearmodels(data, kernel, bandwidth) -> None:
    _assert_kleibergen_paap_matches_linearmodels(
        data, ["endog1"], _INSTRUMENTS, kernel, bandwidth
    )


@pytest.mark.parametrize(("kernel", "bandwidth"), _SETTINGS)
def test_kleibergen_paap_of_two_endogenous_variables_matches_linearmodels(
    kernel, bandwidth
) -> None:
    _assert_kleibergen_paap_matches_linearmodels(
        pl.read_csv(DATA_DIR / "iv_baseline_multi_endog.csv"),
        ["endog1", "endog2"],
        ["z1", "z2", "z3"],
        kernel,
        bandwidth,
    )


@pytest.mark.parametrize(("kernel", "bandwidth"), _SETTINGS)
def test_effective_f_matches_the_oracle(data, kernel, bandwidth) -> None:
    result = _fit(data, kernel, bandwidth).effective_f()
    x_exog, z = _arrays(data)
    expected = mop.mop_effective_f(
        mop.reduced_form(
            data["y"].to_numpy(),
            data["endog1"].to_numpy(),
            x_exog,
            z,
            "hac",
            lags=bandwidth,
            kernel=kernel,
        ),
        alpha=0.05,
    )

    _close(result.statistic, expected.f_eff, label="effective F")
    assert_close(
        result.bias_bound,
        expected.b_tsls,
        rtol=_TOL["rtol_b_tsls"],
        atol=0.0,
        label="B_TSLS",
    )
    for tau, general in expected.generalized.items():
        assert_close(
            result.critical_values[float(tau)],
            general.value,
            rtol=_TOL["rtol_b_tsls"],
            atol=0.0,
            label=f"critical value tau={float(tau)}",
        )
