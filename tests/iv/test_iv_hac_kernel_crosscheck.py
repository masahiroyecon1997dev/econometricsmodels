"""IVのHAC（`hac_kernel`の`"parzen"`・`"qs"`）の、独立実装（R: ivreg2r・momentfit）との
クロスチェック。

参照値は`tests/fixtures/benchmarks/iv_hac_kernel_crosscheck.json`（ivreg2r。2SLS・2段階GMM・
LIML・Fuller・k-class。`generate_iv_hac_kernel_crosscheck_fixtures.py`で生成）と
`iv_hac_kernel_momentfit_crosscheck.json`（momentfit。GMMの標準誤差・検定とC統計量。
`generate_iv_hac_kernel_momentfit_crosscheck_fixtures.py`で生成）。`ivreg2r`はGMMの標準誤差の
定義が違うので、GMMは係数とHansen Jだけを持つ。

役割分担:
    - 主リファレンス（linearmodels）: `test_iv_hac_kernel_reference.py`
    - 独立実装（R: ivreg2r・momentfit）: このファイル
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_kernel import (
    check_c_stat_case,
    check_compared_statistics,
    check_iv_case,
)

from benchmark.iv.constants import C_STAT_SINGLE_ENDOG_TESTS
from benchmark.iv.hac_kernel_cases import (
    Case,
    CStatCase,
    c_stat_cases,
    ivreg2r_cases,
    momentfit_cases,
)

IVREG2R_PATH = BENCHMARKS_DIR / "iv_hac_kernel_crosscheck.json"
MOMENTFIT_PATH = BENCHMARKS_DIR / "iv_hac_kernel_momentfit_crosscheck.json"

_COEFFICIENTS = {"params", "std_errors", "cov_params", "bandwidth"}
_OVERID = {"overid_statistic", "overid_p_value"}
_LIML = _COEFFICIENTS | _OVERID | {"kappa"}
_IVREG2R_EXTRA = {"r_squared", "adj_r_squared", "nobs"}
_IVREG2R_COMPARED = {
    "2sls": _COEFFICIENTS | _OVERID,
    "gmm": {"params", "bandwidth"} | _OVERID,
    "liml": _LIML | _IVREG2R_EXTRA,
    "fuller": _LIML | _IVREG2R_EXTRA,
    "kclass": _COEFFICIENTS | {"kappa"} | _IVREG2R_EXTRA,
}
_MOMENTFIT_COMPARED = dict.fromkeys(
    (
        "gmm",
        "gmm_one_step",
        "gmm_iterated",
        "cue",
        "gmm_weight_only",
        "gmm_cov_only",
    ),
    _COEFFICIENTS
    | _OVERID
    | {
        "test_stats",
        "p_values",
        "conf_int",
        "wald_statistic",
        "wald_p_value",
        "nobs",
        "df_resid",
    },
)


@pytest.fixture(scope="module")
def ivreg2r() -> dict:
    return load_fixtures_with_cov(IVREG2R_PATH)


@pytest.fixture(scope="module")
def momentfit() -> dict:
    return load_fixtures_with_cov(MOMENTFIT_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


def test_fixture_holds_the_compared_statistics(
    ivreg2r: dict, momentfit: dict
) -> None:
    check_compared_statistics(ivreg2r, ivreg2r_cases(), _IVREG2R_COMPARED)
    check_compared_statistics(
        momentfit, momentfit_cases(), _MOMENTFIT_COMPARED
    )


@pytest.mark.parametrize("case", ivreg2r_cases(), ids=lambda c: c.label)
def test_matches_ivreg2r(ivreg2r: dict, case: Case) -> None:
    check_iv_case(ivreg2r, case)


@pytest.mark.parametrize("case", momentfit_cases(), ids=lambda c: c.label)
def test_matches_momentfit(momentfit: dict, case: Case) -> None:
    check_iv_case(momentfit, case, p_values_rtol="rtol_momentfit_p_values")


@pytest.mark.parametrize("case", c_stat_cases(), ids=lambda c: c.label)
def test_c_stat_matches_momentfit(momentfit: dict, case: CStatCase) -> None:
    check_c_stat_case(momentfit, case, C_STAT_SINGLE_ENDOG_TESTS)
