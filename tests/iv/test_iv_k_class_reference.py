"""LIML・Fuller・k-classの主リファレンス（linearmodels `IVLIML`）による数値比較テスト。

フィクスチャは`iv_k_class.json`（`benchmark/iv/fixtures/generate_iv_k_class_fixtures.py`）で、
ケース（`benchmark/iv/k_class_cases.py`）×推定量の設定×`cov_type`を持つ。linearmodelsに
実装の無いhc2・hc3は`test_iv_k_class.py`がnumpyと照合する。独立実装（R `ivreg2r`）との
照合は`test_iv_k_class_crosscheck.py`。
"""

from __future__ import annotations

from functools import partial

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_fields_close,
    assert_inference_close,
    assert_p_value_close,
)
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _iv_k_class_helpers import assert_k_class_p_values_close, k_class_fit
from _tolerances import TOLERANCES

from benchmark.iv.k_class_cases import K_CLASS_CASES

FIXTURE_PATH = BENCHMARKS_DIR / "iv_k_class.json"

RTOL = TOLERANCES["iv_k_class_reference"]["rtol"]
ATOL = TOLERANCES["iv_k_class_reference"]["atol"]

_PARAMS = [
    pytest.param(
        name, estimator, cov_type, id=f"{name}-{estimator}-{cov_type}"
    )
    for name, case in K_CLASS_CASES.items()
    for estimator in case.estimators
    for cov_type in case.cov_types
]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    loaded = load_fixtures_with_cov(FIXTURE_PATH)
    return {**loaded["synthetic"], **loaded["wooldridge"]}


_assert_close = partial(assert_close, rtol=RTOL, atol=ATOL)


# ── 凍結フィクスチャとの数値照合 ──────────────────────────────────────


@pytest.mark.parametrize(("name", "estimator", "cov_type"), _PARAMS)
def test_matches_linearmodels(fixtures, name, estimator, cov_type):
    ref = fixtures[name][estimator][cov_type]
    label = f"{name}/{estimator}/{cov_type}"
    res = k_class_fit(K_CLASS_CASES[name], estimator, cov_type)

    assert_inference_close(
        res,
        ref,
        label,
        rtol=RTOL,
        atol=ATOL,
        p_value_check=partial(assert_k_class_p_values_close, rtol=RTOL),
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    assert_fields_close(
        res,
        ref,
        (
            "kappa",
            "r_squared",
            "adj_r_squared",
            ("wald_statistic", "f_statistic"),
            ("wald_p_value", "f_p_value"),
        ),
        label,
        rtol=RTOL,
        atol=ATOL,
    )
    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    assert res.df_resid == ref["df_resid"], f"{label}/df_resid"

    # 過剰識別検定の参照は、classical・hc0・hc1と丁度識別・kclass（None）だけが持つ。
    if "overid_statistic" in ref:
        if ref["overid_statistic"] is None:
            assert res.overid_statistic is None, f"{label}/overid_statistic"
            assert res.overid_test is None, f"{label}/overid_test"
        else:
            _assert_close(
                res.overid_statistic,
                ref["overid_statistic"],
                f"{label}/overid_statistic",
            )
            assert_p_value_close(
                res.overid_p_value,
                ref["overid_p_value"],
                f"{label}/overid_p_value",
                rtol=RTOL,
            )

    if ref["wu_hausman_statistic"] is None:
        assert res.wu_hausman_statistic is None, f"{label}/wu_hausman"
    else:
        _assert_close(
            res.wu_hausman_statistic,
            ref["wu_hausman_statistic"],
            f"{label}/wu_hausman_statistic",
        )
        assert_p_value_close(
            res.wu_hausman_p_value,
            ref["wu_hausman_p_value"],
            f"{label}/wu_hausman_p_value",
            rtol=RTOL,
        )

    # 重みありのケースは、独立に計算した部分F（重みなしの定義）を持たない。
    if "weak_instrument_f_independent" in ref:
        assert_dict_close(
            res.weak_instrument_f_statistics,
            ref["weak_instrument_f_independent"],
            f"{label}/weak_instrument_f",
            rtol=RTOL,
            atol=ATOL,
        )
