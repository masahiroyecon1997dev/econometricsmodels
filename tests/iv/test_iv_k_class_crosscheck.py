"""LIML・Fuller・k-classの独立クロスチェック（R `ivreg2r`）。

フィクスチャは`iv_k_class_crosscheck.json`（`benchmark/iv/fixtures/
generate_iv_k_class_crosscheck_fixtures.py`）で、主リファレンスと同じケース×推定量の設定×
`cov_type`を持つ。cluster・hacの過剰識別検定（Hansen J）の参照はこのファイルだけが持つ。
"""

from __future__ import annotations

from functools import partial

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_p_value_close,
    assert_p_value_floored,
)
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _iv_k_class_helpers import assert_k_class_p_values_close, k_class_fit
from _tolerances import TOLERANCES

from benchmark.iv.k_class_cases import K_CLASS_CASES

FIXTURE_PATH = BENCHMARKS_DIR / "iv_k_class_crosscheck.json"

RTOL = TOLERANCES["iv_k_class_crosscheck"]["rtol"]
ATOL = TOLERANCES["iv_k_class_crosscheck"]["atol"]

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


# `ivreg2r`に`small=TRUE`を渡す`cov_type`（t分布の推論を返す）。
_SMALL_COV_TYPES = ("classical", "hc1", "cluster")

_assert_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_assert_dict_close = partial(assert_dict_close, rtol=RTOL, atol=ATOL)


# ── 凍結フィクスチャとの数値照合 ──────────────────────────────────────


@pytest.mark.parametrize(("name", "estimator", "cov_type"), _PARAMS)
def test_matches_ivreg2r(fixtures, name, estimator, cov_type):
    ref = fixtures[name][estimator][cov_type]
    label = f"{name}/{estimator}/{cov_type}"
    res = k_class_fit(K_CLASS_CASES[name], estimator, cov_type)

    _assert_dict_close(res.params, ref["params"], f"{label}/params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label}/std_errors"
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    _assert_close(res.kappa, ref["kappa"], f"{label}/kappa")
    _assert_close(res.r_squared, ref["r_squared"], f"{label}/r_squared")
    _assert_close(
        res.adj_r_squared, ref["adj_r_squared"], f"{label}/adj_r_squared"
    )
    assert res.n_obs == ref["nobs"], f"{label}/n_obs"

    # ivreg2rがt分布で返すのはclassical・hc1・cluster（`run_ivreg2r_k_class.R`参照）。
    assert ("test_stats" in ref) == (cov_type in _SMALL_COV_TYPES), label
    if "test_stats" in ref:
        _assert_dict_close(
            res.test_stats, ref["test_stats"], f"{label}/test_stats"
        )
        assert_k_class_p_values_close(
            res.p_values,
            ref["p_values"],
            f"{label}/p_values",
            rtol=RTOL,
        )
        for bound, side in enumerate(("conf_lower", "conf_upper")):
            _assert_dict_close(
                {k: v[bound] for k, v in res.conf_int.items()},
                {k: v[bound] for k, v in ref["conf_int"].items()},
                f"{label}/{side}",
            )
        assert res.stat_df == ref["stat_df"], f"{label}/stat_df"
        _assert_close(
            res.wald_statistic, ref["f_statistic"], f"{label}/f_statistic"
        )
        assert_p_value_floored(
            res.wald_p_value,
            ref["f_p_value"],
            f"{label}/f_p_value",
            rtol=RTOL,
            atol=ATOL,
        )

    if ref["overid_statistic"] is None:
        assert res.overid_statistic is None, f"{label}/overid_statistic"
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
