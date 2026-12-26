"""`RE`の説明変数の無いモデル（`null_model=True`）の数値照合。

1. **plm**（`re_null_model.json`、
   `benchmark/panel/fixtures/generate_re_null_model_fixtures.py`）: `variance_method=
   "wallace_hussain"`の1-way・2-way。plmの`swar`・`amemiya`は説明変数の無いモデルで失敗する。
2. **linearmodels**（ライブ）: 1-wayのSwamy-Arora（既定）。不均衡パネルは`small_sample=True`で
   本実装（`plm`の式）と一致する。
3. **仕様どおりの独立な手計算**（`_re_oracle.py`）: 全ケース×3つの推定法×1-way・2-way×全
   `cov_type`。Swamy-Aroraの2-wayはここだけが参照になる。
"""

from __future__ import annotations

from functools import cache

import pandas as pd
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
)
from _constants import BENCHMARKS_DIR, DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _helpers import load_wooldridge_dataset
from _re_oracle import assert_stats_close, hand_computed, result_stats
from _tolerances import TOLERANCES
from econometricsmodels import RE, REOptions
from linearmodels.panel import RandomEffects

from benchmark.panel.re_null_model_cases import (
    CASES,
    COV_TYPES,
    WAGEPAN_CSV,
    Case,
)

_TOL = TOLERANCES["re_null_model"]
_RTOL = _TOL["rtol"]
_ATOL = _TOL["atol"]
_RTOL_P = _TOL["rtol_p_value"]

_FIXTURES = load_fixtures_with_cov(BENCHMARKS_DIR / "re_null_model.json")

_CASE_IDS = [case.name for case in CASES]

_METHODS = ["swamy_arora", "wallace_hussain", "amemiya"]


@cache
def _data(csv: str) -> pl.DataFrame:
    if csv == WAGEPAN_CSV:
        return load_wooldridge_dataset("wagepan")
    return pl.read_csv(DATA_DIR / f"{csv}.csv")


def _fit(
    case: Case,
    *,
    two_way: bool,
    cov_type: str = "classical",
    variance_method: str = "swamy_arora",
):
    effects = [case.entity_col]
    if two_way:
        effects.append(case.time_col)
    options = REOptions(
        null_model=True,
        cov_type=cov_type,
        variance_method=variance_method,
        cluster=case.entity_col if cov_type == "cluster" else None,
        dk_time=case.time_col if cov_type == "dk" else None,
    )
    return RE(
        _data(case.csv),
        y=case.y_col,
        x=[],
        effects=effects,
        options=options,
    ).fit()


def _fixture(case: Case) -> dict:
    group = "wooldridge" if case.csv == WAGEPAN_CSV else "synthetic"
    return _FIXTURES[group][case.name]


# ── 凍結フィクスチャとの数値照合（plm） ──────────────────────────


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_wallace_hussain_matches_plm(case, two_way):
    entries = _fixture(case)["two_way" if two_way else "one_way"]
    for cov_type, ref in entries.items():
        res = _fit(
            case,
            two_way=two_way,
            cov_type=cov_type,
            variance_method="wallace_hussain",
        )
        label = f"{case.name}/{cov_type}"
        assert_dict_close(
            res.params,
            ref["params"],
            f"{label}/params",
            rtol=_RTOL,
            atol=_ATOL,
        )
        for key in ("sigma2_eps", "sigma2_u", "sigma2_lambda"):
            if key in ref:
                assert_close(
                    getattr(res, key),
                    ref[key],
                    f"{label}/{key}",
                    rtol=_RTOL,
                    atol=_ATOL,
                )
        if "std_errors" not in ref:
            continue
        for key in ("std_errors", "test_stats"):
            assert_dict_close(
                getattr(res, key),
                ref[key],
                f"{label}/{key}",
                rtol=_RTOL,
                atol=_ATOL,
            )
        assert_dict_close(
            res.p_values,
            ref["p_values"],
            f"{label}/p_values",
            rtol=_RTOL_P,
            atol=0.0,
        )
        for side in (0, 1):
            assert_close(
                res.conf_int["const"][side],
                ref["conf_int"]["const"][side],
                f"{label}/conf_int/{side}",
                rtol=_RTOL,
                atol=_ATOL,
            )
        assert_cov_params_close(
            res.cov_params, ref["cov_params"], label, rtol=_RTOL
        )


# ── ライブ linearmodels との照合 ─────────────────────────────────


@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_one_way_swamy_arora_matches_linearmodels(case):
    df = _data(case.csv)
    frame = pd.DataFrame(
        {
            "entity": df[case.entity_col].to_numpy(),
            # linearmodelsは時点の列に数値を要求する。順序は結果に影響しない。
            "time": df[case.time_col].rank("dense").to_numpy(),
            "y": df[case.y_col].to_numpy(),
        }
    ).set_index(["entity", "time"])
    ref = RandomEffects(
        frame.y, pd.DataFrame({"const": 1.0}, index=frame.index)
    ).fit(small_sample=True)

    res = _fit(case, two_way=False)

    decomposition = ref.variance_decomposition
    for label, ours, theirs in [
        ("const", res.params["const"], ref.params["const"]),
        ("se", res.std_errors["const"], ref.std_errors["const"]),
        ("sigma2_eps", res.sigma2_eps, decomposition["Residual"]),
        ("sigma2_u", res.sigma2_u, decomposition["Effects"]),
        ("icc", res.icc, decomposition["Percent due to Effects"]),
    ]:
        assert_close(
            ours, theirs, f"{case.name}/{label}", rtol=_RTOL, atol=_ATOL
        )


# ── 手計算との照合（全cov_type） ─────────────────────────────────


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_null_model_matches_the_hand_computation(case, method, two_way):
    df = _data(case.csv)
    for cov_type in COV_TYPES:
        res = _fit(
            case,
            two_way=two_way,
            cov_type=cov_type,
            variance_method=method,
        )
        ref = hand_computed(
            df,
            [],
            cov_type,
            two_way=two_way,
            variance_method=method,
            entity_col=case.entity_col,
            time_col=case.time_col,
            y_col=case.y_col,
        )
        label = f"{case.name}/{method}/{cov_type}"
        assert_stats_close(
            result_stats(res),
            ref,
            label,
            rtol=_RTOL,
            atol=_ATOL,
            rtol_p_value=_RTOL_P,
        )
