"""Kleibergen-Paapの手計算（`benchmark/iv/references/kp_oracle.py`）の自己検証。

HC2・HC3のrk LMとrk Wald Fは、複数の内生変数ではどのパッケージも計算しない。参照値は
`kp_oracle`の手計算（ダミー変数を外生変数に入れる）で、本実装と同じ定義を書き起こしたものなので
**独立な参照ではない**。ここでは、手計算が信頼できる範囲を、パッケージがある量との一致で確かめる。

- linearmodels（`test_fe_iv_dummy_crosscheck.py`のフィクスチャ）: `hc1`のrk Wald F、
  クラスター（時点）のrk Wald Fとrk LM。内生変数が複数のシナリオを含む全ケース。
  `classical`は比べない（内生変数が複数のとき、手計算の等分散の分散は1〜2%ずれる）。
  HC2・HC3は`hc1`と、観測ごとの重みだけが違う。
- fixestの第一段階のWald F（`test_fe_iv_first_stage_hc_crosscheck.py`のフィクスチャ）: 内生変数が
  1個のHC2・HC3。レバレッジの定義（ダミーを含む`[外生変数, 除外操作変数]`のハット行列の対角）の確認。
"""

from __future__ import annotations

import json
from functools import partial

import pandas as pd
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _fe_iv_helpers import leaf
from _tolerances import TOLERANCES

from benchmark.iv.references.kp_oracle import KleibergenPaap, kleibergen_paap
from benchmark.panel.fe_iv_cases import (
    Case,
    dummy_cases,
    first_stage_hc_cases,
)
from benchmark.panel.references.dummy_2sls_ref import dummy_matrix

_LM = TOLERANCES["fe_iv_dummy_crosscheck"]
_FIXEST = TOLERANCES["fe_iv_first_stage_hc_crosscheck"]
_lm_close = partial(assert_close, rtol=_LM["rtol"], atol=_LM["atol"])
_fixest_close = partial(
    assert_close, rtol=_FIXEST["rtol"], atol=_FIXEST["atol"]
)

PACKAGE_CASES = [
    case for case in dummy_cases() if case.cov.cov_type in ("hc1", "cluster")
]


def _oracle(case: Case, cov: str) -> KleibergenPaap:
    df = pd.read_csv(case.csv_path)
    exog = pd.concat(
        [df[list(case.x_exog)], dummy_matrix(df, case.effects)], axis=1
    )
    return kleibergen_paap(
        df[list(case.x_endog)].to_numpy(dtype=float),
        exog.to_numpy(dtype=float),
        df[list(case.instruments)].to_numpy(dtype=float),
        cov,
        groups=df[case.cov.cluster].to_numpy()
        if case.cov.cov_type == "cluster"
        else None,
    )


@pytest.fixture(scope="module")
def dummy_fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_dummy_crosscheck.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def first_stage_fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_first_stage_hc_crosscheck.json"
    return json.loads(path.read_text())


# ── linearmodelsとの照合（hc1・クラスター） ──────────────────────────


@pytest.mark.parametrize("case", PACKAGE_CASES, ids=lambda case: case.label)
def test_oracle_matches_linearmodels(dummy_fixtures, case) -> None:
    ref = leaf(dummy_fixtures, case)
    kp = _oracle(case, case.cov.cov_type)
    label = case.label

    _lm_close(kp.rk_wald_f, ref["rk_wald_f"], f"{label}/rk_wald_f")
    if case.cov.cov_type == "cluster":
        # linearmodelsのhc1のrk LMはHC0基準なので、クラスターだけで比べる。
        _lm_close(kp.rk_lm_statistic, ref["rk_lm_statistic"], f"{label}/rk_lm")


def test_several_endogenous_variables_are_among_the_package_cases() -> None:
    assert any(len(case.x_endog) > 1 for case in PACKAGE_CASES)


# ── fixestの第一段階のWald Fとの照合（内生変数が1個のHC2・HC3） ────────


@pytest.mark.parametrize(
    "case", first_stage_hc_cases(), ids=lambda case: case.label
)
def test_oracle_matches_the_fixest_first_stage_wald_f(
    first_stage_fixtures, case
) -> None:
    ref = leaf(first_stage_fixtures, case)
    kp = _oracle(case, case.cov.cov_type)
    _fixest_close(kp.rk_wald_f, ref["rk_wald_f"], f"{case.label}/rk_wald_f")
