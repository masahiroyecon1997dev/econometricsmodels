"""FE-2SLS（`FEIV`）のDriscoll-Kraayの弱操作変数診断の、R ivreg2rとのクロスチェック。

`tests/fixtures/benchmarks/fe_iv_dk_diagnostics_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_dk_diagnostics_crosscheck_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_cases.py`の`ivreg2r_dk_cases()`の全ケースで、`kleibergen_paap()`のrk LM
（統計量・自由度・p値）とrk Wald Fを比べる。ivreg2r（Stataの`ivreg2`の移植）は固定効果の吸収を
持たないため、全水準のダミー変数を外生変数に入れた2SLSとして渡す（Frisch-Waugh-Lovell）。

## 検証範囲

- 1-way・2-way・3-wayの固定効果、内生変数が複数のシナリオ、不均衡なパネル、DKのバンド幅（既定・
  1・3・`T-2`）。
- DKのrk LMとrk Wald Fは、ivDiag・linearmodels・fixestのどれも計算しないので、このクロスチェックが
  唯一の独立した参照になる。
- DKの有効Fは、ivreg2rが返さないので比べない（参照が無い）。
"""

from __future__ import annotations

import json
from functools import partial

import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _fe_iv_helpers import fit_case, leaf
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_cases import ivreg2r_dk_cases

_TOL = TOLERANCES["fe_iv_dk_diagnostics_crosscheck"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_p_close = partial(
    assert_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)

CASES = ivreg2r_dk_cases()


@pytest.fixture(scope="module")
def fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_dk_diagnostics_crosscheck.json"
    return json.loads(path.read_text())


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_dk_kleibergen_paap_matches_ivreg2r(fixtures, case) -> None:
    kp = fit_case(case).kleibergen_paap()
    ref = leaf(fixtures, case)
    label = case.label

    _close(kp.rk_lm_statistic, ref["rk_lm_statistic"], f"{label}/rk_lm")
    assert kp.rk_lm_df == ref["rk_lm_df"], label
    _p_close(kp.rk_lm_p_value, ref["rk_lm_p_value"], f"{label}/rk_lm_p_value")
    _close(kp.rk_wald_f, ref["rk_wald_f"], f"{label}/rk_wald_f")
