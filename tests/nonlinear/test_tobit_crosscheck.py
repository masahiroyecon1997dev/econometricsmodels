"""Tobitの独立実装（R `censReg` ＝ `maxLik` エンジン）による数値比較テスト。

`tests/fixtures/benchmarks/tobit_crosscheck.json`（`benchmark/nonlinear/fixtures/
generate_tobit_crosscheck_fixtures.py` で生成）を読み込み、`test_tobit_reference.py`
と同じケース・同じフィールドを `censReg` とクロスチェックする。役割分担は
`test_tobit_reference.py` の docstring 参照（`.claude/rules/testing-policy.md`
「リファレンス実装」）。

`docs/spec/nonlinear-common.md` 8章:「`survreg` と `maxLik` は
最適化実装が完全に独立しているため交差検証として組み合わせる価値が高い」。
主リファレンス（`AER::tobit`）と交差検証（`censReg`）がどちらも R 実装のため、
限界効果等の手計算箇所は `run_tobit_crosscheck.R` 内で本実装の閉形式を再現し、
`numDeriv` による数値微分と一致することを別途確認している（同スクリプト参照）。

Note:
    許容誤差は基本 1e-8（`censReg` 側の maxLik 収束を reltol=1e-14 まで詰めたため、
    合成シナリオは点推定・SE・限界効果とも ~2e-9 で一致する）。ただし以下は
    実測乖離に基づき個別に緩める（`tests/support/common/_tolerances_nonlinear.py` の `tobit_crosscheck`）:
        - `high_condition_number`（x1,x2 相関 0.999）の SE・z・信頼区間・限界効果 SE:
          悪条件下で2つの独立最適化器の解の僅差が分散系で ~1.9e-8 まで増幅する。
        - `mroz`（`hours` 生スケール）の SE・z・Wald・信頼区間・限界効果 SE:
          `censReg` の maxLik が生スケール悪条件データで `survreg` ほど収束が詰まらず
          ~1e-7〜3e-5 乖離する（点推定は ~3e-9 で一致。engine と主リファレンス
          `survreg` は同データで ~3e-10 一致するため `censReg` 側の収束限界）。
"""

from __future__ import annotations

import _tobit_checks as _checks
import pytest
from _constants import BENCHMARKS_DIR
from _tolerances import TOLERANCES

from benchmark.nonlinear.constants import (
    BOUNDARY_COV_TYPES,
    NON_CLUSTER_COV_TYPES,
)

_TOL = TOLERANCES["tobit_crosscheck"]
FIXTURE_PATH = BENCHMARKS_DIR / "tobit_crosscheck.json"


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return _checks.load_fixtures(FIXTURE_PATH)


def _tolerances(scenario: str) -> dict:
    rtol = _TOL["rtol"]
    rtol_inference = rtol
    if scenario == "high_condition_number":
        rtol_inference = _TOL["rtol_high_condition_number"]
    elif scenario == "mroz":
        rtol_inference = _TOL["rtol_mroz"]
    return {
        # 点推定・尤度系は全シナリオで基本方針どおり厳密（実測 ~3e-9）。
        "rtol_point": rtol,
        "rtol_inference": rtol_inference,
        "rtol_conf_int": rtol_inference,
        "atol": _TOL["atol"],
    }


def _boundary_tolerances() -> dict:
    return {
        "rtol_point": _TOL["rtol_boundary_df0_point"],
        "rtol_inference": _TOL["rtol_boundary_df0_inference"],
        "rtol_conf_int": _TOL["rtol_boundary_df0_conf_int"],
        "atol": _TOL["atol"],
    }


def _solver_tolerances() -> dict:
    rtol = _TOL["rtol_solver"]
    return {
        "rtol_point": rtol,
        "rtol_inference": rtol,
        "rtol_conf_int": rtol,
        "atol": _TOL["atol"],
    }


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
@pytest.mark.parametrize("scenario", _checks.SCENARIOS)
def test_matches_censreg(fixtures, scenario, cov_type):
    ref = fixtures["synthetic"][scenario][cov_type]
    res = _checks.build_fit(scenario, cov_type, ref)
    _checks.check_result(
        res, ref, f"{scenario}/{cov_type}", **_tolerances(scenario)
    )


@pytest.mark.parametrize("cov_type", BOUNDARY_COV_TYPES)
@pytest.mark.parametrize("scenario", _checks.BOUNDARY_SCENARIOS)
def test_boundary_df0_matches_censreg(fixtures, scenario, cov_type):
    """`n = k + 1`（残差自由度0）は、`hc1`・`cluster`・`opg`以外で推定できる。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    res = _checks.build_fit(scenario, cov_type, ref)
    assert res.df_resid == 0
    _checks.check_result(
        res, ref, f"{scenario}/{cov_type}", **_boundary_tolerances()
    )


@pytest.mark.parametrize("cov_key", _checks.CLUSTER_COV_KEYS)
def test_cluster_matches_censreg(fixtures, cov_key):
    ref = fixtures["synthetic"][_checks.BASELINE_SCENARIO][cov_key]
    res = _checks.build_fit(_checks.BASELINE_SCENARIO, cov_key, ref)
    _checks.check_result(
        res,
        ref,
        f"{_checks.BASELINE_SCENARIO}/{cov_key}",
        **_tolerances(_checks.BASELINE_SCENARIO),
    )


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_no_intercept_matches_censreg(fixtures, cov_type):
    ref = fixtures["synthetic"]["no_intercept"][cov_type]
    res = _checks.build_no_intercept_fit(cov_type, ref)
    _checks.check_result(
        res,
        ref,
        f"no_intercept/{cov_type}",
        **_tolerances(_checks.BASELINE_SCENARIO),
    )


@pytest.mark.parametrize("solver", _checks.METHODS)
def test_solver_matches_censreg(fixtures, solver):
    ref = fixtures["synthetic"]["solver"][solver]
    res = _checks.build_method_fit(solver, ref)
    _checks.check_result(res, ref, f"solver/{solver}", **_solver_tolerances())


def _combination_tolerances() -> dict:
    rtol = _TOL["rtol_solver_combination"]
    return {
        "rtol_point": rtol,
        "rtol_inference": rtol,
        "rtol_conf_int": rtol,
        "atol": _TOL["atol"],
    }


@pytest.mark.parametrize("solver", _checks.METHODS)
@pytest.mark.parametrize(
    ("scenario", "cov_key"), _checks.SOLVER_COMBINATION_CASES
)
def test_solver_combination_matches_censreg(
    fixtures, scenario, cov_key, solver
):
    ref = fixtures["synthetic"][scenario][cov_key]
    res = _checks.build_fit(scenario, cov_key, ref, solver=solver)
    _checks.check_result(
        res,
        ref,
        f"{scenario}/{cov_key}/{solver}",
        **_combination_tolerances(),
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_mroz_matches_censreg(fixtures, cov_type):
    ref = fixtures["wooldridge"]["mroz"][cov_type]
    res = _checks.build_fit("mroz", cov_type, ref)
    _checks.check_result(res, ref, f"mroz/{cov_type}", **_tolerances("mroz"))
