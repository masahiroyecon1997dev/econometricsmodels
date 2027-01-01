"""Tobitの主リファレンス（R `AER::tobit` ＝ `survival::survreg`）による数値比較テスト。

`tests/fixtures/benchmarks/tobit.json`（`benchmark/nonlinear/fixtures/
generate_tobit_fixtures.py` で生成）を読み込み、打ち切り比率違い・右/区間打ち切り・
構造的悪条件の合成シナリオ × classical/opg/hc0/hc1 + クラスター（均等・不均衡・
G>q 境界）+ solver(bfgs/lbfgs) + Wooldridge 実データ（mroz `hours`、Example 17.2）で、
係数・標準誤差・検定統計量・適合度統計量・限界効果・予測値・打ち切り適合度を
相対誤差 1e-8 で厳密比較する（`.claude/rules/testing-policy.md`「許容誤差」の基本方針）。

役割分担（Logit/Probit の `test_<手法>_*.py` と同じ4分割）:
    - 成功パスの構造・API・オプション反映・predict/marginal_effects/
      censoring_fit_check の構造: `test_tobit_api.py`
    - `ValidationError`/`ComputationError` パス: `test_tobit_validation.py`
    - 主リファレンス（`AER::tobit`）との厳密な数値一致: このファイル
    - 独立実装（`censReg`）とのクロスチェック: `test_tobit_crosscheck.py`

`AER::tobit` は `survival::survreg` の薄いラッパーで係数・スケール・vcov・logLik は
survreg 由来。survreg は内部で `(β, log σ)` を最適化するが、本実装が公開する
`(β, σ)` 空間へヤコビアン `diag(1,…,1, σ)` で変換した値と実測で係数 ~3e-9・
標準誤差 ~1e-9・対数尤度 ~1e-12 で一致する。

Note:
    mroz（`hours` 生スケール）は説明変数のスケール差が大きく、信頼区間の端点が
    0 近傍になる係数で相対誤差が ~1.4e-8 まで増幅する（係数・SE 本体は ~3e-10）。
    このシナリオの `conf_int` のみ緩めた許容誤差を使う（`tests/support/common/_tolerances.py`）。
    テスト対象フィクスチャは主・交差検証で構造が同一のため、テスト本体は
    `_tobit_checks.py` に集約している（`test_tobit_crosscheck.py` も同モジュールを使う）。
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

_TOL = TOLERANCES["tobit_reference"]
FIXTURE_PATH = BENCHMARKS_DIR / "tobit.json"


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return _checks.load_fixtures(FIXTURE_PATH)


def _tolerances(scenario: str) -> dict:
    rtol = _TOL["rtol"]
    rtol_conf_int = _TOL["rtol_mroz_conf_int"] if scenario == "mroz" else rtol
    return {
        "rtol_point": rtol,
        "rtol_inference": rtol,
        "rtol_conf_int": rtol_conf_int,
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
def test_matches_aer_tobit(fixtures, scenario, cov_type):
    ref = fixtures["synthetic"][scenario][cov_type]
    res = _checks.build_fit(scenario, cov_type, ref)
    _checks.check_result(
        res, ref, f"{scenario}/{cov_type}", **_tolerances(scenario)
    )


@pytest.mark.parametrize("cov_type", BOUNDARY_COV_TYPES)
@pytest.mark.parametrize("scenario", _checks.BOUNDARY_SCENARIOS)
def test_boundary_df0_matches_aer_tobit(fixtures, scenario, cov_type):
    """`n = k + 1`（残差自由度0）は、`hc1`・`cluster`・`opg`以外で推定できる。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    res = _checks.build_fit(scenario, cov_type, ref)
    assert res.df_resid == 0
    _checks.check_result(
        res, ref, f"{scenario}/{cov_type}", **_boundary_tolerances()
    )


@pytest.mark.parametrize("cov_key", _checks.CLUSTER_COV_KEYS)
def test_cluster_matches_aer_tobit(fixtures, cov_key):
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
def test_no_intercept_matches_aer_tobit(fixtures, cov_type):
    ref = fixtures["synthetic"]["no_intercept"][cov_type]
    res = _checks.build_no_intercept_fit(cov_type, ref)
    _checks.check_result(
        res,
        ref,
        f"no_intercept/{cov_type}",
        **_tolerances(_checks.BASELINE_SCENARIO),
    )


@pytest.mark.parametrize("solver", _checks.METHODS)
def test_solver_matches_aer_tobit(fixtures, solver):
    ref = fixtures["synthetic"]["solver"][solver]
    res = _checks.build_method_fit(solver, ref)
    _checks.check_result(res, ref, f"solver/{solver}", **_solver_tolerances())


def _combination_tolerances(scenario: str) -> dict:
    if scenario == "mroz":
        rtol_point = _TOL["rtol_mroz_solver_point"]
        rtol_inference = _TOL["rtol_mroz_solver_inference"]
    else:
        rtol_point = rtol_inference = _TOL["rtol_solver_combination"]
    return {
        "rtol_point": rtol_point,
        "rtol_inference": rtol_inference,
        "rtol_conf_int": rtol_inference,
        "atol": _TOL["atol"],
    }


@pytest.mark.parametrize("solver", _checks.METHODS)
@pytest.mark.parametrize(
    ("scenario", "cov_key"),
    _checks.SOLVER_COMBINATION_CASES
    + _checks.SOLVER_COMBINATION_CASES_REAL_DATA,
)
def test_solver_combination_matches_aer_tobit(
    fixtures, scenario, cov_key, solver
):
    ref = fixtures[_checks.fixture_group(scenario)][scenario][cov_key]
    res = _checks.build_fit(scenario, cov_key, ref, solver=solver)
    _checks.check_result(
        res,
        ref,
        f"{scenario}/{cov_key}/{solver}",
        **_combination_tolerances(scenario),
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_mroz_matches_aer_tobit(fixtures, cov_type):
    ref = fixtures["wooldridge"]["mroz"][cov_type]
    res = _checks.build_fit("mroz", cov_type, ref)
    _checks.check_result(res, ref, f"mroz/{cov_type}", **_tolerances("mroz"))
