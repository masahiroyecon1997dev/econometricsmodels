"""FE-GMM（`FEIV`）のHansen JとC統計量の、R ivreg2rとのクロスチェック。

`tests/fixtures/benchmarks/fe_iv_gmm_ivreg2r_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_gmm_ivreg2r_crosscheck_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_gmm_cases.py`の`ivreg2r_hansen_j_cases()`・`ivreg2r_c_stat_cases()`の全ケースで、
`overid_statistic`・`c_stat()`を比べる。ivreg2r（Stataの`ivreg2`の移植）は固定効果の吸収を持たない
ので、固定効果を除いた（within変換した）列に定数項なしの2段階GMMを当て、`dofminus`に吸収した効果の
数を渡す（Stataの`xtivreg2, fe`と同じ規則）。

## 何を確かめるか

`classical`・`robust`重みは、吸収した効果の数だけ`S`を`n/(n − n_absorbed)`倍する本実装の尺度が、
`xtivreg2, fe`の`dofminus`の規則と一致すること。`cluster`重みは補正しないこと。他の参照
（`momentfit`・`linearmodels`・numpyのオラクル）は、この倍率を手で掛けた値と比べており、倍率の規則自体は
`ivreg2r`が独立な参照になる。

## 検証範囲

- Hansen J: 1-way・多内生変数・不均衡・2-way・不均衡な2-way・3-way × 2段階GMMの重み（classical・
  robust・cluster）。
- C統計量: 同じ構造 × 重み × 検定（内生変数だけ・除外操作変数だけ・両方）。両方の検定は、検定する
  内生変数を外生変数側に移した式にしか作れないので、他の内生変数が残る構造（多内生変数）だけ。
- `ivreg2r`は反復GMM・1段階GMMに相当する推定を持たないので、含めない。
"""

from __future__ import annotations

import json
from functools import partial

import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _fe_iv_gmm_helpers import fit_c_stat_case, fit_case
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_gmm_cases import (
    ivreg2r_c_stat_cases,
    ivreg2r_hansen_j_cases,
    real_ivreg2r_c_stat_cases,
    real_ivreg2r_hansen_j_cases,
)
from benchmark.panel.fe_iv_real import REAL_DATASETS

_TOL = TOLERANCES["fe_iv_gmm_ivreg2r_crosscheck"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_p_close = partial(
    assert_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)

J_CASES = ivreg2r_hansen_j_cases()
C_CASES = ivreg2r_c_stat_cases()
REAL_J_CASES = real_ivreg2r_hansen_j_cases()
REAL_C_CASES = real_ivreg2r_c_stat_cases()


@pytest.fixture(scope="module")
def fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_gmm_ivreg2r_crosscheck.json"
    return json.loads(path.read_text())


def _paths(node: dict, prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    """葉（統計量の辞書）の経路の集合。葉は`statistic`のキーを持つ辞書。"""
    if "statistic" in node:
        return {prefix}
    return {
        path
        for key, child in node.items()
        for path in _paths(child, (*prefix, key))
    }


def _leaf(fixtures: dict, section: str, case) -> dict:
    """合成データは`synthetic/<section>/<構造>/...`、実データは`wooldridge/<データ名>/<section>/...`。"""
    if case.base.is_real:
        node = fixtures["wooldridge"][case.base.scenario][section]
        path = case.path[1:]
    else:
        node = fixtures["synthetic"][section]
        path = case.path
    for key in path:
        node = node[key]
    return node


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("case", J_CASES, ids=lambda case: case.label)
def test_hansen_j_matches_ivreg2r(fixtures, case) -> None:
    _check_hansen_j(fixtures, case)


@pytest.mark.parametrize("case", C_CASES, ids=lambda case: case.label)
def test_c_stat_matches_ivreg2r(fixtures, case) -> None:
    _check_c_stat(fixtures, case)


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("case", REAL_J_CASES, ids=lambda case: case.label)
def test_real_data_hansen_j_matches_ivreg2r(fixtures, case) -> None:
    _check_hansen_j(fixtures, case)


@pytest.mark.parametrize("case", REAL_C_CASES, ids=lambda case: case.label)
def test_real_data_c_stat_matches_ivreg2r(fixtures, case) -> None:
    _check_c_stat(fixtures, case)


def _check_hansen_j(fixtures, case) -> None:
    res = fit_case(case)
    ref = _leaf(fixtures, "hansen_j", case)
    label = case.label

    assert res.overid_df == ref["df"], label
    _close(res.overid_statistic, ref["statistic"], f"{label}/hansen_j")
    _p_close(res.overid_p_value, ref["p_value"], f"{label}/hansen_j_p_value")


def _check_c_stat(fixtures, case) -> None:
    res = fit_c_stat_case(case)
    ref = _leaf(fixtures, "c_stat", case)
    label = case.label

    assert res.df == ref["df"], label
    _close(res.statistic, ref["statistic"], f"{label}/statistic")
    _p_close(res.p_value, ref["p_value"], f"{label}/p_value")


def test_the_fixture_holds_exactly_the_leaves_of_the_cases(fixtures) -> None:
    """読み込んだ葉を全て比べていること（ケースが減っても古い葉が黙って残らない）。"""
    synthetic = fixtures["synthetic"]
    assert _paths(synthetic["hansen_j"]) == {c.path for c in J_CASES}
    assert _paths(synthetic["c_stat"]) == {c.path for c in C_CASES}
    real = fixtures["wooldridge"]
    assert set(real) == set(REAL_DATASETS)
    assert {
        (name, *path)
        for name, sections in real.items()
        for path in _paths(sections["hansen_j"])
    } == {c.path for c in REAL_J_CASES}
    assert {
        (name, *path)
        for name, sections in real.items()
        for path in _paths(sections["c_stat"])
    } == {c.path for c in REAL_C_CASES}
