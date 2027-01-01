"""OrderedProbit の独立実装（R: `MASS::polr(method="probit")` + `sandwich`）による数値照合。

`tests/fixtures/benchmarks/ordered_probit_crosscheck.json`（`benchmark/nonlinear/fixtures/
generate_ordered_probit_crosscheck_fixtures.py`で生成）と`ordered_probit_cov_crosscheck.json`を
読み、係数・閾値・SE・z・p 値・信頼区間・共分散・適合度・的中表・カテゴリ別確率（先頭10行・
列和・新規データ）を比べる。

Note:
    `cov_type="hc1"`・`"opg"`はここが主リファレンス（statsmodels の`OrderedModel`は`HC1`の
    小標本補正が無く、`opg`を持たない）。`classical`・`hc0`・`cluster`は主リファレンス
    （statsmodels）に対するクロスチェック。

    `polr`は BFGS 固定で、再 fit を繰り返しても点推定が 1e-7〜1e-6 程度でしか止まらない。
    SE は`polr`の解析勾配を差分した Hessian（差分幅を締めた）と、`estfun.polr`の解析スコアから
    作るので、点推定より精度が良い。許容誤差（`tests/support/common/_tolerances_nonlinear.py`の
    `ordered_probit_crosscheck`）は、点推定・適合度・確率、SE・共分散、z・p 値・信頼区間の
    3区分（`tests/support/nonlinear/_ordered_choice_checks.py`）。`polr`の設定と理由は
    `benchmark/nonlinear/references/run_polr_crosscheck.R`の冒頭。テストの本体は
    `_ordered_choice_checks.py`（OrderedLogit・OrderedProbit で共通）。
"""

from __future__ import annotations

import _ordered_choice_checks as _ordered
import pytest
from econometricsmodels import (
    OrderedProbit,
    OrderedProbitOptions,
    OrderedProbitResults,
)

from benchmark.nonlinear.constants import (
    BOUNDARY_COV_TYPES,
    NON_CLUSTER_COV_TYPES,
)
from benchmark.nonlinear.fixtures._ordered_fixtures import (
    BOUNDARY_SCENARIOS,
    NUMERIC_SCENARIOS,
)

MODEL = _ordered.OrderedChoiceModel(
    link="probit",
    estimator_cls=OrderedProbit,
    options_cls=OrderedProbitOptions,
    results_cls=OrderedProbitResults,
)


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return MODEL.load_fixtures("_crosscheck")


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_matches_r_polr(fixtures, scenario, cov_type):
    _ordered.check_matches_r_polr(MODEL, fixtures, scenario, cov_type)


@pytest.mark.parametrize("cov_type", BOUNDARY_COV_TYPES)
@pytest.mark.parametrize("scenario", BOUNDARY_SCENARIOS)
def test_boundary_df0_matches_r_polr(fixtures, scenario, cov_type):
    """`n = k + K - 1`（残差自由度0）は、`hc1`・`cluster`・`opg`以外で推定できる。"""
    _ordered.check_matches_r_polr(MODEL, fixtures, scenario, cov_type)
    assert MODEL.fit_scenario(scenario, cov_type).df_resid == 0


def test_cluster_matches_r_polr(fixtures):
    _ordered.check_cluster_case_matches_r_polr(MODEL, fixtures, "cluster")


def test_cluster_imbalanced_matches_r_polr(fixtures):
    _ordered.check_cluster_case_matches_r_polr(
        MODEL, fixtures, "cluster_imbalanced"
    )


def test_cluster_g4_matches_r_polr(fixtures):
    _ordered.check_cluster_case_matches_r_polr(MODEL, fixtures, "cluster_g4")


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_confidence_level_matches_r_polr(fixtures, cov_type):
    _ordered.check_confidence_level_matches_r_polr(MODEL, fixtures, cov_type)


def test_confidence_level_cluster_matches_r_polr(fixtures):
    _ordered.check_confidence_level_cluster_matches_r_polr(MODEL, fixtures)


@pytest.mark.parametrize("solver", _ordered.SOLVERS)
@pytest.mark.parametrize(
    ("scenario", "cov_type"), _ordered.CROSSCHECK_SOLVER_CASES
)
def test_solver_matches_r_polr(fixtures, scenario, cov_type, solver):
    _ordered.check_solver_matches_r_polr(
        MODEL, fixtures, scenario, cov_type, solver
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("cov_type", [*NON_CLUSTER_COV_TYPES, "cluster"])
def test_happiness_matches_r_polr(fixtures, cov_type):
    _ordered.check_happiness_matches_r_polr(MODEL, fixtures, cov_type)


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_beauty_matches_r_polr(fixtures, cov_type):
    _ordered.check_beauty_matches_r_polr(MODEL, fixtures, cov_type)
