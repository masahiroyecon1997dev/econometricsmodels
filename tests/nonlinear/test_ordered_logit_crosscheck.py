"""OrderedLogit の独立実装（R: `MASS::polr` + `sandwich`）による数値照合。

`tests/fixtures/benchmarks/ordered_logit_crosscheck.json`（`benchmark/nonlinear/fixtures/
generate_ordered_logit_crosscheck_fixtures.py`で生成）と`ordered_logit_cov_crosscheck.json`を
読み、係数・閾値・SE・z・p 値・信頼区間・共分散・適合度・的中表・カテゴリ別確率（先頭10行・
列和・新規データ）を比べる。

Note:
    `cov_type="hc1"`・`"opg"`はここが主リファレンス（statsmodels の`OrderedModel`は`HC1`の
    小標本補正が無く、`opg`を持たない）。`classical`・`hc0`・`cluster`は主リファレンス
    （statsmodels）に対するクロスチェック。

    `polr`は BFGS 固定で、再 fit を繰り返しても点推定が 1e-7〜1e-6 程度でしか止まらない。
    SE は`polr`の解析勾配を差分した Hessian（差分幅を締めた）と、`estfun.polr`の解析スコアから
    作るので、点推定より精度が良い。許容誤差（`tests/support/_tolerances_nonlinear.py`の
    `ordered_logit_crosscheck`）は、点推定・適合度・確率、SE・共分散、z・p 値・信頼区間の
    3区分（`tests/support/_ordered_logit_checks.py`）。`polr`の設定と理由は
    `benchmark/nonlinear/references/run_polr_crosscheck.R`の冒頭。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _fixture_cov import load_fixtures_with_cov
from _ordered_logit_checks import (
    Tolerances,
    check_r_predictions,
    check_result,
    fit_baseline_cluster,
    fit_beauty,
    fit_happiness,
    fit_scenario,
)
from _tolerances import TOLERANCES

from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    NON_CLUSTER_COV_TYPES,
)
from benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures import (
    NUMERIC_SCENARIOS,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "benchmarks"
    / "ordered_logit_crosscheck.json"
)

_TOL = TOLERANCES["ordered_logit_crosscheck"]
TOL = Tolerances(
    rtol_params=_TOL["rtol_params"],
    rtol_se=_TOL["rtol_se"],
    rtol_inference=_TOL["rtol_inference"],
    atol=_TOL["atol"],
)


# bfgs/lbfgs を R の葉と比べる組み合わせ（シナリオ, cov_type）。statsmodels に無い opg・hc1 は
# R だけが参照なので、solver との組み合わせもここで比べる（classical・hc0・cluster は
# `test_ordered_logit_reference.py`が statsmodels の newton の葉と比べる）。
SOLVER_CASES = [
    (scenario, cov_type)
    for scenario in ("baseline", "near_separation", "k_max")
    for cov_type in ("opg", "hc1")
]
SOLVERS = ["bfgs", "lbfgs"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


def _check(res, ref: dict, label: str) -> None:
    check_result(res, ref, label, TOL)
    check_r_predictions(res, ref, label, TOL)


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_matches_r_polr(fixtures, scenario, cov_type):
    ref = fixtures["synthetic"][scenario][cov_type]
    _check(fit_scenario(scenario, cov_type), ref, f"{scenario}/{cov_type}")


def test_cluster_matches_r_polr(fixtures):
    ref = fixtures["synthetic"]["baseline"]["cluster"]
    _check(fit_baseline_cluster("cluster"), ref, "cluster")


def test_cluster_imbalanced_matches_r_polr(fixtures):
    ref = fixtures["synthetic"]["baseline"]["cluster_imbalanced"]
    _check(
        fit_baseline_cluster("cluster_imbalanced"), ref, "cluster_imbalanced"
    )


def test_cluster_g4_matches_r_polr(fixtures):
    ref = fixtures["synthetic"]["baseline"]["cluster_g4"]
    _check(fit_baseline_cluster("cluster_g4"), ref, "cluster_g4")


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_confidence_level_matches_r_polr(fixtures, cov_type):
    ref = fixtures["synthetic"]["baseline"]["confidence_level"][cov_type]
    res = fit_scenario(
        "baseline", cov_type, confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    _check(res, ref, f"confidence_level/{cov_type}")


def test_confidence_level_cluster_matches_r_polr(fixtures):
    ref = fixtures["synthetic"]["baseline"]["confidence_level"]["cluster"]
    res = fit_baseline_cluster(
        "cluster", confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    _check(res, ref, "confidence_level/cluster")


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(("scenario", "cov_type"), SOLVER_CASES)
def test_solver_matches_r_polr(fixtures, scenario, cov_type, solver):
    """bfgs/lbfgs の opg・hc1 が R と一致する（R は solver によらないので newton と同じ葉。
    bfgs/lbfgs と newton の差は最大`4.5e-7`で、点推定の許容誤差に収まる）。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    res = fit_scenario(scenario, cov_type, solver=solver)
    _check(res, ref, f"solver/{solver}/{scenario}/{cov_type}")


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("cov_type", [*NON_CLUSTER_COV_TYPES, "cluster"])
def test_happiness_matches_r_polr(fixtures, cov_type):
    ref = fixtures["wooldridge"]["happiness"][cov_type]
    _check(fit_happiness(cov_type), ref, f"happiness/{cov_type}")


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_beauty_matches_r_polr(fixtures, cov_type):
    ref = fixtures["wooldridge"]["beauty"][cov_type]
    _check(fit_beauty(cov_type), ref, f"beauty/{cov_type}")
