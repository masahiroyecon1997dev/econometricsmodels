"""OrderedProbit の主リファレンス（statsmodels `OrderedModel`、`distr="probit"`、`method="newton"`）との
数値照合。

`tests/fixtures/benchmarks/ordered_probit.json`（`benchmark/nonlinear/fixtures/
generate_ordered_probit_fixtures.py`で生成）と、係数の分散共分散行列の
`ordered_probit_cov.json`を読み、係数・閾値・SE・z・p 値・信頼区間・共分散・適合度・
的中表・カテゴリ別確率を比べる。statsmodels の閾値（`τ_1`と`log`増分）は生成時に
直接の`τ`の尺度へデルタ法で変換してある。

許容誤差（`tests/support/common/_tolerances_nonlinear.py`の`ordered_probit_reference`）は3区分:
点推定・適合度・確率は厳密に、SE 系は statsmodels の Hessian・スコアが数値微分であることの
誤差を見込んだ値（`large_means`は平均の大きい列で数値 Hessian が悪条件になるので別の値）。
`cov_type`は`ORDERED_STATSMODELS_COV_TYPES`と`cluster`（`hc1`・`opg`は statsmodels に
対応が無く、R が主リファレンス。`test_ordered_probit_crosscheck.py`）。

`bfgs`/`lbfgs`は、同じシナリオの statsmodels（`newton`）の葉と比べる（statsmodels の
`bfgs`は`log`増分で最適化し停止が早いので照合先にしない）。テストの本体は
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
    ORDERED_STATSMODELS_COV_TYPES,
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
    return MODEL.load_fixtures()


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", ORDERED_STATSMODELS_COV_TYPES)
@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_matches_statsmodels(fixtures, scenario, cov_type):
    _ordered.check_matches_statsmodels(MODEL, fixtures, scenario, cov_type)


@pytest.mark.parametrize("cov_type", BOUNDARY_COV_TYPES)
@pytest.mark.parametrize("scenario", BOUNDARY_SCENARIOS)
def test_boundary_df0_matches_statsmodels(fixtures, scenario, cov_type):
    """`n = k + K - 1`（残差自由度0）は、`hc1`・`cluster`・`opg`以外で推定できる。"""
    _ordered.check_matches_statsmodels(MODEL, fixtures, scenario, cov_type)
    assert MODEL.fit_scenario(scenario, cov_type).df_resid == 0


def test_predict_matches_statsmodels(fixtures):
    _ordered.check_predict_matches_statsmodels(MODEL, fixtures)


def test_cluster_matches_statsmodels(fixtures):
    _ordered.check_cluster_case_matches_statsmodels(MODEL, fixtures, "cluster")


def test_cluster_imbalanced_matches_statsmodels(fixtures):
    _ordered.check_cluster_case_matches_statsmodels(
        MODEL, fixtures, "cluster_imbalanced"
    )


def test_cluster_g4_matches_statsmodels(fixtures):
    _ordered.check_cluster_case_matches_statsmodels(
        MODEL, fixtures, "cluster_g4"
    )


@pytest.mark.parametrize("offset", [-1, -3, 7])
def test_shifted_codes_matches_statsmodels(fixtures, offset):
    _ordered.check_shifted_codes_matches_statsmodels(MODEL, fixtures, offset)


@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    fixtures, scenario
):
    _ordered.check_hc1_matches_statsmodels_hc0_with_small_sample_factor(
        MODEL, fixtures, scenario
    )


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize("cov_type", ORDERED_STATSMODELS_COV_TYPES)
def test_confidence_level_matches_statsmodels(fixtures, cov_type):
    _ordered.check_confidence_level_matches_statsmodels(
        MODEL, fixtures, cov_type
    )


def test_confidence_level_cluster_matches_statsmodels(fixtures):
    _ordered.check_confidence_level_cluster_matches_statsmodels(
        MODEL, fixtures
    )


@pytest.mark.parametrize("solver", _ordered.SOLVERS)
@pytest.mark.parametrize(
    ("scenario", "cov_type"), _ordered.REFERENCE_SOLVER_CASES
)
def test_solver_matches_statsmodels_newton(
    fixtures, scenario, cov_type, solver
):
    _ordered.check_solver_matches_statsmodels_newton(
        MODEL, fixtures, scenario, cov_type, solver
    )


@pytest.mark.parametrize("solver", _ordered.SOLVERS)
@pytest.mark.parametrize("case", _ordered.REFERENCE_SOLVER_CLUSTER_CASES)
def test_solver_cluster_matches_statsmodels_newton(fixtures, case, solver):
    _ordered.check_solver_cluster_matches_statsmodels_newton(
        MODEL, fixtures, case, solver
    )


@pytest.mark.parametrize("solver", _ordered.SOLVERS)
def test_solver_happiness_cluster_matches_statsmodels_newton(fixtures, solver):
    _ordered.check_solver_happiness_cluster_matches_statsmodels_newton(
        MODEL, fixtures, solver
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize(
    "cov_type", [*ORDERED_STATSMODELS_COV_TYPES, "cluster"]
)
def test_happiness_matches_statsmodels(fixtures, cov_type):
    _ordered.check_happiness_matches_statsmodels(MODEL, fixtures, cov_type)


@pytest.mark.parametrize("cov_type", ORDERED_STATSMODELS_COV_TYPES)
def test_beauty_matches_statsmodels(fixtures, cov_type):
    _ordered.check_beauty_matches_statsmodels(MODEL, fixtures, cov_type)


def test_happiness_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    fixtures,
):
    _ordered.check_real_data_hc1_matches_statsmodels_hc0_with_small_sample_factor(
        MODEL, fixtures, "happiness"
    )


def test_beauty_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    fixtures,
):
    _ordered.check_real_data_hc1_matches_statsmodels_hc0_with_small_sample_factor(
        MODEL, fixtures, "beauty"
    )


# ── ライブ statsmodels との照合 ───────────────────────────────────────


def test_predict_new_data_matches_statsmodels():
    _ordered.check_predict_new_data_matches_statsmodels(MODEL)
