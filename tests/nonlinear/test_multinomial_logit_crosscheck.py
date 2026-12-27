"""MultinomialLogitの独立実装（R `nnet::multinom` + `sandwich`）とのクロスチェック。

`tests/fixtures/benchmarks/multinomial_logit_crosscheck.json`（`benchmark/nonlinear/
fixtures/generate_multinomial_logit_crosscheck_fixtures.py`で生成）を読み込む。ケースは
主リファレンス（`test_multinomial_logit_reference.py`）と同じで、`cov_type`はstatsmodelsに
無い`hc1`・`opg`を加えた5種（この2つはRが主リファレンス）。限界効果はR
`marginaleffects`（デルタ法のヤコビアンが数値微分なので、標準誤差の許容誤差が緩い）。
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _multinomial_checks import (
    check_predictions,
    check_result,
    fit,
    fit_scenario,
)
from _tolerances import TOLERANCES

from benchmark.common import ALCOHOL_CLUSTER
from benchmark.common.load_wooldridge import load_alcohol_status
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    MULTINOMIAL_BASE_CATEGORY,
    NON_CLUSTER_COV_TYPES,
)
from benchmark.nonlinear.datasets import MULTINOMIAL_NUMERIC_SCENARIOS
from benchmark.nonlinear.fixtures._multinomial_fixtures import (
    baseline_cluster_groups,
    load_scenario,
)

_TOL = TOLERANCES["multinomial_logit_crosscheck"]
_OPTION_CASES = [*NON_CLUSTER_COV_TYPES, "cluster"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(
        BENCHMARKS_DIR / "multinomial_logit_crosscheck.json"
    )


def _check(res, df, ref, label, **kwargs):
    """推定結果と予測確率を比べる。Rの仕上げが収束した参照値であることも確かめる。"""
    assert ref["converged"], label
    assert ref["polish_max_rel_change"] < 1e-10, (
        label
    )  # Rの仕上げの打ち切りの基準
    check_result(res, ref, label, _TOL, **kwargs)
    check_predictions(res, df, ref, label, _TOL)


def _baseline_case(fixtures, group, cov_type, **options):
    """baselineのオプションの派生（`group`の下の`cov_type`の葉）を推定して比べる。"""
    df, x_cols = load_scenario("baseline")
    if cov_type == "cluster":
        options["groups"] = baseline_cluster_groups(df.height)["cluster"]
    _check(
        fit(df, x_cols, cov_type, **options),
        df,
        fixtures["synthetic"]["baseline"][group][cov_type],
        f"baseline/{group}/{cov_type}",
        confidence_level=options.get("confidence_level", 0.95),
    )


# ── 凍結フィクスチャとの数値照合（合成データ） ───────────────────────


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_matches_nnet(fixtures, cov_type):
    df, x_cols = load_scenario("baseline")
    _check(
        fit(df, x_cols, cov_type),
        df,
        fixtures["synthetic"]["baseline"][cov_type],
        f"baseline/{cov_type}",
    )


@pytest.mark.parametrize(
    "name", ["cluster", "cluster_imbalanced", "cluster_g10"]
)
def test_cluster_matches_nnet(fixtures, name):
    df, x_cols = load_scenario("baseline")
    groups = baseline_cluster_groups(df.height)[name]
    _check(
        fit(df, x_cols, "cluster", groups=groups),
        df,
        fixtures["synthetic"]["baseline"][name],
        f"baseline/{name}",
    )


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
@pytest.mark.parametrize(
    "scenario", [s for s in MULTINOMIAL_NUMERIC_SCENARIOS if s != "baseline"]
)
def test_scenario_matches_nnet(fixtures, scenario, cov_type):
    df, x_cols = load_scenario(scenario)
    _check(
        fit_scenario(scenario, df, x_cols, cov_type),
        df,
        fixtures["synthetic"][scenario][cov_type],
        f"{scenario}/{cov_type}",
    )


# ── 凍結フィクスチャとの数値照合（オプション） ───────────────────────


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_no_intercept_matches_nnet(fixtures, cov_type):
    _baseline_case(fixtures, "no_intercept", cov_type, include_intercept=False)


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_confidence_level_matches_nnet(fixtures, cov_type):
    _baseline_case(
        fixtures,
        "confidence_level",
        cov_type,
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_base_category_matches_nnet(fixtures, cov_type):
    _baseline_case(
        fixtures,
        "base_category",
        cov_type,
        base_category=MULTINOMIAL_BASE_CATEGORY,
    )


# ── 凍結フィクスチャとの数値照合（実データ） ─────────────────────────


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_alcohol_matches_nnet(fixtures, cov_type):
    df = load_alcohol_status()
    x_cols = [c for c in df.columns if c != "y"]
    groups = df[ALCOHOL_CLUSTER].to_list() if cov_type == "cluster" else None
    _check(
        fit(df, x_cols, cov_type, groups=groups),
        df,
        fixtures["wooldridge"]["alcohol"][cov_type],
        f"alcohol/{cov_type}",
    )
