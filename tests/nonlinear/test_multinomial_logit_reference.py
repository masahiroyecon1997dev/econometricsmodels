"""MultinomialLogitの主リファレンス（statsmodels `MNLogit`）による数値比較テスト。

`tests/fixtures/benchmarks/multinomial_logit.json`（`benchmark/nonlinear/fixtures/
generate_multinomial_logit_fixtures.py`で生成）を読み込み、多項ロジットのDGPによる合成
データシナリオ×classical/hc0 + クラスター + Wooldridge実データ（alcohol）で、係数・
標準誤差・検定統計量・適合度統計量・的中表・予測確率・限界効果を比べる。

`cov_type="hc1"`・`"opg"`はstatsmodelsに無い（`hc1`はHC0と同じ値）ので、
`test_multinomial_logit_crosscheck.py`（Rが主リファレンス）で比べる。
"""

from __future__ import annotations

import pytest
from _assertions import assert_cov_params_close
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _multinomial_checks import (
    check_predictions,
    check_result,
    fit,
    fit_scenario,
    flat_result,
)
from _tolerances import TOLERANCES

from benchmark.common import ALCOHOL_CLUSTER
from benchmark.common.load_wooldridge import load_alcohol_status
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    MULTINOMIAL_BASE_CATEGORY,
    MULTINOMIAL_STATSMODELS_COV_TYPES,
    NON_NEWTON_SOLVERS,
)
from benchmark.nonlinear.datasets import MULTINOMIAL_NUMERIC_SCENARIOS
from benchmark.nonlinear.fixtures._multinomial_fixtures import (
    baseline_cluster_groups,
    load_scenario,
)

_TOL = TOLERANCES["multinomial_logit_reference"]
_OPTION_CASES = [*MULTINOMIAL_STATSMODELS_COV_TYPES, "cluster"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(BENCHMARKS_DIR / "multinomial_logit.json")


def _baseline_case(fixtures, group, cov_type, **options):
    """baselineのオプションの派生（`group`の下の`cov_type`の葉）を推定して比べる。"""
    df, x_cols = load_scenario("baseline")
    if cov_type == "cluster":
        options["groups"] = baseline_cluster_groups(df.height)["cluster"]
    res = fit(df, x_cols, cov_type, **options)
    ref = fixtures["synthetic"]["baseline"][group][cov_type]
    check_result(
        res,
        ref,
        f"baseline/{group}/{cov_type}",
        _TOL,
        confidence_level=options.get("confidence_level", 0.95),
    )
    return res


# ── 凍結フィクスチャとの数値照合（合成データ） ───────────────────────


@pytest.mark.parametrize("cov_type", MULTINOMIAL_STATSMODELS_COV_TYPES)
def test_matches_statsmodels(fixtures, cov_type):
    df, x_cols = load_scenario("baseline")
    res = fit(df, x_cols, cov_type)
    check_result(
        res,
        fixtures["synthetic"]["baseline"][cov_type],
        f"baseline/{cov_type}",
        _TOL,
    )


def test_predict_matches_statsmodels(fixtures):
    df, x_cols = load_scenario("baseline")
    check_predictions(
        fit(df, x_cols, "classical"),
        df,
        fixtures["synthetic"]["baseline"]["classical"],
        "baseline",
        _TOL,
    )


@pytest.mark.parametrize(
    "name", ["cluster", "cluster_imbalanced", "cluster_g10"]
)
def test_cluster_matches_statsmodels(fixtures, name):
    df, x_cols = load_scenario("baseline")
    groups = baseline_cluster_groups(df.height)[name]
    res = fit(df, x_cols, "cluster", groups=groups)
    check_result(
        res, fixtures["synthetic"]["baseline"][name], f"baseline/{name}", _TOL
    )


@pytest.mark.parametrize("cov_type", MULTINOMIAL_STATSMODELS_COV_TYPES)
@pytest.mark.parametrize(
    "scenario", [s for s in MULTINOMIAL_NUMERIC_SCENARIOS if s != "baseline"]
)
def test_scenario_matches_statsmodels(fixtures, scenario, cov_type):
    df, x_cols = load_scenario(scenario)
    res = fit_scenario(scenario, df, x_cols, cov_type)
    check_result(
        res,
        fixtures["synthetic"][scenario][cov_type],
        f"{scenario}/{cov_type}",
        _TOL,
    )


@pytest.mark.parametrize("scenario", MULTINOMIAL_NUMERIC_SCENARIOS)
def test_hc1_matches_rescaled_statsmodels_hc0(fixtures, scenario):
    """`hc1`はHC0に`n/(n-p)`を掛けたもの（`p`は全カテゴリの係数の数）。

    statsmodelsに`hc1`は無いので、HC0の行列から作る（`hc1`の主リファレンスはR）。
    """
    df, x_cols = load_scenario(scenario)
    ref = fixtures["synthetic"][scenario]["hc0"]["cov_params"]
    factor = df.height / (df.height - len(ref))
    assert_cov_params_close(
        flat_result(fit_scenario(scenario, df, x_cols, "hc1")).cov_params,
        {
            row: {key: value * factor for key, value in values.items()}
            for row, values in ref.items()
        },
        f"{scenario}/hc1",
        rtol=_TOL["rtol"],
    )


# ── 凍結フィクスチャとの数値照合（オプション） ───────────────────────


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_no_intercept_matches_statsmodels(fixtures, cov_type):
    _baseline_case(fixtures, "no_intercept", cov_type, include_intercept=False)


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_confidence_level_matches_statsmodels(fixtures, cov_type):
    _baseline_case(
        fixtures,
        "confidence_level",
        cov_type,
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_base_category_matches_statsmodels(fixtures, cov_type):
    res = _baseline_case(
        fixtures,
        "base_category",
        cov_type,
        base_category=MULTINOMIAL_BASE_CATEGORY,
    )
    assert res.base_category == MULTINOMIAL_BASE_CATEGORY


@pytest.mark.parametrize("solver", NON_NEWTON_SOLVERS)
def test_solver_matches_statsmodels(fixtures, solver):
    """`bfgs`・`lbfgs`は、statsmodelsの`newton`の値と比べる（停止点の差の分だけ緩い）。"""
    df, x_cols = load_scenario("baseline")
    res = fit(df, x_cols, "classical", solver=solver)
    check_result(
        res,
        fixtures["synthetic"]["baseline"]["classical"],
        f"baseline/{solver}",
        _TOL | TOLERANCES["multinomial_logit_solver"],
    )


# ── 凍結フィクスチャとの数値照合（実データ） ─────────────────────────


@pytest.mark.parametrize("cov_type", _OPTION_CASES)
def test_alcohol_matches_statsmodels(fixtures, cov_type):
    df = load_alcohol_status()
    x_cols = [c for c in df.columns if c != "y"]
    groups = df[ALCOHOL_CLUSTER].to_list() if cov_type == "cluster" else None
    res = fit(df, x_cols, cov_type, groups=groups)
    check_result(
        res,
        fixtures["wooldridge"]["alcohol"][cov_type],
        f"alcohol/{cov_type}",
        _TOL,
    )
