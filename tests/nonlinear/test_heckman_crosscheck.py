"""Heckman の独立な R の計算と`momentfit`との数値照合。

独立な計算（`benchmark/nonlinear/references/run_heckman_crosscheck.R`）は定義の式から組んだもので、
全`cov_type`の推論の表・分散共分散行列（方程式をまたぐブロックを含む）・`sigma`・`rho`と丸め・
Wald 統計量・予測値・的中表・限界効果を比べる。頑健な共分散（`hc0`とクラスター）は
`momentfit`の丁度識別の GMM とも比べる。`sampleSelection`との照合は
`test_heckman_reference.py`。

最尤推定（`test_mle_*`）は、定義の尤度を R で直接最大化する計算
（`run_heckman_mle_crosscheck.R`）と、同じ量に対数尤度・情報量規準を加えて比べる。
"""

from __future__ import annotations

import _heckman_checks as checks
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_inference_close,
)
from _constants import MARGEFF_AT
from _tolerances import TOLERANCES

from benchmark.nonlinear.constants import (
    HECKMAN_BASELINE_SCENARIO,
    MLE_SOLVERS,
)
from benchmark.nonlinear.heckman_cases import (
    CROSSCHECK_CASES,
    MLE_CROSSCHECK_CASES,
    MOMENTFIT_CASES,
    HeckmanCase,
)

_TOL = TOLERANCES["heckman_crosscheck"]
RTOL = _TOL["rtol"]
TARGETS = ["expected_latent", "expected_selected", "prob_selected"]
_OPTION_GROUPS = ("no_intercept", "confidence_level")
_BASELINE = HECKMAN_BASELINE_SCENARIO


def _is_synthetic(case: HeckmanCase) -> bool:
    return case.group not in (*_OPTION_GROUPS, "mroz") and not (
        case.key.startswith("cluster")
    )


def _params(cases: list, predicate) -> list:
    return [
        pytest.param(c, id=f"{c.group}-{c.key}") for c in cases if predicate(c)
    ]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return checks.load(checks.CROSSCHECK_PATH)


@pytest.fixture(scope="module")
def mle_fixtures() -> dict:
    return checks.load(checks.MLE_CROSSCHECK_PATH)


@pytest.fixture(scope="module")
def momentfit_fixtures() -> dict:
    return checks.load(checks.MOMENTFIT_PATH)


def _p_value_check(ours: dict, ref: dict, label: str) -> None:
    assert_dict_close(ours, ref, label, rtol=_TOL["rtol_p_value"], atol=0.0)


def _assert_inference(
    res,
    ref: dict,
    label: str,
    *,
    rtol: float,
    rtol_conf_int: float = _TOL["rtol_conf_int"],
) -> None:
    assert_inference_close(
        checks.flat_result(res),
        ref,
        label,
        rtol=rtol,
        atol=0.0,
        rtol_conf_int=max(rtol, rtol_conf_int),
        p_value_check=_p_value_check,
    )


def _assert_model_statistics(res, ref: dict, label: str) -> None:
    for name in ("n_obs", "n_selected", "df_model", "rho_truncated"):
        assert getattr(res, name) == ref[name], f"{label}/{name}"
    for name in (
        "sigma",
        "rho",
        "wald_statistic",
        "selection_bias_statistic",
    ):
        assert_close(
            getattr(res, name),
            ref[name],
            f"{label}/{name}",
            rtol=RTOL,
            atol=0.0,
        )
    for name in ("wald_p_value", "selection_bias_p_value"):
        assert_close(
            getattr(res, name),
            ref[name],
            f"{label}/{name}",
            rtol=_TOL["rtol_p_value"],
            atol=0.0,
        )


def _assert_column(predicted: pl.Series, expected: list, label: str) -> None:
    values = predicted.to_list()
    for i, value in enumerate(expected):
        assert_close(values[i], value, f"{label}/[{i}]", rtol=RTOL, atol=0.0)


def _assert_predictions(res, ref: dict, label: str) -> None:
    assert set(ref["predictions"]) == set(TARGETS), label
    assert set(ref["predict_new_data"]) == set(TARGETS), label
    new_data = pl.DataFrame(ref["new_x"])
    for target in TARGETS:
        _assert_column(
            res.predict(target=target),
            ref["predictions"][target],
            f"{label}/predict/{target}",
        )
        predicted = res.predict(new_data=new_data, target=target)
        assert predicted.len() == len(ref["predict_new_data"][target])
        _assert_column(
            predicted,
            ref["predict_new_data"][target],
            f"{label}/predict_new_data/{target}",
        )
    table = [
        [row["predicted_0"], row["predicted_1"]] for row in res.pred_table()
    ]
    assert table == ref["pred_table"], f"{label}/pred_table"


def _assert_margeff(res, case: HeckmanCase, ref: dict, label: str) -> None:
    assert set(ref) == set(TARGETS), label
    for target in TARGETS:
        assert set(ref[target]) == set(MARGEFF_AT), f"{label}/{target}"
        for at in MARGEFF_AT:
            rows = res.marginal_effects(
                at=at,
                target=target,
                confidence_level=case.confidence_level,
            )
            assert [r["param_name"] for r in rows] == list(ref[target][at])
            for row in rows:
                name = row["param_name"]
                for key, value in ref[target][at][name].items():
                    rtol = _TOL["rtol_p_value"] if key == "p_value" else RTOL
                    # 区間の端点は0に近くなりうるので、標準誤差を尺度にした下限を置く。
                    atol = (
                        RTOL * ref[target][at][name]["std_error"]
                        if key.startswith("conf_")
                        else 0.0
                    )
                    assert_close(
                        row[key],
                        value,
                        f"{label}/margeff/{target}/{at}/{name}/{key}",
                        rtol=rtol,
                        atol=atol,
                    )


def _assert_matches_r(case: HeckmanCase, fixtures: dict) -> None:
    ref = checks.leaf(fixtures, case)
    res = checks.fit(case)
    label = f"{case.group}/{case.key}"
    _assert_inference(res, ref, label, rtol=RTOL)
    _assert_model_statistics(res, ref, label)
    _assert_predictions(res, ref, label)
    _assert_margeff(res, case, ref["margeff"], label)


def _assert_mle_matches_r(case: HeckmanCase, fixtures: dict) -> None:
    ref = checks.leaf(fixtures, case)
    res = checks.fit(case)
    label = f"{case.group}/{case.key}"
    _assert_inference(res, ref, label, rtol=RTOL, rtol_conf_int=RTOL)
    _assert_model_statistics(res, ref, label)
    assert res.df_resid == ref["df_resid"], label
    for name in ("log_likelihood", "aic", "bic"):
        assert_close(
            getattr(res, name),
            ref[name],
            f"{label}/{name}",
            rtol=RTOL,
            atol=0.0,
        )
    _assert_predictions(res, ref, label)
    _assert_margeff(res, case, ref["margeff"], label)


def _assert_matches_momentfit(case: HeckmanCase, fixtures: dict) -> None:
    ref = checks.leaf(fixtures, case)
    ours = checks.flat_result(checks.fit(case))
    label = f"{case.group}/{case.key}"
    assert_dict_close(
        ours.params,
        ref["params"],
        f"{label}/params",
        rtol=_TOL["rtol_momentfit_params"],
        atol=0.0,
    )
    assert_dict_close(
        ours.std_errors,
        ref["std_errors"],
        f"{label}/std_errors",
        rtol=_TOL["rtol_momentfit"],
        atol=0.0,
    )
    assert_cov_params_close(
        ours.cov_params,
        ref["cov_params"],
        label,
        rtol=_TOL["rtol_momentfit"],
    )


# ── 凍結フィクスチャとの数値照合（合成データ） ──────────────────────────


@pytest.mark.parametrize("case", _params(CROSSCHECK_CASES, _is_synthetic))
def test_matches_r(case, fixtures):
    _assert_matches_r(case, fixtures)


@pytest.mark.parametrize(
    "case",
    _params(
        CROSSCHECK_CASES,
        lambda c: c.key.startswith("cluster") and c.group == _BASELINE,
    ),
)
def test_cluster_matches_r(case, fixtures):
    _assert_matches_r(case, fixtures)


@pytest.mark.parametrize("case", _params(MLE_CROSSCHECK_CASES, _is_synthetic))
def test_mle_matches_r(case, mle_fixtures):
    _assert_mle_matches_r(case, mle_fixtures)


@pytest.mark.parametrize(
    "case",
    _params(
        MLE_CROSSCHECK_CASES,
        lambda c: c.key.startswith("cluster") and c.group == _BASELINE,
    ),
)
def test_mle_cluster_matches_r(case, mle_fixtures):
    _assert_mle_matches_r(case, mle_fixtures)


@pytest.mark.parametrize(
    "case", _params(MOMENTFIT_CASES, lambda c: c.group != "mroz")
)
def test_robust_covariance_matches_momentfit(case, momentfit_fixtures):
    _assert_matches_momentfit(case, momentfit_fixtures)


# ── 凍結フィクスチャとの数値照合（オプション） ──────────────────────────


@pytest.mark.parametrize(
    "case", _params(CROSSCHECK_CASES, lambda c: c.group == "no_intercept")
)
def test_no_intercept_matches_r(case, fixtures):
    _assert_matches_r(case, fixtures)


@pytest.mark.parametrize(
    "case", _params(CROSSCHECK_CASES, lambda c: c.group == "confidence_level")
)
def test_confidence_level_matches_r(case, fixtures):
    _assert_matches_r(case, fixtures)


@pytest.mark.parametrize(
    "case",
    _params(MLE_CROSSCHECK_CASES, lambda c: c.group in _OPTION_GROUPS),
)
def test_mle_options_match_r(case, mle_fixtures):
    """切片なしと、既定以外の`confidence_level`。"""
    _assert_mle_matches_r(case, mle_fixtures)


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_mle_solver_matches_r(solver, mle_fixtures):
    """各`solver`を既定の`tol`で解いても、参照値と一致する。"""
    case = next(
        c
        for c in MLE_CROSSCHECK_CASES
        if c.group == _BASELINE and c.key == "classical"
    )
    res = checks.fit(case, solver=solver, tol=None)
    assert res.solver == solver
    _assert_inference(
        res,
        checks.leaf(mle_fixtures, case),
        f"solver/{solver}",
        rtol=_TOL["rtol_default_tol"],
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_solver_matches_r(solver, fixtures):
    """各`solver`を既定の`tol`で解いた1段目でも、参照値と一致する。"""
    case = next(
        c
        for c in CROSSCHECK_CASES
        if c.group == _BASELINE and c.key == "classical"
    )
    res = checks.fit(case, solver=solver, tol=None)
    assert res.solver == solver
    _assert_inference(
        res,
        checks.leaf(fixtures, case),
        f"solver/{solver}",
        rtol=_TOL["rtol_default_tol"],
    )


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge mroz） ──────────


@pytest.mark.parametrize(
    "case", _params(CROSSCHECK_CASES, lambda c: c.group == "mroz")
)
def test_mroz_matches_r(case, fixtures):
    _assert_matches_r(case, fixtures)


@pytest.mark.parametrize(
    "case", _params(MLE_CROSSCHECK_CASES, lambda c: c.group == "mroz")
)
def test_mle_mroz_matches_r(case, mle_fixtures):
    _assert_mle_matches_r(case, mle_fixtures)


@pytest.mark.parametrize(
    "case", _params(MOMENTFIT_CASES, lambda c: c.group == "mroz")
)
def test_mroz_robust_covariance_matches_momentfit(case, momentfit_fixtures):
    _assert_matches_momentfit(case, momentfit_fixtures)
