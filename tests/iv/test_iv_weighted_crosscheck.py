"""重み付き2SLS（`IVOptions.weight`）のリファレンス照合。

`tests/fixtures/benchmarks/iv_weighted_crosscheck.json`
（`benchmark/iv/fixtures/generate_iv_weighted_crosscheck_fixtures.py`で生成）の
2つの実装の値と比べる。

- linearmodels `IV2SLS(weights=...)`（主）: 係数・標準誤差（classical・hc0・hc1）・
  Sargan・Wooldridgeの過剰識別検定（hc0）・Wu-Hausman・第一段階の部分F。
- R `ivreg2r::ivreg2(weights=)`（独立実装）: 係数・標準誤差・過剰識別検定・
  Cragg-Donald・識別不足の検定（classicalはAnderson LM、robustはKleibergen-Paap rk LM）。

データセットは広い重み・整数の重み・集計データ（群の大きさが重み）の3通り、内生変数は
1個と2個。許容誤差は`iv_crosscheck`の`rtol_strict`。Wooldridgeの回帰ベース検定は
linearmodelsがχ²形式（本パッケージはF形式で、内生変数の数で割った値）なので、
統計量に自由度（内生変数の数）を掛けて比べる。

Kleibergen-Paapのrk Wald F・有効F・MOP・Stock-Yogoの臨界値には、重み付きの独立した
参照が無い（`ivreg2r`はrobustでもCragg-Donaldを返す）ため比べない。
"""

from __future__ import annotations

import json

import polars as pl
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions

FIXTURE = json.loads(
    (BENCHMARKS_DIR / "iv_weighted_crosscheck.json").read_text()
)
RTOL = TOLERANCES["iv_crosscheck"]["rtol_strict"]
ATOL = TOLERANCES["iv_crosscheck"]["atol"]
X_EXOG = ["x1", "x2"]

CASES = [
    (dataset, spec)
    for dataset, case in FIXTURE["cases"].items()
    for spec in case["specs"]
]


def _fit(dataset: str, spec: str, cov_type: str):
    case = FIXTURE["cases"][dataset]
    entry = case["specs"][spec]
    data = pl.DataFrame(case["data"])
    result = IV(
        data,
        "y",
        X_EXOG,
        entry["x_endog"],
        entry["instruments"],
        options=IVOptions(cov_type=cov_type, weight="w"),
    ).fit()
    return result, entry


def _check_dict(ours: dict, ref: dict, label: str) -> None:
    assert set(ours) == set(ref), label
    for name, value in ref.items():
        assert_close(
            ours[name], value, f"{label}[{name}]", rtol=RTOL, atol=ATOL
        )


def _r_names(entry: dict) -> dict[str, str]:
    """本パッケージの係数名 -> `ivreg2r`の係数名。"""
    return {"const": "(Intercept)"} | {
        name: name for name in X_EXOG + entry["x_endog"]
    }


@pytest.mark.parametrize(("dataset", "spec"), CASES)
def test_classical_matches_linearmodels_and_ivreg2r(
    dataset: str, spec: str
) -> None:
    result, entry = _fit(dataset, spec, "classical")
    lm = entry["linearmodels"]["classical"]
    r = entry["ivreg2r"]["classical"]
    names = _r_names(entry)

    _check_dict(result.params, lm["params"], "params vs linearmodels")
    _check_dict(result.std_errors, lm["std_errors"], "se vs linearmodels")
    _check_dict(
        {k: result.params[k] for k in names},
        {k: r["coef"][v] for k, v in names.items()},
        "params vs ivreg2r",
    )
    _check_dict(
        {k: result.std_errors[k] for k in names},
        {k: r["se_small"][v] for k, v in names.items()},
        "se vs ivreg2r",
    )

    assert result.overid_statistic is not None
    assert_close(
        result.overid_statistic, lm["sargan"], "sargan", rtol=RTOL, atol=ATOL
    )
    assert_close(
        result.overid_statistic,
        r["overid"],
        "sargan vs ivreg2r",
        rtol=RTOL,
        atol=ATOL,
    )
    assert result.wu_hausman_statistic is not None
    assert_close(
        result.wu_hausman_statistic,
        lm["wu_hausman_f"],
        "wu_hausman",
        rtol=RTOL,
        atol=ATOL,
    )
    _check_dict(
        result.weak_instrument_f_statistics,
        lm["partial_f"],
        "partial F",
    )
    assert_close(
        result.cragg_donald().statistic,
        r["weak_cd"],
        "cragg_donald",
        rtol=RTOL,
        atol=ATOL,
    )
    kp_lm = result.kleibergen_paap().rk_lm_statistic
    assert kp_lm is not None
    assert_close(kp_lm, r["underid_lm"], "rk lm", rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("dataset", "spec"), CASES)
def test_hc0_matches_linearmodels_and_ivreg2r(dataset: str, spec: str) -> None:
    result, entry = _fit(dataset, spec, "hc0")
    lm = entry["linearmodels"]["hc0"]
    r = entry["ivreg2r"]["robust"]

    _check_dict(result.std_errors, lm["std_errors"], "hc0 se vs linearmodels")
    assert result.overid_statistic is not None
    assert_close(
        result.overid_statistic,
        lm["wooldridge_overid"],
        "hansen j vs wooldridge_overid",
        rtol=RTOL,
        atol=ATOL,
    )
    assert_close(
        result.overid_statistic,
        r["overid"],
        "hansen j vs ivreg2r",
        rtol=RTOL,
        atol=ATOL,
    )
    assert result.wu_hausman_statistic is not None
    assert result.wu_hausman_df_num is not None
    assert_close(
        result.wu_hausman_statistic * result.wu_hausman_df_num,
        lm["wooldridge_regression"],
        "wu_hausman vs wooldridge_regression",
        rtol=RTOL,
        atol=ATOL,
    )
    kp_lm = result.kleibergen_paap().rk_lm_statistic
    assert kp_lm is not None
    assert_close(kp_lm, r["underid_lm"], "rk lm", rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("dataset", "spec"), CASES)
def test_hc1_matches_linearmodels_and_ivreg2r(dataset: str, spec: str) -> None:
    result, entry = _fit(dataset, spec, "hc1")
    names = _r_names(entry)
    _check_dict(
        result.std_errors,
        entry["linearmodels"]["hc1"]["std_errors"],
        "hc1 se vs linearmodels",
    )
    _check_dict(
        {k: result.std_errors[k] for k in names},
        {
            k: entry["ivreg2r"]["robust"]["se_small"][v]
            for k, v in names.items()
        },
        "hc1 se vs ivreg2r",
    )
