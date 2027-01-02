"""重み付き2SLS（`IVOptions.weight`）のリファレンス照合。

`tests/fixtures/benchmarks/iv_weighted_crosscheck.json`
（`benchmark/iv/fixtures/generate_iv_weighted_crosscheck_fixtures.py`で生成）の
2つの実装の値と比べる。

- linearmodels `IV2SLS(weights=...)`（主）: 係数・標準誤差・共分散行列・t値・p値・信頼区間・
  R²・調整済みR²・全体F・自由度、Sargan・Wooldridgeの過剰識別検定（hc0）・
  Wu-Hausman・第一段階の部分F・Cragg-Donald・Kleibergen-Paapのrk LM（hc1以外）と
  rk Wald F（hc0以外。robustのLMはhc0、Fはhc1に対応する）。
- R `ivreg2r::ivreg2(weights=)`（独立実装）: 係数・標準誤差・R²・過剰識別検定・
  Cragg-Donald・識別不足の検定（classicalはAnderson LM、それ以外はKleibergen-Paap rk LM）。

設定は`cov_type`（classical・hc0・hc1・cluster・hac）と切片の有無で、clusterは重みが
クラスター内で変動する場合と、クラスターで一定の場合の両方。データセットは広い重み・
整数の重み・集計データ（群の大きさが重み）の3通り、内生変数は1個と2個。許容誤差は
`iv_crosscheck`の`rtol_strict`。linearmodelsのt値・p値・信頼区間・全体Fは、係数と標準誤差から
本パッケージと同じ規則（t分布・F分布、自由度は`df_resid`、clusterは`G - 1`）で計算し直した値
（`benchmark/iv/references/linearmodels_ref.py`の`run`と同じ）。Wooldridgeの回帰ベース検定は
linearmodelsがχ²形式（本パッケージはF形式で、内生変数の数で割った値）なので、統計量に
自由度（内生変数の数）を掛けて比べる。

有効F・MOP・Stock-Yogoの臨界値には、重み付きの独立した参照が無い（linearmodelsに有効Fは
無く、`ivreg2r`のStock-Yogoの臨界値は重みに依らない）ため比べない。Kleibergen-Paapの
rk Wald Fは、`ivreg2r`がrobustでもCragg-Donaldを返すので、linearmodelsとだけ比べる。
"""

from __future__ import annotations

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_p_value_floored,
)
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions

FIXTURE = load_fixtures_with_cov(
    BENCHMARKS_DIR / "iv_weighted_crosscheck.json"
)
RTOL = TOLERANCES["iv_crosscheck"]["rtol_strict"]
ATOL = TOLERANCES["iv_crosscheck"]["atol"]
X_EXOG = ["x1", "x2"]

CASES = [
    (dataset, spec, name)
    for dataset, case in FIXTURE["cases"].items()
    for spec, entry in case["specs"].items()
    for name in entry["cases"]
]
CASE_IDS = [f"{d}-{s}-{n}" for d, s, n in CASES]


def _fit(dataset: str, spec: str, name: str):
    case = FIXTURE["cases"][dataset]
    entry = case["specs"][spec]
    config = entry["cases"][name]
    options = IVOptions(weight=config.get("weight", "w"), **config["options"])
    result = IV(
        pl.DataFrame(case["data"]),
        "y",
        X_EXOG,
        entry["x_endog"],
        entry["instruments"],
        options=options,
    ).fit()
    return result, entry, config


def _check_dict(ours: dict, ref: dict, label: str) -> None:
    assert set(ours) == set(ref), label
    compare = assert_p_value_floored if label == "p_values" else assert_close
    for name, value in ref.items():
        compare(ours[name], value, f"{label}[{name}]", rtol=RTOL, atol=ATOL)


def _r_names(entry: dict, include_intercept: bool) -> dict[str, str]:
    """本パッケージの係数名 -> `ivreg2r`の係数名。"""
    names = {name: name for name in X_EXOG + entry["x_endog"]}
    return ({"const": "(Intercept)"} | names) if include_intercept else names


@pytest.mark.parametrize(("dataset", "spec", "name"), CASES, ids=CASE_IDS)
def test_matches_linearmodels(dataset: str, spec: str, name: str) -> None:
    result, _, config = _fit(dataset, spec, name)
    lm = config["linearmodels"]

    _check_dict(result.params, lm["params"], "params")
    _check_dict(result.std_errors, lm["std_errors"], "std_errors")
    _check_dict(result.test_stats, lm["test_stats"], "test_stats")
    _check_dict(result.p_values, lm["p_values"], "p_values")
    for param, (lower, upper) in lm["conf_int"].items():
        assert_close(
            result.conf_int[param][0],
            lower,
            f"conf_lower[{param}]",
            rtol=RTOL,
            atol=ATOL,
        )
        assert_close(
            result.conf_int[param][1],
            upper,
            f"conf_upper[{param}]",
            rtol=RTOL,
            atol=ATOL,
        )
    assert_cov_params_close(
        result.cov_params, lm["cov_params"], "cov_params", rtol=RTOL
    )
    assert_close(
        result.r_squared, lm["r_squared"], "r_squared", rtol=RTOL, atol=ATOL
    )
    assert_close(
        result.adj_r_squared,
        lm["adj_r_squared"],
        "adj_r_squared",
        rtol=RTOL,
        atol=ATOL,
    )
    assert result.wald_statistic is not None
    assert_close(
        result.wald_statistic,
        lm["f_statistic"],
        "wald F",
        rtol=RTOL,
        atol=ATOL,
    )
    assert result.wald_p_value is not None
    assert_p_value_floored(
        result.wald_p_value, lm["f_p_value"], "wald p", rtol=RTOL, atol=ATOL
    )
    assert result.df_resid == lm["df_resid"]

    # 弱操作変数の診断。linearmodelsのrobustのrk LMはhc0、rk Wald Fはhc1に対応するので、
    # もう一方のcov_typeでは比べない。Cragg-Donaldの統計量はcov_typeに依らない。
    cov_type = config["options"]["cov_type"]
    kp = result.kleibergen_paap()
    assert_close(
        result.cragg_donald().statistic,
        lm["cd_f"],
        "cragg_donald",
        rtol=RTOL,
        atol=ATOL,
    )
    if cov_type != "hc1":
        assert kp.rk_lm_statistic is not None
        assert_close(
            kp.rk_lm_statistic, lm["kp_lm"], "rk lm", rtol=RTOL, atol=ATOL
        )
    if cov_type != "hc0":
        assert kp.rk_wald_f is not None
        assert_close(
            kp.rk_wald_f, lm["kp_f"], "rk wald f", rtol=RTOL, atol=ATOL
        )

    if "sargan" in lm:
        assert result.overid_statistic is not None
        assert_close(
            result.overid_statistic,
            lm["sargan"],
            "sargan",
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
            result.weak_instrument_f_statistics, lm["partial_f"], "partial F"
        )
    if "wooldridge_overid" in lm:
        assert result.overid_statistic is not None
        assert_close(
            result.overid_statistic,
            lm["wooldridge_overid"],
            "hansen j vs wooldridge_overid",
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


@pytest.mark.parametrize(("dataset", "spec", "name"), CASES, ids=CASE_IDS)
def test_matches_ivreg2r(dataset: str, spec: str, name: str) -> None:
    result, entry, config = _fit(dataset, spec, name)
    r = config["ivreg2r"]
    include_intercept = config["options"].get("include_intercept", True)
    names = _r_names(entry, include_intercept)

    _check_dict(
        {k: result.params[k] for k in names},
        {k: r["coef"][v] for k, v in names.items()},
        "params",
    )
    assert set(result.params) == set(names)
    if config["r_se"]:
        _check_dict(
            {k: result.std_errors[k] for k in names},
            {k: r["se"][v] for k, v in names.items()},
            "std_errors",
        )
    assert_close(
        result.r_squared, r["r_squared"], "r_squared", rtol=RTOL, atol=ATOL
    )
    if r["overid"] == "NA":
        # クラスター数が全操作変数の数より少ないとき、重み行列が特異で過剰識別検定は定義されない
        # （本パッケージも`None`。`fit()`は成功する）。
        assert result.overid_statistic is None
    else:
        assert result.overid_statistic is not None
        assert_close(
            result.overid_statistic,
            r["overid"],
            "overid",
            rtol=RTOL,
            atol=ATOL,
        )
    # hc1のrk LMは`(n - l) / n`倍されており（`docs/guide/verification-details.md`のIVの項）、
    # ivreg2rの値と対応しない。
    if config["options"]["cov_type"] != "hc1":
        kp_lm = result.kleibergen_paap().rk_lm_statistic
        assert kp_lm is not None
        assert_close(
            kp_lm, r["underid_lm"], "underid lm", rtol=RTOL, atol=ATOL
        )
    if config["options"]["cov_type"] == "classical":
        assert_close(
            result.cragg_donald().statistic,
            r["weak_cd"],
            "cragg_donald",
            rtol=RTOL,
            atol=ATOL,
        )
