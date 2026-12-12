"""OLS の Durbin-Watson 検定（`OLSResults.durbin_watson_test()`）のテスト。

`test_ols_breusch_godfrey.py`と同じ構成で、診断検定1つを1ファイルにまとめる:

- 構造・オプション反映（`alternative`・`method`・時間列による並べ替え・
  `include_intercept=False`・`cov_type`非依存）
- `ValidationError`/`ComputationError`/`TypeError`パス
- 主リファレンス（statsmodels `durbin_watson`、統計量のみ、`ols_durbin_watson.json`）との数値照合
- 独立実装（R `lmtest::dwtest`の`exact = TRUE`・`FALSE`、`ols_durbin_watson_crosscheck.json`）
  とのクロスチェック
- p値の独立なnumpy/scipy計算（`MAM`の固有値＋Imhofの反転式の数値積分。`scipy.integrate.quad`）

statsmodelsにp値は無い。厳密なp値は`dwtest`（Panのアルゴリズム）と、独立な数値積分の2つで照合する。
合成データには時間列が無いので、行番号の列（`ROW_TIME`）を時間列として足す。
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_argument_case_insensitive, assert_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _errors import raises_error
from _helpers import (
    CASE_SPELLINGS,
    ROW_TIME,
    with_cluster_groups,
    with_row_time,
    wooldridge_loader,
)
from _tolerances import TOLERANCES
from econometricsmodels import (
    IV,
    OLS,
    DiagnosticResult,
    DurbinWatsonTestResult,
    ErrorCode,
    IVOptions,
    OLSOptions,
)
from scipy import integrate
from statsmodels.stats.stattools import durbin_watson

from benchmark.linear.constants import (
    DW_NO_INTERCEPT_SCENARIOS,
    DW_SYNTHETIC_SCENARIOS,
    DW_WOOLDRIDGE_CASES,
)

REF_RTOL = TOLERANCES["ols_durbin_watson_reference"]["rtol"]
CC_RTOL = TOLERANCES["ols_durbin_watson_crosscheck"]["rtol_statistic"]
CC_RTOL_NORMAL = TOLERANCES["ols_durbin_watson_crosscheck"]["rtol_normal"]
CC_ATOL_EXACT = TOLERANCES["ols_durbin_watson_crosscheck"]["atol_exact"]
INDEP_ATOL = TOLERANCES["ols_durbin_watson_independent"]["atol_exact"]

_ref_close = partial(assert_close, rtol=REF_RTOL, atol=0.0)
_cc_close = partial(assert_close, rtol=CC_RTOL, atol=0.0)
_cc_close_normal = partial(assert_close, rtol=CC_RTOL_NORMAL, atol=0.0)
_cc_close_exact = partial(assert_close, rtol=0.0, atol=CC_ATOL_EXACT)

ALTERNATIVES = ["greater", "less", "two-sided"]


def _synthetic(scenario: str) -> tuple[pl.DataFrame, list[str]]:
    """合成データに時間列`ROW_TIME`（行番号）を足して返す。"""
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    return with_row_time(df), [
        c for c in df.columns if c not in ("y", "weight")
    ]


def _parse_formula(formula: str) -> tuple[str, list[str]]:
    lhs, rhs = formula.split("~")
    return lhs.strip(), [t.strip() for t in rhs.split("+")]


def _ar1_dataset(n: int = 60, rho: float = 0.6, seed: int = 0) -> pl.DataFrame:
    """AR(1)誤差を持つデータ（時間順）。時間列は`t`。"""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    u = np.zeros(n)
    for t in range(n):
        u[t] = rho * (u[t - 1] if t else 0.0) + e[t]
    x = rng.normal(size=n)
    return pl.DataFrame({"y": 1.0 + x + u, "x": x, "t": np.arange(n)})


def _independent_exact_cdf(x: np.ndarray, d: float) -> float:
    """`P(DW <= d)`の独立な計算: `MAM`の固有値（numpy）と、Imhofの反転式の数値積分
    （`scipy.integrate.quad`）。`x`は設計行列（定数列を含む。時間順）。"""
    n, k = x.shape
    q, _ = np.linalg.qr(x)
    m = np.eye(n) - q @ q.T
    a = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    a[0, 0] = a[-1, -1] = 1.0
    eig = np.sort(np.linalg.eigvalsh(m @ a @ m))[k:]
    w = eig - d

    def integrand(u: float) -> float:
        theta = 0.5 * np.sum(np.arctan(w * u))
        rho = np.exp(0.25 * np.sum(np.log1p((w * u) ** 2)))
        return float(np.sin(theta) / (u * rho))

    with np.errstate(over="ignore"):
        value, _ = integrate.quad(integrand, 0.0, np.inf, limit=2000)
    return 0.5 - value / np.pi


@pytest.fixture(scope="module")
def reference() -> dict:
    path = BENCHMARKS_DIR / "ols_durbin_watson.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    path = BENCHMARKS_DIR / "ols_durbin_watson_crosscheck.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def load_wooldridge():
    return wooldridge_loader()


@pytest.fixture
def ar1() -> pl.DataFrame:
    return _ar1_dataset()


# ── 構造・オプション反映 ────────────────────────────────────────────


def test_default_returns_exact_greater_result(ar1):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    res = fitted.durbin_watson_test("t")

    assert isinstance(res, DurbinWatsonTestResult)
    assert isinstance(res, DiagnosticResult)
    assert res.distribution == "dw_exact"
    assert res.method == "exact"
    assert res.alternative == "greater"
    assert not hasattr(res, "df")
    assert not hasattr(res, "df_denom")
    assert res.nobs == fitted.n_obs
    assert 0.0 <= res.p_value <= 1.0


def test_normal_method_has_normal_distribution(ar1):
    res = (
        OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test("t", method="normal")
    )
    assert res.distribution == "normal"
    assert res.method == "normal"


def test_statistic_is_the_ratio_of_squared_differences_in_time_order(ar1):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    resid = fitted.residuals.to_numpy()
    expected = np.sum(np.diff(resid) ** 2) / np.sum(resid**2)
    assert_close(
        fitted.durbin_watson_test("t").statistic,
        expected,
        "statistic",
        rtol=REF_RTOL,
        atol=0.0,
    )


def test_detects_positive_autocorrelation_in_ar1_errors(ar1):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    for method in ("exact", "normal"):
        res = fitted.durbin_watson_test("t", method=method)
        assert res.statistic < 1.5
        assert res.p_value < 1e-3
        assert (
            fitted.durbin_watson_test(
                "t", alternative="less", method=method
            ).p_value
            > 0.99
        )


@pytest.mark.parametrize("method", ["exact", "normal"])
def test_alternatives_are_consistent(ar1, method):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    greater, less, two = (
        fitted.durbin_watson_test("t", alternative=a, method=method).p_value
        for a in ALTERNATIVES
    )
    assert_close(greater + less, 1.0, "greater+less", rtol=1e-12, atol=0.0)
    assert_close(
        two, 2.0 * min(greater, less), "two-sided", rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_alternative_argument_is_case_insensitive(ar1, alternative, spelling):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    assert_argument_case_insensitive(
        lambda label: fitted.durbin_watson_test("t", alternative=label),
        alternative,
        spelling,
    )


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("method", ["exact", "normal"])
def test_method_argument_is_case_insensitive(ar1, method, spelling):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    assert_argument_case_insensitive(
        lambda label: fitted.durbin_watson_test("t", method=label),
        method,
        spelling,
    )


def test_rows_are_ordered_by_the_time_column_not_by_row_position(ar1):
    ordered = OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test("t")
    shuffled = ar1.sample(fraction=1.0, shuffle=True, seed=7)

    res = OLS(shuffled, y="y", x=["x"]).fit().durbin_watson_test("t")
    _cc_close(res.statistic, ordered.statistic, "statistic")
    assert_close(
        res.p_value, ordered.p_value, "p_value", rtol=1e-9, atol=1e-12
    )

    by_row = with_row_time(shuffled)
    ignored = OLS(by_row, y="y", x=["x"]).fit().durbin_watson_test(ROW_TIME)
    assert abs(ignored.statistic - ordered.statistic) > 1e-6


def test_only_the_order_of_the_time_values_matters(ar1):
    base = OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test("t")
    monotone = ar1.with_columns((pl.col("t") ** 2 + 5).alias("t"))
    assert OLS(monotone, y="y", x=["x"]).fit().durbin_watson_test("t") == base


@pytest.mark.parametrize(
    "cov_type", ["hc0", "hc1", "hc2", "hc3", "hac", "cluster"]
)
def test_result_does_not_depend_on_any_cov_type(ar1, cov_type):
    df = with_cluster_groups(with_row_time(ar1), 10)
    kwargs = {
        "hac": {"hac_lags": 1, "hac_time": ROW_TIME},
        "cluster": {"cluster": "cluster_group"},
    }.get(cov_type, {})
    classical = OLS(df, y="y", x=["x"]).fit().durbin_watson_test("t")
    res = (
        OLS(
            df,
            y="y",
            x=["x"],
            options=OLSOptions(cov_type=cov_type, **kwargs),
        )
        .fit()
        .durbin_watson_test("t")
    )
    assert res == classical


def test_result_is_invariant_to_the_scale_of_the_regressors_and_of_y(ar1):
    base = OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test("t")
    scaled = ar1.with_columns(
        (pl.col("x") * 1.0e5 + 2.0e3).alias("x"),
        (pl.col("y") * 1.0e3).alias("y"),
    )
    res = OLS(scaled, y="y", x=["x"]).fit().durbin_watson_test("t")
    _cc_close(res.statistic, base.statistic, "statistic")
    assert_close(res.p_value, base.p_value, "p_value", rtol=1e-6, atol=1e-10)


def test_to_dict_is_json_ready(ar1):
    res = OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test("t")
    as_dict = res.to_dict()
    assert set(as_dict) == {
        "statistic",
        "p_value",
        "distribution",
        "nobs",
        "method",
        "alternative",
    }
    assert json.loads(json.dumps(as_dict)) == as_dict


# ── ValidationError / ComputationError / TypeError ──────────────────


def test_time_is_required(ar1):
    with pytest.raises(TypeError):
        OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test()


@pytest.mark.parametrize("time", [1, None, ["t"]])
def test_time_that_is_not_a_str_raises_type_error(ar1, time):
    with pytest.raises(TypeError, match="time"):
        OLS(ar1, y="y", x=["x"]).fit().durbin_watson_test(time)


@pytest.mark.parametrize("argument", ["alternative", "method"])
def test_choice_that_is_not_a_str_raises_type_error(ar1, argument):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    with pytest.raises(TypeError, match=argument):
        fitted.durbin_watson_test("t", **{argument: 1})


def test_options_are_keyword_only(ar1):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    with pytest.raises(TypeError):
        fitted.durbin_watson_test("t", "greater")


@pytest.mark.parametrize(
    ("argument", "value"),
    [("alternative", "both"), ("method", "pan")],
)
def test_unknown_choice_raises_validation_error(ar1, argument, value):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option=argument,
        value=value,
        allowed=(
            ["greater", "less", "two-sided"]
            if argument == "alternative"
            else ["exact", "normal"]
        ),
    ):
        fitted.durbin_watson_test("t", **{argument: value})


def test_missing_time_column_raises_validation_error(ar1):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nope",
        argument="time",
        data_argument="data",
    ):
        fitted.durbin_watson_test("nope")


def test_time_column_with_ties_raises_validation_error(ar1):
    df = ar1.with_columns((pl.col("t") // 2).alias("t"))
    fitted = OLS(df, y="y", x=["x"]).fit()
    with raises_error(
        ErrorCode.COLUMN_VALUES_TIED,
        column="t",
        first_row=0,
        second_row=1,
        argument="time",
        data_argument="data",
    ):
        fitted.durbin_watson_test("t")


def test_result_without_training_data_raises_validation_error():
    rng = np.random.default_rng(3)
    n = 120
    z1, z2, x1 = rng.normal(size=(3, n))
    endog = 0.7 * z1 + 0.4 * z2 + 0.3 * x1 + rng.normal(size=n)
    y = 1.0 + 0.5 * endog + 0.2 * x1 + rng.normal(size=n)
    df = pl.DataFrame(
        {"y": y, "endog1": endog, "x1": x1, "z1": z1, "z2": z2}
    ).with_columns(pl.int_range(pl.len()).alias("t"))
    res = IV(
        df,
        y="y",
        x_endog=["endog1"],
        x_exog=["x1"],
        instruments=["z1", "z2"],
        options=IVOptions(),
    ).fit()
    first_stage = res.first_stage()["endog1"]
    with raises_error(
        ErrorCode.TRAINING_DATA_NOT_RETAINED, method="durbin_watson_test"
    ):
        first_stage.durbin_watson_test("t")


# ── 主リファレンス（statsmodels）との数値照合 ───────────────────────


def _check_statistic(fitted, time: str, ref: dict, label: str) -> None:
    res = fitted.durbin_watson_test(time)
    _ref_close(res.statistic, ref["statistic"], f"{label}/statistic")
    assert res.nobs == ref["n_obs"], f"{label}/n_obs"


@pytest.mark.parametrize("scenario", DW_SYNTHETIC_SCENARIOS)
def test_matches_statsmodels(reference, scenario):
    df, x_cols = _synthetic(scenario)
    fitted = OLS(df, y="y", x=x_cols).fit()
    _check_statistic(
        fitted, ROW_TIME, reference["synthetic"][scenario], scenario
    )


@pytest.mark.parametrize("scenario", DW_NO_INTERCEPT_SCENARIOS)
def test_no_intercept_matches_statsmodels(reference, scenario):
    df, x_cols = _synthetic(scenario)
    fitted = OLS(
        df, y="y", x=x_cols, options=OLSOptions(include_intercept=False)
    ).fit()
    _check_statistic(
        fitted,
        ROW_TIME,
        reference["synthetic"][f"{scenario}_no_intercept"],
        f"{scenario}_no_intercept",
    )


@pytest.mark.parametrize("case", list(DW_WOOLDRIDGE_CASES))
def test_wooldridge_matches_statsmodels(reference, load_wooldridge, case):
    dataset, formula, time = DW_WOOLDRIDGE_CASES[case]
    y, x_cols = _parse_formula(formula)
    df = load_wooldridge(dataset).sample(fraction=1.0, shuffle=True, seed=3)
    fitted = OLS(df, y=y, x=x_cols).fit()
    _check_statistic(fitted, time, reference["wooldridge"][case], case)


def test_matches_statsmodels_live(ar1):
    fitted = OLS(ar1, y="y", x=["x"]).fit()
    _ref_close(
        fitted.durbin_watson_test("t").statistic,
        float(durbin_watson(fitted.residuals.to_numpy())),
        "statistic",
    )


# ── 独立実装（R `lmtest::dwtest`）とのクロスチェック ─────────────────


def _check_against_r(fitted, time: str, ref: dict, label: str) -> None:
    for method in ("exact", "normal"):
        for alternative in ALTERNATIVES:
            res = fitted.durbin_watson_test(
                time, alternative=alternative, method=method
            )
            expected = ref["p_values"][method][alternative.replace("-", ".")]
            _cc_close(res.statistic, ref["statistic"], f"{label}/statistic")
            name = f"{label}/{method}/{alternative}"
            if method == "exact":
                _cc_close_exact(res.p_value, expected, name)
            else:
                _cc_close_normal(res.p_value, expected, name)
    assert fitted.n_obs == ref["n_obs"], f"{label}/n_obs"


@pytest.mark.parametrize("scenario", DW_SYNTHETIC_SCENARIOS)
def test_matches_r(crosscheck, scenario):
    df, x_cols = _synthetic(scenario)
    fitted = OLS(df, y="y", x=x_cols).fit()
    _check_against_r(
        fitted, ROW_TIME, crosscheck["synthetic"][scenario], scenario
    )


@pytest.mark.parametrize("scenario", DW_NO_INTERCEPT_SCENARIOS)
def test_no_intercept_matches_r(crosscheck, scenario):
    df, x_cols = _synthetic(scenario)
    fitted = OLS(
        df, y="y", x=x_cols, options=OLSOptions(include_intercept=False)
    ).fit()
    _check_against_r(
        fitted,
        ROW_TIME,
        crosscheck["synthetic"][f"{scenario}_no_intercept"],
        f"{scenario}_no_intercept",
    )


@pytest.mark.parametrize("case", list(DW_WOOLDRIDGE_CASES))
def test_wooldridge_matches_r(crosscheck, load_wooldridge, case):
    dataset, formula, time = DW_WOOLDRIDGE_CASES[case]
    y, x_cols = _parse_formula(formula)
    df = load_wooldridge(dataset).sample(fraction=1.0, shuffle=True, seed=3)
    fitted = OLS(df, y=y, x=x_cols).fit()
    _check_against_r(fitted, time, crosscheck["wooldridge"][case], case)


# ── 独立なnumpy/scipy計算との照合（厳密なp値） ───────────────────────


@pytest.mark.parametrize("n", [12, 25, 60])
@pytest.mark.parametrize("intercept", [True, False])
def test_exact_p_value_matches_independent_numerical_inversion(n, intercept):
    df = _ar1_dataset(n=n, rho=0.3, seed=n)
    fitted = OLS(
        df, y="y", x=["x"], options=OLSOptions(include_intercept=intercept)
    ).fit()
    res = fitted.durbin_watson_test("t")

    x = df["x"].to_numpy()[:, None]
    if intercept:
        x = np.column_stack([np.ones(n), x])
    expected = _independent_exact_cdf(x, res.statistic)
    assert_close(
        res.p_value,
        expected,
        f"n={n}/intercept={intercept}",
        rtol=0.0,
        atol=INDEP_ATOL,
    )


@pytest.mark.parametrize("scenario", DW_SYNTHETIC_SCENARIOS)
def test_exact_p_value_matches_independent_numerical_inversion_on_fixtures(
    scenario,
):
    """Rの`dwtest`（Panのアルゴリズム）はnが数百で最大4.4e-4ずれる。そのずれは本実装ではなく
    Rの側にあることを、独立な数値積分との一致（機械精度に近い）で確かめる。"""
    df, x_cols = _synthetic(scenario)
    res = OLS(df, y="y", x=x_cols).fit().durbin_watson_test(ROW_TIME)
    x = np.column_stack(
        [np.ones(len(df))] + [df[c].to_numpy() for c in x_cols]
    )
    expected = _independent_exact_cdf(x, res.statistic)
    assert_close(res.p_value, expected, scenario, rtol=0.0, atol=INDEP_ATOL)
