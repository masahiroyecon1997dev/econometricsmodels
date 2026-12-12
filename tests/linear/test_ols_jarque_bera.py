"""OLS の Jarque-Bera 検定（`OLSResults.jarque_bera_test()`）のテスト。

診断検定1つを1ファイルにまとめる（`test_ols_white.py`と同じ区分）:

- 構造・オプション反映（結果型・定義式との一致・`cov_type`非依存・尺度不変・
  切片なしの残差の中心化）
- `ComputationError`パス
- 主リファレンス（statsmodels `jarque_bera`、`ols_jarque_bera.json`）との数値照合
- 独立実装（R `tseries::jarque.bera.test`、`ols_jarque_bera_crosscheck.json`）とのクロスチェック

補助回帰を使わず残差だけから計算するので、元のデータを保持しない結果
（`IVResults.first_stage()`）でも呼べる。
"""

from __future__ import annotations

import dataclasses
import json
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _errors import raises_error
from _helpers import wooldridge_loader
from _tolerances import TOLERANCES
from econometricsmodels import (
    IV,
    OLS,
    DiagnosticResult,
    ErrorCode,
    JarqueBeraTestResult,
    OLSOptions,
)
from scipy import stats

from benchmark.linear.constants import (
    JB_NO_INTERCEPT_SCENARIOS,
    JB_SYNTHETIC_SCENARIOS,
    JB_WOOLDRIDGE_CASES,
)

REF_RTOL = TOLERANCES["ols_jarque_bera_reference"]["rtol"]
REF_ATOL = TOLERANCES["ols_jarque_bera_reference"]["atol"]
REF_ATOL_P = TOLERANCES["ols_jarque_bera_reference"]["atol_p_value"]
CC_RTOL = TOLERANCES["ols_jarque_bera_crosscheck"]["rtol_strict"]
CC_ATOL = TOLERANCES["ols_jarque_bera_crosscheck"]["atol"]
CC_ATOL_P = TOLERANCES["ols_jarque_bera_crosscheck"]["atol_p_value"]
CC_MIN_P_TSERIES = TOLERANCES["ols_jarque_bera_crosscheck"]["min_p_tseries"]

# 統計量・歪度・尖度は絶対誤差フロアを併用し、p値は相対誤差のみで比較する（裾のp値を検証するため）。
_ref_close = partial(assert_close, rtol=REF_RTOL, atol=REF_ATOL)
_ref_close_p = partial(assert_close, rtol=REF_RTOL, atol=REF_ATOL_P)
_cc_close = partial(assert_close, rtol=CC_RTOL, atol=CC_ATOL)
_cc_close_p = partial(assert_close, rtol=CC_RTOL, atol=CC_ATOL_P)

NO_INTERCEPT_SUFFIX = "_no_intercept"


def _synthetic(scenario: str) -> tuple[pl.DataFrame, list[str]]:
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    return df, [c for c in df.columns if c not in ("y", "weight")]


def _fit_synthetic_case(name: str):
    """フィクスチャのケース名（`*_no_intercept`は切片なし）からOLSの結果を作る。"""
    include_intercept = not name.endswith(NO_INTERCEPT_SUFFIX)
    scenario = name.removesuffix(NO_INTERCEPT_SUFFIX)
    df, x_cols = _synthetic(scenario)
    return OLS(
        df,
        y="y",
        x=x_cols,
        options=OLSOptions(include_intercept=include_intercept),
    ).fit()


def _parse_formula(formula: str) -> tuple[str, list[str]]:
    lhs, rhs = formula.split("~")
    return lhs.strip(), [t.strip() for t in rhs.split("+")]


def _fit_wooldridge_case(case: str, load_wooldridge):
    dataset, formula = JB_WOOLDRIDGE_CASES[case]
    y, x_cols = _parse_formula(formula)
    return OLS(load_wooldridge(dataset), y=y, x=x_cols).fit()


def _synthetic_case_names() -> list[str]:
    return [
        *JB_SYNTHETIC_SCENARIOS,
        *(f"{s}{NO_INTERCEPT_SUFFIX}" for s in JB_NO_INTERCEPT_SCENARIOS),
    ]


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads((BENCHMARKS_DIR / "ols_jarque_bera.json").read_text())


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return json.loads(
        (BENCHMARKS_DIR / "ols_jarque_bera_crosscheck.json").read_text()
    )


@pytest.fixture(scope="module")
def load_wooldridge():
    return wooldridge_loader()


@pytest.fixture
def baseline() -> OLS:
    df, x_cols = _synthetic("baseline")
    return OLS(df, y="y", x=x_cols)


# ── 構造・オプション反映 ────────────────────────────────────────────


def test_returns_jarque_bera_result_with_chi2_distribution(baseline):
    res = baseline.fit().jarque_bera_test()

    assert isinstance(res, JarqueBeraTestResult)
    assert isinstance(res, DiagnosticResult)
    assert res.distribution == "chi2"
    assert res.df == 2
    assert res.df_denom is None
    assert res.statistic >= 0.0
    assert 0.0 <= res.p_value <= 1.0


def test_matches_the_definition_computed_from_the_residuals(baseline):
    """`JB = n/6 (S^2 + (K-3)^2/4)`を、`residuals`から独立に組み立てて照合する
    （statsmodels・Rとの照合とは別の、定義そのものの確認）。"""
    fitted = baseline.fit()
    u = fitted.residuals.to_numpy()
    d = u - u.mean()
    m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
    skew = m3 / m2**1.5
    kurt = m4 / m2**2
    jb = len(u) / 6.0 * (skew**2 + (kurt - 3.0) ** 2 / 4.0)

    res = fitted.jarque_bera_test()
    _ref_close(res.statistic, jb, "statistic")
    _ref_close(res.skewness, skew, "skewness")
    _ref_close(res.kurtosis, kurt, "kurtosis")
    _ref_close_p(res.p_value, stats.chi2.sf(jb, 2), "p_value")


def test_kurtosis_is_not_the_excess_kurtosis(baseline):
    """尖度は正規分布で3（超過尖度ではない）。大標本の正規誤差では3に近い。"""
    rng = np.random.default_rng(5)
    n = 20000
    x = rng.normal(size=n)
    y = 1.0 + x + rng.normal(size=n)
    res = (
        OLS(pl.DataFrame({"y": y, "x": x}), y="y", x=["x"])
        .fit()
        .jarque_bera_test()
    )

    assert abs(res.kurtosis - 3.0) < 0.2
    assert abs(res.skewness) < 0.1
    assert res.p_value > 0.001


def test_normal_errors_are_not_rejected_and_skewed_errors_are():
    rng = np.random.default_rng(8)
    n = 500
    x = rng.normal(size=n)
    normal = OLS(
        pl.DataFrame({"y": 1.0 + x + rng.normal(size=n), "x": x}),
        y="y",
        x=["x"],
    ).fit()
    skewed = OLS(
        pl.DataFrame({"y": 1.0 + x + rng.exponential(size=n), "x": x}),
        y="y",
        x=["x"],
    ).fit()

    assert normal.jarque_bera_test().p_value > 0.05
    assert skewed.jarque_bera_test().p_value < 1e-10
    assert skewed.jarque_bera_test().skewness > 0.5


def test_takes_no_arguments(baseline):
    """`statistic`などの引数は持たない（検定は残差だけから決まる）。"""
    fitted = baseline.fit()
    with pytest.raises(TypeError):
        fitted.jarque_bera_test("lm")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        fitted.jarque_bera_test(statistic="lm")  # type: ignore[call-arg]


@pytest.mark.parametrize("cov_type", ["classical", "hc1", "hc3"])
def test_result_does_not_depend_on_cov_type(baseline, cov_type):
    df, x_cols = _synthetic("baseline")
    base = baseline.fit().jarque_bera_test()
    other = (
        OLS(df, y="y", x=x_cols, options=OLSOptions(cov_type=cov_type))
        .fit()
        .jarque_bera_test()
    )
    assert other == base


@pytest.mark.parametrize(
    ("scale", "shift"), [(1e-4, 0.0), (1e4, 0.0), (1.0, 50.0)]
)
def test_result_is_invariant_to_the_scale_and_location_of_y(scale, shift):
    """`y`の尺度・位置を変えても（切片ありなら）残差の歪度・尖度は変わらない。尺度と位置は
    別々に変える（両方を極端に変えると`y`自体の桁落ちで残差が変わる）。"""
    df, x_cols = _synthetic("baseline")
    base = OLS(df, y="y", x=x_cols).fit().jarque_bera_test()
    changed = (
        OLS(
            df.with_columns(pl.col("y") * scale + shift),
            y="y",
            x=x_cols,
        )
        .fit()
        .jarque_bera_test()
    )

    _ref_close(changed.statistic, base.statistic, "statistic")
    _ref_close(changed.skewness, base.skewness, "skewness")
    _ref_close(changed.kurtosis, base.kurtosis, "kurtosis")


def test_residuals_of_a_model_without_intercept_are_centered():
    """切片なしのモデルの残差は平均が0とは限らない。statsmodels・Rと同じく平均で中心化する
    ので、定数を足しても統計量は変わらない（数値照合は`*_no_intercept`のケース）。"""
    fitted = _fit_synthetic_case("baseline_no_intercept")
    u = fitted.residuals.to_numpy()
    assert abs(u.mean()) > 1e-3

    d = u - u.mean()
    skew = (d**3).mean() / (d**2).mean() ** 1.5
    _ref_close(fitted.jarque_bera_test().skewness, skew, "skewness")


def test_to_dict_is_json_ready(baseline):
    res = baseline.fit().jarque_bera_test()
    d = res.to_dict()

    assert json.loads(json.dumps(d)) == d
    assert set(d) == {
        "statistic",
        "p_value",
        "df",
        "df_denom",
        "distribution",
        "skewness",
        "kurtosis",
    }


def test_result_is_frozen(baseline):
    res = baseline.fit().jarque_bera_test()
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.statistic = 0.0  # type: ignore[misc]


def test_works_for_a_result_without_retained_training_data():
    """残差だけを使うので、元のデータを保持しない結果（`IVResults.first_stage()`が返す
    `OLSResults`）でも呼べる。他の診断（White・Breusch-Pagan等）は
    `TRAINING_DATA_NOT_RETAINED`になる。"""
    rng = np.random.default_rng(3)
    n = 120
    z1, z2, x1 = rng.normal(size=(3, n))
    endog = 0.7 * z1 + 0.4 * z2 + 0.3 * x1 + rng.normal(size=n)
    y = 1.0 + 0.5 * endog + 0.2 * x1 + rng.normal(size=n)
    df = pl.DataFrame({"y": y, "endog1": endog, "x1": x1, "z1": z1, "z2": z2})
    res = IV(
        df,
        y="y",
        x_endog=["endog1"],
        x_exog=["x1"],
        instruments=["z1", "z2"],
    ).fit()
    first_stage = res.first_stage()["endog1"]

    result = first_stage.jarque_bera_test()
    assert isinstance(result, JarqueBeraTestResult)
    assert 0.0 <= result.p_value <= 1.0


# ── ComputationError ────────────────────────────────────────────────


def test_constant_residuals_raise_computation_error():
    """切片なしで`x = ±1`、`y`が定数だと係数は0で、残差が定数（分散0）になる。"""
    df = pl.DataFrame({"y": [1.0] * 6, "x": [1.0, -1.0] * 3})
    fitted = OLS(
        df, y="y", x=["x"], options=OLSOptions(include_intercept=False)
    ).fit()

    with raises_error(
        ErrorCode.DIAGNOSTIC_STATISTIC_UNDEFINED, test="JARQUE_BERA"
    ):
        fitted.jarque_bera_test()


# ── 主リファレンス（statsmodels `jarque_bera`）との数値照合 ───────────


def _check_against(res, ref: dict, label: str) -> None:
    _ref_close(res.statistic, ref["jb"], f"{label}/statistic")
    _ref_close_p(res.p_value, ref["p_value"], f"{label}/p_value")
    _ref_close(res.skewness, ref["skewness"], f"{label}/skewness")
    _ref_close(res.kurtosis, ref["kurtosis"], f"{label}/kurtosis")
    assert res.df == 2, f"{label}/df"


@pytest.mark.parametrize("case", _synthetic_case_names())
def test_matches_statsmodels(reference, case):
    fitted = _fit_synthetic_case(case)

    assert fitted.n_obs == reference["synthetic"][case]["n_obs"]
    _check_against(
        fitted.jarque_bera_test(), reference["synthetic"][case], case
    )


@pytest.mark.parametrize("case", list(JB_WOOLDRIDGE_CASES))
def test_wooldridge_matches_statsmodels(reference, load_wooldridge, case):
    fitted = _fit_wooldridge_case(case, load_wooldridge)

    assert fitted.n_obs == reference["wooldridge"][case]["n_obs"]
    _check_against(
        fitted.jarque_bera_test(), reference["wooldridge"][case], case
    )


# ── 独立実装（R `tseries::jarque.bera.test`）とのクロスチェック ─────


def _check_against_r(res, ref: dict, label: str) -> None:
    _cc_close(res.statistic, ref["jb"], f"{label}/statistic")
    _cc_close_p(res.p_value, ref["p_value"], f"{label}/p_value")
    _cc_close(res.skewness, ref["skewness"], f"{label}/skewness")
    _cc_close(res.kurtosis, ref["kurtosis"], f"{label}/kurtosis")
    # `tseries`自身のp値（`1 - pchisq`）は裾で桁落ちするので、十分大きいp値だけ照合する。
    if ref["p_value_tseries"] >= CC_MIN_P_TSERIES:
        _cc_close_p(
            res.p_value, ref["p_value_tseries"], f"{label}/p_value_tseries"
        )


@pytest.mark.parametrize("case", _synthetic_case_names())
def test_matches_r(crosscheck, case):
    fitted = _fit_synthetic_case(case)

    assert fitted.n_obs == crosscheck["synthetic"][case]["n_obs"]
    _check_against_r(
        fitted.jarque_bera_test(), crosscheck["synthetic"][case], case
    )


@pytest.mark.parametrize("case", list(JB_WOOLDRIDGE_CASES))
def test_wooldridge_matches_r(crosscheck, load_wooldridge, case):
    fitted = _fit_wooldridge_case(case, load_wooldridge)

    assert fitted.n_obs == crosscheck["wooldridge"][case]["n_obs"]
    _check_against_r(
        fitted.jarque_bera_test(), crosscheck["wooldridge"][case], case
    )
