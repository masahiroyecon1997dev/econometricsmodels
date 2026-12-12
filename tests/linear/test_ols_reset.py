"""OLS の RESET 検定（`OLSResults.reset_test()`）のテスト。

診断検定1つを1ファイルにまとめる（`test_ols_white.py`と同じ区分）:

- 構造・オプション反映（結果型・`statistic`・`powers`・`cov_type`非依存・尺度不変・
  切片なしのモデル・足した列がランクを増やさない退化ケース）
- `ValidationError`/`ComputationError`パス
- 主リファレンス（statsmodels `linear_reset`、`ols_reset.json`）との数値照合
- 独立実装（R `lm`＋`anova`、`ols_reset_crosscheck.json`）とのクロスチェック

自由度は足した列のランクで数える。通常のケースでは列の本数と同じで、statsmodels・R
`lmtest::resettest`と一致する。退化したケース（`ŷ`が少数の値しか取らず、冪の列が元の列に
従属する）はこの2つと異なるため、独立なnumpy計算（ライブ）とRの`lm`＋`anova`で照合する。
"""

from __future__ import annotations

import dataclasses
import json
from functools import partial

import _error_expectations as msgs
import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import assert_argument_case_insensitive, assert_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _errors import raises_error
from _helpers import CASE_SPELLINGS, wooldridge_loader
from _tolerances import TOLERANCES
from econometricsmodels import (
    IV,
    OLS,
    DiagnosticResult,
    ErrorCode,
    OLSOptions,
    ResetTestResult,
)
from scipy import stats

from benchmark.linear.constants import (
    RESET_SYNTHETIC_CASES,
    RESET_WOOLDRIDGE_CASES,
)

REF_RTOL = TOLERANCES["ols_reset_reference"]["rtol"]
REF_ATOL = TOLERANCES["ols_reset_reference"]["atol"]
REF_ATOL_P = TOLERANCES["ols_reset_reference"]["atol_p_value"]
REF_RTOL_ILL = TOLERANCES["ols_reset_reference"]["rtol_ill_conditioned"]
CC_RTOL = TOLERANCES["ols_reset_crosscheck"]["rtol_strict"]
CC_ATOL = TOLERANCES["ols_reset_crosscheck"]["atol"]
CC_ATOL_P = TOLERANCES["ols_reset_crosscheck"]["atol_p_value"]

# 統計量は絶対誤差フロアを併用し、p値は相対誤差のみで比較する（裾のp値を検証するため）。
_ref_close = partial(assert_close, rtol=REF_RTOL, atol=REF_ATOL)
_ref_close_p = partial(assert_close, rtol=REF_RTOL, atol=REF_ATOL_P)
_cc_close = partial(assert_close, rtol=CC_RTOL, atol=CC_ATOL)
_cc_close_p = partial(assert_close, rtol=CC_RTOL, atol=CC_ATOL_P)
# `linear_reset`のF版が桁落ちするケース（`ŷ`の冪の列がほぼ共線）。
_ref_close_ill = partial(assert_close, rtol=REF_RTOL_ILL, atol=REF_ATOL)
_ref_close_ill_p = partial(assert_close, rtol=REF_RTOL_ILL, atol=REF_ATOL_P)
ILL_CONDITIONED_F_CASES = frozenset({"many_regressors"})


def _synthetic(scenario: str) -> tuple[pl.DataFrame, list[str]]:
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    return df, [c for c in df.columns if c not in ("y", "weight")]


def _fit_synthetic_case(name: str):
    case = RESET_SYNTHETIC_CASES[name]
    df, x_cols = _synthetic(case["scenario"])
    return OLS(
        df,
        y="y",
        x=x_cols,
        options=OLSOptions(include_intercept=case["include_intercept"]),
    ).fit()


def _parse_formula(formula: str) -> tuple[str, list[str]]:
    lhs, rhs = formula.split("~")
    return lhs.strip(), [t.strip() for t in rhs.split("+")]


def _fit_wooldridge_case(case: str, load_wooldridge):
    dataset, formula = RESET_WOOLDRIDGE_CASES[case]
    y, x_cols = _parse_formula(formula)
    return OLS(load_wooldridge(dataset), y=y, x=x_cols).fit()


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads((BENCHMARKS_DIR / "ols_reset.json").read_text())


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return json.loads(
        (BENCHMARKS_DIR / "ols_reset_crosscheck.json").read_text()
    )


@pytest.fixture(scope="module")
def load_wooldridge():
    return wooldridge_loader()


@pytest.fixture
def baseline() -> OLS:
    df, x_cols = _synthetic("baseline")
    return OLS(df, y="y", x=x_cols)


def _quadratic_data(n: int = 200, curvature: float = 0.0, seed: int = 4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 1.0 + x + curvature * x**2 + rng.normal(size=n)
    return pl.DataFrame({"y": y, "x": x})


# ── 構造・オプション反映 ────────────────────────────────────────────


def test_default_returns_lm_version_with_chi2_distribution(baseline):
    res = baseline.fit().reset_test()

    assert isinstance(res, ResetTestResult)
    assert isinstance(res, DiagnosticResult)
    assert res.distribution == "chi2"
    assert res.df_denom is None
    assert res.df == 2
    assert res.powers == [2, 3]
    assert res.dropped_powers == []
    assert 0.0 <= res.p_value <= 1.0


def test_f_version_has_f_distribution_and_denominator_degrees_of_freedom(
    baseline,
):
    fitted = baseline.fit()
    res = fitted.reset_test(statistic="f")

    assert res.distribution == "f"
    assert res.df == 2
    # n - (model columns) - (added columns)
    assert res.df_denom == fitted.n_obs - 4 - 2
    assert 0.0 <= res.p_value <= 1.0


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("statistic", ["lm", "f"])
def test_statistic_argument_is_case_insensitive(baseline, statistic, spelling):
    fitted = baseline.fit()
    assert_argument_case_insensitive(
        lambda label: fitted.reset_test(statistic=label),
        statistic,
        spelling,
    )


def test_powers_default_to_two_and_three_and_may_be_a_list_or_tuple(baseline):
    fitted = baseline.fit()
    base = fitted.reset_test()

    assert fitted.reset_test(powers=(2, 3)) == base
    assert fitted.reset_test(powers=[2, 3]) == base
    assert fitted.reset_test(powers=(2, 3)) == base


def test_powers_order_does_not_change_the_statistic_but_is_echoed(baseline):
    fitted = baseline.fit()
    base = fitted.reset_test(statistic="f")
    swapped = fitted.reset_test(powers=(3, 2), statistic="f")

    assert swapped.powers == [3, 2]
    assert_close(
        swapped.statistic,
        base.statistic,
        "statistic",
        rtol=REF_RTOL,
        atol=REF_ATOL,
    )
    assert swapped.df == base.df


def test_powers_and_statistic_must_be_given_by_keyword(baseline):
    with pytest.raises(TypeError):
        baseline.fit().reset_test((2, 3))  # type: ignore[misc]
    with pytest.raises(TypeError):
        baseline.fit().reset_test("f")  # type: ignore[misc]


@pytest.mark.parametrize("cov_type", ["classical", "hc1", "hc3"])
def test_result_does_not_depend_on_cov_type(baseline, cov_type):
    df, x_cols = _synthetic("baseline")
    base = baseline.fit().reset_test()
    other = (
        OLS(df, y="y", x=x_cols, options=OLSOptions(cov_type=cov_type))
        .fit()
        .reset_test()
    )
    assert other == base


@pytest.mark.parametrize(
    ("scale", "shift"), [(1e-4, 0.0), (1e4, 0.0), (1.0, 50.0)]
)
def test_result_is_invariant_to_the_scale_and_location_of_y(scale, shift):
    """`y`の尺度・位置を変えても（切片ありなら）当てはめ値の冪が張る空間と残差の相対的な大きさは
    変わらない（`ŷ`の位置の変化は`X`の列に吸収される）。"""
    df, x_cols = _synthetic("baseline")
    base = OLS(df, y="y", x=x_cols).fit()
    changed = OLS(
        df.with_columns(pl.col("y") * scale + shift), y="y", x=x_cols
    ).fit()

    for statistic in ("lm", "f"):
        assert_close(
            changed.reset_test(statistic=statistic).statistic,
            base.reset_test(statistic=statistic).statistic,
            statistic,
            rtol=1e-8,
            atol=REF_ATOL,
        )


def test_lm_is_the_definition_computed_from_two_regressions(baseline):
    """`LM = n (SSR_r - SSR_u) / SSR_r`を、2つの回帰の残差二乗和から独立に組み立てる。"""
    fitted = baseline.fit()
    df, x_cols = _synthetic("baseline")
    x = sm.add_constant(df.select(x_cols).to_numpy())
    y = df["y"].to_numpy()
    yhat = fitted.predict().to_numpy()
    ssr_r = sm.OLS(y, x).fit().ssr
    ssr_u = sm.OLS(y, np.column_stack([x, yhat**2, yhat**3])).fit().ssr
    lm = len(y) * (ssr_r - ssr_u) / ssr_r

    res = fitted.reset_test()
    _ref_close(res.statistic, lm, "statistic")
    _ref_close_p(res.p_value, stats.chi2.sf(lm, 2), "p_value")


def test_functional_form_misspecification_is_rejected():
    linear = OLS(_quadratic_data(), y="y", x=["x"]).fit()
    curved = OLS(_quadratic_data(curvature=0.8), y="y", x=["x"]).fit()

    assert linear.reset_test(statistic="f").p_value > 0.05
    assert curved.reset_test(statistic="f").p_value < 1e-10
    assert curved.reset_test(statistic="lm").p_value < 1e-10


def test_model_without_intercept_uses_the_regressors_as_they_are():
    """切片なしのモデル（残差の平均が0とは限らない）では定数を足さずに検定する。
    statsmodels・Rとの数値照合は`*_no_intercept`のケース。"""
    df, x_cols = _synthetic("baseline")
    fitted = OLS(
        df,
        y="y",
        x=x_cols,
        options=OLSOptions(include_intercept=False),
    ).fit()
    y = df["y"].to_numpy()
    x = df.select(x_cols).to_numpy()
    yhat = fitted.predict().to_numpy()
    ssr_r = sm.OLS(y, x).fit().ssr
    ssr_u = sm.OLS(y, np.column_stack([x, yhat**2, yhat**3])).fit().ssr

    res = fitted.reset_test()
    assert abs(fitted.residuals.to_numpy().mean()) > 1e-3
    _ref_close(res.statistic, len(y) * (ssr_r - ssr_u) / ssr_r, "statistic")


def _three_level_model(seed: int = 12):
    """`x`が3水準（0, 1, 2）なので`ŷ`は3つの値しか取らず、`ŷ³`は`{1, ŷ, ŷ²}`の線形結合。"""
    rng = np.random.default_rng(seed)
    x = np.tile([0.0, 1.0, 2.0], 10)
    y = 1.0 + 0.7 * x + 0.5 * x**2 + rng.normal(size=len(x))
    return pl.DataFrame({"y": y, "x": x})


def test_added_column_that_adds_no_rank_is_dropped_and_df_counts_the_rank():
    df = _three_level_model()
    fitted = OLS(df, y="y", x=["x"]).fit()
    res = fitted.reset_test(statistic="f")

    # 足した2列のランクは1。後の冪（3）が落ち、`F(1, n - 2 - 1)`になる。
    assert res.powers == [2, 3]
    assert res.dropped_powers == [3]
    assert res.df == 1
    assert res.df_denom == len(df) - 2 - 1

    # 独立なnumpy計算（`ŷ²`だけを足したモデル）。
    y = df["y"].to_numpy()
    x = sm.add_constant(df["x"].to_numpy())
    yhat = fitted.predict().to_numpy()
    ssr_r = sm.OLS(y, x).fit().ssr
    ssr_u = sm.OLS(y, np.column_stack([x, yhat**2])).fit().ssr
    f = ((ssr_r - ssr_u) / 1) / (ssr_u / (len(y) - 3))
    _ref_close(res.statistic, f, "statistic")
    _ref_close_p(res.p_value, stats.f.sf(f, 1, len(y) - 3), "p_value")

    lm = fitted.reset_test(statistic="lm")
    assert lm.df == 1
    assert lm.dropped_powers == [3]


def test_the_dropped_power_depends_on_the_order_of_powers():
    """従属する列は、先に足した列に対して落とす（Rの`lm`と同じ規則）。"""
    fitted = OLS(_three_level_model(), y="y", x=["x"]).fit()

    assert fitted.reset_test(powers=(2, 3)).dropped_powers == [3]
    assert fitted.reset_test(powers=(3, 2)).dropped_powers == [2]


def test_to_dict_is_json_ready_and_returns_copies(baseline):
    res = baseline.fit().reset_test()
    d = res.to_dict()

    assert json.loads(json.dumps(d)) == d
    assert set(d) == {
        "statistic",
        "p_value",
        "df",
        "df_denom",
        "distribution",
        "powers",
        "dropped_powers",
    }
    d["powers"].append(99)
    assert res.powers == [2, 3]


def test_result_is_frozen(baseline):
    res = baseline.fit().reset_test()
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.statistic = 0.0  # type: ignore[misc]


# ── ValidationError・TypeError ──────────────────────────────────────


@pytest.mark.parametrize(
    "powers", [2, "2,3", None, 2.0, {2, 3}, np.array([2, 3]), range(2, 4)]
)
def test_powers_that_is_not_a_list_or_tuple_raises_type_error(
    baseline, powers
):
    with pytest.raises(TypeError, match="powers must be a list or tuple"):
        baseline.fit().reset_test(powers=powers)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "powers", [[2, "3"], (2, 3.0), [True, 3], (2, None), [2.5]]
)
def test_powers_element_that_is_not_an_int_raises_type_error(baseline, powers):
    with pytest.raises(TypeError, match=r"powers\[\d\] must be an int"):
        baseline.fit().reset_test(powers=powers)


def test_non_string_statistic_raises_type_error(baseline):
    with pytest.raises(TypeError):
        baseline.fit().reset_test(statistic=1)  # type: ignore[arg-type]


def test_unknown_statistic_raises_validation_error(baseline):
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="statistic",
        value="chi2",
        allowed=msgs.ALLOWED_DIAGNOSTIC_STATISTICS,
    ):
        baseline.fit().reset_test(statistic="chi2")


@pytest.mark.parametrize(
    ("powers", "shown"),
    [
        ((), "[]"),
        ((2, 2), "[2, 2]"),
        ((2, 3, 2), "[2, 3, 2]"),
        ((1, 3), "[1, 3]"),
        ((0,), "[0]"),
        ((-2, 3), "[-2, 3]"),
    ],
)
def test_invalid_powers_raise_validation_error(baseline, powers, shown):
    """空・重複・2未満（負や1/2のような非整数を含む）は拒否する。"""
    with raises_error(ErrorCode.RESET_POWERS_INVALID, value=shown):
        baseline.fit().reset_test(powers=powers)


def test_too_few_observations_for_the_added_columns_raises():
    """`n <= k + len(powers)`は拒否する。`k`は定数を含む列数。"""
    df = pl.DataFrame(
        {
            "y": [1.0, 2.5, 2.0, 4.1, 3.8, 6.2],
            "x1": [0.1, 0.9, 0.4, 1.7, 1.1, 2.3],
            "x2": [1.0, 0.2, 0.7, 0.1, 0.9, 0.3],
        }
    )
    fitted = OLS(df, y="y", x=["x1", "x2"]).fit()

    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS_FOR_DIAGNOSTIC,
        test="RESET",
        n_obs=6,
        n_params=6,
        min_obs=7,
    ):
        fitted.reset_test(powers=(2, 3, 4))
    # `n = k + len(powers) + 1`なら通る。
    assert fitted.reset_test(powers=(2, 3), statistic="f").df_denom == 1


def test_result_without_training_data_raises_validation_error():
    """`IVResults.first_stage()`が返す`OLSResults`は単一のソースDataFrameを持たず、
    説明変数を再抽出できない（`white_test()`と同じ）。"""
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

    with raises_error(
        ErrorCode.TRAINING_DATA_NOT_RETAINED, method="reset_test"
    ):
        res.first_stage()["endog1"].reset_test()


# ── ComputationError ────────────────────────────────────────────────


def test_dummy_only_model_has_no_added_column_that_adds_rank():
    """0/1のダミーだけのモデルは`ŷ`が2つの値しか取らず、全ての冪が元の列の線形結合になる。"""
    rng = np.random.default_rng(7)
    d = np.tile([0.0, 1.0], 20)
    df = pl.DataFrame({"y": 1.0 + 0.5 * d + rng.normal(size=40), "d": d})
    fitted = OLS(df, y="y", x=["d"]).fit()

    with raises_error(ErrorCode.DIAGNOSTIC_STATISTIC_UNDEFINED, test="RESET"):
        fitted.reset_test()


# ── 主リファレンス（statsmodels `linear_reset`）との数値照合 ──────────


def _check_against(fitted, powers, ref: dict, label: str) -> None:
    f_close, f_close_p = (
        (_ref_close_ill, _ref_close_ill_p)
        if label in ILL_CONDITIONED_F_CASES
        else (_ref_close, _ref_close_p)
    )
    lm = fitted.reset_test(powers=powers, statistic="lm")
    f = fitted.reset_test(powers=powers, statistic="f")

    _ref_close(lm.statistic, ref["lm"], f"{label}/lm")
    _ref_close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p_value")
    f_close(f.statistic, ref["f"], f"{label}/f")
    f_close_p(f.p_value, ref["f_p_value"], f"{label}/f_p_value")
    assert lm.df == ref["df"] == f.df, f"{label}/df"
    assert f.df_denom == ref["f_df_denom"], f"{label}/df_denom"
    assert fitted.n_obs == ref["n_obs"], f"{label}/n_obs"
    # 足した列が元の列に従属しない通常のケース。
    assert f.dropped_powers == [], f"{label}/dropped_powers"


@pytest.mark.parametrize("case", list(RESET_SYNTHETIC_CASES))
def test_matches_statsmodels(reference, case):
    fitted = _fit_synthetic_case(case)
    powers = tuple(RESET_SYNTHETIC_CASES[case]["powers"])

    _check_against(fitted, powers, reference["synthetic"][case], case)


@pytest.mark.parametrize("case", list(RESET_WOOLDRIDGE_CASES))
def test_wooldridge_matches_statsmodels(reference, load_wooldridge, case):
    fitted = _fit_wooldridge_case(case, load_wooldridge)

    _check_against(fitted, (2, 3), reference["wooldridge"][case], case)


# ── 独立実装（R）とのクロスチェック ─────────────────────────────────


def _check_against_r(fitted, powers, ref: dict, label: str) -> None:
    lm = fitted.reset_test(powers=powers, statistic="lm")
    f = fitted.reset_test(powers=powers, statistic="f")

    _cc_close(lm.statistic, ref["lm"], f"{label}/lm")
    _cc_close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p_value")
    _cc_close(f.statistic, ref["f"], f"{label}/f")
    _cc_close_p(f.p_value, ref["f_p_value"], f"{label}/f_p_value")
    # 自由度: `anova`の自由度（足した列のランク）。
    assert lm.df == ref["df"] == f.df, f"{label}/df"
    assert f.df_denom == ref["f_df_denom"], f"{label}/df_denom"
    assert fitted.n_obs == ref["n_obs"], f"{label}/n_obs"
    # `lmtest::resettest`（冪が`2:3`のときだけ記録。自由度が列の本数と同じなら同じ値）。
    if "native_f" in ref and ref["native_df"] == f.df:
        _cc_close(f.statistic, ref["native_f"], f"{label}/native_f")
        _cc_close_p(f.p_value, ref["native_p_value"], f"{label}/native_p")


@pytest.mark.parametrize("case", list(RESET_SYNTHETIC_CASES))
def test_matches_r(crosscheck, case):
    fitted = _fit_synthetic_case(case)
    powers = tuple(RESET_SYNTHETIC_CASES[case]["powers"])

    _check_against_r(fitted, powers, crosscheck["synthetic"][case], case)


@pytest.mark.parametrize("case", list(RESET_WOOLDRIDGE_CASES))
def test_wooldridge_matches_r(crosscheck, load_wooldridge, case):
    fitted = _fit_wooldridge_case(case, load_wooldridge)

    _check_against_r(fitted, (2, 3), crosscheck["wooldridge"][case], case)
