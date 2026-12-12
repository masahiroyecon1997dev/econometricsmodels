"""WLSの事後診断（`WLSResults`の`white_test()`・`breusch_pagan_test()`・`breusch_godfrey_test()`・
`jarque_bera_test()`・`reset_test()`・`durbin_watson_test()`）の構造・不変条件・エラー。

WLSは`sqrt(w)`倍したデータへのOLSなので、診断は重み付き残差`sqrt(w) * u`で行う。数値の照合は
`test_wls_diagnostics_reference.py`（statsmodels）・`test_wls_diagnostics_crosscheck.py`（R）が
担い、ここでは次を確かめる。

- 変換後のデータ（`sqrt(w)`倍の`y`と`X`。切片は`sqrt(w)`の列）への`OLS`（`include_intercept=False`）の
  診断との一致（本実装内の不変条件）。White・Breusch-Paganの補助回帰は元の列で行うので、変換後の
  モデルでは`breusch_pagan_test(variables=...)`に元の列（White検定は元の列・二乗・交差項）を渡す。
- 重みが全て1のときはOLSと一致し、重みを定数倍しても統計量は変わらない。
- 重みが効いている（OLSと値が異なる）こと。
- 引数の大文字小文字、エラー、pickleの往復。
"""

from __future__ import annotations

import pickle
from collections.abc import Callable

import _error_expectations as msgs
import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_argument_case_insensitive,
    assert_close,
    assert_differs,
)
from _errors import raises_error
from _helpers import CASE_SPELLINGS, ROW_TIME
from _tolerances import TOLERANCES
from _wls_diagnostics_cases import WlsDiagnosticCase, load_synthetic_case
from econometricsmodels import (
    OLS,
    WLS,
    BreuschGodfreyTestResult,
    BreuschPaganTestResult,
    DiagnosticResult,
    DurbinWatsonTestResult,
    ErrorCode,
    JarqueBeraTestResult,
    OLSOptions,
    ResetTestResult,
    WhiteTestResult,
    WLSOptions,
    WLSResults,
)

API = TOLERANCES["wls_diagnostics_api"]

# 重みが全て同じでない代表ケース: 重みが誤差分散に反比例する・説明変数に依存し範囲が広い・極端。
WEIGHTED_CASES = [
    "baseline",
    "heteroskedastic",
    "baseline_wide_regressor_weight",
    "baseline_extreme_weight",
    "baseline_no_intercept",
    "baseline_wide_regressor_weight_no_intercept",
]


def _fit_wls(case: WlsDiagnosticCase, df: pl.DataFrame | None = None):
    return WLS(
        case.df if df is None else df,
        y=case.y,
        x=case.x,
        weight="weight",
        options=WLSOptions(include_intercept=case.include_intercept),
    ).fit()


def _transformed_ols(case: WlsDiagnosticCase):
    """`sqrt(w)`倍の変換後データへの`OLS`（切片は`sqrt(w)`の列`s`）と、その補助回帰の列名。

    返す`terms`は、White検定の補助回帰の項（元の列・二乗・交差項。重みを掛けない）を列にしたもの。
    """
    sqrt_w = case.df["weight"].sqrt()
    x = case.x
    squares = [f"{c}__sq" for c in x]
    products = [f"{a}__x__{b}" for i, a in enumerate(x) for b in x[i + 1 :]]
    df = case.df.with_columns(
        [(pl.col(case.y) * sqrt_w).alias("ys"), sqrt_w.alias("s")]
        + [(pl.col(c) * sqrt_w).alias(f"{c}__s") for c in x]
        + [(pl.col(c) ** 2).alias(f"{c}__sq") for c in x]
        + [
            (pl.col(a) * pl.col(b)).alias(f"{a}__x__{b}")
            for i, a in enumerate(x)
            for b in x[i + 1 :]
        ]
    )
    columns = (["s"] if case.include_intercept else []) + [
        f"{c}__s" for c in x
    ]
    ols = OLS(
        df,
        y="ys",
        x=columns,
        options=OLSOptions(include_intercept=False),
    ).fit()
    return ols, [*x, *squares, *products]


# (名前, WLSの呼び出し, 変換後のOLSの呼び出し)。`terms`はWhite検定の補助回帰の項、`x`は元の列。
Oracle = tuple[
    str,
    Callable[[WLSResults], DiagnosticResult],
    Callable[[object, list[str], list[str]], DiagnosticResult],
]
ORACLES: list[Oracle] = [
    (
        "white_lm",
        lambda r: r.white_test(),
        lambda o, x, terms: o.breusch_pagan_test(variables=terms),
    ),
    (
        "white_f",
        lambda r: r.white_test(statistic="f"),
        lambda o, x, terms: o.breusch_pagan_test(
            variables=terms, statistic="f"
        ),
    ),
    (
        "breusch_pagan_koenker",
        lambda r: r.breusch_pagan_test(),
        lambda o, x, terms: o.breusch_pagan_test(variables=x),
    ),
    (
        "breusch_pagan_original",
        lambda r: r.breusch_pagan_test(studentize=False),
        lambda o, x, terms: o.breusch_pagan_test(
            variables=x, studentize=False
        ),
    ),
    (
        "breusch_pagan_f",
        lambda r: r.breusch_pagan_test(statistic="f"),
        lambda o, x, terms: o.breusch_pagan_test(variables=x, statistic="f"),
    ),
    (
        "breusch_godfrey_1",
        lambda r: r.breusch_godfrey_test(ROW_TIME, 1),
        lambda o, x, terms: o.breusch_godfrey_test(ROW_TIME, 1),
    ),
    (
        "breusch_godfrey_4_f",
        lambda r: r.breusch_godfrey_test(ROW_TIME, 4, statistic="f"),
        lambda o, x, terms: o.breusch_godfrey_test(ROW_TIME, 4, statistic="f"),
    ),
    (
        "jarque_bera",
        lambda r: r.jarque_bera_test(),
        lambda o, x, terms: o.jarque_bera_test(),
    ),
    (
        "reset_default",
        lambda r: r.reset_test(),
        lambda o, x, terms: o.reset_test(),
    ),
    (
        "reset_f_powers_3_4",
        lambda r: r.reset_test(powers=(3, 4), statistic="f"),
        lambda o, x, terms: o.reset_test(powers=(3, 4), statistic="f"),
    ),
    (
        "durbin_watson_exact",
        lambda r: r.durbin_watson_test(ROW_TIME),
        lambda o, x, terms: o.durbin_watson_test(ROW_TIME),
    ),
    (
        "durbin_watson_normal_less",
        lambda r: r.durbin_watson_test(
            ROW_TIME, alternative="less", method="normal"
        ),
        lambda o, x, terms: o.durbin_watson_test(
            ROW_TIME, alternative="less", method="normal"
        ),
    ),
]
# 補助回帰の項の名前は検定で異なる（元の列名と、変換後の列名）ので、数値だけを比べる。
NAME_FIELDS = frozenset({"aux_terms", "dropped_terms"})


def _assert_same_result(
    ours: DiagnosticResult, expected: DiagnosticResult, label: str, rtol: float
) -> None:
    a, b = ours.to_dict(), expected.to_dict()
    assert a.keys() == b.keys(), label
    for key, value in b.items():
        if key in NAME_FIELDS:
            assert len(a[key]) == len(value), f"{label}/{key}"
        elif isinstance(value, float):
            atol = API[
                "atol_p_value" if key == "p_value" else "atol_statistic"
            ]
            assert_close(a[key], value, f"{label}/{key}", rtol=rtol, atol=atol)
        else:
            assert a[key] == value, f"{label}/{key}"


# ── 構造・結果型 ────────────────────────────────────────────────────────


def test_result_types_and_fields():
    res = _fit_wls(load_synthetic_case("baseline"))
    expected = [
        (res.white_test(), WhiteTestResult),
        (res.breusch_pagan_test(), BreuschPaganTestResult),
        (res.breusch_godfrey_test(ROW_TIME, 2), BreuschGodfreyTestResult),
        (res.jarque_bera_test(), JarqueBeraTestResult),
        (res.reset_test(), ResetTestResult),
        (res.durbin_watson_test(ROW_TIME), DurbinWatsonTestResult),
    ]
    for result, result_type in expected:
        assert isinstance(result, result_type)
        assert isinstance(result, DiagnosticResult)
        assert 0.0 <= result.p_value <= 1.0
        assert set(result.to_dict()) >= {
            "statistic",
            "p_value",
            "distribution",
        }
    assert res.white_test().distribution == "chi2"
    assert res.white_test(statistic="f").distribution == "f"


# ── 変換後のデータへのOLSとの一致（本実装内の不変条件） ─────────────────


@pytest.mark.parametrize(
    ("label", "wls_call", "ols_call"),
    ORACLES,
    ids=[oracle[0] for oracle in ORACLES],
)
@pytest.mark.parametrize("name", WEIGHTED_CASES)
def test_diagnostics_equal_ols_on_the_transformed_data(
    name, label, wls_call, ols_call
):
    """重み付き残差での検定は、`sqrt(w)`倍の変換後データへのOLS（切片は`sqrt(w)`の列）の診断と
    一致する。"""
    case = load_synthetic_case(name)
    res = _fit_wls(case)
    ols, terms = _transformed_ols(case)
    _assert_same_result(
        wls_call(res),
        ols_call(ols, case.x, terms),
        f"{name}/{label}",
        API["rtol"],
    )


# ── 重みが全て1のときはOLSと一致する／重みの定数倍で不変 ────────────────

UNIT_WEIGHT_CALLS: list[tuple[str, Callable]] = [
    (label, wls_call) for label, wls_call, _ in ORACLES
]


@pytest.mark.parametrize(
    ("label", "call"), UNIT_WEIGHT_CALLS, ids=[c[0] for c in UNIT_WEIGHT_CALLS]
)
@pytest.mark.parametrize("name", ["baseline", "baseline_no_intercept"])
def test_unit_weights_equal_the_ols_diagnostics(name, label, call):
    case = load_synthetic_case(name)
    unit = _fit_wls(case, case.df.with_columns(weight=pl.lit(1.0)))
    ols = OLS(
        case.df,
        y=case.y,
        x=case.x,
        options=OLSOptions(include_intercept=case.include_intercept),
    ).fit()
    _assert_same_result(call(unit), call(ols), f"{name}/{label}", API["rtol"])


@pytest.mark.parametrize("scale", [7.3, 1e-3])
@pytest.mark.parametrize(
    ("label", "call"), UNIT_WEIGHT_CALLS, ids=[c[0] for c in UNIT_WEIGHT_CALLS]
)
@pytest.mark.parametrize("name", ["heteroskedastic", "baseline_no_intercept"])
def test_diagnostics_do_not_change_when_the_weights_are_rescaled(
    name, label, call, scale
):
    """重みを定数倍しても、重み付き残差の尺度が変わるだけで、どの統計量も変わらない。"""
    case = load_synthetic_case(name)
    base = _fit_wls(case)
    scaled = _fit_wls(
        case, case.df.with_columns(weight=pl.col("weight") * scale)
    )
    _assert_same_result(
        call(scaled),
        call(base),
        f"{name}/{label}/scale={scale}",
        API["rtol"],
    )


# ── 重みが効いている（OLSと値が異なる） ──────────────────────────────────


@pytest.mark.parametrize(
    "name", ["heteroskedastic", "baseline_extreme_weight"]
)
def test_weights_change_the_diagnostics_relative_to_ols(name):
    """重みを使う検定は、同じ回帰を重みなしで当てはめたOLSの検定と値が異なる（重みが無視される
    実装の取りこぼしを検出する）。"""
    case = load_synthetic_case(name)
    wls, ols = (
        _fit_wls(case),
        OLS(case.df, y=case.y, x=case.x).fit(),
    )
    for label, call in (
        ("white", lambda r: r.white_test()),
        ("breusch_pagan", lambda r: r.breusch_pagan_test()),
        ("jarque_bera", lambda r: r.jarque_bera_test()),
        ("reset", lambda r: r.reset_test()),
        ("breusch_godfrey", lambda r: r.breusch_godfrey_test(ROW_TIME, 2)),
        ("durbin_watson", lambda r: r.durbin_watson_test(ROW_TIME)),
    ):
        assert_differs(
            call(wls).statistic,
            call(ols).statistic,
            f"{name}/{label}",
            min_rel=API["min_rel_weighted_vs_ols"],
        )


# ── 引数の大文字小文字 ───────────────────────────────────────────────────

CASE_INSENSITIVE_ARGUMENTS = [
    ("white_test", (), "statistic", "lm"),
    ("white_test", (), "statistic", "f"),
    ("breusch_pagan_test", (), "statistic", "lm"),
    ("breusch_pagan_test", (), "statistic", "f"),
    ("breusch_godfrey_test", (ROW_TIME, 2), "statistic", "lm"),
    ("breusch_godfrey_test", (ROW_TIME, 2), "statistic", "f"),
    ("reset_test", (), "statistic", "lm"),
    ("reset_test", (), "statistic", "f"),
    ("durbin_watson_test", (ROW_TIME,), "alternative", "greater"),
    ("durbin_watson_test", (ROW_TIME,), "alternative", "less"),
    ("durbin_watson_test", (ROW_TIME,), "alternative", "two-sided"),
    ("durbin_watson_test", (ROW_TIME,), "method", "exact"),
    ("durbin_watson_test", (ROW_TIME,), "method", "normal"),
]


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize(
    ("method", "args", "argument", "value"), CASE_INSENSITIVE_ARGUMENTS
)
def test_string_arguments_are_case_insensitive(
    method, args, argument, value, spelling
):
    res = _fit_wls(load_synthetic_case("heteroskedastic"))
    assert_argument_case_insensitive(
        lambda label: getattr(res, method)(*args, **{argument: label}),
        value,
        spelling,
    )


# ── ValidationError ─────────────────────────────────────────────────────


def test_unknown_statistic_raises_validation_error():
    res = _fit_wls(load_synthetic_case("baseline"))
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="statistic",
        value="chi2",
        allowed=msgs.ALLOWED_DIAGNOSTIC_STATISTICS,
    ):
        res.white_test(statistic="chi2")


@pytest.mark.parametrize("nlags", [0, -1])
def test_nlags_below_one_raises_validation_error(nlags):
    res = _fit_wls(load_synthetic_case("baseline"))
    with raises_error(ErrorCode.NLAGS_NOT_POSITIVE, value=nlags):
        res.breusch_godfrey_test(ROW_TIME, nlags)


@pytest.mark.parametrize(
    "call",
    [
        lambda r: r.breusch_godfrey_test("nope", 1),
        lambda r: r.durbin_watson_test("nope"),
    ],
    ids=["breusch_godfrey", "durbin_watson"],
)
def test_missing_time_column_raises_validation_error(call):
    res = _fit_wls(load_synthetic_case("baseline"))
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nope",
        argument="time",
        data_argument="data",
    ):
        call(res)


# ── pickle ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("label", "call"), UNIT_WEIGHT_CALLS, ids=[c[0] for c in UNIT_WEIGHT_CALLS]
)
def test_diagnostics_survive_a_pickle_round_trip(label, call):
    """データと重みの列名を持つので、復元した結果でも同じ診断が使える。"""
    res = _fit_wls(load_synthetic_case("heteroskedastic"))
    clone = pickle.loads(pickle.dumps(res))
    assert call(clone).to_dict() == call(res).to_dict()


def test_diagnostics_work_when_the_weight_column_is_also_a_regressor():
    """重みに使った列を説明変数にも含められる（`WLS`の仕様）。重みの列は取り込みで重複しない。"""
    case = load_synthetic_case("heteroskedastic")
    df = case.df.with_columns(w_copy=pl.col("weight"))
    res = WLS(df, case.y, [*case.x, "weight"], "weight").fit()
    assert isinstance(res.white_test(), WhiteTestResult)
    assert np.isfinite(res.durbin_watson_test(ROW_TIME).statistic)
