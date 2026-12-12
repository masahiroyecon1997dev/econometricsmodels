"""WLSの事後診断（`WLSResults.white_test()`・`breusch_pagan_test()`・`jarque_bera_test()`・
`reset_test()`・`durbin_watson_test()`）を、主リファレンス（statsmodels）の凍結フィクスチャと照合する。

WLSは`sqrt(w)`倍したデータへのOLSなので、診断は重み付き残差`sqrt(w) * u`（statsmodelsの
`WLS.wresid`）で行う。White・Breusch-Paganの補助回帰の説明変数は元の列（重みを掛けない）と定数、
RESETは変換後のデータ（`wendog`・`wexog`）へのOLSの`linear_reset`。Breusch-Godfreyは
statsmodelsが定数列を持たないモデルの補助回帰に定数を足すため対象外で、Rのクロスチェック
（`test_wls_diagnostics_crosscheck.py`）だけで照合する。Durbin-Watsonはstatsmodelsに統計量だけがあり、
p値はRのクロスチェックで照合する。

フィクスチャ: `tests/fixtures/benchmarks/wls_diagnostics.json`
（`benchmark/linear/fixtures/generate_wls_diagnostics_fixtures.py`）。
ケース: 合成データ（`wls_diagnostic_synthetic_cases()`。重みが説明変数に依存し範囲の広いシナリオ・
極端な重み・切片なしを含む）と、Wooldridge実データ（`401ksubs`、重みは`1 / inc`）。
"""

from __future__ import annotations

import json
from functools import partial

import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _helpers import ROW_TIME
from _tolerances import TOLERANCES
from _wls_diagnostics_cases import (
    WlsDiagnosticCase,
    load_synthetic_case,
    load_wooldridge_case,
)
from econometricsmodels import WLS, WLSOptions, WLSResults

from benchmark.linear.constants import (
    WLS_DIAGNOSTIC_BP_VARIABLE_SETS,
    WLS_DIAGNOSTIC_RESET_EXTRA_POWERS,
    WLS_DIAGNOSTIC_WOOLDRIDGE_CASES,
    wls_diagnostic_synthetic_cases,
)

REF = TOLERANCES["wls_diagnostics_reference"]
# 統計量は絶対誤差フロアを併用し、p値は相対誤差のみで比較する（裾のp値を検証するため）。
_close = partial(assert_close, rtol=REF["rtol"], atol=REF["atol"])
_close_p = partial(assert_close, rtol=REF["rtol"], atol=REF["atol_p_value"])
_close_ill = partial(
    assert_close, rtol=REF["rtol_ill_conditioned"], atol=REF["atol"]
)
_close_ill_p = partial(
    assert_close, rtol=REF["rtol_ill_conditioned"], atol=REF["atol_p_value"]
)

# `linear_reset`のF版が桁落ちするケース（`ols_reset_reference`の注記と同じ理由）。
ILL_CONDITIONED_RESET_F_CASES = frozenset({"many_regressors"})

# 非既定の冪(2, 3, 4)のRESETで、statsmodelsの`linear_reset`が生の冪の回帰で桁落ちするケース。
# `scale_variance_mild`は相対1.4e-8ずれるだけなので`rtol_ill_conditioned`で比べる。
# `many_regressors`は説明変数が多く冪が高いためF・LMとも1〜10%ずれる（Rのクロスチェック
# `test_wls_diagnostics_crosscheck.py`は同じケースを機械精度で照合している）ので、ここでは照合しない。
RESET_EXTRA_POWERS_ILL_CONDITIONED = frozenset({"scale_variance_mild"})
RESET_EXTRA_POWERS_STATSMODELS_UNRELIABLE = frozenset({"many_regressors"})

CASES = [
    *(("synthetic", name) for name in wls_diagnostic_synthetic_cases()),
    *(("wooldridge", name) for name in WLS_DIAGNOSTIC_WOOLDRIDGE_CASES),
]


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads((BENCHMARKS_DIR / "wls_diagnostics.json").read_text())


def _load(group: str, name: str) -> WlsDiagnosticCase:
    if group == "synthetic":
        return load_synthetic_case(name)
    return load_wooldridge_case(name)


def _fit(case: WlsDiagnosticCase) -> WLSResults:
    return WLS(
        case.df,
        y=case.y,
        x=case.x,
        weight="weight",
        options=WLSOptions(include_intercept=case.include_intercept),
    ).fit()


@pytest.fixture(scope="module")
def fitted() -> dict:
    """ケースごとに1回だけ推定する（各テストが共有する）。"""
    return {(group, name): _fit(_load(group, name)) for group, name in CASES}


@pytest.mark.parametrize(("group", "name"), CASES)
def test_white_matches_statsmodels(reference, fitted, group, name):
    res, ref = fitted[(group, name)], reference[group][name]
    label = f"{group}/{name}"
    lm = res.white_test()
    _close(lm.statistic, ref["white"]["lm"], f"{label}/white/lm")
    _close_p(lm.p_value, ref["white"]["lm_p_value"], f"{label}/white/lm_p")
    f = res.white_test(statistic="f")
    _close(f.statistic, ref["white"]["f"], f"{label}/white/f")
    _close_p(f.p_value, ref["white"]["f_p_value"], f"{label}/white/f_p")


@pytest.mark.parametrize(("group", "name"), CASES)
def test_breusch_pagan_matches_statsmodels(reference, fitted, group, name):
    res, ref = fitted[(group, name)], reference[group][name]["breusch_pagan"]
    label = f"{group}/{name}/breusch_pagan"
    lm = res.breusch_pagan_test()
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
    assert lm.df == ref["df"], label
    original = res.breusch_pagan_test(studentize=False)
    _close(original.statistic, ref["lm_original"], f"{label}/lm_original")
    _close_p(
        original.p_value, ref["lm_original_p_value"], f"{label}/lm_original_p"
    )
    f = res.breusch_pagan_test(statistic="f")
    _close(f.statistic, ref["f"], f"{label}/f")
    _close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")


@pytest.mark.parametrize(("group", "name"), CASES)
def test_jarque_bera_matches_statsmodels(reference, fitted, group, name):
    res, ref = fitted[(group, name)], reference[group][name]["jarque_bera"]
    label = f"{group}/{name}/jarque_bera"
    result = res.jarque_bera_test()
    _close(result.statistic, ref["jb"], f"{label}/jb")
    _close_p(result.p_value, ref["p_value"], f"{label}/p")
    _close(result.skewness, ref["skewness"], f"{label}/skewness")
    _close(result.kurtosis, ref["kurtosis"], f"{label}/kurtosis")


@pytest.mark.parametrize(("group", "name"), CASES)
def test_reset_matches_statsmodels(reference, fitted, group, name):
    res, ref = fitted[(group, name)], reference[group][name]["reset"]
    label = f"{group}/{name}/reset"
    ill = name in ILL_CONDITIONED_RESET_F_CASES
    close_f, close_f_p = (
        (_close_ill, _close_ill_p) if ill else (_close, _close_p)
    )
    f = res.reset_test(statistic="f")
    close_f(f.statistic, ref["f"], f"{label}/f")
    close_f_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["df"], ref["f_df_denom"]), label
    lm = res.reset_test()
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")


@pytest.mark.parametrize(("group", "name"), CASES)
def test_durbin_watson_statistic_matches_statsmodels(
    reference, fitted, group, name
):
    """statsmodelsの`durbin_watson`は統計量だけ。p値はRのクロスチェックで照合する。"""
    res, ref = fitted[(group, name)], reference[group][name]
    result = res.durbin_watson_test(ROW_TIME, method="normal")
    _close(
        result.statistic,
        ref["durbin_watson"]["statistic"],
        f"{group}/{name}/durbin_watson",
    )
    assert result.nobs == ref["n_obs"]


SYNTHETIC_CASES = [
    ("synthetic", name) for name in wls_diagnostic_synthetic_cases()
]


@pytest.mark.parametrize(("group", "name"), SYNTHETIC_CASES)
@pytest.mark.parametrize("variables", WLS_DIAGNOSTIC_BP_VARIABLE_SETS)
def test_breusch_pagan_variables_matches_statsmodels(
    reference, fitted, group, name, variables
):
    """`variables=`で補助回帰の説明変数を指定する（モデルに無い列`z_extra`を含む）。補助変数は
    重みを掛けない元の列と定数で、重みを掛けると値が変わる（`z_extra`は重みと無関係な値）。"""
    res = fitted[(group, name)]
    ref = reference[group][name]["breusch_pagan_variables"][variables]
    label = f"{group}/{name}/breusch_pagan_variables/{variables}"
    columns = WLS_DIAGNOSTIC_BP_VARIABLE_SETS[variables]
    lm = res.breusch_pagan_test(variables=columns)
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
    assert lm.df == ref["df"], label
    original = res.breusch_pagan_test(variables=columns, studentize=False)
    _close(original.statistic, ref["lm_original"], f"{label}/lm_original")
    _close_p(
        original.p_value, ref["lm_original_p_value"], f"{label}/lm_original_p"
    )
    f = res.breusch_pagan_test(variables=columns, statistic="f")
    _close(f.statistic, ref["f"], f"{label}/f")
    _close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")


@pytest.mark.parametrize(
    ("group", "name"),
    [
        case
        for case in SYNTHETIC_CASES
        if case[1] not in RESET_EXTRA_POWERS_STATSMODELS_UNRELIABLE
    ],
)
def test_reset_non_default_powers_matches_statsmodels(
    reference, fitted, group, name
):
    """既定の`(2, 3)`と異なる冪（検定する項の数も変わる）。"""
    res = fitted[(group, name)]
    ref = reference[group][name]["reset_extra_powers"]
    label = f"{group}/{name}/reset_extra_powers"
    close, close_p = (
        (_close_ill, _close_ill_p)
        if name in RESET_EXTRA_POWERS_ILL_CONDITIONED
        else (_close, _close_p)
    )
    powers = tuple(ref["powers"])
    assert powers == WLS_DIAGNOSTIC_RESET_EXTRA_POWERS
    f = res.reset_test(powers=powers, statistic="f")
    close(f.statistic, ref["f"], f"{label}/f")
    close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["df"], ref["f_df_denom"]), label
    lm = res.reset_test(powers=powers)
    close(lm.statistic, ref["lm"], f"{label}/lm")
    close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
