"""WLSの事後診断（`WLSResults`の6つの検定）を、独立実装（R）のクロスチェックと照合する。

Rの`lmtest`の検定を重み付きの`lm(weights = )`に直接当てた値は使わない（`bptest`は重みを独自に
扱い、`bgtest`は重みを無視し、`dwtest`は拒否し、`resettest`は変換後のモデルと値が異なる）。
参照値は、`weighted.residuals()`と`model.matrix()`から作った`sqrt(w)`倍の変換後データ（切片は
`sqrt(w)`の列）の重みなしの`lm`に、各検定を当てたもの。`sqrt(w)`倍の構成そのものは本実装と同じで、
独立性は検定の計算の分（`benchmark/linear/references/run_wls_diagnostics_crosscheck.R`）。

statsmodelsが対象外のBreusch-Godfreyと、Durbin-Watsonのp値は、ここだけで照合する。Rの厳密な
Durbin-Watson p値（Panのアルゴリズム）は誤差が大きいので絶対誤差で比べ、本実装の厳密な値は
独立な数値積分（`_durbin_watson_oracle.py`）で別に検証する。

フィクスチャ: `tests/fixtures/benchmarks/wls_diagnostics_crosscheck.json`
（`benchmark/linear/fixtures/generate_wls_diagnostics_crosscheck_fixtures.py`）。
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _durbin_watson_oracle import independent_exact_cdf
from _helpers import ROW_TIME
from _tolerances import TOLERANCES
from _wls_diagnostics_cases import (
    BP_VARIABLE_CASES,
    RESET_POWER_CASES,
    WlsDiagnosticCase,
    expected_bp_columns,
    load_synthetic_case,
    load_wooldridge_case,
)
from econometricsmodels import WLS, WLSOptions, WLSResults

from benchmark.linear.constants import (
    WLS_DIAGNOSTIC_DW_EXACT_MAX_N,
    WLS_DIAGNOSTIC_NLAGS,
    WLS_DIAGNOSTIC_WOOLDRIDGE_CASES,
    wls_diagnostic_synthetic_cases,
)

CC = TOLERANCES["wls_diagnostics_crosscheck"]
INDEP_ATOL = TOLERANCES["wls_diagnostics_independent"]["atol_exact"]
# 統計量は絶対誤差フロアを併用し、p値は相対誤差のみで比較する（裾のp値を検証するため）。
_close = partial(assert_close, rtol=CC["rtol_strict"], atol=CC["atol"])
_close_p = partial(
    assert_close, rtol=CC["rtol_strict"], atol=CC["atol_p_value"]
)

CASES = [
    *(("synthetic", name) for name in wls_diagnostic_synthetic_cases()),
    *(("wooldridge", name) for name in WLS_DIAGNOSTIC_WOOLDRIDGE_CASES),
]
# 厳密なDurbin-Watson p値は、観測数が`WLS_DIAGNOSTIC_DW_EXACT_MAX_N`以下のケース（合成データ）だけが持つ。
ALTERNATIVES = {"greater": "greater", "less": "less", "two-sided": "two.sided"}


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    path = BENCHMARKS_DIR / "wls_diagnostics_crosscheck.json"
    return json.loads(path.read_text())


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
def cases() -> dict:
    return {key: _load(*key) for key in CASES}


@pytest.fixture(scope="module")
def fitted(cases) -> dict:
    """ケースごとに1回だけ推定する（各テストが共有する）。"""
    return {key: _fit(case) for key, case in cases.items()}


@pytest.mark.parametrize(("group", "name"), CASES)
def test_white_matches_r(crosscheck, fitted, group, name):
    res, ref = fitted[(group, name)], crosscheck[group][name]["white"]
    label = f"{group}/{name}/white"
    lm = res.white_test()
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
    assert lm.df == ref["df"], label
    f = res.white_test(statistic="f")
    _close(f.statistic, ref["f"], f"{label}/f")
    _close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["f_df_num"], ref["f_df_denom"]), label


@pytest.mark.parametrize(("group", "name"), CASES)
def test_breusch_pagan_matches_r(crosscheck, fitted, group, name):
    res = fitted[(group, name)]
    ref = crosscheck[group][name]["breusch_pagan"]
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
    assert (f.df, f.df_denom) == (ref["f_df_num"], ref["f_df_denom"]), label


@pytest.mark.parametrize("nlags", WLS_DIAGNOSTIC_NLAGS)
@pytest.mark.parametrize(("group", "name"), CASES)
def test_breusch_godfrey_matches_r(crosscheck, fitted, group, name, nlags):
    """statsmodelsは変換後のモデルの補助回帰に定数を足すため、Rだけで照合する。"""
    res = fitted[(group, name)]
    ref = crosscheck[group][name]["breusch_godfrey"]["nlags"][str(nlags)]
    label = f"{group}/{name}/breusch_godfrey/{nlags}"
    lm = res.breusch_godfrey_test(ROW_TIME, nlags)
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
    assert lm.df == ref["df"], label
    f = res.breusch_godfrey_test(ROW_TIME, nlags, statistic="f")
    _close(f.statistic, ref["f"], f"{label}/f")
    _close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["f_df_num"], ref["f_df_denom"]), label


@pytest.mark.parametrize(("group", "name"), CASES)
def test_jarque_bera_matches_r(crosscheck, fitted, group, name):
    res = fitted[(group, name)]
    ref = crosscheck[group][name]["jarque_bera"]
    label = f"{group}/{name}/jarque_bera"
    result = res.jarque_bera_test()
    _close(result.statistic, ref["jb"], f"{label}/jb")
    _close_p(result.p_value, ref["p_value"], f"{label}/p")
    _close(result.skewness, ref["skewness"], f"{label}/skewness")
    _close(result.kurtosis, ref["kurtosis"], f"{label}/kurtosis")
    # `tseries`自身のp値（`1 - pchisq`）は裾で桁落ちするので、十分大きいp値だけ照合する。
    if ref["p_value_tseries"] >= CC["min_p_tseries"]:
        _close_p(result.p_value, ref["p_value_tseries"], f"{label}/p_tseries")


@pytest.mark.parametrize(("group", "name"), CASES)
def test_reset_matches_r(crosscheck, fitted, group, name):
    res, ref = fitted[(group, name)], crosscheck[group][name]["reset"]
    label = f"{group}/{name}/reset"
    f = res.reset_test(statistic="f")
    _close(f.statistic, ref["f"], f"{label}/f")
    _close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["df"], ref["f_df_denom"]), label
    lm = res.reset_test()
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
    # 冪が`2:3`のときは`lmtest::resettest`（変換後のモデルの`lm`）とも一致する。
    _close(f.statistic, ref["native_f"], f"{label}/native_f")
    _close_p(f.p_value, ref["native_p_value"], f"{label}/native_p")
    assert f.df == ref["native_df"], label


@pytest.mark.parametrize("alternative", ALTERNATIVES)
@pytest.mark.parametrize(("group", "name"), CASES)
def test_durbin_watson_matches_r(crosscheck, fitted, group, name, alternative):
    """統計量と正規近似のp値は閉形式で機械精度一致。厳密なp値は、Rの`dwtest`（Panの
    アルゴリズム）の誤差を含むので絶対誤差で比べる（フィクスチャにあるケースだけ）。"""
    res = fitted[(group, name)]
    ref = crosscheck[group][name]["durbin_watson"]
    label = f"{group}/{name}/durbin_watson/{alternative}"
    r_alternative = ALTERNATIVES[alternative]

    normal = res.durbin_watson_test(
        ROW_TIME, alternative=alternative, method="normal"
    )
    _close(normal.statistic, ref["statistic"], f"{label}/statistic")
    _close_p(
        normal.p_value,
        ref["p_values"]["normal"][r_alternative],
        f"{label}/normal",
    )
    assert normal.nobs == crosscheck[group][name]["n_obs"]

    # 厳密なp値の有無は観測数で決まる（有るはずのケースで欠けたまま通らないように確かめる）。
    has_exact = (
        crosscheck[group][name]["n_obs"] <= WLS_DIAGNOSTIC_DW_EXACT_MAX_N
    )
    assert ("exact" in ref["p_values"]) == has_exact, label
    if has_exact:
        exact = res.durbin_watson_test(ROW_TIME, alternative=alternative)
        assert_close(
            exact.p_value,
            ref["p_values"]["exact"][r_alternative],
            f"{label}/exact",
            rtol=0.0,
            atol=CC["atol_dw_exact"],
        )


@pytest.mark.parametrize("name", wls_diagnostic_synthetic_cases())
def test_durbin_watson_exact_p_value_matches_independent_numerical_inversion(
    cases, fitted, name
):
    """Rの厳密なp値のずれ（`wls_diagnostics_crosscheck`の注記）が、本実装ではなくR側にあることを、
    独立な数値積分（変換後の設計行列`sqrt(w)·[1, X]`）との一致で確かめる。実データは観測数が大きく
    （`O(n^3)`）対象外。"""
    case, res = cases[("synthetic", name)], fitted[("synthetic", name)]
    sqrt_w = np.sqrt(case.df["weight"].to_numpy())
    columns = [case.df[c].to_numpy() for c in case.x]
    if case.include_intercept:
        columns = [np.ones(case.df.height), *columns]
    design = np.column_stack(columns) * sqrt_w[:, None]
    result = res.durbin_watson_test(ROW_TIME)
    expected = independent_exact_cdf(design, result.statistic)
    assert_close(result.p_value, expected, name, rtol=0.0, atol=INDEP_ATOL)


@pytest.mark.parametrize(("group", "name", "variables"), BP_VARIABLE_CASES)
def test_breusch_pagan_variables_matches_r(
    crosscheck, fitted, group, name, variables
):
    """`variables=`で補助回帰の説明変数を指定する（モデルに無い列を含む）。補助変数は重みを掛けない
    元の列と定数で、重みを掛けると値が変わる（`z_extra`は重みと無関係な値）。"""
    res = fitted[(group, name)]
    ref = crosscheck[group][name]["breusch_pagan_variables"][variables]
    label = f"{group}/{name}/breusch_pagan_variables/{variables}"
    columns = expected_bp_columns(group, name, variables)
    assert ref["columns"] == columns, label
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


@pytest.mark.parametrize(("group", "name", "key"), RESET_POWER_CASES)
def test_reset_non_default_powers_matches_r(
    crosscheck, fitted, group, name, key
):
    """既定の`(2, 3)`と異なる冪（検定する項の数・連続でない冪も含む）。変換後のモデルは切片列を持たず
    `lmtest::resettest`が当てはめ値を中心化しないので、全ての冪で`resettest`とも一致する。"""
    res = fitted[(group, name)]
    ref = crosscheck[group][name]["reset_extra_powers"][key]
    label = f"{group}/{name}/reset_extra_powers/{key}"
    powers = tuple(ref["powers"])
    assert ",".join(map(str, powers)) == key
    f = res.reset_test(powers=powers, statistic="f")
    _close(f.statistic, ref["f"], f"{label}/f")
    _close_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["df"], ref["f_df_denom"]), label
    lm = res.reset_test(powers=powers)
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")
    ref_native = ref
    _close(f.statistic, ref_native["native_f"], f"{label}/native_f")
    _close_p(f.p_value, ref_native["native_p_value"], f"{label}/native_p")
    assert f.df == ref_native["native_df"], label
