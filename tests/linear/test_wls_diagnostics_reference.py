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

import numpy as np
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _hac_helpers import ROW_TIME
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

# 非既定の冪のRESETで、statsmodelsの`linear_reset`が生の冪の回帰で桁落ちするケース（実測と根拠は
# `tests/support/common/_tolerances_linear.py`の`wls_diagnostics_reference`）。
# - F統計量・F版のp値だけが少しずれるケース: (ケース, 冪) -> その項目の相対許容誤差のキー。
# - 説明変数が多く冪が高い`many_regressors`はF・LMとも0.14〜10%ずれるので、統計量・p値は照合しない
#   （自由度は照合する。Rのクロスチェック`test_wls_diagnostics_crosscheck.py`は同じケースを機械精度で照合している）。
RESET_EXTRA_POWERS_F_TOLERANCE = {
    ("scale_variance_mild", "2,3,4"): "rtol_reset_extra_powers_f",
    ("baseline_extreme_weight", "2,4"): "rtol_reset_extra_powers_f",
    ("many_regressors", "2"): "rtol_reset_many_regressors_f",
}
RESET_EXTRA_POWERS_STATSMODELS_UNRELIABLE = frozenset(
    {("many_regressors", "2,4"), ("many_regressors", "2,3,4")}
)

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


def test_white_drops_the_near_dependent_square_of_the_stored_square_column(
    fitted,
):
    """`incsq`は保存時に丸められていて`inc^2`とほぼ従属（重複の許容誤差は超える）。補助回帰から
    重複の3項と`inc^2`を除き、statsmodelsの照合（除外後の補助回帰）とRは同じ項の集合になる。"""
    white = fitted[("wooldridge", "401ksubs_polynomial")].white_test()
    assert white.dropped_terms == ["age^2", "male^2", "e401k^2", "inc^2"]
    assert white.df == len(white.aux_terms) - 1 == 23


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


@pytest.mark.parametrize(("group", "name", "variables"), BP_VARIABLE_CASES)
def test_breusch_pagan_variables_matches_statsmodels(
    reference, fitted, group, name, variables
):
    """`variables=`で補助回帰の説明変数を指定する（モデルに無い列を含む）。補助変数は重みを掛けない
    元の列と定数で、重みを掛けると値が変わる（`z_extra`は重みと無関係な値）。"""
    res = fitted[(group, name)]
    ref = reference[group][name]["breusch_pagan_variables"][variables]
    label = f"{group}/{name}/breusch_pagan_variables/{variables}"
    columns = expected_bp_columns(group, name, variables)
    assert ref["columns"] == columns, label
    lm = res.breusch_pagan_test(variables=columns)
    if variables == "reordered_all":
        # 全説明変数は、並べ替えても既定（モデルの説明変数）と同じ値になる。
        default = res.breusch_pagan_test()
        _close(lm.statistic, default.statistic, f"{label}/default")
        assert lm.df == default.df, label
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
def test_reset_non_default_powers_matches_statsmodels(
    reference, fitted, group, name, key
):
    """既定の`(2, 3)`と異なる冪（検定する項の数・連続でない冪も含む）。"""
    res = fitted[(group, name)]
    ref = reference[group][name]["reset_extra_powers"][key]
    label = f"{group}/{name}/reset_extra_powers/{key}"
    if (name, key) in RESET_EXTRA_POWERS_STATSMODELS_UNRELIABLE:
        # 統計量・p値は照合しない（桁落ちするF・LM）。自由度は桁落ちと無関係なので照合する。
        f = res.reset_test(powers=tuple(ref["powers"]), statistic="f")
        assert (f.df, f.df_denom) == (ref["df"], ref["f_df_denom"]), label
        return
    tolerance_key = RESET_EXTRA_POWERS_F_TOLERANCE.get((name, key))
    close_f, close_f_p = (
        (
            partial(assert_close, rtol=REF[tolerance_key], atol=REF["atol"]),
            partial(
                assert_close,
                rtol=REF[tolerance_key],
                atol=REF["atol_p_value"],
            ),
        )
        if tolerance_key
        else (_close, _close_p)
    )
    powers = tuple(ref["powers"])
    assert ",".join(map(str, powers)) == key
    f = res.reset_test(powers=powers, statistic="f")
    close_f(f.statistic, ref["f"], f"{label}/f")
    close_f_p(f.p_value, ref["f_p_value"], f"{label}/f_p")
    assert (f.df, f.df_denom) == (ref["df"], ref["f_df_denom"]), label
    lm = res.reset_test(powers=powers)
    _close(lm.statistic, ref["lm"], f"{label}/lm")
    _close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p")


def _koenker_lm(u: np.ndarray, columns: np.ndarray) -> float:
    """`u^2`を定数と`columns`に回帰した`n * R^2`（Koenker版のBreusch-Pagan）。"""
    design = np.column_stack([np.ones(len(u)), columns])
    y = u**2
    fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    r2 = 1.0 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    return len(u) * r2


@pytest.mark.parametrize(("group", "name", "variables"), BP_VARIABLE_CASES)
def test_breusch_pagan_variables_reference_is_sensitive_to_weighting_them(
    reference, fitted, group, name, variables
):
    """`variables=`の照合が、補助変数に重みを掛けた実装を見分けられることの確認。指定した列に
    `sqrt(w)`を掛けて補助回帰した統計量は、フィクスチャの値（掛けない）と明確に異なる。"""
    case = _load(group, name)
    sqrt_w = np.sqrt(case.df["weight"].to_numpy())
    wresid = fitted[(group, name)].residuals.to_numpy() * sqrt_w
    columns = case.df.select(expected_bp_columns(group, name, variables))
    z = columns.to_numpy()
    expected = reference[group][name]["breusch_pagan_variables"][variables][
        "lm"
    ]
    # 掛けない補助変数は、フィクスチャ（statsmodels）とnumpyの手計算が一致する。
    _close(_koenker_lm(wresid, z), expected, f"{group}/{name}/unweighted")
    weighted = _koenker_lm(wresid, z * sqrt_w[:, None])
    assert abs(weighted - expected) > 1e-3 * abs(expected), (name, variables)
