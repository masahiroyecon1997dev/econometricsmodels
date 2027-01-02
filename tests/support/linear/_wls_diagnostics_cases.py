"""WLSの事後診断のベンチマーク照合（statsmodels・R）が共有する、ケースの読み込みと推定。

フィクスチャのキー（`benchmark/linear/constants.py`の`wls_diagnostic_synthetic_cases()`・
`WLS_DIAGNOSTIC_WOOLDRIDGE_CASES`）から、データ・被説明変数・説明変数・切片の有無を作る。
Breusch-Godfrey・Durbin-Watsonの時間列`ROW_TIME`は行順（合成データは行順がそのまま時間順。
実データは横断面で、数値の照合に留まる）。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from _constants import DATA_DIR
from _hac_helpers import with_row_time
from econometricsmodels import WLS, WLSOptions, WLSResults

from benchmark.linear.constants import (
    WLS_DIAGNOSTIC_BP_SYNTHETIC_SET_NAMES,
    WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX,
    WLS_DIAGNOSTIC_RESET_EXTRA_POWERS,
    WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS,
    WLS_DIAGNOSTIC_WOOLDRIDGE_CASES,
    wls_diagnostic_bp_variable_sets,
    wls_diagnostic_synthetic_cases,
)
from benchmark.linear.datasets import (
    with_wls_diagnostic_extra_column,
    wls_diagnostic_wooldridge_frame,
)


@dataclass(frozen=True)
class WlsDiagnosticCase:
    """1ケースのデータとモデルの指定（重みの列は`weight`）。"""

    df: pl.DataFrame
    y: str
    x: list[str]
    include_intercept: bool


def load_synthetic_case(name: str) -> WlsDiagnosticCase:
    """合成データのケース（`<シナリオ>`または`<シナリオ>_no_intercept`）を読む。"""
    include_intercept = not name.endswith(WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX)
    scenario = name.removesuffix(WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX)
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x = [c for c in df.columns if c not in ("y", "weight")]
    # モデルに無い列`z_extra`（`breusch_pagan_test(variables=...)`の照合用）を足す。`x`には含めない。
    df = with_wls_diagnostic_extra_column(df)
    return WlsDiagnosticCase(with_row_time(df), "y", x, include_intercept)


def load_wooldridge_case(name: str) -> WlsDiagnosticCase:
    """Wooldridge実データのケース（`WLS_DIAGNOSTIC_WOOLDRIDGE_CASES`のキー）を読む。"""
    dataset, formula = WLS_DIAGNOSTIC_WOOLDRIDGE_CASES[name]
    lhs, rhs = formula.split("~")
    x = [term.strip() for term in rhs.split("+")]
    df = wls_diagnostic_wooldridge_frame(dataset)
    return WlsDiagnosticCase(with_row_time(df), lhs.strip(), x, True)


def load_case(group: str, name: str) -> WlsDiagnosticCase:
    """`group`（`synthetic`/`wooldridge`）と名前からケースを読む。"""
    if group == "synthetic":
        return load_synthetic_case(name)
    return load_wooldridge_case(name)


def fit_case(case: WlsDiagnosticCase) -> WLSResults:
    """ケースを`cov_type`既定のWLSで推定する（事後診断は`cov_type`に依らない）。"""
    return WLS(
        case.df,
        y=case.y,
        x=case.x,
        weight="weight",
        options=WLSOptions(include_intercept=case.include_intercept),
    ).fit()


# 既定以外のオプションのケース。合成データは全ケース×全パターン、Wooldridge実データは`variables`の2組と
# 冪`(2, 3, 4)`だけ（`benchmark/linear/constants.py`の`WLS_DIAGNOSTIC_*`）。
_SYNTHETIC = [("synthetic", name) for name in wls_diagnostic_synthetic_cases()]
_WOOLDRIDGE = [
    ("wooldridge", name) for name in WLS_DIAGNOSTIC_WOOLDRIDGE_CASES
]
_SYNTHETIC_RESET_KEYS = [
    ",".join(map(str, p)) for p in WLS_DIAGNOSTIC_RESET_EXTRA_POWERS
]
BP_VARIABLE_CASES = [
    *(
        (group, name, key)
        for group, name in _SYNTHETIC
        for key in WLS_DIAGNOSTIC_BP_SYNTHETIC_SET_NAMES
    ),
    *(
        (group, name, key)
        for group, name in _WOOLDRIDGE
        for key in WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS
    ),
]
RESET_POWER_CASES = [
    *(
        (group, name, key)
        for group, name in _SYNTHETIC
        for key in _SYNTHETIC_RESET_KEYS
    ),
    *((group, name, "2,3,4") for group, name in _WOOLDRIDGE),
]


def expected_bp_columns(group: str, name: str, key: str) -> list[str]:
    """`breusch_pagan_test(variables=...)`に渡す列（フィクスチャの`columns`と一致するはず）。"""
    if group == "wooldridge":
        return WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS[key]
    return wls_diagnostic_bp_variable_sets(load_synthetic_case(name).x)[key]
