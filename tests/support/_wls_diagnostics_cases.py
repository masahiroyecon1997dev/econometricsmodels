"""WLSの事後診断のベンチマーク照合（statsmodels・R）が共有する、ケースの読み込み。

フィクスチャのキー（`benchmark/linear/constants.py`の`wls_diagnostic_synthetic_cases()`・
`WLS_DIAGNOSTIC_WOOLDRIDGE_CASES`）から、データ・被説明変数・説明変数・切片の有無を作る。
Breusch-Godfrey・Durbin-Watsonの時間列`ROW_TIME`は行順（合成データは行順がそのまま時間順。
実データは横断面で、数値の照合に留まる）。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from _constants import DATA_DIR
from _helpers import with_row_time

from benchmark.linear.constants import (
    WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX,
    WLS_DIAGNOSTIC_WOOLDRIDGE_CASES,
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
