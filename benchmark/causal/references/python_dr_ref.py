"""共変量のあるDIDを、独立実装（Pythonの`differences`・`diff-diff`）で推定する。

どちらもATT(g,t)と標準誤差だけを取り出し、分散は個体（行）を独立とみなすもの
（`robust`）だけを使う。時点は、R側（`run_did.R`）と同じく観測される時点の順の番号にして
渡し、処置時点はそれ以降の最初の観測期にする（本パッケージの定義）。

- `differences`はパネルに使う。
- `diff-diff`は反復クロスセクションに使う（パネルは対照の重みを処置群の数で割る別の式で、
  `DRDID`・本実装と異なる）。
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
from diff_diff import CallawaySantAnna
from differences import ATTgt

# `(群の時点, 時点)` → `(推定値, 標準誤差)`。
Cells = dict[tuple[int, int], tuple[float, float]]

# `diff-diff`は傾向スコアを`[pscore_trim, 1 - pscore_trim]`に丸める。照合するデータの
# 傾向スコアが丸められないように、小さい値にする。
_PSCORE_CLIP = 1e-9


def _by_period_index(data: pl.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """時点を番号（1始まり）に、処置時点を処置される最初の期の番号（対照は0）に
    する。"""
    times = sorted(data["t"].unique().to_list())
    frame = data.to_pandas()
    frame["t"] = [times.index(t) + 1 for t in data["t"]]
    frame["g"] = [
        0
        if start is None
        else next(i for i, t in enumerate(times, start=1) if t >= start)
        for start in data["start"]
    ]
    return frame, times


def run_differences(
    data: pl.DataFrame,
    covariates: list[str],
    control_group: str,
    anticipation: int,
) -> Cells:
    """`differences`でパネルを推定する。"""
    # 処置されない個体が無いデータで、対照に使う期を絞るという注意を毎回出す。
    warnings.filterwarnings("ignore", message="No never treated entities")
    frame, times = _by_period_index(data)
    frame["g"] = frame["g"].where(frame["g"] > 0, np.nan)
    model = ATTgt(
        frame[["id", "t", "y", "g", *covariates]].set_index(["id", "t"]),
        cohort_column="g",
        base_period="universal",
        anticipation=anticipation,
    )
    model.fit(
        f"y ~ {' + '.join(covariates)}",
        est_method="dr",
        control_group=control_group,
        progress_bar=False,
    )
    table = model.results() if callable(model.results) else model.results
    table = table.reset_index()
    # 列名は多段（例: `("ATTgtElements", "analytic", "std_error")`）。
    table.columns = [
        "|".join(str(part) for part in name if str(part))
        if isinstance(name, tuple)
        else str(name)
        for name in table.columns
    ]

    def column(key: str) -> str:
        return next(c for c in table.columns if key in c.split("|"))

    cohort, time = column("cohort"), column("time")
    effect, std_error = column("ATT"), column("std_error")
    return {
        (times[int(row[cohort]) - 1], times[int(row[time]) - 1]): (
            float(row[effect]),
            float(row[std_error]),
        )
        for _, row in table.iterrows()
    }


def run_diff_diff(
    data: pl.DataFrame,
    covariates: list[str],
    control_group: str,
    anticipation: int,
) -> Cells:
    """`diff-diff`で反復クロスセクションを推定する。"""
    frame, times = _by_period_index(data)
    # 行ごとに別の個体。
    frame["unit"] = np.arange(len(frame))
    # 反復クロスセクションでは、分布が時点で変わらないという前提の注意を毎回出す。
    warnings.filterwarnings("ignore", message="panel=False uses repeated")
    result = CallawaySantAnna(
        control_group=control_group,
        anticipation=anticipation,
        estimation_method="dr",
        base_period="universal",
        panel=False,
        cband=False,
        pscore_trim=_PSCORE_CLIP,
    ).fit(
        frame,
        outcome="y",
        unit="unit",
        time="t",
        first_treat="g",
        covariates=covariates,
    )
    return {
        (times[int(g) - 1], times[int(t) - 1]): (
            float(cell["effect"]),
            float(cell["se"]),
        )
        for (g, t), cell in result.group_time_effects.items()
    }
