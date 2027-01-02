"""1行だけが傾きの方向を決めるデータ（`test_unit_leverage.py`・
`test_singular_slope_covariance.py`が使う）。
"""

from __future__ import annotations

import numpy as np
import polars as pl

# 単一方程式データの観測数と、ダミー`d`が非ゼロの行。
N = 30
DUMMY_ROW = 5
# パネルの個体数、個体0の期間数、他の個体の期間数。
N_ENTITIES = 10
SHORT_ENTITY_PERIODS = 2
PERIODS = 5


def single_equation_data(unit: float) -> pl.DataFrame:
    """`d`が`DUMMY_ROW`だけで非ゼロの単一方程式データ（`unit`は`d`の単位）。"""
    rng = np.random.default_rng(0)
    z = rng.normal(size=N)
    e = rng.normal(size=N)
    endog = z + 0.5 * e + rng.normal(size=N)
    d = np.zeros(N)
    d[DUMMY_ROW] = unit
    return pl.DataFrame(
        {
            "y": endog + e,
            "x1": rng.normal(size=N),
            "d": d,
            "endog": endog,
            "z": z,
            "w": rng.uniform(0.5, 2.0, size=N),
            "t": np.arange(N),
            "g": np.arange(N) % 6,
        }
    )


def panel_data(unit: float) -> pl.DataFrame:
    """個体0だけが2期間で、`x2`はその個体の最初の期間だけ非ゼロのパネル。"""
    rng = np.random.default_rng(0)
    ids, time, x2 = [], [], []
    for i in range(N_ENTITIES):
        periods = SHORT_ENTITY_PERIODS if i == 0 else PERIODS
        for t in range(periods):
            ids.append(i)
            time.append(t)
            x2.append(unit if (i == 0 and t == 0) else 0.0)
    n = len(ids)
    z = rng.normal(size=n)
    e = rng.normal(size=n)
    endog = z + 0.5 * e + rng.normal(size=n)
    return pl.DataFrame(
        {
            "id": ids,
            "y": endog + e,
            "x1": rng.normal(size=n),
            "x2": x2,
            "endog": endog,
            "z": z,
            "time": time,
        }
    )
