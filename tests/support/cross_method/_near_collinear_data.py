"""ほぼ共線な説明変数を持つ小さなデータ（`test_near_collinear_*.py`・
`test_collinearity_boundary.py`が使う）。`eps`が小さいほど2列が共線に近い。
"""

from __future__ import annotations

import numpy as np
import polars as pl

# `panel_data`の個体数と時点数。
N_ENTITIES = 12
N_PERIODS = 5


def ols_data(eps: float) -> pl.DataFrame:
    """`x2 = x1 + eps·ノイズ`（相関は`1 - O(eps²)`）の小さなデータ（40行、8クラスター）。"""
    n = 40
    i = np.arange(n)
    x1 = ((i * 7) % 13) - 6.0
    x2 = x1 + eps * (((i * 5) % 11) - 5.0)
    noise = np.where(i % 2 == 0, 0.7, -0.4) + 0.1 * (i % 5)
    return pl.DataFrame(
        {
            "y": 1.0 + 2.0 * x1 + 3.0 * x2 + noise,
            "x1": x1,
            "x2": x2,
            "w": 1.0 + 0.25 * (i % 4),
            "g": [f"g{k % 8}" for k in i],
        }
    )


def iv_data(eps: float) -> pl.DataFrame:
    """外生変数`x1`・`x2`がほぼ共線、内生変数1個、操作変数3個（60行、8クラスター）。"""
    rng = np.random.default_rng(5)
    n = 60
    i = np.arange(n)
    x1 = ((i * 7) % 13) - 6.0
    x2 = x1 + eps * (((i * 5) % 11) - 5.0)
    z = np.column_stack(
        [((i * 3) % 7) - 3.0, ((i * 11) % 9) - 4.0, ((i * 2) % 5) - 2.0]
    )
    endog = z @ np.array([0.8, 0.5, 0.3]) + 0.4 * x1 + rng.normal(size=n)
    y = 1.0 + 2.0 * x1 + 3.0 * x2 + 1.5 * endog + rng.normal(size=n)
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "endog": endog,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "g": [f"g{k % 8}" for k in i],
        }
    )


def panel_data(eps: float) -> pl.DataFrame:
    """個体12×時点5。`x3 = x1 + eps·ノイズ`、内生変数1個、操作変数3個。"""
    rng = np.random.default_rng(1)
    n = N_ENTITIES * N_PERIODS
    entity = np.repeat(np.arange(N_ENTITIES), N_PERIODS)
    x1 = rng.normal(size=n)
    x3 = x1 + eps * rng.normal(size=n)
    z = rng.normal(size=(n, 3))
    alpha = np.repeat(rng.normal(size=N_ENTITIES), N_PERIODS)
    endog = z @ np.array([0.8, 0.5, 0.3]) + 0.4 * x1 + rng.normal(size=n)
    y = 1 + x1 + 0.5 * x3 + endog + alpha + rng.normal(size=n)
    return pl.DataFrame(
        {
            "entity": entity,
            "y": y,
            "x1": x1,
            "x3": x3,
            "endog": endog,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
        }
    )
