"""Heckmanの標本選択の合成データ（`tests/nonlinear/`と`tests/cross_method/`が使う）。"""

from __future__ import annotations

import numpy as np
import polars as pl


def heckman_dataset(n: int = 200) -> pl.DataFrame:
    """Heckmanの標本選択データ。選択されない行の`y`はnullで、`s`は`Boolean`。

    `x1`は両方の式、`x2`はアウトカム式だけ、`z1`は選択式だけ（除外制約）の列。
    """
    rng = np.random.default_rng(3)
    x1, x2, z1, u, v = (rng.standard_normal(n) for _ in range(5))
    s = 0.3 + 0.5 * x1 + 0.8 * z1 + u > 0
    y = 1 + 0.7 * x1 - 0.4 * x2 + 0.6 * u + 0.8 * v
    return pl.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "z1": z1, "s": s}
    ).with_columns(y=pl.when(pl.col("s")).then(pl.col("y")))
