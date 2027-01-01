"""CUEのC統計量のテストがテスト内で作るデータ。

- `cap_frame`: `J_c`の上限処理が効くデータ（IVとFE-IVのテストが使う）。`J_c`の局所最小化が、
  `J_e`の最小点での`J_c`の値より高い所で止まるデータは、弱い操作変数と裾の重い不均一分散の誤差で
  作れる。`seed`は、上限の有無で統計量が大きく変わるものを選ぶ。
- `overidentified_frame`: 妥当な除外操作変数が4本あるデータ。操作変数を外して検定しても
  過剰識別のままになる。
"""

from __future__ import annotations

import numpy as np
import polars as pl


def cap_frame(seed: int, *, n_entities: int, n_periods: int) -> pl.DataFrame:
    """内生変数`d`・除外操作変数`z1`〜`z3`・被説明変数`y`・個体`entity`の列を持つデータ。"""
    rng = np.random.default_rng(seed)
    n = n_entities * n_periods
    z = rng.normal(size=(n, 3))
    u = rng.standard_t(3, size=n) * (1 + 0.8 * np.abs(z[:, 0]))
    d = 0.15 * z.sum(axis=1) + 0.8 * u + rng.normal(size=n)
    return pl.DataFrame(
        {
            "y": 0.5 * d + u,
            "d": d,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "entity": np.repeat(np.arange(n_entities), n_periods),
        }
    )


def overidentified_frame() -> pl.DataFrame:
    """内生変数`d`・外生変数`x1`・除外操作変数`z1`〜`z4`（すべて妥当）・被説明変数`y`のデータ。"""
    rng = np.random.default_rng(5)
    n = 200
    z = rng.normal(size=(n, 4))
    x1 = rng.normal(size=n)
    u = rng.normal(size=n) * (1 + 0.5 * np.abs(z[:, 0]))
    d = z @ np.array([0.6, 0.5, 0.4, 0.3]) + 0.5 * u + rng.normal(size=n)
    return pl.DataFrame(
        {
            "y": 1.0 + 0.5 * d + 0.8 * x1 + u,
            "d": d,
            "x1": x1,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "z4": z[:, 3],
        }
    )
