"""重み付き2SLSのテスト（`test_iv_weighted_api.py`・`test_iv_weighted_validation.py`）が
共有するデータと推定のヘルパー。
"""

from __future__ import annotations

import numpy as np
import polars as pl
from econometricsmodels import IV, IVOptions

X_EXOG = ["x1", "x2"]
X_ENDOG = ["q1"]
INSTRUMENTS = ["z1", "z2", "z3"]


def weighted_iv_data() -> pl.DataFrame:
    """不均一分散の誤差を持つ内生変数1個・操作変数3個のデータ。重み`w`は正の乱数、
    `ones`は全て1の重み。"""
    rng = np.random.default_rng(7)
    n = 120
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    z = rng.normal(size=(n, 3))
    u = rng.normal(size=n) * (0.5 + np.abs(x1))
    q1 = (
        0.7 * z[:, 0]
        + 0.5 * z[:, 1]
        + 0.3 * z[:, 2]
        + 0.4 * u
        + rng.normal(size=n)
    )
    y = 1 + 0.5 * x1 - 0.3 * x2 + 0.8 * q1 + u
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "q1": q1,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "w": np.exp(rng.normal(size=n)),
            "ones": np.ones(n),
        }
    )


def fit_weighted_iv(
    data: pl.DataFrame, cov_type: str = "classical", **options
):
    return IV(
        data,
        "y",
        X_EXOG,
        X_ENDOG,
        INSTRUMENTS,
        options=IVOptions(cov_type=cov_type, **options),
    ).fit()
