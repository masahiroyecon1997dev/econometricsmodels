"""HACの時間順序列`hac_time`に関するテストの共通部品（線形・IV・パネル・横断テストが使う）。

- `ROW_TIME` / `with_row_time` / `hac_time_for`: `hac_time`は必須（行順を暗黙に使わない）
  なので、行順をそのまま時間順として使うテストが、行番号の列を明示的に足して`hac_time`に渡す。
- `reorder_rows`: `hac_time`の行順入れ替えテストで、行の並べ替えだけを施したDataFrameを作る
  （時間順のDataFrame側は線形系統用の`_ols_helpers.py`の`hac_reorder_frame`）。
- `HAC_AUTO_LAG_SAMPLE_SIZES` / `hac_lag_frame`: 自動選択ラグを標本サイズごとに確かめる。
- `TIED_TIME_COLUMNS`: `hac_time`に同値を含む時点列（全値同一・各値2回・離れた1組のみ同値）と
  その最初の同値の行の組。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

# 行順をそのまま時間順として使うHACテスト用の、行番号の列名。
ROW_TIME = "row_time"


def with_row_time(df: pl.DataFrame) -> pl.DataFrame:
    """行番号（0始まり）の列`ROW_TIME`を足す。`hac_time=ROW_TIME`と組み合わせて、
    データの行順を時間順として使う（statsmodels等の行順HACとの照合用）。
    """
    return df.with_columns(pl.int_range(pl.len()).alias(ROW_TIME))


def hac_time_for(*settings: str) -> dict[str, str]:
    """`settings`（`cov_type`や`gmm_weight_type`の値）のどれかがHACなら
    `{"hac_time": ROW_TIME}`、そうでなければ空dict（`hac_time`は使われないと
    `ValidationError`になるため、HACのときだけ渡す）。
    """
    if any(setting.lower() == "hac" for setting in settings):
        return {"hac_time": ROW_TIME}
    return {}


def reorder_rows(df: pl.DataFrame, order: Sequence[int]) -> pl.DataFrame:
    """`df`の行を`order`（行番号の置換）の順に並べ替えた、中身の同じDataFrame。

    `hac_time`の行順入れ替えテストで「並べ替えただけ」を構成上保証するために使う。
    `order`が恒等置換（並べ替えにならない）または置換でない場合は`ValueError`。
    """
    n = df.height
    if sorted(order) != list(range(n)):
        raise ValueError(f"order is not a permutation of range({n}): {order}")
    if list(order) == list(range(n)):
        raise ValueError("order is the identity and does not reorder rows")
    return df[list(order)]


# `hac_bandwidth_used`/`dk_bandwidth_used`の自動選択ラグ（`floor(4*(n/100)^(2/9))`）を
# `benchmark.common.hac_auto_lag`と直接突き合わせる標本サイズ。式の値が切り替わる前後
# （n=100は丁度4、n=8・20・500・1000は値が異なる）と、厳密値が整数（16）になる
# 境界n=51200（浮動小数点では15.999…になり、RustとPythonで同じく15に床される）を含む。
HAC_AUTO_LAG_SAMPLE_SIZES = [8, 20, 100, 500, 1000, 51200]


def hac_lag_frame(n: int, seed: int = 0) -> pl.DataFrame:
    """`n`行の合成データ（HACの自動選択ラグを標本サイズごとに確かめる用）。

    列は`y`/`x1`/`x2`/`endog1`/`z1`/`z2`/`weight`（OLS/WLS/IVの各既定の
    列構成）と、行番号の`ROW_TIME`。統計的な性質は問わない（推定が特異に
    ならず走ればよい）。
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    endog1 = z1 + 0.5 * z2 + rng.normal(size=n)
    y = 1.0 + x1 - 0.5 * x2 + endog1 + rng.normal(size=n)
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "endog1": endog1,
            "z1": z1,
            "z2": z2,
            "weight": rng.uniform(0.5, 2.0, size=n),
        }
    ).pipe(with_row_time)


# 同値を含む時点列を作るpolars式と、最初に報告される同値の行の組（0始まり）。
# 行順に黙ってフォールバックして時系列順のHACに見えてしまう入力の代表。
TIED_TIME_COLUMNS = [
    pytest.param(pl.lit(1), (0, 1), id="all_identical"),
    pytest.param(pl.int_range(pl.len()) // 2, (0, 1), id="each_twice"),
    # 行0と行2だけが同値。間に別の値を挟んでも、行順ではなく値で重複を見つける。
    pytest.param(
        pl.when(pl.int_range(pl.len()) == 2)
        .then(0)
        .otherwise(pl.int_range(pl.len())),
        (0, 2),
        id="one_pair_not_adjacent",
    ),
]
