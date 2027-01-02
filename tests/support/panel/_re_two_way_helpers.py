"""2-way REのテスト（`test_re_two_way_api.py`・`test_re_two_way_validation.py`）が共有する、
小さなパネルと推定・手計算のヘルパー。

データ（6エンティティ×4時点）: `xi`は個体間でのみ、`xt`は時点間でのみ変わる（どちらも
RE（2-way）で許容される）。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _constants import DATA_DIR
from _re_oracle import hand_computed
from econometricsmodels import RE, REOptions

from benchmark.panel.re_two_way_cases import SMALL_PANEL_CSV


def two_way_small_panel() -> pl.DataFrame:
    """6エンティティ×4時点（`benchmark/panel/datasets.py`の`re_two_way_small_panel`を
    固定したCSV）に、テスト用の列を足したもの。"""
    base = pl.read_csv(DATA_DIR / SMALL_PANEL_CSV)
    entity_idx = pl.col("entity").str.slice(1).cast(pl.Int64)  # 1〜6
    return base.with_columns(
        # 個体平均も時点平均も0の交互作用列。
        z=(entity_idx - 3.5) * (pl.col("time") - 2.5),
        # entityと別のクラスター列（3グループ）。
        grp=pl.format("g{}", (entity_idx - 1) // 2),
        # timeと別の並び順の時点列（値の昇順は t = 2, 4, 1, 3）。
        dk_perm=pl.col("time").replace_strict(
            {1: 30, 2: 10, 3: 40, 4: 20}, return_dtype=pl.Int64
        ),
        # 3時点にまとめた時点列。
        dk3=pl.min_horizontal(pl.col("time"), 3),
    )


def fit_two_way(df, options, x=("x1", "xi", "xt"), *, two_way=True):
    """既定は2-way（`effects=["entity", "time"]`）。`two_way=False`で1-way。"""
    effects = ["entity", "time"] if two_way else ["entity"]
    return RE(df, y="y", x=list(x), effects=effects, options=options).fit()


def two_way_oracle(panel, x, cov_type, **kwargs):
    """仕様どおりの手計算（`_re_oracle.py`）。2-wayのDKは`dk_bandwidth=1`（T=4の既定）。"""
    return hand_computed(
        panel, list(x), cov_type, two_way=True, dk_bandwidth=1, **kwargs
    )


def two_way_options(cov_type, **kwargs):
    extra = {"dk_time": "time", "dk_bandwidth": 1} if cov_type == "dk" else {}
    if cov_type == "cluster":
        extra["cluster"] = "entity"
    return REOptions(cov_type=cov_type, **{**extra, **kwargs})


def dense_gls(res, df: pl.DataFrame, x: tuple[str, ...]) -> np.ndarray:
    """推定された分散成分から密な`Ω`を組んだGLSの係数。"""
    ratio_u = res.sigma2_u / res.sigma2_eps
    ratio_lambda = res.sigma2_lambda / res.sigma2_eps
    entity = df["entity"].to_numpy()
    time = df["time"].to_numpy()
    omega = (
        np.eye(df.height)
        + ratio_u * (entity[:, None] == entity[None, :])
        + ratio_lambda * (time[:, None] == time[None, :])
    )
    design = np.column_stack(
        [np.ones(df.height)] + [df[c].to_numpy() for c in x]
    )
    weighted = np.linalg.solve(omega, design)
    return np.linalg.solve(weighted.T @ design, weighted.T @ df["y"])


def shape_panel(df: pl.DataFrame, unbalanced: bool) -> pl.DataFrame:
    """`unbalanced`なら先頭の1行を落として不均衡パネル（対称平方根の経路）にする。"""
    return df.slice(1) if unbalanced else df


SHAPES = pytest.mark.parametrize(
    "unbalanced", [False, True], ids=["balanced", "unbalanced"]
)


def two_way_baseline() -> pl.DataFrame:
    """`baseline`（40エンティティ×6時点）に一次元の列`xi`・`xt`を足したもの。"""
    e = pl.col("entity").str.slice(1).cast(pl.Int64)
    t = pl.col("time").str.slice(1).cast(pl.Int64)
    return pl.read_csv(DATA_DIR / "fe_baseline.csv").with_columns(
        xi=e * 0.3 + (e % 5), xt=t * 0.5 + (t % 3)
    )
