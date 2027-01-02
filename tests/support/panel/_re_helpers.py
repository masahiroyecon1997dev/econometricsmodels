"""`test_re_*.py`共通の小さなヘルパー（engineラッパー）。

`tests/support/panel/_fe_helpers.py`と同じ位置づけの、RE用ヘルパー。
"""

from __future__ import annotations

import polars as pl
from _constants import DATA_DIR
from econometricsmodels import RE, REOptions, REResults


def our_fit_re(
    df: pl.DataFrame,
    *,
    x: list[str] | None = None,
    effects: list[str] | None = None,
    options: REOptions | None = None,
) -> REResults:
    """既定は`x=["x1", "x2"], effects=["entity"]`（`_fe_helpers.our_fit`と同じ既定、
    `benchmark/panel/datasets.py`が生成する列構成。RE専用の合成データセットは
    無く`fe_*.csv`を再利用するため列構成もFEと共通、`benchmark/panel/
    references/linearmodels_ref.py`モジュールdoc参照）。
    """
    kwargs = {}
    if options is not None:
        kwargs["options"] = options
    return RE(
        df,
        y="y",
        x=["x1", "x2"] if x is None else x,
        effects=["entity"] if effects is None else effects,
        **kwargs,
    ).fit()


def fit_re_with_cluster_column(csv_name: str, x_cols: list[str], groups):
    """凍結CSVに`groups`をクラスター列として足し、`cov_type="cluster"`のREで推定する。"""
    df = pl.read_csv(DATA_DIR / csv_name).with_columns(
        pl.Series("cluster_group", groups)
    )
    return RE(
        df,
        y="y",
        x=x_cols,
        effects=["entity"],
        options=REOptions(cov_type="cluster", cluster="cluster_group"),
    ).fit()
