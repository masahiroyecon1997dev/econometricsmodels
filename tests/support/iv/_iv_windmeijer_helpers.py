"""Windmeijer補正の外部照合（`plm::pgmm`）で、動的パネルを`IV`に写すヘルパー。

`pgmm`の階差GMM（`y ~ lag(y, 1) + x | lag(y, 2:99)`）は、階差式
`Δy_it = ρ Δy_{i,t-1} + β Δx_it + Δe_it`（`t = 3..T`）の線形IVの問題で、操作変数は
`Δx_it`と、`y_{i,s}`（`s = 1..t-2`）を期`t`ごと・ラグ`s`ごとに別の列にしたもの
（標準の非collapseのArellano-Bond操作変数。期`t`以外の行は0）。
"""

from __future__ import annotations

import polars as pl
from econometricsmodels import IV, IVOptions, IVResults

Y = "dy"
X_EXOG = ["dx"]
X_ENDOG = ["dy_lag"]
CLUSTER = "id_label"


def arellano_bond_frame(panel: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """列`id`・`t`・`y`・`x`の動的パネルから、階差式のデータと操作変数の列名を作る。

    Returns:
        `dy`・`dy_lag`・`dx`・クラスター列`id_label`（個体を文字列にしたもの）・操作変数の列
        `z_t<期>_s<ラグ>`を持つデータ（個体・期の順）と、操作変数の列名。
    """
    panel = panel.sort(["id", "t"])
    n_periods = panel["t"].max()
    wide = panel.pivot(on="t", index="id", values="y").sort("id")
    differenced = panel.with_columns(
        dy=pl.col("y") - pl.col("y").shift(1).over("id"),
        dy_lag=pl.col("y").shift(1).over("id")
        - pl.col("y").shift(2).over("id"),
        dx=pl.col("x") - pl.col("x").shift(1).over("id"),
    ).filter(pl.col("t") >= 3)
    differenced = differenced.join(wide, on="id", how="left")
    instruments: list[str] = []
    for period in range(3, n_periods + 1):
        for lag in range(1, period - 1):
            name = f"z_t{period}_s{lag}"
            instruments.append(name)
            differenced = differenced.with_columns(
                pl.when(pl.col("t") == period)
                .then(pl.col(str(lag)))
                .otherwise(0.0)
                .alias(name)
            )
    keep = ["id", "t", "dy", "dy_lag", "dx", *instruments]
    frame = differenced.select(keep).with_columns(
        pl.col("id").cast(pl.Utf8).alias(CLUSTER)
    )
    return frame, instruments


def fit_dynamic_panel(
    frame: pl.DataFrame,
    instruments: list[str],
    *,
    gmm_type: str,
    windmeijer: bool = False,
) -> IVResults:
    """階差式を、個体でクラスターした重み・共分散のGMMで推定する（`pgmm`に合わせて切片なし）。"""
    options = IVOptions(
        estimator="gmm",
        gmm_type=gmm_type,
        gmm_weight_type="cluster" if gmm_type == "two_step" else None,
        cov_type="cluster",
        cluster=CLUSTER,
        include_intercept=False,
        windmeijer=windmeijer,
    )
    return IV(
        frame,
        y=Y,
        x_exog=X_EXOG,
        x_endog=X_ENDOG,
        instruments=instruments,
        options=options,
    ).fit()
