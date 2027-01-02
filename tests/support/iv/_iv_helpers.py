"""`test_iv_*.py` 共通の小さなヘルパー（engine ラッパー、連続更新GMMの照合ケース）。

`tests/support/iv/` は `pyproject.toml` の `pythonpath` に載っているため、
`from _iv_helpers import ...` の裸importで解決できる（`_ols_helpers.py` に対応）。
`our_fit` は api と validation の両方が、`cue_*` は連続更新GMMの reference と crosscheck の
両方が使うため、ここに置く。
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl
from _hac_helpers import ROW_TIME, with_row_time
from econometricsmodels import IV, IVOptions, IVResults

from benchmark.iv.constants import CUE_BASELINE_COV_TYPES, CUE_SCENARIOS


def iv_name_collision_frame() -> pl.DataFrame:
    """列名`const`が自動追加される定数項と衝突する`ValidationError`テスト用の、
    4行のDataFrame（列は`y`/`x1`/`endog1`/`z1`/`const`）。

    `const`を`x_exog`・`x_endog`・`instruments`のどれに置くかは呼び出し側が選ぶ
    （衝突は入力の列名だけで判定されるため、値は問わない）。
    """
    return pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x1": [2.0, 1.0, 4.0, 3.0],
            "endog1": [3.0, 4.0, 1.0, 2.0],
            "z1": [2.0, 4.0, 1.0, 3.0],
            "const": [1.0, 3.0, 2.0, 4.0],
        }
    )


def our_fit(
    df: pl.DataFrame,
    *,
    x_exog: list[str] | None = None,
    x_endog: list[str] | None = None,
    instruments: list[str] | None = None,
    options: IVOptions | None = None,
) -> IVResults:
    """既定は `x_exog=["x1"], x_endog=["endog1"], instruments=["z1", "z2"]`
    （IV テストの大半が使う共通パターン）。異なる変数構成が必要なテストのみ
    明示的に上書きする。

    HACのテストが行順を時間順として使えるよう、行番号の列（`ROW_TIME`）を常に
    足して渡す（`hac_time`は必須で、行順を暗黙には使わないため。他の列には影響しない）。
    """
    kwargs = {}
    if options is not None:
        kwargs["options"] = options
    return IV(
        with_row_time(df),
        y="y",
        x_exog=["x1"] if x_exog is None else x_exog,
        x_endog=["endog1"] if x_endog is None else x_endog,
        instruments=["z1", "z2"] if instruments is None else instruments,
        **kwargs,
    ).fit()


def cue_options(weight_type: str, cov_type: str) -> IVOptions:
    """連続更新GMMのオプション。クラスター列は`cluster_group`、時間列は`ROW_TIME`。"""
    kwargs: dict = {}
    if "cluster" in (weight_type, cov_type):
        kwargs["cluster"] = "cluster_group"
    if "hac" in (weight_type, cov_type):
        kwargs["hac_time"] = ROW_TIME
    return IVOptions(
        estimator="gmm",
        gmm_type="cue",
        gmm_weight_type=weight_type,
        cov_type=cov_type,
        **kwargs,
    )


def cue_cases(
    weights: dict[str, list[str]], *, excluded_weights: Iterable[str] = ()
) -> list[tuple[str, str]]:
    """`{重み: cov_typeの一覧}`を`(重み, cov_type)`の組にする。"""
    return [
        (w, c)
        for w, covs in weights.items()
        if w not in excluded_weights
        for c in covs
    ]


def cue_scenario_cases(
    *, excluded_weights: Iterable[str] = ()
) -> list[tuple[str, str, str]]:
    """合成データの`(シナリオ, 重み, cov_type)`の組。"""
    cases = [
        ("baseline", w, c)
        for w, c in cue_cases(
            CUE_BASELINE_COV_TYPES, excluded_weights=excluded_weights
        )
    ]
    for scenario, weights in CUE_SCENARIOS.items():
        cases += [
            (scenario, w, c)
            for w, c in cue_cases(weights, excluded_weights=excluded_weights)
        ]
    return cases
