"""`test_ols_*.py`・`test_wls_*.py` 共通の小さなヘルパー（statsmodels ラッパー・engine ラッパー、
`hac_time`の行順入れ替えテスト用データ`hac_reorder_frame`）。

`tests/support/linear/` は `pyproject.toml` の `pythonpath` に載っているため、
`from _ols_helpers import ...` の裸importで解決できる（`_helpers.py` と同じ）。
ライブ statsmodels 照合（reference）と predict() の statsmodels 照合（api）の
双方が同じラッパーを使うため、ここに置く。

許容誤差は独自の絶対誤差定数を持たず、`_tolerances_linear.py` の `"ols_reference"`
（`_assertions.assert_close` 経由、`tol = max(rtol*|ref|, atol)`）で統一する。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import statsmodels.api as sm
from _constants import WIDE_X
from econometricsmodels import OLS, OLSOptions, OLSResults

# 共有`dataset`フィクスチャ（説明変数2列）の説明変数。幅のあるデータ
# （`wide_dataset`）では`_constants.WIDE_X`を`x`引数で渡す。
NARROW_X = ["x1", "x2"]


def wide_new_data(n_rows: int = 3) -> pl.DataFrame:
    """`wide_dataset`の説明変数（x1..x8）に対する予測用データ。列ごとに値の並びが
    異なる（列`j`の`i`行目は`0.1*(i+1)*(j+1) - 0.35`）ため、列の取り違えがあると
    予測値が変わる。
    """
    return pl.DataFrame(
        {
            name: [0.1 * (i + 1) * (j + 1) - 0.35 for i in range(n_rows)]
            for j, name in enumerate(WIDE_X, start=1)
        }
    )


def parse_formula(formula: str) -> tuple[str, list[str]]:
    """ベンチマークのケース定義の式（`y ~ x1 + x2`）を、`y`と`x`の列名に分ける。"""
    lhs, rhs = formula.split("~")
    return lhs.strip(), [t.strip() for t in rhs.split("+")]


def sm_design(df: pl.DataFrame, x: list[str] = NARROW_X) -> np.ndarray:
    """定数列付き設計行列を返す（statsmodelsと同じ列順）。"""
    return sm.add_constant(df.select(x).to_numpy())


def _sm_results(model, df: pl.DataFrame, cov_type: str):
    """statsmodelsのモデルを`cov_type`で推定する。`cluster`は`cluster`列を使う。

    `use_t=True`を明示指定する（本プロジェクトはcov_typeによらず
    t分布で統一する方針だが、statsmodelsの既定は`cov_type="nonrobust"`
    以外でuse_t=False。`docs/spec/ols-spec.md`「標準誤差」参照）。
    """
    if cov_type == "classical":
        return model.fit(use_t=True)
    if cov_type == "cluster":
        groups = df["cluster"].to_numpy()
        return model.fit(
            cov_type="cluster", cov_kwds={"groups": groups}, use_t=True
        )
    return model.fit(cov_type=cov_type.upper(), use_t=True)


def sm_fit(
    df: pl.DataFrame, cov_type: str = "classical", x: list[str] = NARROW_X
):
    """statsmodels `sm.OLS`での推定。"""
    model = sm.OLS(df["y"].to_numpy(), sm_design(df, x))
    return _sm_results(model, df, cov_type)


def sm_wls_fit(
    df: pl.DataFrame,
    cov_type: str = "classical",
    x: list[str] = NARROW_X,
    weight: str = "weight",
):
    """statsmodels `sm.WLS`での推定。"""
    model = sm.WLS(
        df["y"].to_numpy(),
        sm_design(df, x),
        weights=df[weight].to_numpy(),
    )
    return _sm_results(model, df, cov_type)


def our_fit(
    df: pl.DataFrame, cov_type: str = "classical", x: list[str] = NARROW_X
) -> OLSResults:
    """`OLS`での推定。`cluster`は`cluster`列を使う。"""
    cluster = "cluster" if cov_type == "cluster" else None
    options = OLSOptions(cov_type=cov_type, cluster=cluster)
    return OLS(df, y="y", x=x, options=options).fit()


# `hac_time`の行順入れ替えテスト（OLS/WLS）の時間順データ（n=5）と、行の並べ替え。
# `engine/src/linear/ols/cov_params/tests/hc_hac.rs`の
# `fit_computes_hac_std_errors_respecting_time_order`と
# 同じデータ（x=[1..5]、y=[2,4,5,4,5]）で、`HAC_REORDER_ORDER`は時間列が
# [3,1,5,2,4]の順に並ぶ行の取り方。
HAC_REORDER_ORDER = [2, 0, 4, 1, 3]


def hac_reorder_frame() -> pl.DataFrame:
    """`hac_time`の行順入れ替えテスト用の、時間順に並んだ5行（列は`y`/`x1`/`time`）。"""
    return pl.DataFrame(
        {
            "y": [2.0, 4.0, 5.0, 4.0, 5.0],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "time": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
