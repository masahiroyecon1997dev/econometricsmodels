"""linearmodelsによる、OLS・WLSのHACのカーネル（Parzen・Quadratic Spectral）の主リファレンス。

`IV2SLS`を内生変数なしで使う（OLSになる）。WLSは定数列を含めて`sqrt(weight)`を掛けた列を
渡す。`debiased=False`の共分散が本実装の`hac`と同じ定義（小標本補正なし）で、t統計量・p値・
信頼区間・全体のF統計量は本実装の規約（`t(n - k)`・`F(q, n - k)`）で計算し直す。
linearmodelsが独立に検証するのはカーネルの重み・使うラグ・サンドイッチの組み立て。
"""

from __future__ import annotations

import numpy as np
import polars as pl
from linearmodels.iv import IV2SLS
from scipy import stats

from benchmark.common.reference.hac_kernel import t_inference


def run(
    df: pl.DataFrame,
    *,
    y: str,
    x: tuple[str, ...],
    weight: str | None,
    kernel: str,
    bandwidth: float,
) -> dict:
    pdf = df.to_pandas()
    exog = pdf[list(x)].astype(float)
    exog.insert(0, "const", 1.0)
    dependent = pdf[y].astype(float)
    if weight is not None:
        root = np.sqrt(pdf[weight].to_numpy(dtype=float))
        exog = exog.mul(root, axis=0)
        dependent = dependent * root
    res = IV2SLS(dependent, exog, None, None).fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=False,
    )
    df_resid = len(pdf) - exog.shape[1]
    result, f_statistic, q = t_inference(res.params, res.cov, df_resid)
    result["f_statistic"] = f_statistic
    result["f_p_value"] = float(stats.f.sf(f_statistic, q, df_resid))
    return result
