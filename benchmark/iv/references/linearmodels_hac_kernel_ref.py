"""linearmodelsによる、IVのHACのカーネル（Parzen・Quadratic Spectral）の主リファレンス。

2SLSは`IV2SLS`の`cov_type="kernel"`（`debiased=False`。本実装の`hac`は小標本補正なし）で、
t・p値・信頼区間・F形式のWaldは本実装の規約（`t(n - k)`・`F(q, n - k)`）で計算し直す。
過剰識別検定は、同じカーネルの重みの2段階GMMのHansen J（本実装の2SLSの`overid_statistic`は
2SLS残差から作った重みで再推定したJ）。

GMMは`IVGMM`の2段階で、`center=False`（本実装はモーメントを中心化しない）、重みと共分散に
同じカーネルとバンド幅を使う。推論は正規分布とカイ二乗（qで割らない）。
"""

from __future__ import annotations

import numpy as np
import polars as pl
from linearmodels.iv import IV2SLS, IVGMM
from scipy import stats

from benchmark.common.reference.extract import cov_frame_to_dict
from benchmark.common.reference.hac_kernel import t_inference


def _parts(df: pl.DataFrame, y: str, x_exog, x_endog, instruments):
    pdf = df.to_pandas()
    exog = pdf[list(x_exog)].astype(float)
    exog.insert(0, "const", 1.0)
    return pdf[y], exog, pdf[list(x_endog)], pdf[list(instruments)]


def _gmm(parts, kernel: str, bandwidth: float):
    model = IVGMM(
        *parts,
        weight_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        center=False,
    )
    return model.fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=False,
    )


def run_2sls(
    df: pl.DataFrame,
    *,
    y: str,
    x_exog: tuple[str, ...],
    x_endog: tuple[str, ...],
    instruments: tuple[str, ...],
    kernel: str,
    bandwidth: float,
) -> dict:
    parts = _parts(df, y, x_exog, x_endog, instruments)
    res = IV2SLS(*parts).fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=False,
    )
    df_resid = len(parts[0]) - len(res.params)
    result, f_statistic, q = t_inference(res.params, res.cov, df_resid)
    j = _gmm(parts, kernel, bandwidth).j_stat
    result["wald_statistic"] = f_statistic
    result["wald_p_value"] = float(stats.f.sf(f_statistic, q, df_resid))
    result["overid_statistic"] = float(j.stat)
    result["overid_p_value"] = float(j.pval)
    return result


def run_gmm(
    df: pl.DataFrame,
    *,
    y: str,
    x_exog: tuple[str, ...],
    x_endog: tuple[str, ...],
    instruments: tuple[str, ...],
    kernel: str,
    bandwidth: float,
) -> dict:
    parts = _parts(df, y, x_exog, x_endog, instruments)
    res = _gmm(parts, kernel, bandwidth)
    params, cov = res.params, res.cov
    se = np.sqrt(np.diag(cov.to_numpy()))
    crit = stats.norm.ppf(0.975)
    slopes = [name for name in params.index if name != "const"]
    b = params[slopes].to_numpy()
    wald = float(b @ np.linalg.solve(cov.loc[slopes, slopes].to_numpy(), b))
    names = list(params.index)
    return {
        "params": {k: float(params[k]) for k in names},
        "std_errors": dict(zip(names, map(float, se), strict=True)),
        "cov_params": cov_frame_to_dict(cov),
        "test_stats": {
            k: float(params[k] / s) for k, s in zip(names, se, strict=True)
        },
        "p_values": {
            k: float(2 * stats.norm.sf(abs(params[k] / s)))
            for k, s in zip(names, se, strict=True)
        },
        "conf_int": {
            k: [float(params[k] - crit * s), float(params[k] + crit * s)]
            for k, s in zip(names, se, strict=True)
        },
        "wald_statistic": wald,
        "wald_p_value": float(stats.chi2.sf(wald, len(slopes))),
        "overid_statistic": float(res.j_stat.stat),
        "overid_p_value": float(res.j_stat.pval),
    }
