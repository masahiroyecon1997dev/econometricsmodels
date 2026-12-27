"""linearmodelsによる、IVのHACのカーネル（Parzen・Quadratic Spectral）の主リファレンス。

2SLSは`IV2SLS`、LIML・Fuller・k-classは`IVLIML`の`cov_type="kernel"`（`debiased=False`。本実装の
`hac`は小標本補正なし）で、t・p値・信頼区間・F形式のWaldは本実装の規約（`t(n - k)`・
`F(q, n - k)`）で計算し直す。Wu-Hausmanは推定量に依らず、`wooldridge_regression`の統計量を
内生変数の数で割った値。2SLSの過剰識別検定は、同じカーネルの重みの2段階GMMのHansen J
（本実装の2SLSの`overid_statistic`は2SLS残差から作った重みで再推定したJ）。`IVLIML`には
同じ量が無いので、k-classの過剰識別検定はivreg2rのクロスチェックが持つ。

GMMは`IVGMM`（2段階・反復）と`IVGMMCUE`で、`center=False`（本実装はモーメントを中心化しない）。
重みと共分散は、HACにする側へ同じカーネルとバンド幅を使い、HACにしない側はrobust
（本実装の`robust`の重み・`hc0`の共分散）。推論は正規分布とカイ二乗（qで割らない）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from linearmodels.iv import IV2SLS, IVGMM, IVGMMCUE, IVLIML
from scipy import stats

from benchmark.common.reference.extract import cov_frame_to_dict
from benchmark.common.reference.hac_kernel import t_inference


def _parts(df: pl.DataFrame, y: str, x_exog, x_endog, instruments):
    pdf = df.to_pandas()
    exog = pdf[list(x_exog)].astype(float)
    exog.insert(0, "const", 1.0)
    return pdf[y], exog, pdf[list(x_endog)], pdf[list(instruments)]


def _gmm(
    parts,
    kernel: str,
    bandwidth: float,
    *,
    method: str = "two_step",
    hac_weight: bool = True,
    hac_cov: bool = True,
    iter_limit: int = 2,
):
    hac = {"kernel": kernel, "bandwidth": bandwidth}
    weight = {"weight_type": "kernel", **hac}
    if not hac_weight:
        weight = {"weight_type": "robust"}
    cov = {"cov_type": "kernel", **hac}
    if not hac_cov:
        cov = {"cov_type": "robust"}
    if method == "cue":
        model = IVGMMCUE(*parts, center=False, **weight)
        return model.fit(display=False, debiased=False, **cov)
    model = IVGMM(*parts, center=False, **weight)
    return model.fit(iter_limit=iter_limit, debiased=False, **cov)


def _iv_result(res, parts) -> dict:
    """2SLS・k-classの推論とWu-Hausman。"""
    df_resid = len(parts[0]) - len(res.params)
    result, f_statistic, q = t_inference(res.params, res.cov, df_resid)
    result["wald_statistic"] = f_statistic
    result["wald_p_value"] = float(stats.f.sf(f_statistic, q, df_resid))
    n_endog = parts[2].shape[1]
    wu_hausman = float(res.wooldridge_regression.stat) / n_endog
    result["wu_hausman_statistic"] = wu_hausman
    result["wu_hausman_p_value"] = float(
        stats.f.sf(wu_hausman, n_endog, df_resid - n_endog)
    )
    return result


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
    result = _iv_result(res, parts)
    j = _gmm(parts, kernel, bandwidth).j_stat
    result["overid_statistic"] = float(j.stat)
    result["overid_p_value"] = float(j.pval)
    return result


def run_k_class(
    df: pl.DataFrame,
    *,
    y: str,
    x_exog: tuple[str, ...],
    x_endog: tuple[str, ...],
    instruments: tuple[str, ...],
    kernel: str,
    bandwidth: float,
    fuller: float = 0.0,
    kappa: float | None = None,
) -> dict:
    """LIML（`fuller`はFullerの修正）と`kappa`を指定するk-class。"""
    parts = _parts(df, y, x_exog, x_endog, instruments)
    res = IVLIML(*parts, fuller=fuller, kappa=kappa).fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=False,
    )
    result = _iv_result(res, parts)
    result["kappa"] = float(res.kappa)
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
    method: str = "two_step",
    hac_weight: bool = True,
    hac_cov: bool = True,
    iter_limit: int = 2,
) -> dict:
    """GMM。`method`は`"two_step"`・`"iterated"`（`iter_limit`回の推定）・`"cue"`。

    `"one_step"`は`iter_limit=1`と合わせて使う（点推定は初期の重み`(Z'Z)^-1`）。本実装の1段階の
    Hansen Jは`classical`の`S`で作りSargan統計量に一致するので、参照も`IV2SLS`の`sargan`にする
    （`IVGMM`の1段階の`j_stat`は別の重みで計算される）。
    """
    parts = _parts(df, y, x_exog, x_endog, instruments)
    res = _gmm(
        parts,
        kernel,
        bandwidth,
        method=method,
        hac_weight=hac_weight,
        hac_cov=hac_cov,
        iter_limit=iter_limit,
    )
    params: pd.Series = res.params
    cov = res.cov
    se = np.sqrt(np.diag(cov.to_numpy()))
    crit = stats.norm.ppf(0.975)
    slopes = [name for name in params.index if name != "const"]
    b = params[slopes].to_numpy()
    wald = float(b @ np.linalg.solve(cov.loc[slopes, slopes].to_numpy(), b))
    names = list(params.index)
    if method == "one_step":
        j = IV2SLS(*parts).fit(cov_type="unadjusted", debiased=False).sargan
    else:
        j = res.j_stat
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
        "overid_statistic": float(j.stat),
        "overid_p_value": float(j.pval),
    }
