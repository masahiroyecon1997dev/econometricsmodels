"""linearmodelsによる、Driscoll-Kraay型パネルHACのカーネル（Parzen・Quadratic
Spectral）の主リファレンス。

## 小標本補正の換算

linearmodelsの`debiased=True`の共分散は`n/(n - K)`（`K`は吸収した効果を含むパラメータ数）、
本実装は`T/(T-1) × (n-1)/(n-K)`なので、本実装の値は
linearmodelsの共分散に`T/(T-1) × (n-1)/n`を掛けたもの。t検定の自由度は本実装の
`T-1`で、t統計量・p値・信頼区間はこの換算後の標準誤差から計算し直す。linearmodelsが
独立に検証するのはカーネルの重み・使うラグ・時点ごとの集計で、補正係数と自由度は
手計算（fixest・plmがBartlettで検証する規約と同じ）。

## FE・RE

`PanelOLS`・`RandomEffects`の`cov_type="kernel"`。F統計量は`f_statistic_robust`を
同じ換算の逆数倍する。

## FE-IV

linearmodelsに固定効果つき操作変数法のDriscoll-Kraay推定は無いので、個体内平均を引いた
列に対して、係数は`IV2SLS`、共分散は`linearmodels.panel.covariance.DriscollKraay`を
直接使う。第一段階の予測値`X̂`と構造残差`e`はこのモジュールが作り、`eps = y* - X̂β`が`e`に
なるよう`y* = X̂β + e`を渡す。カーネルの計算は独立だが、データの準備は手書き。Wald統計量
（F形式）もここで計算する。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS, RandomEffects
from linearmodels.panel.covariance import DriscollKraay
from scipy import stats

from benchmark.common.reference.extract import cov_frame_to_dict


def _factor(t_periods: int, n_obs: int) -> float:
    return t_periods / (t_periods - 1) * (n_obs - 1) / n_obs


def _inference(params: pd.Series, cov: pd.DataFrame, t_periods: int) -> dict:
    """換算後の共分散`cov`から、`t(T-1)`の推論を作る。"""
    df = t_periods - 1
    se = pd.Series(np.sqrt(np.diag(cov.to_numpy())), index=params.index)
    test_stats = params / se
    crit = stats.t.ppf(0.975, df)
    return {
        "params": {k: float(v) for k, v in params.items()},
        "std_errors": {k: float(v) for k, v in se.items()},
        "cov_params": cov_frame_to_dict(cov),
        "test_stats": {k: float(v) for k, v in test_stats.items()},
        "p_values": {
            k: float(2 * stats.t.sf(abs(v), df)) for k, v in test_stats.items()
        },
        "conf_int": {
            k: [
                float(params[k] - crit * se[k]),
                float(params[k] + crit * se[k]),
            ]
            for k in params.index
        },
        "stat_df": df,
    }


def run_panel(
    df: pl.DataFrame,
    model: str,
    *,
    y: str,
    x: tuple[str, ...],
    entity: str,
    time: str,
    kernel: str,
    bandwidth: float | None,
) -> dict:
    """FE（`fe_one_way`・`fe_two_way`）・RE（`re`）。

    `bandwidth`が`None`ならlinearmodelsの規則で決まる（FE-IVも同じ）。
    """
    pdf = df.to_pandas()
    # linearmodelsの時点インデックスは数値か日付だけなので、値の順のコードにする。
    pdf[time] = pd.factorize(pdf[time], sort=True)[0]
    pdf = pdf.set_index([entity, time])
    t_periods = df[time].n_unique()
    if model == "re":
        pdf["const"] = 1.0
        mod = RandomEffects(pdf[y], pdf[["const", *x]])
        # 不均衡パネルの1-wayのSwamy-Aroraを本実装と同じトレース形にする。
        extra = {"small_sample": True}
    else:
        mod = PanelOLS(
            pdf[y],
            pdf[list(x)],
            entity_effects=True,
            time_effects=model == "fe_two_way",
        )
        extra = {}
    res = mod.fit(
        cov_type="kernel",
        kernel=kernel,
        bandwidth=bandwidth,
        debiased=True,
        **extra,
    )
    factor = _factor(t_periods, int(res.nobs))
    result = _inference(res.params, res.cov * factor, t_periods)
    f_statistic = float(res.f_statistic_robust.stat) / factor
    q = len(x)
    result["f_statistic"] = f_statistic
    result["f_p_value"] = float(stats.f.sf(f_statistic, q, t_periods - 1))
    return result


def run_fe_iv(
    df: pl.DataFrame,
    *,
    y: str,
    x_exog: tuple[str, ...],
    x_endog: tuple[str, ...],
    instruments: tuple[str, ...],
    entity: str,
    time: str,
    kernel: str,
    bandwidth: float | None,
) -> dict:
    """1-wayの個体固定効果の2SLS（モジュールdoc「FE-IV」参照）。"""
    pdf = df.to_pandas()
    columns = [y, *x_exog, *x_endog, *instruments]
    within = pdf[columns] - pdf.groupby(entity)[columns].transform("mean")
    n_entities = pdf[entity].nunique()
    t_periods = pdf[time].nunique()
    n_obs = len(pdf)

    fitted = IV2SLS(
        within[y],
        within[list(x_exog)],
        within[list(x_endog)],
        within[list(instruments)],
    ).fit(cov_type="unadjusted")
    names = [*x_exog, *x_endog]
    params = fitted.params[names]

    x_mat = within[names].to_numpy()
    z_mat = within[[*x_exog, *instruments]].to_numpy()
    x_hat = z_mat @ np.linalg.lstsq(z_mat, x_mat, rcond=None)[0]
    beta = params.to_numpy()
    resid = within[y].to_numpy() - x_mat @ beta
    y_star = x_hat @ beta + resid
    entity_ids = pd.factorize(pdf[entity], sort=True)[0]
    time_ids = pd.factorize(pdf[time], sort=True)[0]
    cov = DriscollKraay(
        y_star[:, None],
        x_hat,
        beta[:, None],
        entity_ids[:, None],
        time_ids[:, None],
        debiased=True,
        extra_df=n_entities,
        kernel=kernel,
        bandwidth=bandwidth,
    ).cov
    cov = pd.DataFrame(
        cov * _factor(t_periods, n_obs), index=names, columns=names
    )

    result = _inference(params, cov, t_periods)
    q = len(names)
    wald = float(beta @ np.linalg.solve(cov.to_numpy(), beta)) / q
    result["wald_statistic"] = wald
    result["wald_p_value"] = float(stats.f.sf(wald, q, t_periods - 1))
    return result
