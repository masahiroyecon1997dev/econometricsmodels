"""Kleibergen-Paap（2006）のrk LM統計量とrk Wald Fの手計算（オラクル）。

`docs/methods/iv.md`の定義（外生変数を除いた後の第一段階の係数行列の特異値分解と、最小特異値の
方向のスコアの共分散）をnumpyで書き起こした。パッケージが計算しない`cov_type`（`hc2`・`hc3`）を
複数の内生変数で確かめるために使う。**独立した実装ではない**（本実装と同じ定義を同じ人が書いた）。
そのため、パッケージ（linearmodels）が計算する`hc1`・`cluster`で一致することを、同じ関数で先に
確かめてから、`hc2`・`hc3`に使う（`tests/panel/test_fe_iv_kp_oracle.py`）。独立な参照が無い限界は
`docs/guide/verification-details.md`に書く。

`classical`は検証に使わない: 内生変数が1個なら一致するが、複数のとき、linearmodelsの`classical`の
rk Wald FはCragg-Donaldの統計量に一致し（実測）、ここのスコアの形（最小特異値の方向の分散）の
`classical`とは式が違うため1〜2%ずれる。ずれるのは`classical`だけで、`hc*`・`cluster`には影響しない。

固定効果は、ダミー変数を外生変数に入れて表す（`n_absorbed`は使わない）。`hc2`・`hc3`のレバレッジは
`[外生変数, 除外操作変数]`のハット行列の対角で、ダミーを含む。

## 小標本の扱い

- rk LM: `n λ' V⁻¹ λ`。`hc1`だけ`V`に`n/(n - l)`を掛ける（`l`は`[外生変数, 除外操作変数]`の列数）。
- rk Wald F: `κ W / m`。`classical`は`(n - l)/n`、`cluster`は`(n - l)(G - 1)/(G (n - 1))`、`hc*`は1
  （`hc1`は`V`のほうに`n/(n - l)`）。`hac`は`classical`と同じ`(n - l)/n`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from benchmark.iv.references.hac_weights import Kernel, hac_sum

CovKind = Literal["classical", "hc1", "hc2", "hc3", "cluster", "hac"]


@dataclass(frozen=True)
class KleibergenPaap:
    """rk LM（統計量・自由度・p値）とrk Wald F。"""

    rk_lm_statistic: float
    rk_lm_df: int
    rk_lm_p_value: float
    rk_wald_f: float


def _residualize(a: np.ndarray, q: np.ndarray) -> np.ndarray:
    return a - q @ (q.T @ a)


def _scores(
    u: np.ndarray,
    z: np.ndarray,
    c_x: np.ndarray,
    c_z: np.ndarray,
    v_perp: np.ndarray,
    u_perp: np.ndarray,
) -> np.ndarray:
    """観測ごとのスコア`ψ_i = (V⊥' C_X⁻¹ u_i) (U⊥' C_Z⁻¹ z_i)`（`n x (m - k2 + 1)`）。"""
    left = np.linalg.solve(c_x, u.T).T @ v_perp
    right = np.linalg.solve(c_z, z.T).T @ u_perp
    return left[:, None] * right


def _covariance(
    psi: np.ndarray,
    sigma: float,
    cov: CovKind,
    leverage: np.ndarray,
    groups: np.ndarray | None,
    hac: tuple[Kernel, float] | None,
) -> np.ndarray:
    n = psi.shape[0]
    if cov == "classical":
        return sigma * np.eye(psi.shape[1])
    if cov == "cluster":
        _, codes = np.unique(groups, return_inverse=True)
        summed = np.zeros((codes.max() + 1, psi.shape[1]))
        np.add.at(summed, codes, psi)
        return summed.T @ summed / n
    if cov == "hac":
        return hac_sum(psi, *hac) / n
    weight = np.ones(n)
    if cov in ("hc2", "hc3"):
        weight = 1.0 / (1.0 - leverage) ** (1 if cov == "hc2" else 2)
    return (psi * weight[:, None]).T @ psi / n


def kleibergen_paap(
    x_endog: np.ndarray,
    x_exog: np.ndarray,
    instruments: np.ndarray,
    cov: CovKind,
    *,
    groups: np.ndarray | None = None,
    hac: tuple[Kernel, float] | None = None,
) -> KleibergenPaap:
    """rk LMとrk Wald Fを求める。

    Args:
        x_endog: 内生変数（`n x k2`）。
        x_exog: 外生変数（`n x k1`。固定効果のダミーを含め、定数が要るときは定数列も含める）。
        instruments: 除外操作変数（`n x m`）。
        cov: 共分散の種類。
        groups: `cov="cluster"`のクラスター。
        hac: `cov="hac"`のカーネルとバンド幅。時間順は行順。
    """
    x2 = np.asarray(x_endog, dtype=float)
    x1 = np.asarray(x_exog, dtype=float)
    z2 = np.asarray(instruments, dtype=float)
    n, k2 = x2.shape
    m = z2.shape[1]
    l_cols = x1.shape[1] + m

    q_x1 = np.linalg.qr(x1, mode="reduced")[0]
    xt = _residualize(x2, q_x1)
    zt = _residualize(z2, q_x1)
    # 列の尺度を平均二乗1にそろえる（統計量は尺度に依らない）。
    xt = xt / np.sqrt(np.mean(xt**2, axis=0))
    zt = zt / np.sqrt(np.mean(zt**2, axis=0))

    q_zz = zt.T @ zt / n
    q_xx = xt.T @ xt / n
    q_zx = zt.T @ xt / n
    c_z = np.linalg.cholesky(q_zz)
    c_x = np.linalg.cholesky(q_xx)
    theta = np.linalg.solve(c_x, np.linalg.solve(c_z, q_zx).T).T
    u_mat, _, vt = np.linalg.svd(theta, full_matrices=True)
    v_perp = vt[k2 - 1]
    u_perp = u_mat[:, k2 - 1 :]
    lam = u_perp.T @ theta @ v_perp

    leverage = np.sum(
        np.linalg.qr(np.hstack([x1, z2]), mode="reduced")[0] ** 2, axis=1
    )
    first_stage_resid = xt - zt @ np.linalg.solve(zt.T @ zt, zt.T @ xt)

    def statistic(u: np.ndarray, sigma: float) -> float:
        psi = _scores(u, zt, c_x, c_z, v_perp, u_perp)
        v = _covariance(psi, sigma, cov, leverage, groups, hac)
        if cov == "hc1":
            v = v * n / (n - l_cols)
        return float(n * lam @ np.linalg.solve(v, lam))

    c_inv_v = np.linalg.solve(c_x, v_perp)
    sigma_lm = float(c_inv_v @ q_xx @ c_inv_v)
    sigma_f = float(
        c_inv_v @ (first_stage_resid.T @ first_stage_resid / n) @ c_inv_v
    )
    w_lm = statistic(xt, sigma_lm)
    w_rk = statistic(first_stage_resid, sigma_f)

    if cov in ("classical", "hac"):
        kappa = (n - l_cols) / n
    elif cov == "cluster":
        g = len(np.unique(groups))
        kappa = (n - l_cols) * (g - 1) / (g * (n - 1))
    else:
        kappa = 1.0
    df = m - k2 + 1
    return KleibergenPaap(
        rk_lm_statistic=w_lm,
        rk_lm_df=df,
        rk_lm_p_value=float(stats.chi2.sf(w_lm, df)),
        rk_wald_f=kappa * w_rk / m,
    )
