"""Durbin-Watson検定の厳密なp値の、独立なnumpy/scipy計算。

本実装（`MAM`の固有値＋Imhofの反転式の積分）とは別に、numpyの`eigvalsh`とscipyの`quad`で
`P(DW <= d)`を求める。Rの`dwtest`（Panのアルゴリズム）の誤差が本実装ではなくR側にあることの
確認と、本実装の厳密なp値の検証に使う（OLS・WLSの両方のテストが共有する）。
"""

from __future__ import annotations

import numpy as np
from scipy import integrate


def independent_exact_cdf(x: np.ndarray, d: float) -> float:
    """`P(DW <= d)`の独立な計算: `MAM`の固有値（numpy）と、Imhofの反転式の数値積分
    （`scipy.integrate.quad`）。`x`は設計行列（定数列を含む。時間順）。WLSは変換後の
    設計行列（`sqrt(w)`倍。切片列は`sqrt(w)`）を渡す。"""
    n, k = x.shape
    q, _ = np.linalg.qr(x)
    m = np.eye(n) - q @ q.T
    a = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    a[0, 0] = a[-1, -1] = 1.0
    eig = np.sort(np.linalg.eigvalsh(m @ a @ m))[k:]
    w = eig - d

    def integrand(u: float) -> float:
        theta = 0.5 * np.sum(np.arctan(w * u))
        rho = np.exp(0.25 * np.sum(np.log1p((w * u) ** 2)))
        return float(np.sin(theta) / (u * rho))

    with np.errstate(over="ignore"):
        value, _ = integrate.quad(integrand, 0.0, np.inf, limit=2000)
    return 0.5 - value / np.pi
