"""Windmeijer（2005）補正済みの分散の、numpyによる独立の組み立て。

エンジンの閉形式（白色化座標・`D`の行列ベクトル積）は使わず、定義どおりに明示的な逆行列で組む:
`V_c = c (V₂ + D V₂ + V₂D' + D V₁ D')`。`D = ∂β̂₂/∂β̂₁'`は、2段階目の写像
`β̂₁ ↦ β̂₂(S(β̂₁))`の中心差分で求める（`∂S/∂β_j`の解析式を使わない）。`S(β)`は残差のスコア
`u_i = (y_i − x_i'β) z_i`の外積の和（ロバスト）・グループ内で合計したスコアの外積の和（クラスター）・
Bartlettカーネルの自己共分散の和（HAC）で、`n`で割らず小標本補正も含まない。

`c`は`cov_type`の小標本補正（`hc1`は`n/(n-k)`、`cluster`は`(G/(G-1))((n-1)/(n-k))`、`hc0`・`hac`は1）。
"""

from __future__ import annotations

import numpy as np


def _moment_covariance(
    weight: str,
    scores: np.ndarray,
    groups: np.ndarray | None,
    order: np.ndarray | None,
    lags: int,
) -> np.ndarray:
    if weight == "robust":
        return scores.T @ scores
    if weight == "cluster":
        sums = np.stack(
            [scores[groups == g].sum(axis=0) for g in np.unique(groups)]
        )
        return sums.T @ sums
    ordered = scores[order]
    s = ordered.T @ ordered
    for h in range(1, lags + 1):
        gamma = ordered[h:].T @ ordered[:-h]
        s += (1.0 - h / (lags + 1.0)) * (gamma + gamma.T)
    return s


def windmeijer_covariance(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    weight: str,
    cov_type: str,
    *,
    groups: np.ndarray | None = None,
    order: np.ndarray | None = None,
    lags: int = 0,
) -> np.ndarray:
    """補正済みの係数の分散共分散行列（小標本補正込み）を返す。"""
    n, k = x.shape

    def s_of(beta: np.ndarray) -> np.ndarray:
        scores = (y - x @ beta)[:, None] * z
        return _moment_covariance(weight, scores, groups, order, lags)

    def beta_with(w: np.ndarray) -> np.ndarray:
        xz = x.T @ z
        return np.linalg.solve(xz @ w @ xz.T, xz @ w @ (z.T @ y))

    w0 = np.linalg.inv(z.T @ z)
    beta1 = beta_with(w0)
    s1 = s_of(beta1)
    w = np.linalg.inv(s1)
    xz = x.T @ z
    v2 = np.linalg.inv(xz @ w @ xz.T)
    bread0 = np.linalg.inv(xz @ w0 @ xz.T)
    v1 = bread0 @ xz @ w0 @ s1 @ w0 @ xz.T @ bread0

    d = np.zeros((k, k))
    for j in range(k):
        h = 1e-5 * (1.0 + abs(beta1[j]))
        up, down = beta1.copy(), beta1.copy()
        up[j] += h
        down[j] -= h
        d[:, j] = (
            beta_with(np.linalg.inv(s_of(up)))
            - beta_with(np.linalg.inv(s_of(down)))
        ) / (2.0 * h)

    v_c = v2 + d @ v2 + v2 @ d.T + d @ v1 @ d.T
    if cov_type == "hc1":
        factor = n / (n - k)
    elif cov_type == "cluster":
        g = len(np.unique(groups))
        factor = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    else:
        factor = 1.0
    return factor * v_c
