"""HACのカーネルの重みを定義式（`docs/methods/`）から書き起こしたもの。弱操作変数の診断の
オラクル（`kp_oracle.py`・`mop_oracle.py`）が使う。本実装の重みの計算は使わない。"""

from __future__ import annotations

from typing import Literal

import numpy as np

Kernel = Literal["bartlett", "parzen", "qs"]


def lag_weights(kernel: Kernel, bandwidth: float, n: int) -> np.ndarray:
    """ラグ`1..n-1`の重み（長さ`n-1`）。"""
    lags = np.arange(1, n, dtype=float)
    if kernel == "qs":
        if bandwidth == 0:
            return np.zeros_like(lags)
        z = 6 * np.pi * lags / (5 * bandwidth)
        return 3 / z**2 * (np.sin(z) / z - np.cos(z))
    z = lags / (bandwidth + 1)
    if kernel == "bartlett":
        return np.where(lags <= bandwidth, 1 - z, 0.0)
    if kernel == "parzen":
        inner = 1 - 6 * z**2 + 6 * z**3
        outer = 2 * (1 - z) ** 3
        return np.where(
            lags <= bandwidth, np.where(z <= 0.5, inner, outer), 0.0
        )
    raise ValueError(f"unknown kernel: {kernel}")


def hac_sum(
    scores: np.ndarray, kernel: Kernel, bandwidth: float
) -> np.ndarray:
    """時間順に並んだスコア（`n x d`）の`Γ_0 + Σ_j w_j (Γ_j + Γ_j')`。"""
    meat = scores.T @ scores
    for j, weight in enumerate(
        lag_weights(kernel, bandwidth, len(scores)), start=1
    ):
        if weight == 0.0:
            continue
        gamma = scores[j:].T @ scores[:-j]
        meat = meat + weight * (gamma + gamma.T)
    return meat
