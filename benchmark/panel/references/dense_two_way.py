"""不均衡パネルの2-way REの参照が使う、密行列の変換。

参照値の生成スクリプト（`plm`に渡すDriscoll-Kraay用の変換後データ）と、テストの独立な
手計算（`tests/support/panel/_re_oracle.py`）が同じ定義を使う。本実装（engine）は呼ばない。
engineは数値積分で同じ対称平方根を計算するが、ここは観測数×観測数の行列を作って固有値分解
する。
"""

from __future__ import annotations

import numpy as np


def dummy_matrix(codes: np.ndarray) -> np.ndarray:
    """0始まりのコードから、観測数×水準数のダミー行列を作る。"""
    return np.eye(int(codes.max()) + 1)[codes]


def two_way_basis(ecodes: np.ndarray, tcodes: np.ndarray) -> np.ndarray:
    """個体と時点のダミーが張る空間の正規直交基底（非連結なパネルでも、実際のランクの
    列数になる）。"""
    dummies = np.column_stack([dummy_matrix(ecodes), dummy_matrix(tcodes)])
    u, s, _ = np.linalg.svd(dummies, full_matrices=False)
    return u[:, s > s[0] * max(dummies.shape) * np.finfo(float).eps]


def two_way_within(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """`values`（列方向）から、個体と時点のダミーへの射影を引く。"""
    return values - basis @ (basis.T @ values)


def inverse_symmetric_root(
    ecodes: np.ndarray,
    tcodes: np.ndarray,
    ratio_u: float,
    ratio_lambda: float,
) -> np.ndarray:
    """`(I + ratio_u·D_e D_e' + ratio_lambda·D_t D_t')^{-1/2}`（対称）。`ratio_*`は
    効果の分散と誤差の分散の比。"""
    omega = (
        np.eye(len(ecodes))
        + ratio_u * (ecodes[:, None] == ecodes[None, :])
        + ratio_lambda * (tcodes[:, None] == tcodes[None, :])
    )
    values, vectors = np.linalg.eigh(omega)
    return (vectors / np.sqrt(values)) @ vectors.T
