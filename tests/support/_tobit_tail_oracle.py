"""Tobitの`marginal_effects(target="expected_uncensored")`を、`z`が数百から
数千になる遠い裾で照合するための独立な参照計算。

実装（engineの連分数）とは別に、次の2つで`w=Var[Z|za<Z<zb]`（`Z`は標準正規）と
その境界での偏微分を作り、デルタ法の標準誤差まで組み立てる。

- `|z|>=SERIES_MIN_Z`の片側の裾: 漸近級数`w=Σ(2k-1)c_k z^{-2k}`（`c_k`は逆ミルズ比の
  漸近展開`λ=z+Σc_k z^{-(2k-1)}`の係数。`λ'=λ(λ-z)`から決まり、`w=1-λ'`）。
  `dw/dz`は項別の微分。
- それ以外: `scipy.stats.truncnorm`の平均・分散と、境界の密度`Pa=φ(za)/W`による
  `w_a=Pa(w-(m-za)²)`・`w_b=Pb((zb-m)²-w)`。

両側の区間で片方の境界が遠い裾にあるとき、もう一方の境界は幅（数十`σ`）の先にあって
効かないとして片側の級数を使う（呼び出し側が幅を十分広く取る）。
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, truncnorm

# 逆ミルズ比の漸近展開の係数`c_1..c_16`（`λ=z+Σ c_k z^{-(2k-1)}`）。
_C = (
    1,
    -2,
    10,
    -74,
    706,
    -8162,
    110410,
    -1708394,
    29752066,
    -576037442,
    12277827850,
    -285764591114,
    7213364729026,
    -196316804255522,
    5731249477826890,
    -178676789473121834,
)

# 16項の級数の打ち切り誤差は`z=10`で相対`1e-13`程度、scipyの分散は`z<10`で十分正確。
SERIES_MIN_Z = 10.0


def _series_w_and_derivative(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`z>=SERIES_MIN_Z`での片側の裾の`w`と`dw/dz`。"""
    w = sum((2 * k - 1) * c * z ** (-2.0 * k) for k, c in enumerate(_C, 1))
    dw = -sum(
        2 * k * (2 * k - 1) * c * z ** (-2.0 * k - 1)
        for k, c in enumerate(_C, 1)
    )
    return w, dw


def truncated_w_terms(
    za: np.ndarray, zb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """標準化した下限`za`・上限`zb`（無い側は`-inf`・`+inf`）の各観測について
    `(w, w_a, w_b)`を返す。
    """
    za = np.asarray(za, dtype=float)
    zb = np.asarray(zb, dtype=float)
    w = np.empty_like(za)
    w_a = np.zeros_like(za)
    w_b = np.zeros_like(za)

    upper_tail = za >= SERIES_MIN_Z
    w[upper_tail], w_a[upper_tail] = _series_w_and_derivative(za[upper_tail])

    lower_tail = (zb <= -SERIES_MIN_Z) & ~upper_tail
    w[lower_tail], d = _series_w_and_derivative(-zb[lower_tail])
    w_b[lower_tail] = -d

    rest = ~(upper_tail | lower_tail)
    a, b = za[rest], zb[rest]
    dist = truncnorm(a, b)
    var, mean = dist.var(), dist.mean()
    mass = np.where(
        a > 0.0, norm.sf(a) - norm.sf(b), norm.cdf(b) - norm.cdf(a)
    )
    w[rest] = var
    finite_a = np.isfinite(a)
    w_a_rest = np.zeros_like(a)
    w_a_rest[finite_a] = (
        norm.pdf(a[finite_a])
        / mass[finite_a]
        * (var[finite_a] - (mean[finite_a] - a[finite_a]) ** 2)
    )
    w_a[rest] = w_a_rest
    finite_b = np.isfinite(b)
    w_b_rest = np.zeros_like(a)
    w_b_rest[finite_b] = (
        norm.pdf(b[finite_b])
        / mass[finite_b]
        * ((b[finite_b] - mean[finite_b]) ** 2 - var[finite_b])
    )
    w_b[rest] = w_b_rest
    return w, w_a, w_b


def expected_uncensored_effects(
    x: np.ndarray,
    params: np.ndarray,
    sigma: float,
    cov: np.ndarray,
    lower: float | None,
    upper: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """平均限界効果（`at="overall"`）`β_j·mean(w)`とそのデルタ法の標準誤差。

    `x`は定数列を含む設計行列、`params`は`x`の係数、`cov`は`(係数, σ)`の共分散。
    定数列を除いた`x`の各列について`(効果, 標準誤差)`と、観測ごとの`za`の
    大きい方（裾の遠さの確認用）を返す。
    """
    mu = x @ params
    za = (
        (lower - mu) / sigma
        if lower is not None
        else np.full_like(mu, -np.inf)
    )
    zb = (
        (upper - mu) / sigma if upper is not None else np.full_like(mu, np.inf)
    )
    w, w_a, w_b = truncated_w_terms(za, zb)
    k = x.shape[1]
    mean_w = w.mean()
    # `∂za/∂μ=∂zb/∂μ=-1/σ`・`∂z/∂σ=-z/σ`。境界が無い側は`w_a`・`w_b`が0
    d_mu = -(w_a + w_b)
    d_sigma = -(
        w_a * np.where(np.isfinite(za), za, 0.0)
        + w_b * np.where(np.isfinite(zb), zb, 0.0)
    )
    effects = np.empty(k - 1)
    std_errors = np.empty(k - 1)
    for j in range(1, k):
        grad = np.zeros(k + 1)
        grad[:k] = params[j] * (d_mu[:, None] * x).mean(axis=0) / sigma
        grad[j] += mean_w
        grad[k] = params[j] * d_sigma.mean() / sigma
        effects[j - 1] = params[j] * mean_w
        std_errors[j - 1] = np.sqrt(grad @ cov @ grad)
    distance = np.maximum(
        np.where(np.isfinite(za), np.abs(za), 0.0),
        np.where(np.isfinite(zb), np.abs(zb), 0.0),
    )
    return effects, std_errors, distance
