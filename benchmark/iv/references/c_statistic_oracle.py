"""C統計量（difference-in-Hansen）の参照実装。numpy・scipyで書いた独立実装。

`IVResults.c_stat()`は、内生変数の外生性と除外操作変数の直交性を同じ枠組みで検定する。
linearmodelsの`IVGMMResults.c_stat`は前者だけなので、後者はこの実装が参照になる。
`tests/iv/test_c_statistic_oracle.py`が、この実装を次の2つと照合する。

- 内生変数の外生性: linearmodelsの`c_stat`（機械精度で一致）
- 除外操作変数の直交性: linearmodelsの`IVGMM`の`weight_matrix`・`estimate_parameters`・
  `_j_statistic`を部品に、同じ手順を組み直した計算

定義はHayashi (2000) pp. 218-221, 232-234、Baum-Schaffer-Stillman (2003) 4.4節。

1. `Z_full = [x_exog, 検定する内生変数, 除外操作変数すべて]`で2段階GMMを推定する。1段階目の重みは
   `(Z_full'Z_full)⁻¹`、2段階目は1段階目の残差から作ったモーメント共分散`S_e`の逆行列。
   このときのHansen Jが`J_e`。
2. `S_e`のうち、検定するモーメント条件を除いた`Z_c`に当たる部分行列`S_c`を重みに、`Z_c`で推定する
   （`S_e⁻¹`の部分行列ではない）。このときのHansen Jが`J_c`。
3. `C = J_e − J_c`を`χ²(検定するモーメント条件の数)`で検定する。

`S`は`n`で割らない生の和（`classical`は`σ̂²Z'Z`、`σ̂² = ê'ê/n`で中心化しない）。小標本補正は無い。

## 連続更新GMM（`cue=True`）

`J_e`・`J_c`を、`Z_full`・`Z_c`でのCUE（`J(β) = m(β)'S(β)⁻¹m(β)`の最小化）の最小値にする。
それぞれ、その操作変数の2段階GMMの推定値を開始点にした局所最小化で、大域探索はしない
（`J`は非凸で、別の開始点からはより小さい値が見つかることがある）。`J_c`は、`J_e`の最小点`β̂_e`での
`J_c`の目的関数の値を上限にする。`S_c(β)`は`S_e(β)`の部分行列なので`J_e(β̂_e) ≥ J_c(β̂_e)`で、
`C ≥ 0`になる。最小化は、`J = ‖L⁻¹m‖²`（`S = LL'`）の残差`L⁻¹m`にscipyのLevenberg-Marquardtを
当てる（本実装のL-BFGSとは別のアルゴリズム）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import linalg, optimize, stats

Weight = Literal["classical", "robust", "cluster", "hac"]


@dataclass(frozen=True)
class CStatistic:
    statistic: float
    p_value: float
    df: int
    j_with_tested: float
    j_without_tested: float
    # CUEで、`J_c`の最小化が見つけた値（上限を掛ける前）。これが`j_without_tested`より大きければ、
    # 上限が効いている。CUE以外と丁度識別の`Z_c`では`None`。
    j_without_tested_minimum: float | None = None


def _moment_covariance(
    weight: Weight,
    z: np.ndarray,
    residuals: np.ndarray,
    groups: np.ndarray | None,
    lags: int | None,
) -> np.ndarray:
    scores = z * residuals[:, None]
    if weight == "classical":
        return (residuals @ residuals / len(residuals)) * (z.T @ z)
    if weight == "robust":
        return scores.T @ scores
    if weight == "cluster":
        assert groups is not None
        s = np.zeros((z.shape[1], z.shape[1]))
        for g in np.unique(groups):
            total = scores[groups == g].sum(axis=0)
            s += np.outer(total, total)
        return s
    assert lags is not None
    s = scores.T @ scores
    for lag in range(1, lags + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        s += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return s


def _gmm(
    z: np.ndarray, x: np.ndarray, y: np.ndarray, s: np.ndarray
) -> np.ndarray:
    s_inv = np.linalg.inv(s)
    zx = z.T @ x
    return np.linalg.solve(zx.T @ s_inv @ zx, zx.T @ s_inv @ (z.T @ y))


def _hansen_j(
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    s: np.ndarray,
) -> float:
    moments = z.T @ (y - x @ beta)
    return float(moments @ np.linalg.solve(s, moments))


def _cue(
    weight: Weight,
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    lags: int | None,
) -> tuple[float, np.ndarray]:
    """2段階GMMの推定値から始めたCUEの局所最小化。`(J, β)`。"""

    def covariance(beta: np.ndarray) -> np.ndarray:
        return _moment_covariance(weight, z, y - x @ beta, groups, lags)

    one_step = _gmm(z, x, y, z.T @ z)
    s = covariance(one_step)
    two_step = _gmm(z, x, y, s)
    zx = z.T @ x
    # 変数を`β = β̂₂ + T u`（`T T'`は2段階GMMの`(X'Z S⁻¹ Z'X)⁻¹`）に直し、列の尺度と相関を除く。
    transform = np.linalg.cholesky(
        np.linalg.inv(zx.T @ np.linalg.solve(s, zx))
    )

    def residuals(u: np.ndarray) -> np.ndarray:
        beta = two_step + transform @ u
        chol = np.linalg.cholesky(covariance(beta))
        return linalg.solve_triangular(chol, z.T @ (y - x @ beta), lower=True)

    solution = optimize.least_squares(
        residuals,
        np.zeros(x.shape[1]),
        jac="3-point",
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
        max_nfev=10_000,
    )
    if not solution.success:
        raise RuntimeError(
            f"the CUE oracle did not converge: {solution.message}"
        )
    return float(
        solution.fun @ solution.fun
    ), two_step + transform @ solution.x


def c_statistic(
    y: np.ndarray,
    x_exog: np.ndarray,
    x_endog: np.ndarray,
    instruments: np.ndarray,
    *,
    tested_endog: list[int],
    tested_instruments: list[int],
    weight: Weight,
    groups: np.ndarray | None = None,
    lags: int | None = None,
    cue: bool = False,
) -> CStatistic:
    """C統計量。行はこの順に時間順（`weight="hac"`のとき）。

    Args:
        y: 被説明変数（n,）。
        x_exog: 外生変数（n, k_exog）。定数項を使うなら定数列を含める。
        x_endog: 内生変数（n, k_endog）。
        instruments: 除外操作変数（n, q）。
        tested_endog: 外生性を検定する内生変数の列の位置。
        tested_instruments: 直交性を検定する除外操作変数の列の位置。
        weight: `S_e`の種類。
        groups: `weight="cluster"`のクラスターのラベル（n,）。
        lags: `weight="hac"`のラグ数。
        cue: `J_e`・`J_c`をCUEの最小値にする。
    """
    x = np.column_stack([x_exog, x_endog])
    z_full = np.column_stack([x_exog, x_endog[:, tested_endog], instruments])
    k_exog, m_endog = x_exog.shape[1], len(tested_endog)
    kept = list(range(k_exog)) + [
        k_exog + m_endog + j
        for j in range(instruments.shape[1])
        if j not in tested_instruments
    ]

    z_c = z_full[:, kept]
    just_identified = len(kept) == x.shape[1]
    j_minimum = None
    if cue:
        j_with, beta_e = _cue(weight, z_full, x, y, groups, lags)
        if just_identified:
            j_without = 0.0
        else:
            j_minimum, _ = _cue(weight, z_c, x, y, groups, lags)
            s_c = _moment_covariance(weight, z_c, y - x @ beta_e, groups, lags)
            j_without = min(j_minimum, _hansen_j(z_c, x, y, beta_e, s_c))
    else:
        beta0 = _gmm(z_full, x, y, z_full.T @ z_full)
        s_e = _moment_covariance(weight, z_full, y - x @ beta0, groups, lags)
        beta_e = _gmm(z_full, x, y, s_e)
        j_with = _hansen_j(z_full, x, y, beta_e, s_e)

        s_c = s_e[np.ix_(kept, kept)]
        if just_identified:
            j_without = 0.0
        else:
            beta_c = _gmm(z_c, x, y, s_c)
            j_without = _hansen_j(z_c, x, y, beta_c, s_c)

    df = len(tested_endog) + len(tested_instruments)
    statistic = max(j_with - j_without, 0.0)
    return CStatistic(
        statistic=statistic,
        p_value=float(stats.chi2.sf(statistic, df)),
        df=df,
        j_with_tested=j_with,
        j_without_tested=j_without,
        j_without_tested_minimum=j_minimum,
    )
