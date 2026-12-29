"""HAC型の共分散のカーネル（Parzen・Quadratic Spectral）の照合で、手法をまたいで共有する
カーネルとバンド幅のキー。

DK（パネル、`benchmark/panel/dk_kernel_cases.py`）とHAC（OLS・WLS・IV、
`benchmark/linear/hac_kernel_cases.py`・`benchmark/iv/hac_kernel_cases.py`）が使う。
`length`は系列の長さで、DKは時点数、HACは観測数。

本実装はQSのバンド幅が`1.2 * length / n_dimensions`以上だと受け付けない（`n_dimensions`は
共分散が支える次元の数で、各ケースのモジュールが決める）。受け付けないバンド幅のケースは作らず、
QSの`bw_max`は受け付ける最大の整数にする。
"""

from __future__ import annotations

import math

from benchmark.common.dgp import hac_auto_lag

KERNELS = ("parzen", "qs")

# バンド幅のキー。`default`はバンド幅を指定しない（既定式）、`bw_max`は受け付ける上限
# （Parzenは`length - 1`、QSはそれと上のランクの制限の小さい方の整数）。0はラグ0だけでカーネルに
# 依らないので、engineの単体テストが確かめる。
BANDWIDTH_KEYS = ("default", "bw1", "bw3", "bw_max")
# 非整数のバンド幅（QSだけが受ける）。1未満と1より大きい値。
FRACTIONAL_BANDWIDTH_KEYS = ("bw0.5", "bw2.5")


def bandwidth_keys(kernel: str) -> tuple[str, ...]:
    """カーネルごとに照合するバンド幅のキー。"""
    if kernel == "qs":
        return BANDWIDTH_KEYS + FRACTIONAL_BANDWIDTH_KEYS
    return BANDWIDTH_KEYS


def _largest_qs_bandwidth(length: int, n_dimensions: int) -> int:
    """QSで受け付ける最大の整数のバンド幅。"""
    below_rank_limit = math.ceil(6 * length / (5 * n_dimensions)) - 1
    return min(length - 1, below_rank_limit)


def bandwidth_option(
    kernel: str, key: str, length: int, n_dimensions: int
) -> float | None:
    """本実装のバンド幅オプションに渡す値。"""
    if kernel == "qs" and key == "bw_max":
        return _largest_qs_bandwidth(length, n_dimensions)
    return {
        "default": None,
        "bw1": 1,
        "bw3": 3,
        "bw_max": length - 1,
        "bw0.5": 0.5,
        "bw2.5": 2.5,
    }[key]


def resolved_bandwidth(
    kernel: str, key: str, length: int, n_dimensions: int
) -> float:
    """実際に使うバンド幅（`default`は本実装の既定式の値）。"""
    value = bandwidth_option(kernel, key, length, n_dimensions)
    return hac_auto_lag(length) if value is None else value


def is_accepted(kernel: str, key: str, length: int, n_dimensions: int) -> bool:
    """本実装がこのバンド幅を受け付けるか（QSのランクの制限）。"""
    if kernel != "qs":
        return True
    bandwidth = resolved_bandwidth(kernel, key, length, n_dimensions)
    return 5 * n_dimensions * bandwidth < 6 * length


def ivreg2r_bandwidth(kernel: str, bandwidth: float) -> float:
    """本実装のバンド幅に対応する`ivreg2r`の`bw`（`dkraay`）の値。Bartlett・Parzenは
    `+ 1`（重みが`j/bw`の関数）、QSは同じ値。`ivreg2r`は`bw <= length - 1`を要求する。"""
    return bandwidth if kernel == "qs" else bandwidth + 1
