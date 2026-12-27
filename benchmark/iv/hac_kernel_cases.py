"""IVのHAC（`cov_type="hac"`、GMMは`gmm_weight_type="hac"`も）のカーネル（Parzen・Quadratic
Spectral）のフィクスチャのケース定義。

主リファレンス（linearmodels、`generate_iv_hac_kernel_fixtures.py`）とクロスチェック
（R ivreg2r、`generate_iv_hac_kernel_crosscheck_fixtures.py`）の生成スクリプトと、テストが
同じ定義を使う。Bartlett（既定のカーネル）はIVのlinearmodels・Rのフィクスチャが検証するので、
ここには含めない。GMMは2段階で、重みと共分散に同じカーネルとバンド幅を使う。時間順は行順。
時系列の実データは無いので合成データだけにする。

フィクスチャは`<データ>/<model>/<kernel>/<バンド幅のキー>`の木。
"""

from __future__ import annotations

from typing import NamedTuple

import polars as pl

from benchmark.common import DATA_DIR
from benchmark.common.hac_kernel_keys import KERNELS, bandwidth_keys

DATASETS = ("baseline", "autocorrelated")
MODELS = ("2sls", "gmm")

Y = "y"
X_EXOG = ("x1",)
X_ENDOG = ("endog1",)
INSTRUMENTS = ("z1", "z2")


class Case(NamedTuple):
    dataset: str
    model: str
    kernel: str
    bandwidth_key: str

    @property
    def label(self) -> str:
        return "/".join(self)


def csv_path(dataset: str):
    return DATA_DIR / f"iv_{dataset}.csv"


def frame(dataset: str) -> pl.DataFrame:
    return pl.read_csv(csv_path(dataset))


def cases() -> list[Case]:
    return [
        Case(dataset, model, kernel, key)
        for dataset in DATASETS
        for model in MODELS
        for kernel in KERNELS
        for key in bandwidth_keys(kernel)
    ]


def ivreg2r_cases() -> list[Case]:
    """`ivreg2r`が`bw <= n - 1`を要求するので、Parzenの`bw_max`（本実装のバンド幅が`n - 1`で
    `bw = n`）は含めない。"""
    return [
        case
        for case in cases()
        if not (case.kernel != "qs" and case.bandwidth_key == "bw_max")
    ]
