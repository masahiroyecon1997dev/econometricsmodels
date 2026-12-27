"""OLS・WLSのHAC（`cov_type="hac"`）のカーネル（Parzen・Quadratic Spectral）の
フィクスチャのケース定義。

主リファレンス（linearmodels、`generate_hac_kernel_fixtures.py`）とクロスチェック
（R sandwich、`generate_hac_kernel_crosscheck_fixtures.py`）の生成スクリプトと、テストが
同じ定義を使う。Bartlett（既定のカーネル）はOLS・WLSのstatsmodelsのフィクスチャが検証するので、
ここには含めない。時間順は行順（`prminwge`は年の順に並んでいる）。

フィクスチャは`<データ>/<model>/<kernel>/<バンド幅のキー>`の木。
"""

from __future__ import annotations

from typing import NamedTuple

import polars as pl

from benchmark.common import DATA_DIR
from benchmark.common.hac_kernel_keys import KERNELS, bandwidth_keys
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.linear.constants import WOOLDRIDGE_HAC_CASES

PRMINWGE = "prminwge"
# `baseline`はi.i.d.の誤差、`autocorrelated`はAR(1)の誤差（HACが本来の対象）、
# `prminwge`は実データの時系列。
SYNTHETIC_DATASETS = ("baseline", "autocorrelated")
# 実データに重みは無いので、WLSは合成データだけにする。
MODEL_DATASETS: dict[str, tuple[str, ...]] = {
    "ols": (*SYNTHETIC_DATASETS, PRMINWGE),
    "wls": SYNTHETIC_DATASETS,
}
WEIGHT_COLUMN = "weight"


class Spec(NamedTuple):
    """1つの`(model, データ)`の列の指定。`weight`はOLSでは`None`。"""

    y: str
    x: tuple[str, ...]
    weight: str | None


class Case(NamedTuple):
    dataset: str
    model: str
    kernel: str
    bandwidth_key: str

    @property
    def label(self) -> str:
        return "/".join(self)


def spec(model: str, dataset: str) -> Spec:
    weight = WEIGHT_COLUMN if model == "wls" else None
    if dataset == PRMINWGE:
        y, x = WOOLDRIDGE_HAC_CASES[PRMINWGE]
        return Spec(y, tuple(x), weight)
    return Spec("y", ("x1", "x2", "x3"), weight)


def frame(dataset: str) -> pl.DataFrame:
    if dataset == PRMINWGE:
        return load_wooldridge(PRMINWGE)
    return pl.read_csv(DATA_DIR / f"synthetic_{dataset}.csv")


def cases() -> list[Case]:
    return [
        Case(dataset, model, kernel, key)
        for model, datasets in MODEL_DATASETS.items()
        for dataset in datasets
        for kernel in KERNELS
        for key in bandwidth_keys(kernel)
    ]
