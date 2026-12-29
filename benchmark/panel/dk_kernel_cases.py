"""Driscoll-Kraay型パネルHACのカーネル（Parzen・Quadratic Spectral）のフィクスチャの
ケース定義。

主リファレンス（linearmodels、`generate_panel_dk_kernel_fixtures.py`）とクロスチェック
（plm＋sandwich、`generate_panel_dk_kernel_crosscheck_fixtures.py`）の生成スクリプトと、
テストが同じ定義を使う。Bartlett（既定のカーネル）は各手法のfixest・plmのフィクスチャが
検証するので、ここには含めない（fixestはカーネルを選べない）。

フィクスチャは`<データ>/<model>/<kernel>/<バンド幅のキー>`の木。
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import polars as pl

from benchmark.common import (
    DATA_DIR,
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_X,
    WAGEPAN_Y,
    hac_kernel_keys,
)
from benchmark.common.hac_kernel_keys import (
    KERNELS,
    bandwidth_keys,
    is_accepted,
    ivreg2r_bandwidth,
)
from benchmark.common.load_wooldridge import load as load_wooldridge

__all__ = [
    "CROSSCHECK_MODELS",
    "IVREG2R_KERNELS",
    "KERNELS",
    "MODEL_DATASETS",
    "PRIMARY_MODELS",
    "WAGEPAN",
    "Case",
    "bandwidth_keys",
    "bandwidth_option",
    "cases",
    "csv_path",
    "ivreg2r_bandwidth",
    "ivreg2r_cases",
    "n_periods",
    "resolved_bandwidth",
    "spec",
]

WAGEPAN = "wagepan"

_PANEL_DATASETS = (
    "baseline",
    "unbalanced",
    "cross_sectionally_correlated",
    WAGEPAN,
)

# model -> データ。`fe_iv`のデータは`fe_iv_<名前>.csv`、それ以外は`fe_<名前>.csv`。
# FE-IVの実データの定式化はプロジェクトに無いので、合成データだけにする。
MODEL_DATASETS: dict[str, tuple[str, ...]] = {
    "fe_one_way": _PANEL_DATASETS,
    "fe_two_way": _PANEL_DATASETS,
    "re": _PANEL_DATASETS,
    "fe_iv": ("baseline", "unbalanced", "long_panel"),
    # REのハウスマン検定（`re`と同じデータ）。
    "hausman": _PANEL_DATASETS,
}

# linearmodelsはハウスマン検定を持たず、plmは2-wayのwithinに対するSCC共分散行列を持たない。
PRIMARY_MODELS = ("fe_one_way", "fe_two_way", "re", "fe_iv")
CROSSCHECK_MODELS = ("fe_one_way", "re", "fe_iv", "hausman")


class Spec(NamedTuple):
    """1つの`(model, データ)`の列の指定。`fe_iv`以外は`x_endog`・`instruments`が空。"""

    y: str
    x: tuple[str, ...]
    x_endog: tuple[str, ...]
    instruments: tuple[str, ...]
    entity: str
    time: str


class Case(NamedTuple):
    dataset: str
    model: str
    kernel: str
    bandwidth_key: str

    @property
    def label(self) -> str:
        return "/".join(self)


def spec(model: str, dataset: str) -> Spec:
    if model == "fe_iv":
        return Spec("y", ("x1",), ("endog1",), ("z1", "z2"), "entity", "time")
    if dataset == WAGEPAN:
        return Spec(
            WAGEPAN_Y,
            tuple(WAGEPAN_X),
            (),
            (),
            WAGEPAN_ENTITY,
            WAGEPAN_TIME,
        )
    return Spec("y", ("x1", "x2"), (), (), "entity", "time")


def csv_path(model: str, dataset: str):
    """合成データの凍結CSV（`wagepan`には無い）。"""
    prefix = "fe_iv" if model == "fe_iv" else "fe"
    return DATA_DIR / f"{prefix}_{dataset}.csv"


def n_periods(df: pl.DataFrame, model: str, dataset: str) -> int:
    return df[spec(model, dataset).time].n_unique()


def n_dimensions(model: str, dataset: str) -> int:
    """共分散が支える次元の数。REはハウスマン検定の補助回帰の傾きの数（どのデータも説明変数は
    全て時間変化するので、本体の2倍）、ほかは傾き係数の数。"""
    columns = spec(model, dataset)
    slopes = len(columns.x) + len(columns.x_endog)
    return 2 * slopes if model in ("re", "hausman") else slopes


def bandwidth_option(case: Case, length: int) -> float | None:
    """ケースの本実装のバンド幅オプション。"""
    return hac_kernel_keys.bandwidth_option(
        case.kernel,
        case.bandwidth_key,
        length,
        n_dimensions(case.model, case.dataset),
    )


def resolved_bandwidth(case: Case, length: int) -> float:
    """ケースで実際に使うバンド幅。"""
    return hac_kernel_keys.resolved_bandwidth(
        case.kernel,
        case.bandwidth_key,
        length,
        n_dimensions(case.model, case.dataset),
    )


@cache
def _length(model: str, dataset: str) -> int:
    """ケースのデータの時点数。"""
    df = (
        load_wooldridge(WAGEPAN)
        if dataset == WAGEPAN
        else pl.read_csv(csv_path(model, dataset))
    )
    return n_periods(df, model, dataset)


def _is_accepted(case: Case) -> bool:
    return is_accepted(
        case.kernel,
        case.bandwidth_key,
        _length(case.model, case.dataset),
        n_dimensions(case.model, case.dataset),
    )


def cases(models: tuple[str, ...]) -> list[Case]:
    every = (
        Case(dataset, model, kernel, key)
        for model in models
        for dataset in MODEL_DATASETS[model]
        for kernel in KERNELS
        for key in bandwidth_keys(kernel)
    )
    return [case for case in every if _is_accepted(case)]


# ── FEIV（2SLS）のivreg2rによるクロスチェック ────────────────────────

# `ivreg2r`は3つのカーネルを全て持つ（Bartlettを含む）。
IVREG2R_KERNELS = ("bartlett", *KERNELS)


def ivreg2r_cases() -> list[Case]:
    """`fe_iv`の合成データ × 3つのカーネル × バンド幅。`ivreg2r`が`bw <= T - 1`を要求するので、
    Bartlett・Parzenの`bw_max`（本実装のバンド幅が`T - 1`）は含めない。Bartlettは整数のバンド幅だけ。"""
    return [
        Case(dataset, "fe_iv", kernel, key)
        for dataset in MODEL_DATASETS["fe_iv"]
        for kernel in IVREG2R_KERNELS
        for key in bandwidth_keys(kernel)
        if not (kernel != "qs" and key == "bw_max")
        and _is_accepted(Case(dataset, "fe_iv", kernel, key))
    ]
