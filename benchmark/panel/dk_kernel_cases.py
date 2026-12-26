"""Driscoll-Kraay型パネルHACのカーネル（Parzen・Quadratic Spectral）のフィクスチャの
ケース定義。

主リファレンス（linearmodels、`generate_panel_dk_kernel_fixtures.py`）とクロスチェック
（plm＋sandwich、`generate_panel_dk_kernel_crosscheck_fixtures.py`）の生成スクリプトと、
テストが同じ定義を使う。Bartlett（既定のカーネル）は各手法のfixest・plmのフィクスチャが
検証するので、ここには含めない（fixestはカーネルを選べない）。

フィクスチャは`<データ>/<model>/<kernel>/<バンド幅のキー>`の木。
"""

from __future__ import annotations

from typing import NamedTuple

import polars as pl

from benchmark.common import (
    DATA_DIR,
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_X,
    WAGEPAN_Y,
    hac_auto_lag,
)

KERNELS = ("parzen", "qs")

# バンド幅のキー。`default`は`dk_bandwidth`を指定しない（既定式）、`bw_max`は`T-1`
# （許容範囲の上限）。0はラグ0だけでカーネルに依らないので、engineの単体テストが確かめる。
BANDWIDTH_KEYS = ("default", "bw1", "bw3", "bw_max")
# 非整数のバンド幅（QSだけが受ける）。1未満と1より大きい値。
FRACTIONAL_BANDWIDTH_KEYS = ("bw0.5", "bw2.5")


def bandwidth_keys(kernel: str) -> tuple[str, ...]:
    """カーネルごとに照合するバンド幅のキー。"""
    if kernel == "qs":
        return BANDWIDTH_KEYS + FRACTIONAL_BANDWIDTH_KEYS
    return BANDWIDTH_KEYS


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


def bandwidth_option(key: str, t_periods: int) -> float | None:
    """`dk_bandwidth`に渡す値。"""
    return {
        "default": None,
        "bw1": 1,
        "bw3": 3,
        "bw_max": t_periods - 1,
        "bw0.5": 0.5,
        "bw2.5": 2.5,
    }[key]


def resolved_bandwidth(key: str, t_periods: int) -> float:
    """実際に使うバンド幅（`default`は本実装の既定式の値）。"""
    value = bandwidth_option(key, t_periods)
    return hac_auto_lag(t_periods) if value is None else value


def cases(models: tuple[str, ...]) -> list[Case]:
    return [
        Case(dataset, model, kernel, key)
        for model in models
        for dataset in MODEL_DATASETS[model]
        for kernel in KERNELS
        for key in bandwidth_keys(kernel)
    ]


# ── FEIV（2SLS）のivreg2rによるクロスチェック ────────────────────────

# `ivreg2r`は3つのカーネルを全て持つ（Bartlettを含む）。
IVREG2R_KERNELS = ("bartlett", *KERNELS)


def ivreg2r_bandwidth(kernel: str, bandwidth: float) -> float:
    """本実装のバンド幅に対応する`ivreg2r`の`dkraay`の値。Bartlett・Parzenは`+ 1`（重みが
    `j/bw`の関数）、QSは同じ値。`ivreg2r`は`bw <= T - 1`を要求する。"""
    return bandwidth if kernel == "qs" else bandwidth + 1


def ivreg2r_cases() -> list[Case]:
    """`fe_iv`の合成データ × 3つのカーネル × バンド幅。`ivreg2r`が`bw <= T - 1`を要求するので、
    Bartlett・Parzenの`bw_max`（本実装のバンド幅が`T - 1`）は含めない。Bartlettは整数のバンド幅だけ。"""
    return [
        Case(dataset, "fe_iv", kernel, key)
        for dataset in MODEL_DATASETS["fe_iv"]
        for kernel in IVREG2R_KERNELS
        for key in bandwidth_keys(kernel)
        if not (kernel != "qs" and key == "bw_max")
    ]
