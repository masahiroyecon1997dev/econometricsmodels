"""IVのHAC（`cov_type="hac"`、GMMは`gmm_weight_type="hac"`も）のカーネル（Parzen・Quadratic
Spectral）のフィクスチャのケース定義。

主リファレンス（linearmodels、`generate_iv_hac_kernel_fixtures.py`）とクロスチェック
（R ivreg2r、`generate_iv_hac_kernel_crosscheck_fixtures.py`。R momentfit、
`generate_iv_hac_kernel_momentfit_crosscheck_fixtures.py`）の生成スクリプトと、テストが
同じ定義を使う。Bartlett（既定のカーネル）はIVのlinearmodels・Rのフィクスチャが検証するので、
ここには含めない。時間順は行順。時系列の実データは無いので合成データだけにする。

2SLSと2段階GMM（`FULL_MODELS`）は全バンド幅のキーを持つ。他の推定量と、重みと共分散の片方だけを
HACにする組み合わせ（`REPRESENTATIVE_MODELS`）は、カーネルの計算を前者と共有するので、
既定と指定の2つのバンド幅だけを持つ。

フィクスチャは`<データ>/<model>/<kernel>/<バンド幅のキー>`の木。C統計量は
`<データ>/c_stat/<kernel>/<バンド幅のキー>/<検定名>`。
"""

from __future__ import annotations

from typing import NamedTuple

import polars as pl

from benchmark.common import DATA_DIR, hac_kernel_keys
from benchmark.common.hac_kernel_keys import KERNELS, bandwidth_keys

DATASETS = ("baseline", "autocorrelated")
FULL_MODELS = ("2sls", "gmm")
K_CLASS_MODELS = ("liml", "fuller", "kclass")
# 重みか共分散の片方だけがHACの2段階GMMは`gmm_weight_only`・`gmm_cov_only`。
REPRESENTATIVE_MODELS = (
    *K_CLASS_MODELS,
    "gmm_one_step",
    "gmm_iterated",
    "cue",
    "gmm_weight_only",
    "gmm_cov_only",
)
MODELS = (*FULL_MODELS, *REPRESENTATIVE_MODELS)
GMM_MODELS = (
    "gmm",
    "gmm_one_step",
    "gmm_iterated",
    "cue",
    "gmm_weight_only",
    "gmm_cov_only",
)
REPRESENTATIVE_BANDWIDTH_KEYS: dict[str, tuple[str, ...]] = {
    "parzen": ("default", "bw3"),
    "qs": ("default", "bw2.5"),
}

# 反復GMMの推定回数（初回推定を含む）。linearmodelsの`iter_limit`・momentfitの`iterated:`。
ITERATED_MAX_ITER = 3
FULLER_ALPHA = 1.0
KAPPA = 0.5

# 本実装の`IVOptions`のキーワード引数（HACの`hac_*`以外）。`cov_type`の既定は`"hac"`。
_MODEL_OPTIONS: dict[str, dict] = {
    "2sls": {},
    "liml": {"estimator": "liml"},
    "fuller": {"estimator": "liml", "fuller_alpha": FULLER_ALPHA},
    "kclass": {"estimator": "kclass", "kappa": KAPPA},
    "gmm": {
        "estimator": "gmm",
        "gmm_type": "two_step",
        "gmm_weight_type": "hac",
    },
    # 1段階は重みの種類を持たない（共分散だけがHAC）。
    "gmm_one_step": {"estimator": "gmm", "gmm_type": "one_step"},
    # 固定回数の反復は、収束しない極小の`gmm_tol`で作る。
    "gmm_iterated": {
        "estimator": "gmm",
        "gmm_type": "iterated",
        "gmm_weight_type": "hac",
        "gmm_max_iter": ITERATED_MAX_ITER,
        "gmm_tol": 1e-300,
        "raise_on_non_convergence": False,
    },
    "cue": {
        "estimator": "gmm",
        "gmm_type": "cue",
        "gmm_weight_type": "hac",
    },
    "gmm_weight_only": {
        "estimator": "gmm",
        "gmm_weight_type": "hac",
        "cov_type": "hc0",
    },
    "gmm_cov_only": {
        "estimator": "gmm",
        "gmm_weight_type": "robust",
        "cov_type": "hac",
    },
}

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


class CStatCase(NamedTuple):
    dataset: str
    kernel: str
    bandwidth_key: str

    @property
    def label(self) -> str:
        return "/".join(self)


def csv_path(dataset: str):
    return DATA_DIR / f"iv_{dataset}.csv"


def frame(dataset: str) -> pl.DataFrame:
    return pl.read_csv(csv_path(dataset))


def model_options(model: str) -> dict:
    """`model`の推定オプション（`hac_*`以外）。`cov_type`を必ず含む。"""
    return {"cov_type": "hac", **_MODEL_OPTIONS[model]}


# 共分散が支える次元の数のうち、照合する統計量で最も多いもの（定数を含む全操作変数の数。
# GMMの重み行列と2SLSの過剰識別検定が使う）。
N_DIMENSIONS = 1 + len(X_EXOG) + len(INSTRUMENTS)


def bandwidth_option(case: Case | CStatCase, length: int) -> float | None:
    """ケースの本実装のバンド幅オプション。"""
    return hac_kernel_keys.bandwidth_option(
        case.kernel, case.bandwidth_key, length, N_DIMENSIONS
    )


def resolved_bandwidth(case: Case | CStatCase, length: int) -> float:
    """ケースで実際に使うバンド幅。"""
    return hac_kernel_keys.resolved_bandwidth(
        case.kernel, case.bandwidth_key, length, N_DIMENSIONS
    )


def _keys(model: str, kernel: str) -> tuple[str, ...]:
    if model in FULL_MODELS:
        return bandwidth_keys(kernel)
    return REPRESENTATIVE_BANDWIDTH_KEYS[kernel]


def cases(models: tuple[str, ...] = MODELS) -> list[Case]:
    return [
        Case(dataset, model, kernel, key)
        for dataset in DATASETS
        for model in models
        for kernel in KERNELS
        for key in _keys(model, kernel)
    ]


def ivreg2r_cases() -> list[Case]:
    """`ivreg2r`が値を持つ推定量（2SLS・2段階GMM・k-class）のケース。`ivreg2r`が`bw <= n - 1`を
    要求するので、Parzenの`bw_max`（本実装のバンド幅が`n - 1`で`bw = n`）は含めない。"""
    return [
        case
        for case in cases((*FULL_MODELS, *K_CLASS_MODELS))
        if not (case.kernel != "qs" and case.bandwidth_key == "bw_max")
    ]


def momentfit_cases() -> list[Case]:
    """`momentfit`が値を持つGMMのケース。"""
    return cases(GMM_MODELS)


def c_stat_cases() -> list[CStatCase]:
    return [
        CStatCase(dataset, kernel, key)
        for dataset in DATASETS
        for kernel in KERNELS
        for key in REPRESENTATIVE_BANDWIDTH_KEYS[kernel]
    ]
