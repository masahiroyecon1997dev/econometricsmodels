"""linear系統（OLS/WLS）の合成データセットをCSVとして固定（凍結）する。

`benchmark/regenerate_all.py`（合成データ＋全フィクスチャの一括再生成）から呼ばれる。
単体でも実行できる。

使用例（リポジトリルートから）:
    python -m benchmark.linear.freeze
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark.common import (
    DATA_DIR,
    freeze_scenarios,
    run_freeze_cli,
)
from benchmark.linear.constants import (
    EXTREME_WEIGHT_ORDERS,
    REGRESSOR_WEIGHT_COEFS,
    WIDE_BETA,
    WIDE_K,
)
from benchmark.linear.datasets import (
    SCENARIOS as SYNTHETIC_SCENARIOS,
)
from benchmark.linear.datasets import (
    generate_linear_dataset,
    with_extreme_weight,
    with_regressor_weight,
)

# benchmark/linear/datasets.pyのSCENARIOS（全シナリオ、benchmark/linear/constants.pyの
# NUMERIC_SCENARIOSにperfect_multicollinearity・
# scale_variance（いずれもComputationErrorパスのテストで使う、数値比較はしない）を
# 加えたもの）をそのまま使う。

# cluster_g2ケース専用。k=1だとrng呼び出し順序が変わるため
# baseline（既定k=3）とは別データになる。
SYNTHETIC_K1_SCENARIOS = ["baseline"]

# n=k+1（自由度1ちょうど）の成功パス確認専用。SCENARIOSには
# 追加せず、cluster_g2ケースと同様にbaselineをn=k+1でオーバーライドした
# 専用データとして固定する。kはbaseline既定と揃え（generate_linear_dataset()の
# k=3、つまりx1..x3）。engine側の`k`は定数項を含む設計行列の列数
# （= generate_linear_dataset()のk + 1 = 4）のため、df_resid=1ちょうどにするには
# n = 4 + 1 = 5 が必要（n = generate_linear_dataset()のk + 2）。
SYNTHETIC_BOUNDARY_DF1_SCENARIOS = ["baseline"]

# api・列順系のテスト用（`tests/linear/conftest.py`の`wide_dataset`）。baselineを
# 説明変数8列・真の係数を離して置いたもの（`WIDE_BETA`参照）でオーバーライドした専用
# データとして固定する。NUMERIC_SCENARIOSには入れない（数値フィクスチャJSONの
# 対象ではなく、既存シナリオのrng呼び出し順にも影響しない）。
SYNTHETIC_WIDE_SCENARIOS = ["baseline"]

# WLSの「説明変数に依存し範囲の広い重み」シナリオ。wide（`SYNTHETIC_WIDE_SCENARIOS`）の
# `weight`列だけを`exp(0.5*x1 - 0.5*x2)`に置き換えた専用データ
# （`REGRESSOR_WEIGHT_COEFS`参照）。乱数を使わないので、wideのCSVも既存シナリオの
# 乱数順序も変わらない。
SYNTHETIC_REGRESSOR_WEIGHT_SCENARIOS = ["baseline"]


# WLSの「極端な重み」シナリオ。baseline（既定のnとk）の`weight`列だけを1e-3〜1e3に
# 置き換えた専用データ（`with_extreme_weight`参照）。乱数を使わないので、既存シナリオの乱数順序は
# 変わらない。
SYNTHETIC_EXTREME_WEIGHT_SCENARIOS = ["baseline"]


def _generate_extreme_weight_dataset(scenario: str, **kwargs):
    df, beta = generate_linear_dataset(scenario, **kwargs)
    return with_extreme_weight(df, EXTREME_WEIGHT_ORDERS), beta


def _generate_regressor_weight_dataset(scenario: str, **kwargs):
    df, beta = generate_linear_dataset(scenario, **kwargs)
    return with_regressor_weight(df, REGRESSOR_WEIGHT_COEFS), beta


def freeze(output_dir: Path) -> None:
    true_betas: dict[str, list[float]] = {}
    freeze_scenarios(
        output_dir,
        generate_linear_dataset,
        SYNTHETIC_SCENARIOS,
        "synthetic",
        true_betas,
    )
    freeze_scenarios(
        output_dir,
        generate_linear_dataset,
        SYNTHETIC_K1_SCENARIOS,
        "synthetic",
        true_betas,
        filename_suffix="_k1",
        key_suffix="_k1",
        k=1,
    )
    freeze_scenarios(
        output_dir,
        generate_linear_dataset,
        SYNTHETIC_BOUNDARY_DF1_SCENARIOS,
        "synthetic",
        true_betas,
        filename_suffix="_df1",
        key_suffix="_df1",
        n=5,
        k=3,
    )
    freeze_scenarios(
        output_dir,
        generate_linear_dataset,
        SYNTHETIC_WIDE_SCENARIOS,
        "synthetic",
        true_betas,
        filename_suffix="_wide",
        key_suffix="_wide",
        n=100,
        k=WIDE_K,
        beta=np.array(WIDE_BETA),
    )
    freeze_scenarios(
        output_dir,
        _generate_regressor_weight_dataset,
        SYNTHETIC_REGRESSOR_WEIGHT_SCENARIOS,
        "synthetic",
        true_betas,
        filename_suffix="_wide_regressor_weight",
        key_suffix="_wide_regressor_weight",
        n=100,
        k=WIDE_K,
        beta=np.array(WIDE_BETA),
    )
    freeze_scenarios(
        output_dir,
        _generate_extreme_weight_dataset,
        SYNTHETIC_EXTREME_WEIGHT_SCENARIOS,
        "synthetic",
        true_betas,
        filename_suffix="_extreme_weight",
        key_suffix="_extreme_weight",
    )
    (output_dir / "synthetic_true_beta.json").write_text(
        json.dumps(true_betas, indent=2)
    )


if __name__ == "__main__":
    run_freeze_cli(
        freeze,
        str(DATA_DIR),
        "wrote frozen linear datasets",
        description=__doc__,
    )
