"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の主リファレンスのフィクスチャ
（tests/fixtures/benchmarks/fe_iv_gmm_cue.json）を生成するスクリプト。

固定効果をwithin変換で除いた列（群の平均、2-way以上はダミー変数行列への射影を`numpy.linalg.lstsq`で。
本実装の交互射影・閉形式とは別の計算）に、`linearmodels.iv.IVGMMCUE`（定数項なし、`center=False`）を
当てる。`center=False`は、本実装が重み`S`をモーメントを中心化せずに作るのに揃える。係数・Hansen Jは
`IVGMMCUE`のまま（`classical`・`robust`重みは`(n − n_absorbed)/n`倍した本実装の尺度）、標準誤差は
漸近共分散に小標本補正のスカラー（手書き）を掛ける。古典的な重みのケースは、`IVLIML`の係数を
`liml_params`として持つ（CUEは古典的な重みでLIMLに一致する、閉形式の厳密なオラクル）。
定義と本実装との対応は`benchmark/panel/references/within_gmm_ref.py`のモジュールdocが正本。
ケースは`benchmark/panel/fe_iv_gmm_cases.py`の`cue_cases()`。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`fe_iv_gmm_cue_cov.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_gmm_cue_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import linearmodels
import numpy as np
import pandas as pd
import scipy

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.fe_iv_gmm_cases import cue_cases
from benchmark.panel.fe_iv_real import REAL_DATASETS
from benchmark.panel.references.within_gmm_ref import run_within_gmm


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in cue_cases():
        df = pd.read_csv(case.base.csv_path)
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = run_within_gmm(df, case)
    fixtures["_meta"] = {
        "method": "fe_iv_gmm_cue",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "linearmodels IVGMMCUE (center=False, within-transformed data)",
        "linearmodels_version": linearmodels.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "note": (
            "固定効果を除いた列（群の平均、2-way以上はダミー変数行列への最小二乗射影）に定数項なしの"
            "IVGMMCUE（center=False）を当てる。係数・Hansen JはIVGMMCUEのまま、overid_statisticは"
            "classical・robust重みで(n-n_absorbed)/nを掛けた本実装の尺度。標準誤差はIVGMMCUEの漸近共分散"
            "（debiased=False）にclassical・hc1でn/df_resid、clusterでG/(G-1)*(n-1)/(n-K)"
            "（Kはfixestのnonnested）を掛けた値。classical重みはIVLIMLの係数をliml_paramsに持つ。"
            "z分布・chi2。r_squared_*は構造残差ベース（3-wayは置かない）。"
        ),
    }
    return group_by_dataset_source(fixtures, list(REAL_DATASETS))


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_gmm_cue.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "fe_iv_gmm_cue_cov.json",
        cov_purpose=(
            "within変換後のデータへのlinearmodels IVGMMCUE（center=False）による、FE-GMMの連続更新GMMの係数の分散共分散行列。標準誤差のフィクスチャfe_iv_gmm_cue.jsonと同じケース。"
        ),
    )
