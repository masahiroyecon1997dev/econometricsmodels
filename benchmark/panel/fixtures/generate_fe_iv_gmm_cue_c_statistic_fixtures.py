"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の`c_stat()`のフィクスチャ
（tests/fixtures/benchmarks/fe_iv_gmm_cue_c_statistic.json）を生成するスクリプト。

固定効果をwithin変換で除いた列に、numpy・scipyで書いた独立のC統計量
（`benchmark/iv/references/c_statistic_oracle.py`の`cue=True`。`J_e`・`J_c`のCUEを、2段階GMMの
推定値を開始点にした局所最小化で求め、`J_c`は`J_e`の最小点での値を上限にする）を当てる。CUE版の
C統計量を返す外部のパッケージは無い。
ケースは`benchmark/panel/fe_iv_gmm_cases.py`の`cue_c_stat_cases()`（構造 × 重み × 検定）と
`real_c_stat_cases()`（実データ）。定義とスケール（`classical`・`robust`重みの
`(n − n_absorbed)/n`）は`benchmark/panel/references/within_c_stat_ref.py`のモジュールdocが正本。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_gmm_cue_c_statistic_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import scipy

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.fe_iv_gmm_cases import (
    cue_c_stat_cases,
    real_c_stat_cases,
)
from benchmark.panel.fe_iv_real import REAL_DATASETS
from benchmark.panel.references.within_c_stat_ref import run_within_c_stat


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in [*cue_c_stat_cases(), *real_c_stat_cases()]:
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = run_within_c_stat(
            pd.read_csv(case.base.csv_path), case, cue=True
        )
    fixtures["_meta"] = {
        "method": "fe_iv_gmm_cue_c_statistic",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "numpy/scipy c_statistic oracle, cue (within-transformed data)",
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "note": (
            "固定効果を除いた列に定数項なしのC統計量（J_e・J_cはCUEの最小値。2段階GMMの推定値から"
            "の局所最小化をscipyのLevenberg-Marquardtで行い、J_cはJ_eの最小点での値を上限にする）を"
            "当てる。Sは生の和。classical・robust重みはstatistic・j_*に(n-n_absorbed)/nを掛けた"
            "本実装の尺度。pはchi2。"
        ),
    }
    return group_by_dataset_source(fixtures, list(REAL_DATASETS))


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_gmm_cue_c_statistic.json",
        description=__doc__,
    )
