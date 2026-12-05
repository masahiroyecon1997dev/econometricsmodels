"""FE-2SLS（`FEIV`）のクラスターの過剰識別検定のクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/fe_iv_overid_crosscheck.json）を生成するスクリプト。

固定効果のダミー変数を外生変数に入れた2SLSのscore検定（numpy。
`benchmark/panel/references/dummy_2sls_ref.py`の`run_cluster_overid`）を参照にする。within変換
（交互射影）もGMMも使わない独立な計算。ケースは`benchmark/panel/fe_iv_cases.py`の
`cluster_overid_cases()`。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_overid_crosscheck_fixtures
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
from benchmark.panel.fe_iv_cases import cluster_overid_cases
from benchmark.panel.references.dummy_2sls_ref import run_cluster_overid


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in cluster_overid_cases():
        df = pd.read_csv(case.csv_path)
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = run_cluster_overid(df, case)
    fixtures["_meta"] = {
        "method": "fe_iv",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "numpy (dummy-variable 2SLS, cluster-robust score test)",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "note": (
            "固定効果のダミー変数を入れた2SLSの残差と、追加の操作変数をX̂に回帰した残差の積のスコアを"
            "クラスターごとに足した、クラスターに頑健なscore検定。小標本補正は掛けない。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_overid_crosscheck.json",
        description=__doc__,
    )
