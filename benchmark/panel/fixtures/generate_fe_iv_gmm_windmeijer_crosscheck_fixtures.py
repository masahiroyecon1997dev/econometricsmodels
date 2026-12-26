"""FE-GMMのWindmeijer（2005）補正の独立クロスチェックのフィクスチャ
（tests/fixtures/benchmarks/fe_iv_gmm_windmeijer_crosscheck.json）を生成するスクリプト。

固定効果を除いた列を階差に持つ擬似パネルにR `plm::pgmm`（`benchmark/panel/references/run_pgmm_fe.R`）を
当てる。擬似パネルの作り方と、小標本補正のスカラー（手書き）は
`benchmark/panel/references/within_pgmm_r.py`のモジュールdocが正本。
ケースは`benchmark/panel/fe_iv_gmm_cases.py`の`windmeijer_cases()`。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから
`fe_iv_gmm_windmeijer_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_gmm_windmeijer_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np
import scipy

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.fe_iv_gmm_cases import GmmCase, windmeijer_cases
from benchmark.panel.fe_iv_real import REAL_DATASETS
from benchmark.panel.references.within_pgmm_r import (
    read_case_data,
    run_within_pgmm,
)

_MAX_WORKERS = 4


def _run(case: GmmCase) -> dict:
    return run_within_pgmm(read_case_data(case), case)


def _r(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", f"cat(as.character({expression}))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    cases = windmeijer_cases()
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        results = list(pool.map(_run, cases))
    fixtures: dict = {}
    for case, result in zip(cases, results, strict=True):
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = result
    fixtures["_meta"] = {
        "method": "fe_iv_gmm_windmeijer",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "plm::pgmm (R, within-transformed data as differences)",
        "r_version": _r("getRversion()"),
        "plm_version": _r('packageVersion("plm")'),
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "note": (
            'pgmm(model="twosteps", fsm="I", collapse=TRUE, lost.ts=2)を、固定効果を除いた列が階差に'
            "なる擬似パネルに当てる（擬似個体はcluster重みでクラスター、robust重みで観測）。分散と"
            "Waldに、hc1はn/(n-k-n_absorbed)、clusterはG/(G-1)*(n-1)/(n-K)（fixestのnonnested）を"
            "掛ける（手書きのスカラー）。overid_statisticはrobust重みで(n-n_absorbed)/nを掛けた"
            "本実装の尺度。z分布・chi2。"
        ),
    }
    return group_by_dataset_source(fixtures, REAL_DATASETS)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_gmm_windmeijer_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "fe_iv_gmm_windmeijer_cov_crosscheck.json",
        cov_purpose=(
            "within変換後のデータを階差に持つ擬似パネルへのR plm::pgmmによる、FE-GMMのWindmeijer補正済みの"
            "係数の分散共分散行列。標準誤差のフィクスチャfe_iv_gmm_windmeijer_crosscheck.jsonと同じケース。"
        ),
    )
