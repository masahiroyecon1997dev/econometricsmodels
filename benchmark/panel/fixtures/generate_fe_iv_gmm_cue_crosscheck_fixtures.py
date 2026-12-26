"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の独立クロスチェックのフィクスチャ
（tests/fixtures/benchmarks/fe_iv_gmm_cue_crosscheck.json）を生成するスクリプト。

主リファレンス（`generate_fe_iv_gmm_fixtures.py`）と同じwithin変換後のデータを、定数項なしの式で
R `momentfit`（`benchmark/iv/references/run_momentfit.R`。`gmmFit(type = "cue")`を、定数項なしでは
明示した2SLSの係数から始める）に渡す。`linearmodels`とは別の実装の部品で、係数・共分散行列の本体・
Hansen Jを作る。重みは`robust`・`cluster`（古典的な重みは目的関数が別になるので`IVLIML`との照合で
検証する）、標準誤差は`classical`・`hc1`・`cluster`。標準誤差の小標本補正のスカラー（手書き）は
`benchmark/panel/references/within_gmm_r.py`のモジュールdocが正本。
ケースは`benchmark/panel/fe_iv_gmm_cases.py`の`cue_crosscheck_cases()`。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`fe_iv_gmm_cue_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_gmm_cue_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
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
    CUE_CROSSCHECK_EXCLUDED,
    GmmCase,
    cue_crosscheck_cases,
)
from benchmark.panel.fe_iv_real import REAL_DATASETS
from benchmark.panel.references.within_gmm_r import run_within_momentfit

_MAX_WORKERS = 4


def _run(case: GmmCase) -> dict:
    return run_within_momentfit(pd.read_csv(case.base.csv_path), case)


def _r(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", f"cat(as.character({expression}))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    cases = cue_crosscheck_cases()
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        results = list(pool.map(_run, cases))
    fixtures: dict = {}
    for case, result in zip(cases, results, strict=True):
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = result
    fixtures["_meta"] = {
        "method": "fe_iv_gmm_cue",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "momentfit (R, within-transformed data)",
        "r_version": _r("getRversion()"),
        "momentfit_version": _r('packageVersion("momentfit")'),
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "note": (
            "固定効果を除いた列に定数項なしの式でmomentfitのgmmFit(type='cue')を当てる（centeredVcov=FALSE。"
            "定数項なしでは明示した2SLSの係数をtheta0にする）。標準誤差はrun_momentfit.Rの補正(n-k)を、"
            "hc1・classicalでdf_resid、clusterでn-K（fixestのnonnested）に直したスカラー（手書き）を掛けた値。"
            "overid_statisticはrobust重みで(n-n_absorbed)/nを掛けた本実装の尺度。z分布・chi2。"
            "古典的な重みとjtrainは比べない（古典的な重みは目的関数が別、jtrainは2つの実装の解が離れる）。"
        ),
    }
    return group_by_dataset_source(
        fixtures,
        [d for d in REAL_DATASETS if d not in CUE_CROSSCHECK_EXCLUDED],
    )


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_gmm_cue_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "fe_iv_gmm_cue_cov_crosscheck.json",
        cov_purpose=(
            "within変換後のデータへのR momentfitによる、FE-GMMの連続更新GMMの係数の分散共分散行列。標準誤差のフィクスチャfe_iv_gmm_cue_crosscheck.jsonと同じケース。"
        ),
    )
