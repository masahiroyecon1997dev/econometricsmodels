"""IVのHACのカーネル（Parzen・QS）の主リファレンス（linearmodels）のフィクスチャ
（tests/fixtures/benchmarks/iv_hac_kernel.json）を生成するスクリプト。

ケースの定義は`benchmark/iv/hac_kernel_cases.py`、規約の対応は
`benchmark/iv/references/linearmodels_hac_kernel_ref.py`のモジュールdoc参照。係数の分散
共分散行列は、同じ`build_fixtures()`のツリーから`iv_hac_kernel_cov.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_hac_kernel_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import linearmodels

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.hac_kernel_keys import resolved_bandwidth
from benchmark.iv.hac_kernel_cases import (
    INSTRUMENTS,
    X_ENDOG,
    X_EXOG,
    Case,
    Y,
    cases,
    frame,
)
from benchmark.iv.references.linearmodels_hac_kernel_ref import (
    run_2sls,
    run_gmm,
)

_RUNNERS = {"2sls": run_2sls, "gmm": run_gmm}


def _run(case: Case) -> dict:
    df = frame(case.dataset)
    bandwidth = resolved_bandwidth(case.bandwidth_key, df.height)
    result = _RUNNERS[case.model](
        df,
        y=Y,
        x_exog=X_EXOG,
        x_endog=X_ENDOG,
        instruments=INSTRUMENTS,
        kernel=case.kernel,
        bandwidth=bandwidth,
    )
    return {**result, "bandwidth": bandwidth}


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in cases():
        (
            fixtures.setdefault(case.dataset, {})
            .setdefault(case.model, {})
            .setdefault(case.kernel, {})
        )[case.bandwidth_key] = _run(case)

    fixtures["_meta"] = {
        "method": "iv_hac_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "linearmodels",
        "linearmodels_version": linearmodels.__version__,
        "note": (
            "IVのHAC（Parzen・QS）。2SLSはIV2SLSのkernel共分散（debiased=False）で"
            "推論はt(n-k)・F(q, n-k)、過剰識別検定は同じ重みの2段階GMMのJ。GMMは"
            "IVGMMの2段階（center=False）で、重みと共分散に同じカーネル。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_hac_kernel.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_hac_kernel_cov.json",
        cov_purpose=(
            "linearmodelsによる、IVのHAC（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャiv_hac_kernel.jsonと同じケース。"
        ),
    )
