"""OLS・WLSのHACのカーネル（Parzen・QS）の主リファレンス（linearmodels）のフィクスチャ
（tests/fixtures/benchmarks/hac_kernel.json）を生成するスクリプト。

ケースの定義は`benchmark/linear/hac_kernel_cases.py`、規約の対応は
`benchmark/linear/references/linearmodels_hac_kernel_ref.py`のモジュールdoc参照。係数の分散
共分散行列は、同じ`build_fixtures()`のツリーから`hac_kernel_cov.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_hac_kernel_fixtures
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
from benchmark.linear.hac_kernel_cases import (
    PRMINWGE,
    Case,
    cases,
    frame,
    spec,
)
from benchmark.linear.references.linearmodels_hac_kernel_ref import run


def _run(case: Case) -> dict:
    df = frame(case.dataset)
    columns = spec(case.model, case.dataset)
    # `default`も本実装の既定式の値を渡す（linearmodelsの省略時はデータ依存の選択）。
    bandwidth = resolved_bandwidth(case.bandwidth_key, df.height)
    result = run(
        df,
        y=columns.y,
        x=columns.x,
        weight=columns.weight,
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
        "method": "hac_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "linearmodels",
        "linearmodels_version": linearmodels.__version__,
        "note": (
            "OLS・WLSのHAC（Parzen・QS）。linearmodelsのIV2SLS（内生変数なし）の"
            "debiased=Falseの共分散。t・p値・信頼区間・Fはt(n-k)・F(q, n-k)で手計算。"
        ),
    }
    return group_by_dataset_source(fixtures, [PRMINWGE])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "hac_kernel.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "hac_kernel_cov.json",
        cov_purpose=(
            "linearmodelsによる、OLS・WLSのHAC（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャhac_kernel.jsonと同じケース。"
        ),
    )
