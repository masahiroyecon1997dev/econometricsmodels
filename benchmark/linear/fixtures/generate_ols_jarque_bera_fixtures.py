"""Jarque-Bera検定のフィクスチャ（tests/fixtures/benchmarks/ols_jarque_bera.json）を生成する。

主リファレンスはstatsmodelsの`jarque_bera`（`benchmark/linear/references/
statsmodels_jarque_bera_ref.py`）。ケース定義は`benchmark/linear/constants.py`の`JB_*`を使い、
Rクロスチェック（`generate_ols_jarque_bera_crosscheck_fixtures.py`）と常に同じケースを検証する。

Jarque-Bera検定は残差だけから計算し、`cov_type`に依存しない。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_ols_jarque_bera_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import statsmodels

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.linear.constants import (
    JB_NO_INTERCEPT_SCENARIOS,
    JB_SYNTHETIC_SCENARIOS,
    JB_WOOLDRIDGE_CASES,
)
from benchmark.linear.references.statsmodels_jarque_bera_ref import (
    run_jarque_bera,
)


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}

    for scenario in JB_SYNTHETIC_SCENARIOS:
        fixtures["synthetic"][scenario] = run_jarque_bera(
            dataset_source="synthetic", dataset=scenario, formula=None
        )
    for scenario in JB_NO_INTERCEPT_SCENARIOS:
        fixtures["synthetic"][f"{scenario}_no_intercept"] = run_jarque_bera(
            dataset_source="synthetic",
            dataset=scenario,
            formula=None,
            include_intercept=False,
        )

    for case, (dataset, formula) in JB_WOOLDRIDGE_CASES.items():
        fixtures["wooldridge"][case] = run_jarque_bera(
            dataset_source="wooldridge", dataset=dataset, formula=formula
        )

    fixtures["_meta"] = {
        "method": "ols_jarque_bera",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "statsmodels.stats.stattools.jarque_bera",
        "statsmodels_version": statsmodels.__version__,
        "note": (
            "残差を平均で中心化して歪度・尖度（尖度は超過でなくKが3の定義）を求める。"
            "*_no_interceptは切片なしのモデルの残差で、平均が0とは限らない。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ols_jarque_bera.json",
        description=__doc__,
    )
