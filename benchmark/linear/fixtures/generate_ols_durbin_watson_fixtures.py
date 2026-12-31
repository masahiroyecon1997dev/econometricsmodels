"""Durbin-Watson検定のフィクスチャ（tests/fixtures/benchmarks/ols_durbin_watson.json）を生成する。

主リファレンスはstatsmodelsの`durbin_watson`（統計量のみ。`benchmark/linear/references/
statsmodels_durbin_watson_ref.py`）。ケース定義は`benchmark/linear/constants.py`の`DW_*`を使い、
Rクロスチェック（`generate_ols_durbin_watson_crosscheck_fixtures.py`）と常に同じケースを検証する。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_ols_durbin_watson_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import statsmodels

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.linear.constants import (
    DW_NO_INTERCEPT_SCENARIOS,
    DW_SYNTHETIC_SCENARIOS,
    DW_WOOLDRIDGE_CASES,
)
from benchmark.linear.references.statsmodels_durbin_watson_ref import (
    run_durbin_watson,
)


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}

    for scenario in DW_SYNTHETIC_SCENARIOS:
        fixtures["synthetic"][scenario] = run_durbin_watson(
            dataset_source="synthetic", dataset=scenario, formula=None
        )
        if scenario in DW_NO_INTERCEPT_SCENARIOS:
            fixtures["synthetic"][f"{scenario}_no_intercept"] = (
                run_durbin_watson(
                    dataset_source="synthetic",
                    dataset=scenario,
                    formula=None,
                    include_intercept=False,
                )
            )

    for case, (dataset, formula, time_column) in DW_WOOLDRIDGE_CASES.items():
        fixtures["wooldridge"][case] = run_durbin_watson(
            dataset_source="wooldridge",
            dataset=dataset,
            formula=formula,
            time_column=time_column,
        )

    fixtures["_meta"] = {
        "method": "ols_durbin_watson",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "statsmodels.stats.stattools.durbin_watson",
        "statsmodels_version": statsmodels.__version__,
        "note": (
            "統計量のみ（statsmodelsにp値は無い）。合成データは行順を時間順として"
            "扱い、wooldridge.phillipsはyear昇順に並べた時系列。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ols_durbin_watson.json",
        description=__doc__,
    )
