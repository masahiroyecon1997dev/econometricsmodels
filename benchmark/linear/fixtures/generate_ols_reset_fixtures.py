"""RESET検定のフィクスチャ（tests/fixtures/benchmarks/ols_reset.json）を生成する。

主リファレンスはstatsmodelsの`linear_reset`（F版。LM版はstatsmodelsに無いので独立に計算。
`benchmark/linear/references/statsmodels_reset_ref.py`）。ケース定義は
`benchmark/linear/constants.py`の`RESET_*`を使い、Rクロスチェック
（`generate_ols_reset_crosscheck_fixtures.py`）と常に同じケースを検証する。

RESET検定は残差と当てはめ値だけで決まり、`cov_type`に依存しない。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_ols_reset_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import statsmodels

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.linear.constants import (
    RESET_DEFAULT_POWERS,
    RESET_SYNTHETIC_CASES,
    RESET_WOOLDRIDGE_CASES,
)
from benchmark.linear.references.statsmodels_reset_ref import run_reset


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}

    for name, case in RESET_SYNTHETIC_CASES.items():
        fixtures["synthetic"][name] = run_reset(
            dataset_source="synthetic",
            dataset=case["scenario"],
            formula=None,
            powers=tuple(case["powers"]),
            include_intercept=case["include_intercept"],
        )

    for case, (dataset, formula) in RESET_WOOLDRIDGE_CASES.items():
        fixtures["wooldridge"][case] = run_reset(
            dataset_source="wooldridge",
            dataset=dataset,
            formula=formula,
            powers=RESET_DEFAULT_POWERS,
        )

    fixtures["_meta"] = {
        "method": "ols_reset",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "statsmodels.stats.diagnostic.linear_reset",
        "statsmodels_version": statsmodels.__version__,
        "note": (
            "F版はlinear_reset（use_f=True）。LM版はstatsmodelsに無いため、"
            "n * (SSR_r - SSR_u) / SSR_rを元のモデルと当てはめ値の冪を足したモデルの"
            "残差二乗和から独立に計算した値。足した列が元の列に従属するケース（自由度が"
            "ランクと列の本数で異なる）はフィクスチャに含めず、テストで独立に計算する。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ols_reset.json",
        description=__doc__,
    )
