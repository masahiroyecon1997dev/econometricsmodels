"""Heckman の頑健な共分散の momentfit によるフィクスチャ
（tests/fixtures/benchmarks/heckman_momentfit.json）を生成するスクリプト。

`run_heckman_momentfit.R`が、積み上げたモーメント条件を丁度識別の GMM として推定する。
`hc0`とクラスターが対象（`heckman_cases.MOMENTFIT_CASES`）。微分は数値微分なので、
独立な計算（`generate_heckman_crosscheck_fixtures.py`）より精度が落ちる。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_heckman_momentfit_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.heckman_cases import MOMENTFIT_CASES
from benchmark.nonlinear.references.heckman_r import (
    r_package_version,
    r_version,
    run_heckman_r,
)


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in MOMENTFIT_CASES:
        fixtures.setdefault(case.group, {})[case.key] = run_heckman_r(
            "run_heckman_momentfit.R",
            case,
            case.cov_type,
            case.cluster or "NA",
        )
    fixtures["_meta"] = {
        "method": "heckman",
        "primary_reference": "r-momentfit-stacked-moments",
        "role": "crosscheck",
        "purpose": (
            "momentfit の丁度識別の GMM による Heckman two-step の頑健な共分散"
            "（hc0 とクラスター）。クラスターの小標本補正は行列に掛けている。"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version(),
        "momentfit_version": r_package_version("momentfit"),
    }
    return group_by_dataset_source(fixtures, ["mroz"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "heckman_momentfit.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "heckman_momentfit_cov.json",
        cov_purpose=(
            "momentfit による Heckman の係数の分散共分散行列（hc0 とクラスター）。"
            "heckman_momentfit.jsonと同じケース。"
        ),
    )
