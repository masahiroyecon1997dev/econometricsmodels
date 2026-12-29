"""Heckman の主リファレンス用フィクスチャ（tests/fixtures/benchmarks/heckman.json）を
生成するスクリプト。

主リファレンスは R `sampleSelection::selection(method = "2step")`。`classical`だけで、返す量は
方程式ごとの係数・標準誤差・分散共分散行列と`sigma`・`rho`・予測値。方程式をまたぐ分散は
返らない（`NA`）ので、葉は方程式ごと（`outcome`・`selection`）に分ける。`|ρ̂| > 1`のケースは
`sampleSelection`が丸めないので、アウトカム式の標準誤差と`sigma`・`rho`を落とす。

ケースは`benchmark/nonlinear/heckman_cases.py`の`REFERENCE_CASES`。頑健な共分散・方程式間の
分散・限界効果は`generate_heckman_crosscheck_fixtures.py`が担う。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_heckman_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.heckman_cases import (
    REFERENCE_CASES,
    TRUNCATED_SCENARIOS,
)
from benchmark.nonlinear.references.heckman_r import (
    r_package_version,
    r_version,
    run_heckman_r,
)

# 予測値は先頭の行だけを固定する。
PREDICT_HEAD = 10


def build_fixtures() -> dict:
    fixtures: dict = {}
    truncated = set()
    for case in REFERENCE_CASES:
        result = run_heckman_r("run_heckman_sample_selection.R", case)
        if abs(result["rho"]) > 1:
            truncated.add(case.group)
            result["outcome"] = {"params": result["outcome"]["params"]}
            del result["sigma"], result["rho"]
            # `expected_selected`は丸める前の`β_λ`を使い、本実装と同じ値になる。
        result["predictions"] = {
            target: values[:PREDICT_HEAD]
            for target, values in result["predictions"].items()
        }
        fixtures.setdefault(case.group, {})[case.key] = result
    if truncated != set(TRUNCATED_SCENARIOS):
        raise RuntimeError(
            f"|rho| > 1 in {sorted(truncated)}, expected {TRUNCATED_SCENARIOS}"
        )

    fixtures["_meta"] = {
        "method": "heckman",
        "primary_reference": "r-sampleSelection-2step",
        "role": "primary",
        "purpose": (
            "Heckman（two-step、classical）の主リファレンス。方程式ごとの係数・標準誤差・"
            "sigma・rho・予測値（先頭10行）。|ρ̂| > 1 のシナリオはアウトカム式の標準誤差と"
            "sigma・rho を持たない（sampleSelection は丸めない）。"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version(),
        "sampleSelection_version": r_package_version("sampleSelection"),
        "maxLik_version": r_package_version("maxLik"),
    }
    return group_by_dataset_source(fixtures, ["mroz"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "heckman.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "heckman_cov.json",
        cov_purpose=(
            "R sampleSelection（two-step）の、方程式ごとの分散共分散行列。"
            "統計量のフィクスチャheckman.jsonと同じケース。"
        ),
    )
