"""Heckman のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/heckman_crosscheck.json）
を生成するスクリプト。

定義の式から R で独立に組んだ計算（`run_heckman_crosscheck.R`）で、全`cov_type`の係数・
標準誤差・分散共分散行列・検定統計量・信頼区間・`sigma`・`rho`・Wald 統計量・限界効果・
予測値・的中表を固定する。`sampleSelection`が返さない量（方程式をまたぐ分散、`rho`の丸め、
頑健な共分散、限界効果）は、この値が参照値になる。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_heckman_crosscheck_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.heckman_cases import (
    CROSSCHECK_CASES,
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
    for case in CROSSCHECK_CASES:
        result = run_heckman_r(
            "run_heckman_crosscheck.R",
            case,
            case.cov_type,
            case.cluster or "NA",
            str(case.confidence_level),
        )
        if result["rho_truncated"]:
            truncated.add(case.group)
        result["predictions"] = {
            target: values[:PREDICT_HEAD]
            for target, values in result["predictions"].items()
        }
        fixtures.setdefault(case.group, {})[case.key] = result
    if truncated != set(TRUNCATED_SCENARIOS):
        raise RuntimeError(
            f"rho truncated in {sorted(truncated)}, "
            f"expected {TRUNCATED_SCENARIOS}"
        )

    fixtures["_meta"] = {
        "method": "heckman",
        "primary_reference": "r-independent-computation",
        "role": "crosscheck",
        "purpose": (
            "定義の式から R で独立に組んだ Heckman two-step の計算。係数の並びは"
            '[outcome, selection, auxiliary]で、名前は"<方程式>:<名前>"。'
            "Probit は観測情報行列の Newton 法、頑健な共分散は積み上げたモーメントの"
            "numDeriv の数値微分、限界効果の解析式は予測値の数値微分で確かめている。"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version(),
        "numDeriv_version": r_package_version("numDeriv"),
    }
    return group_by_dataset_source(fixtures, ["mroz"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "heckman_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "heckman_cov_crosscheck.json",
        cov_purpose=(
            "独立な R の計算による、Heckman の係数の分散共分散行列（cov_typeごと、"
            "方程式をまたぐブロックを含む）。heckman_crosscheck.jsonと同じケース。"
        ),
    )
