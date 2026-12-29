"""Heckman の最尤推定のクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/heckman_mle_crosscheck.json）を生成するスクリプト。

定義の式から R で独立に組んだ計算（`run_heckman_mle_crosscheck.R`）で、全`cov_type`の
係数・標準誤差・分散共分散行列・検定統計量・信頼区間・対数尤度・情報量規準・Wald 統計量・
選択バイアスの検定・限界効果・予測値・的中表を固定する。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_heckman_mle_crosscheck_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.heckman_cases import MLE_CROSSCHECK_CASES
from benchmark.nonlinear.references.heckman_r import (
    r_package_version,
    r_version,
    run_heckman_r,
)

# 予測値は先頭の行だけを固定する。
PREDICT_HEAD = 10


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in MLE_CROSSCHECK_CASES:
        result = run_heckman_r(
            "run_heckman_mle_crosscheck.R",
            case,
            case.cov_type,
            case.cluster or "NA",
            str(case.confidence_level),
        )
        result["predictions"] = {
            target: values[:PREDICT_HEAD]
            for target, values in result["predictions"].items()
        }
        fixtures.setdefault(case.group, {})[case.key] = result

    fixtures["_meta"] = {
        "method": "heckman",
        "primary_reference": "r-independent-computation",
        "role": "crosscheck",
        "purpose": (
            "定義の式から R で独立に組んだ Heckman の最尤推定。係数の並びは"
            '[outcome, selection, auxiliary]で、名前は"<方程式>:<名前>"。'
            "公開のパラメータ(β, γ, ρ, σ)で直接最大化し、Hessian は解析的なスコアの"
            "numDeriv の数値微分で作る。限界効果の解析式は予測値の数値微分で確かめている。"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version(),
        "numDeriv_version": r_package_version("numDeriv"),
    }
    return group_by_dataset_source(fixtures, ["mroz"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "heckman_mle_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "heckman_mle_cov_crosscheck.json",
        cov_purpose=(
            "独立な R の計算による、Heckman の最尤推定の係数の分散共分散行列"
            "（cov_typeごと）。heckman_mle_crosscheck.jsonと同じケース。"
        ),
    )
