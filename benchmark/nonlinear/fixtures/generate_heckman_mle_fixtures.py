"""Heckman の最尤推定の主リファレンス用フィクスチャ
（tests/fixtures/benchmarks/heckman_mle.json）を生成するスクリプト。

主リファレンスは R `sampleSelection::selection(method = "ml")`。`cov_type`ごとの
係数・標準誤差・分散共分散行列と対数尤度を固定する。共分散は`sampleSelection`の
`vcov`・`estfun`と`sandwich`パッケージで作る。

ケースは`benchmark/nonlinear/heckman_cases.py`の`MLE_REFERENCE_CASES`。限界効果・予測値・
検定は`generate_heckman_mle_crosscheck_fixtures.py`が担う。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_heckman_mle_fixtures
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.heckman_cases import (
    MLE_REFERENCE_CASES,
    HeckmanCase,
)
from benchmark.nonlinear.references.heckman_r import (
    r_package_version,
    r_version,
    run_heckman_r,
)


def _names(case: HeckmanCase) -> list[str]:
    """R の出力の並び`[outcome, selection, rho, sigma]`の"<方程式>:<名前>"。"""
    constant = ["const"] if case.include_intercept else []
    return [
        *(f"outcome:{name}" for name in [*constant, *case.x]),
        *(f"selection:{name}" for name in [*constant, *case.x_select]),
        "auxiliary:rho",
        "auxiliary:sigma",
    ]


def _leaf(case: HeckmanCase, result: dict) -> dict:
    names = _names(case)
    p = len(names)
    flat = result["cov_params"][case.cov_type]
    cov = {
        a: {b: flat[i * p + j] for j, b in enumerate(names)}
        for i, a in enumerate(names)
    }
    return {
        "params": dict(zip(names, result["params"], strict=True)),
        "std_errors": {a: math.sqrt(cov[a][a]) for a in names},
        "cov_params": cov,
        "log_likelihood": result["log_likelihood"],
    }


def build_fixtures() -> dict:
    fixtures: dict = {}
    results: dict = {}
    for case in MLE_REFERENCE_CASES:
        # 1回の実行が全`cov_type`（クラスターは指定した組み方）を返すので、入力が同じケースは
        # 使い回す。
        run = (case.group, case.dataset, case.include_intercept, case.cluster)
        if case.cov_type == "cluster":
            run = (*run, case.key)
        if run not in results:
            results[run] = run_heckman_r(
                "run_heckman_mle_sample_selection.R",
                case,
                case.cluster or "NA",
            )
        fixtures.setdefault(case.group, {})[case.key] = _leaf(
            case, results[run]
        )

    fixtures["_meta"] = {
        "method": "heckman",
        "primary_reference": "r-sampleSelection-ml",
        "role": "primary",
        "purpose": (
            "Heckman の最尤推定の主リファレンス。cov_typeごとの係数・標準誤差・"
            '対数尤度。係数名は"<方程式>:<名前>"。'
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version(),
        "sampleSelection_version": r_package_version("sampleSelection"),
        "maxLik_version": r_package_version("maxLik"),
        "sandwich_version": r_package_version("sandwich"),
    }
    return group_by_dataset_source(fixtures, ["mroz"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "heckman_mle.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "heckman_mle_cov.json",
        cov_purpose=(
            "R sampleSelection（最尤推定）の分散共分散行列（cov_typeごと）。"
            "統計量のフィクスチャheckman_mle.jsonと同じケース。"
        ),
    )
