"""LIML・Fuller・k-classの独立クロスチェック（R `ivreg2r`）のフィクスチャ
（tests/fixtures/benchmarks/iv_k_class_crosscheck.json）を生成するスクリプト。

ケースと推定量の設定は主リファレンス（`generate_iv_k_class_fixtures.py`）と同じ
（`benchmark/iv/k_class_cases.py`）。比較するのは係数・標準誤差・分散共分散行列・κ・R²・
調整済みR²・観測数・過剰識別検定（classicalはSargan、それ以外は推定量の残差から重みを作る
Hansen J）と、classical・hc1・clusterではt値・p値・信頼区間・全体F・t分布の自由度。
ivreg2rは`kclass`でも過剰識別検定を返すが、本パッケージは`None`にするので持たない。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_k_class_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    hac_auto_lag,
    run_fixture_cli,
)
from benchmark.iv.k_class_cases import (
    K_CLASS_CASES,
    K_CLASS_ESTIMATORS,
    TIME_COLUMN,
    WEIGHT_COLUMN,
    KClassCase,
    load_case_frame,
)
from benchmark.iv.references.ivreg2r_k_class_ref import run_ivreg2r_k_class


def _config(case: KClassCase, settings: dict, cov_type: str, n: int) -> dict:
    config = {
        **settings,
        "cov_type": cov_type,
        "confidence_level": case.confidence_level,
    }
    if case.cluster is not None:
        config["cluster"] = case.cluster
    if cov_type == "hac":
        config["bw"] = hac_auto_lag(n) + 1
        config["tvar"] = TIME_COLUMN
    if case.weighted:
        config["weight"] = WEIGHT_COLUMN
    if not case.include_intercept:
        config["noconstant"] = True
    return config


def _case_fixtures(case: KClassCase, tmp: Path) -> dict:
    df = load_case_frame(case)
    csv_path = tmp / "case.csv"
    df.write_csv(csv_path)
    configs = {
        f"{estimator}|{cov_type}": _config(
            case, K_CLASS_ESTIMATORS[estimator], cov_type, df.height
        )
        for estimator in case.estimators
        for cov_type in case.cov_types
    }
    results = run_ivreg2r_k_class(
        csv_path,
        case.y,
        case.x_exog,
        case.x_endog,
        case.instruments,
        configs,
    )
    nested: dict = {}
    for key, result in results.items():
        estimator, cov_type = key.split("|")
        if K_CLASS_ESTIMATORS[estimator]["estimator"] == "kclass":
            result["overid_statistic"] = None
            result["overid_p_value"] = None
        nested.setdefault(estimator, {})[cov_type] = result
    return nested


def _r_output(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", expression],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        fixtures: dict = {
            name: _case_fixtures(case, Path(tmp))
            for name, case in K_CLASS_CASES.items()
        }
    fixtures["_meta"] = {
        "method": "iv_k_class",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "ivreg2r",
        "r_version": _r_output("cat(as.character(getRversion()))"),
        "ivreg2r_version": _r_output(
            'cat(as.character(packageVersion("ivreg2r")))'
        ),
        "note": (
            "ivreg2r::ivreg2（method='liml'・fuller=・kclass=）。classical・hc1・clusterは"
            "small=TRUE、hc0・hacはsmall=FALSE（本実装の有限標本補正に合わせる）。HACはBartlett、"
            "bwはラグ数+1。過剰識別検定はclassicalがSargan、それ以外はHansen J。kclassはnull"
            "（本実装がnullにする）。"
        ),
    }
    return group_by_dataset_source(
        fixtures,
        [n for n, c in K_CLASS_CASES.items() if c.source == "wooldridge"],
    )


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_k_class_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_k_class_cov_crosscheck.json",
        cov_purpose=(
            "R ivreg2rによる、LIML・Fuller・k-classの係数の分散共分散行列"
            "（ケース×推定量×cov_type）。iv_k_class_crosscheck.jsonと同じケース。"
        ),
    )
