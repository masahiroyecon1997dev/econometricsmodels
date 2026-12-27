"""LIML・Fuller・k-classの主リファレンス（linearmodels `IVLIML`）のフィクスチャ
（tests/fixtures/benchmarks/iv_k_class.json）を生成するスクリプト。

ケースと推定量の設定は`benchmark/iv/k_class_cases.py`。`synthetic`・`wooldridge`の下は
ケース名 → 推定量の設定名 → `cov_type`の順に値を持つ。

hc2・hc3はlinearmodelsに実装が無いため対象外（engineの手計算の照合と、
`tests/iv/test_iv_k_class.py`のnumpyによる照合が確認する）。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_k_class_fixtures
"""

from __future__ import annotations

import warnings
from datetime import UTC, datetime

import linearmodels

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.iv.k_class_cases import (
    K_CLASS_CASES,
    K_CLASS_ESTIMATORS,
    WEIGHT_COLUMN,
    KClassCase,
    load_case_frame,
)
from benchmark.iv.references.linearmodels_ref import run


def _reference(case: KClassCase, settings: dict, cov_type: str) -> dict:
    with warnings.catch_warnings():
        # `df1`のFuller（`κ < 1`）等でのlinearmodelsの警告は値に影響しない。
        warnings.simplefilter("ignore")
        result = run(
            dataset=case.dataset,
            x_exog_cols=case.x_exog,
            x_endog_cols=case.x_endog,
            instrument_cols=case.instruments,
            cov_type=cov_type,
            cluster=case.cluster,
            confidence_level=case.confidence_level,
            y_col=case.y,
            include_intercept=case.include_intercept,
            k_class=settings,
            frame=load_case_frame(case),
            weight_col=WEIGHT_COLUMN if case.weighted else None,
        )
    result.pop("_meta")
    return result


def build_fixtures() -> dict:
    fixtures: dict = {
        name: {
            estimator: {
                cov_type: _reference(case, settings, cov_type)
                for cov_type in case.cov_types
            }
            for estimator in case.estimators
            for settings in [K_CLASS_ESTIMATORS[estimator]]
        }
        for name, case in K_CLASS_CASES.items()
    }
    fixtures["_meta"] = {
        "method": "iv_k_class",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "linearmodels",
        "linearmodels_version": linearmodels.__version__,
        "note": (
            "linearmodels IVLIML（fuller=・kappa=）。cov_typeとdebiasedの対応・t分布/F分布への"
            "計算し直しは2SLS（iv.json）と同じ。kappaは実際に使ったκ。過剰識別検定はclassicalが"
            "res.sargan、hc0・hc1がres.wooldridge_overid（LIMLの構造残差）で、cluster・hacは"
            "持たない（ivreg2rのクロスチェックが持つ）。kclassはnull。Wu-Hausmanは推定量に依らない。"
            "weightedはanalytic weight w=exp(sin(行番号))。"
        ),
    }
    return group_by_dataset_source(
        fixtures,
        [n for n, c in K_CLASS_CASES.items() if c.source == "wooldridge"],
    )


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_k_class.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_k_class_cov.json",
        cov_purpose=(
            "linearmodels IVLIMLによる、LIML・Fuller・k-classの係数の分散共分散行列"
            "（ケース×推定量×cov_type）。標準誤差のフィクスチャiv_k_class.jsonと同じケース。"
        ),
    )
