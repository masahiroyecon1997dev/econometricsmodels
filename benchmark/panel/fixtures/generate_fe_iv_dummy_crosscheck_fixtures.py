"""FE-2SLS（`FEIV`）のダミー変数を明示した2SLSによるクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/fe_iv_dummy_crosscheck.json）を生成するスクリプト。

固定効果のダミー変数を外生変数に入れた2SLS（`linearmodels.iv.IV2SLS`）を参照にする。within変換
（交互射影）を使わない独立な計算で、係数・標準誤差・共分散・過剰識別検定・Wu-Hausman・部分F・
Cragg-Donald・Kleibergen-Paap・有効F（MOPの論文の式だけから書いた独立実装）・R²を比べる。
linearmodelsにHC2・HC3が無いため、そのケースの標準誤差は、ダミー変数を入れたRの`ivreg` +
`sandwich::vcovHC`を参照にする。numpyで書いたダミー変数2SLSとの一致（相対誤差1e-9以内）を生成時に確かめる。

定義と本実装との対応（Sargan・Wu-Hausmanの尺度、KP rk LMがHC0基準であること、クラスターの
`K`の数え方）は`benchmark/panel/references/dummy_2sls_ref.py`のモジュールdocが正本。
ケースは`benchmark/panel/fe_iv_cases.py`の`dummy_cases()`と、`overid_df2_cases()`の`classical`・`hc1`。
クラスターの過剰識別検定の参照は`generate_fe_iv_overid_crosscheck_fixtures.py`。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`fe_iv_dummy_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_dummy_crosscheck_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import linearmodels
import numpy as np
import pandas as pd
import scipy

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.fe_iv_cases import (
    dummy_cases,
    overid_df2_cases,
    real_cases,
)
from benchmark.panel.fe_iv_real import REAL_DATASETS
from benchmark.panel.references.dummy_2sls_ref import run_dummy_2sls


def build_fixtures() -> dict:
    fixtures: dict = {}
    df2_cases = [
        case for case in overid_df2_cases() if case.cov.cov_type != "cluster"
    ]
    for case in [*dummy_cases(), *df2_cases, *real_cases("dummy")]:
        df = pd.read_csv(case.csv_path)
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = run_dummy_2sls(df, case)
    fixtures["_meta"] = {
        "method": "fe_iv",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "linearmodels IV2SLS (dummy variables) / R ivreg + sandwich (HC2, HC3; numpy check)",
        "linearmodels_version": linearmodels.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "note": (
            "固定効果のダミー変数（1つ目は全水準、2つ目以降は最初の水準を落とす）を外生変数に入れた"
            "2SLS。classicalはunadjusted、hc1はrobust（どちらもdebiased=True）、cluster_timeは1-wayの"
            "個体FEでの時点クラスター。hc2・hc3はlinearmodelsに無くRのivreg + sandwich::vcovHC（numpyの手計算との一致を生成時に確認。有効FはMOPの論文の式）。"
            "overid_statisticはclassicalがlinearmodelsのsargan、hc1がwooldridge_overidに(n-n_absorbed)/nを"
            "掛けた本実装の尺度、cluster_timeはnumpyで書いたクラスターのscore検定。"
            "wu_hausman_statisticはwooldridge_regression.statを内生変数の数で割ったF。"
            "rk_lm_statistic・rk_lm_p_valueはhc1ではlinearmodelsがHC0基準のため置かない。"
            "r_squared_*はPanelOLS._rsquared（構造残差ベース）、2-wayのwithinはダミー射影の手計算、"
            "3-wayは置かない。"
        ),
    }
    return group_by_dataset_source(fixtures, list(REAL_DATASETS))


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_dummy_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "fe_iv_dummy_cov_crosscheck.json",
        cov_purpose=(
            "ダミー変数を明示した2SLS（linearmodels IV2SLS、HC2・HC3はR ivreg + sandwich）による、FE-2SLSの係数の分散共分散行列。標準誤差のフィクスチャfe_iv_dummy_crosscheck.jsonと同じケース。"
        ),
    )
