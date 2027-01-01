"""説明変数の無いRE（`null_model=True`）のplmクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/re_null_model.json）を生成するスクリプト。

## 参照実装

値は`plm::plm(y ~ 1, model = "random", random.method = "walhus")`と`ercomp`の分散成分。
plmの`swar`・`amemiya`は、説明変数の無いwithin回帰を作れず`empty model`で失敗する。
Swamy-Arora（本実装の既定）は、1-wayを`linearmodels.RandomEffects`とのライブ照合が、全ケースを
手計算（`tests/support/panel/_re_oracle.py`）が担う（`tests/panel/test_re_null_model_reference.py`）。

## ケース

`benchmark/panel/re_null_model_cases.py`の`CASES`を、1-way・2-wayと全`cov_type`で推定する。
不均衡の2-wayはplmの共分散行列が使えないので、係数と分散成分だけを持つ（classicalの1回）。
dkのバンド幅は本実装の既定式で求めた値を`maxlag`に渡す。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`re_null_model_cov.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_re_null_model_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.re_null_model_cases import (
    CASES,
    COV_TYPES,
    WAGEPAN_CSV,
    Case,
)
from benchmark.panel.references.r import (
    default_dk_bandwidth,
    run_re_null_model_plm_r,
)

# 不均衡の2-wayで持つ統計量（plmの共分散行列から作る値は持たない）。
_POINT_KEYS = ("params", "sigma2_eps", "sigma2_u", "sigma2_lambda")


def _csv_path(case: Case, tmp: Path) -> Path:
    if case.csv != WAGEPAN_CSV:
        return DATA_DIR / f"{case.csv}.csv"
    path = tmp / f"{case.name}.csv"
    load_wooldridge("wagepan").write_csv(path)
    return path


def _run(case: Case, csv_path: Path, two_way: bool) -> dict:
    bandwidth = default_dk_bandwidth(csv_path, case.time_col)
    point_only = two_way and not case.balanced
    entry = {
        cov_type: run_re_null_model_plm_r(
            csv_path,
            case.y_col,
            cov_type,
            entity_col=case.entity_col,
            time_col=case.time_col,
            two_way=two_way,
            maxlag=bandwidth if cov_type == "dk" else None,
        )
        for cov_type in (["classical"] if point_only else COV_TYPES)
    }
    if point_only:
        return {
            cov_type: {key: stats[key] for key in _POINT_KEYS}
            for cov_type, stats in entry.items()
        }
    return entry


def build_fixtures() -> dict:
    fixtures: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            csv_path = _csv_path(case, Path(tmp))
            fixtures[case.name] = {
                "one_way": _run(case, csv_path, two_way=False),
                "two_way": _run(case, csv_path, two_way=True),
            }

    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    plm_version = subprocess.run(
        ["Rscript", "-e", 'cat(as.character(packageVersion("plm")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    fixtures["_meta"] = {
        "method": "re_null_model",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "plm (R)",
        "r_version": r_version,
        "plm_version": plm_version,
        "plm_call": (
            "plm(y ~ 1, data, model='random', effect='individual' | "
            "'twoways', random.method='walhus')"
        ),
        "r_scripts": [
            "benchmark/panel/references/run_plm_re_null_model.R",
        ],
        "note": (
            "説明変数の無いRE。plmのswar・amemiyaは`empty model`で失敗するためwalhusだけ。"
            "係数・標準誤差はplmの値、t値・p値・信頼区間はt分布で計算し直した値、分散成分は"
            "ercompの値。不均衡の2-wayはplmの共分散行列が使えないので係数と分散成分だけ。"
            "dkのバンド幅は本実装の既定式をmaxlagに渡している。"
        ),
    }
    return group_by_dataset_source(
        fixtures,
        [c.name for c in CASES if c.csv == WAGEPAN_CSV],
    )


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "re_null_model.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "re_null_model_cov.json",
        cov_purpose=(
            "R plmによる、説明変数の無いREの係数の分散共分散行列（cov_typeごと）。"
            "標準誤差のフィクスチャre_null_model.jsonと同じケース。"
        ),
    )
