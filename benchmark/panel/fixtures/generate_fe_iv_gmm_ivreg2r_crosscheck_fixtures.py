"""FE-GMM（`FEIV`）のHansen JとC統計量のivreg2rによるクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/fe_iv_gmm_ivreg2r_crosscheck.json）を生成するスクリプト。

`FEIVResults.overid_statistic`（2段階GMMのHansen J）と`c_stat()`を、Rの`ivreg2r`
（Stataの`ivreg2`の移植）で求めた値に固定する。固定効果を除いた（within変換した）列に、定数項なしの
2段階GMMを当て、`dofminus`に吸収した効果の数を渡す（Stataの`xtivreg2, fe`と同じ規則。
`classical`・`robust`重みの`S`が`n/(n − n_absorbed)`倍になり、`cluster`重みは補正しない）。
参照の組み立ては`benchmark/panel/references/ivreg2r_ref.py`と`run_ivreg2r_gmm.R`。

葉は`hansen_j/<構造>/<推定方式>/<cov>`（`fe_iv_gmm_cases.py`の`ivreg2r_hansen_j_cases()`）と
`c_stat/<構造>/<重み>/<検定>`（`ivreg2r_c_stat_cases()`）。`ivreg2r`は反復GMM・1段階GMMに相当する
推定を持たないので含めない。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_gmm_ivreg2r_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.fe_iv_gmm_cases import (
    ivreg2r_c_stat_cases,
    ivreg2r_hansen_j_cases,
    real_ivreg2r_c_stat_cases,
    real_ivreg2r_hansen_j_cases,
)
from benchmark.panel.fe_iv_real import REAL_DATASETS
from benchmark.panel.references.ivreg2r_ref import (
    run_ivreg2r_c_stat,
    run_ivreg2r_hansen_j,
)

_MAX_WORKERS = 4


def _put(fixtures: dict, path: tuple[str, ...], value: dict) -> None:
    node = fixtures
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value


def _path(section: str, case) -> tuple[str, ...]:
    """葉のキー。合成データは`<section>/<構造>/...`、実データは`<データ名>/<section>/...`
    （`group_by_dataset_source`が`wooldridge`の下に振り分ける）。"""
    base = case.base
    if base.is_real:
        return (base.scenario, section, *case.path[1:])
    return (section, *case.path)


def build_fixtures() -> dict:
    j_cases = [*ivreg2r_hansen_j_cases(), *real_ivreg2r_hansen_j_cases()]
    c_cases = [*ivreg2r_c_stat_cases(), *real_ivreg2r_c_stat_cases()]
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        j_results = list(pool.map(run_ivreg2r_hansen_j, j_cases))
        c_results = list(pool.map(run_ivreg2r_c_stat, c_cases))
    fixtures: dict = {}
    for case, result in zip(j_cases, j_results, strict=True):
        _put(fixtures, _path("hansen_j", case), result)
    for case, result in zip(c_cases, c_results, strict=True):
        _put(fixtures, _path("c_stat", case), result)
    fixtures["_meta"] = {
        "method": "fe_iv_gmm",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "ivreg2r (R, within-transformed data)",
        "ivreg2r_version": subprocess.run(
            ["Rscript", "-e", 'cat(as.character(packageVersion("ivreg2r")))'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout,
        "note": (
            "固定効果を除いた列に定数項なしの2段階GMM（gmm2s）を当て、dofminusに吸収した効果の数を"
            "渡す（xtivreg2, feと同じ規則）。classical・robust重みはn/(n-n_absorbed)倍のSの尺度、"
            "cluster重みは補正なし。hansen_jはdiagnostics()のoverid、c_statは内生変数だけの検定が"
            "endogeneity、操作変数だけの検定がorthog、両方の検定は検定する内生変数を外生変数側に移した"
            "式へのorthog。"
        ),
    }
    return group_by_dataset_source(fixtures, list(REAL_DATASETS))


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_gmm_ivreg2r_crosscheck.json",
        description=__doc__,
    )
