"""Driscoll-Kraay型パネルHACのカーネル（Parzen・QS）の独立クロスチェック
（R: plm＋sandwich）のフィクスチャ
（tests/fixtures/benchmarks/panel_dk_kernel_crosscheck.json）を生成するスクリプト。

ケースの定義は`benchmark/panel/dk_kernel_cases.py`、重みと小標本補正は
`benchmark/panel/references/run_plm_dk_kernel.R`のコメント参照。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから
`panel_dk_kernel_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_panel_dk_kernel_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.dk_kernel_cases import (
    CROSSCHECK_MODELS,
    WAGEPAN,
    Case,
    cases,
    csv_path,
    n_periods,
    resolved_bandwidth,
    spec,
)
from benchmark.panel.references.r import run_dk_kernel_plm_r

# ケースのmodel -> Rスクリプトのmodel。
_R_MODELS = {
    "fe_one_way": "fe",
    "re": "re",
    "fe_iv": "fe_iv",
    "hausman": "hausman",
}


def _formula(case: Case) -> str:
    columns = spec(case.model, case.dataset)
    rhs = " + ".join([*columns.x, *columns.x_endog])
    if case.model == "fe_iv":
        instruments = " + ".join([*columns.x, *columns.instruments])
        return f"{columns.y} ~ {rhs} | {instruments}"
    return f"{columns.y} ~ {rhs}"


def _run(case: Case, wagepan_csv: Path) -> dict:
    path = (
        wagepan_csv
        if case.dataset == WAGEPAN
        else csv_path(case.model, case.dataset)
    )
    columns = spec(case.model, case.dataset)
    t_periods = n_periods(pl.read_csv(path), case.model, case.dataset)
    bandwidth = resolved_bandwidth(case.bandwidth_key, t_periods)
    result = run_dk_kernel_plm_r(
        path,
        _formula(case),
        _R_MODELS[case.model],
        case.kernel,
        entity_col=columns.entity,
        time_col=columns.time,
        bandwidth=bandwidth,
    )
    return {**result, "bandwidth": bandwidth}


def _r_output(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", f"cat(as.character({expression}))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    fixtures: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        wagepan_csv = Path(tmp) / "wagepan.csv"
        load_wooldridge(WAGEPAN).write_csv(wagepan_csv)
        for case in cases(CROSSCHECK_MODELS):
            (
                fixtures.setdefault(case.dataset, {})
                .setdefault(case.model, {})
                .setdefault(case.kernel, {})
            )[case.bandwidth_key] = _run(case, wagepan_csv)

    fixtures["_meta"] = {
        "method": "panel_dk_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "plm (R) + sandwich",
        "r_version": _r_output("getRversion()"),
        "plm_version": _r_output('packageVersion("plm")'),
        "sandwich_version": _r_output('packageVersion("sandwich")'),
        "note": (
            "FE（1-way）・RE・FE-IVのDriscoll-Kraay（Parzen・QS）とREのハウスマン"
            "検定。plm::vcovSCCのwjにsandwich::kweightsを渡す。小標本補正・自由度は"
            "Bartlettのplmクロスチェックと同じ規約（FE・FE-IVはHC0に"
            "T/(T-1)·(n-1)/(n-k-G)を手計算で掛け、REとハウスマンはtype='sss'）。"
            "FE-IVのF統計量は持たない。"
        ),
    }
    return group_by_dataset_source(fixtures, [WAGEPAN])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "panel_dk_kernel_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "panel_dk_kernel_cov_crosscheck.json",
        cov_purpose=(
            "R plm＋sandwichによる、Driscoll-Kraay（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャpanel_dk_kernel_crosscheck.jsonと同じケース。"
        ),
    )
