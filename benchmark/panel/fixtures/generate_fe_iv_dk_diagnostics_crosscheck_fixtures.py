"""FE-2SLS（`FEIV`）のDriscoll-Kraayの弱操作変数診断のivreg2rによるクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/fe_iv_dk_diagnostics_crosscheck.json）を生成するスクリプト。

`FEIVResults.kleibergen_paap()`のrk LM（統計量・自由度・p値）とrk Wald Fを、Rの`ivreg2r`
（Stataの`ivreg2`の移植）で求めた値に固定する。ivDiag・linearmodels・fixestがDKに対応しないため、
この2つのDKの統計量の参照は`ivreg2r`だけになる。固定効果は、全水準のダミー変数を外生変数に入れて
表す（`benchmark/panel/references/ivreg2r_ref.py`）。ケースは`benchmark/panel/fe_iv_cases.py`の
`ivreg2r_dk_cases()`。

DKの有効Fは`ivreg2r`が返さないので、このフィクスチャに含めない。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_dk_diagnostics_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.fe_iv_cases import ivreg2r_dk_cases
from benchmark.panel.references.ivreg2r_ref import run_ivreg2r_dk


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in ivreg2r_dk_cases():
        node = fixtures
        for key in case.path[:-1]:
            node = node.setdefault(key, {})
        node[case.path[-1]] = run_ivreg2r_dk(case)
    fixtures["_meta"] = {
        "method": "fe_iv",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "ivreg2r (R)",
        "ivreg2r_version": subprocess.run(
            ["Rscript", "-e", 'cat(as.character(packageVersion("ivreg2r")))'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout,
        "note": (
            "固定効果は全水準のダミー変数（1つ目の効果は全水準、2つ目以降は最初の水準を落とす）を"
            "外生変数に入れて表す（定数項なし）。dkraayは本実装のバンド幅+1（ivreg2のBartlettの"
            "重みは1-j/bw）。rk_lm_*はdiagnostics()のunderid、rk_wald_fはweak_id_robust。"
            "有効Fはivreg2rが返さないので含めない。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_dk_diagnostics_crosscheck.json",
        description=__doc__,
    )
