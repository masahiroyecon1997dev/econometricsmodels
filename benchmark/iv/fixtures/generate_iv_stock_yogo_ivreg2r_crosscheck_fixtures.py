"""Stock-Yogo（2005）の臨界値表のクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/iv_stock_yogo_ivreg2r_crosscheck.json）を生成するスクリプト。

`CraggDonaldResult.tsls_bias_critical_values`・`tsls_size_critical_values`
（`engine/src/shared/stock_yogo.rs`の表）を、Rの`ivreg2r`（Stataの`ivreg2`の移植）が
`diagnostics()`で返す臨界値に固定する。臨界値は内生変数の数`n`と除外操作変数の数`K2`だけで決まり、
データに依らない。各（`n`, `K2`）で識別される合成データの2SLSを`ivreg2r`で当て、表に無いセル
（行が出ない）は`null`にする。範囲は`benchmark/iv/constants.py`の`STOCK_YOGO_*`。
`K2 < n`は識別されず推定できないので含めない。

葉は`stock_yogo/<n>/<K2>`で、`bias`（相対バイアス）と`size`（サイズ歪み）を水準（小数の文字列）→臨界値
の辞書で持つ。参照の組み立ては`benchmark/iv/references/run_ivreg2r_stock_yogo.R`。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_stock_yogo_ivreg2r_crosscheck_fixtures
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.iv.constants import (
    STOCK_YOGO_MAX_EXCLUDED,
    STOCK_YOGO_MAX_N_ENDOG,
)

_R_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "references"
    / "run_ivreg2r_stock_yogo.R"
)


def build_fixtures() -> dict:
    proc = subprocess.run(
        [
            "Rscript",
            str(_R_SCRIPT),
            str(STOCK_YOGO_MAX_N_ENDOG),
            str(STOCK_YOGO_MAX_EXCLUDED),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed:\n{proc.stderr}")
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Rscript did not print JSON:\n{proc.stdout}\n{proc.stderr}"
        ) from exc
    fixtures: dict = {"stock_yogo": {}}
    for cell in raw["cells"]:
        node = fixtures["stock_yogo"].setdefault(str(cell["n_endog"]), {})
        node[str(cell["n_excluded"])] = {
            "bias": cell["bias"],
            "size": cell["size"],
        }
    fixtures["_meta"] = {
        "method": "iv_stock_yogo",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "ivreg2r (R, diagnostics()$weak_id_sy)",
        "ivreg2r_version": raw["ivreg2r_version"],
        "note": (
            "臨界値はnとK2だけで決まりデータに依らない。各(n, K2)の合成データの2SLSをivreg2で当て、"
            "diagnostics()のweak_id_syの行を読む。表に無いセルは行が出ないのでnull。K2 < nは識別されず"
            "推定できないので含めない。"
        ),
    }
    # 実データは使わない（臨界値はデータに依らない）。他のフィクスチャと形を揃える。
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_stock_yogo_ivreg2r_crosscheck.json",
        description=__doc__,
    )
