"""OLS・WLSのHACのカーネル（Parzen・QS）の独立クロスチェック（R sandwich）のフィクスチャ
（tests/fixtures/benchmarks/hac_kernel_crosscheck.json）を生成するスクリプト。

ケースの定義は`benchmark/linear/hac_kernel_cases.py`、重みの対応は
`benchmark/linear/references/run_sandwich_hac_kernel.R`のコメント参照。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_hac_kernel_crosscheck_fixtures
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.hac_kernel_keys import resolved_bandwidth
from benchmark.linear.hac_kernel_cases import (
    PRMINWGE,
    Case,
    cases,
    frame,
    spec,
)

_R_SCRIPT = (
    Path(__file__).parents[1] / "references" / "run_sandwich_hac_kernel.R"
)


def _run(case: Case, csv: Path) -> dict:
    df = frame(case.dataset)
    columns = spec(case.model, case.dataset)
    bandwidth = resolved_bandwidth(case.bandwidth_key, df.height)
    df.write_csv(csv)
    command = [
        "Rscript",
        str(_R_SCRIPT),
        str(csv),
        f"{columns.y} ~ {' + '.join(columns.x)}",
        case.kernel,
        str(bandwidth),
        columns.weight or "",
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed for {case.label}:\n{proc.stderr}")
    return {**json.loads(proc.stdout), "bandwidth": bandwidth}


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
        csv = Path(tmp) / "data.csv"
        for case in cases():
            (
                fixtures.setdefault(case.dataset, {})
                .setdefault(case.model, {})
                .setdefault(case.kernel, {})
            )[case.bandwidth_key] = _run(case, csv)

    fixtures["_meta"] = {
        "method": "hac_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "sandwich (R)",
        "r_version": _r_output("getRversion()"),
        "sandwich_version": _r_output('packageVersion("sandwich")'),
        "note": (
            "OLS・WLSのHAC（Parzen・QS）。vcovHACのweightsにkweightsを渡し、"
            "prewhite・adjustなし。t・p値・信頼区間・Fはt(n-k)・F(q, n-k)。"
        ),
    }
    return group_by_dataset_source(fixtures, [PRMINWGE])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "hac_kernel_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "hac_kernel_cov_crosscheck.json",
        cov_purpose=(
            "R sandwichによる、OLS・WLSのHAC（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャhac_kernel_crosscheck.jsonと同じケース。"
        ),
    )
