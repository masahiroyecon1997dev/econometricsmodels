"""IVのHACのカーネル（Parzen・QS）の独立クロスチェック（R ivreg2r）のフィクスチャ
（tests/fixtures/benchmarks/iv_hac_kernel_crosscheck.json）を生成するスクリプト。

ケースの定義は`benchmark/iv/hac_kernel_cases.py`、比較する量とバンド幅の対応は
`benchmark/iv/references/run_ivreg2r_hac_kernel.R`のコメント参照。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_hac_kernel_crosscheck_fixtures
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
from benchmark.common.hac_kernel_keys import (
    ivreg2r_bandwidth,
    resolved_bandwidth,
)
from benchmark.iv.hac_kernel_cases import (
    INSTRUMENTS,
    X_ENDOG,
    X_EXOG,
    Y,
    csv_path,
    frame,
    ivreg2r_cases,
)

_R_SCRIPT = (
    Path(__file__).parents[1] / "references" / "run_ivreg2r_hac_kernel.R"
)


def _run(dataset: str, kernel: str, bandwidth: float) -> dict:
    command = [
        "Rscript",
        str(_R_SCRIPT),
        str(csv_path(dataset)),
        Y,
        ",".join(X_EXOG),
        ",".join(X_ENDOG),
        ",".join(INSTRUMENTS),
        kernel,
        str(ivreg2r_bandwidth(kernel, bandwidth)),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({command}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def _r_output(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", f"cat(as.character({expression}))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    fixtures: dict = {}
    # 1回の実行で2SLSとGMMの両方を返すので、(データ, カーネル, キー)ごとに1回だけ呼ぶ。
    runs: dict[tuple[str, str, str], dict] = {}
    for case in ivreg2r_cases():
        bandwidth = resolved_bandwidth(
            case.bandwidth_key, frame(case.dataset).height
        )
        key = (case.dataset, case.kernel, case.bandwidth_key)
        if key not in runs:
            runs[key] = _run(case.dataset, case.kernel, bandwidth)
        (
            fixtures.setdefault(case.dataset, {})
            .setdefault(case.model, {})
            .setdefault(case.kernel, {})
        )[case.bandwidth_key] = {
            **runs[key][case.model],
            "bandwidth": bandwidth,
        }

    fixtures["_meta"] = {
        "method": "iv_hac_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "ivreg2r (R)",
        "r_version": _r_output("getRversion()"),
        "ivreg2r_version": _r_output('packageVersion("ivreg2r")'),
        "note": (
            "IVのHAC（Parzen・QS）。2SLSは係数・標準誤差・共分散行列・Hansen J、"
            "2段階GMMは係数とHansen J。小標本補正なし。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_hac_kernel_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_hac_kernel_cov_crosscheck.json",
        cov_purpose=(
            "R ivreg2rによる、IVの2SLSのHAC（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャiv_hac_kernel_crosscheck.jsonと同じケース。"
        ),
    )
