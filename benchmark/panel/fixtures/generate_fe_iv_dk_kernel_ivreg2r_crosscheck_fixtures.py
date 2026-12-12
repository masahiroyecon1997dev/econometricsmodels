"""FE-2SLS（`FEIV`）のDriscoll-Kraay（Bartlett・Parzen・QS）のivreg2rによるクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/fe_iv_dk_kernel_ivreg2r_crosscheck.json）を生成するスクリプト。

`FEIVResults`の係数・標準誤差・共分散行列・全体のWald統計量を、Rの`ivreg2r`（Stataの`ivreg2`の移植）で
求めた値に固定する。固定効果はダミー変数で表し、`small = TRUE`で本実装の小標本補正と一致させる。バンド幅は
Bartlett・Parzenが`+ 1`、QSが同じ値（`benchmark/panel/dk_kernel_cases.py`の`ivreg2r_bandwidth`）。
ケースは`ivreg2r_cases()`、参照の組み立ては`benchmark/panel/references/ivreg2r_ref.py`と
`run_ivreg2r_dk_kernel.R`。KP統計量の内部は`ivreg2r`ではBartlett固定なので比べない。

葉は`<データ>/<カーネル>/<バンド幅のキー>`。係数の分散共分散行列は、同じ`build_fixtures()`のツリーから
`fe_iv_dk_kernel_ivreg2r_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_fe_iv_dk_kernel_ivreg2r_crosscheck_fixtures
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
from benchmark.panel.dk_kernel_cases import ivreg2r_cases
from benchmark.panel.references.ivreg2r_ref import run_ivreg2r_dk_kernel

_MAX_WORKERS = 4


def build_fixtures() -> dict:
    cases = ivreg2r_cases()
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        results = list(pool.map(run_ivreg2r_dk_kernel, cases))
    fixtures: dict = {}
    for case, result in zip(cases, results, strict=True):
        (fixtures.setdefault(case.dataset, {}).setdefault(case.kernel, {}))[
            case.bandwidth_key
        ] = result
    fixtures["_meta"] = {
        "method": "fe_iv_dk_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "ivreg2r (R, dummy-variable 2SLS)",
        "ivreg2r_version": subprocess.run(
            ["Rscript", "-e", 'cat(as.character(packageVersion("ivreg2r")))'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "note": (
            "固定効果は全水準のダミー変数。ivreg2(..., dkraay = bw, kernel, small = TRUE)で本実装の小標本補正と"
            "一致する。bwはBartlett・Parzenが本実装のバンド幅+1、QSが同じ値（bw <= T-1が条件）。"
            "全体のWaldは、ivreg2rの係数と共分散行列のうち傾きの係数からF = b'V^-1 b / qで作る"
            "（ivreg2rのmodel_fはダミーを含む全係数のF検定）。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "fe_iv_dk_kernel_ivreg2r_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR
        / "fe_iv_dk_kernel_ivreg2r_cov_crosscheck.json",
        cov_purpose=(
            "R ivreg2rによる、FE-2SLSのDriscoll-Kraay（Bartlett・Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャfe_iv_dk_kernel_ivreg2r_crosscheck.jsonと同じケース。"
        ),
    )
