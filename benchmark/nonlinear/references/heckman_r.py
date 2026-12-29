"""Heckman の R スクリプトの呼び出し。

式が2本（アウトカム式と選択式）あるので、`benchmark.common.reference.r.run_r`の
「式1本＋`cov_type`」の引数の形を使わず、列名をカンマ区切りで渡す。
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from benchmark.nonlinear.heckman_cases import HeckmanCase, case_data

_HERE = Path(__file__).resolve().parent


def r_version() -> str:
    return _rscript(["-e", "cat(as.character(getRversion()))"])


def r_package_version(package: str) -> str:
    return _rscript(
        ["-e", f'cat(as.character(packageVersion("{package}")))'],
    )


def _rscript(args: list[str]) -> str:
    proc = subprocess.run(
        ["Rscript", *args], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({args}):\n{proc.stderr}")
    return proc.stdout


def run_heckman_r(script: str, case: HeckmanCase, *extra_args: str) -> dict:
    """`case`のデータと列の役割を`script`に渡し、出力の JSON を返す。"""
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / f"{case.group}_{case.key}.csv"
        case_data(case).write_csv(csv_path)
        output = _rscript(
            [
                str(_HERE / script),
                str(csv_path),
                case.y,
                ",".join(case.x),
                case.selected,
                ",".join(case.x_select),
                "TRUE" if case.include_intercept else "FALSE",
                *extra_args,
            ]
        )
    return json.loads(output)
