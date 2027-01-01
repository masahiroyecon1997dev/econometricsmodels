"""`run_did.R`・`run_twfe.R`の呼び出し。"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import polars as pl

_REFERENCES = Path(__file__).resolve().parent


def _run(
    script: str, data: pl.DataFrame, cases: list[dict], *args: str
) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        csv_path = Path(directory) / "data.csv"
        cases_path = Path(directory) / "cases.json"
        data.write_csv(csv_path, float_precision=None)
        cases_path.write_text(json.dumps(cases))
        command = [
            "Rscript",
            str(_REFERENCES / script),
            str(csv_path),
            str(cases_path),
            *args,
        ]
        process = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
    if process.returncode != 0:
        raise RuntimeError(f"{script} failed:\n{process.stderr}")
    return json.loads(process.stdout)


def run_did(data: pl.DataFrame, cases: list[dict], data_type: str) -> dict:
    """R `did`で`cases`を推定する。

    Args:
        data: 列`id`（反復クロスセクションには無い）・`t`・`y`・`d`・`start`・`cl`。
        cases: `benchmark.causal.did_cases.cases()`の出力。
        data_type: `panel`・`unbalanced`・`rcs`。

    Returns:
        `results`（ケースごとの`key`・`cov_type`・`result`）と版の情報。
    """
    return _run("run_did.R", data, cases, data_type)


def run_twfe(data: pl.DataFrame, cases: list[dict], data_type: str) -> dict:
    """R `fixest`のTWFEイベントスタディで`cases`を推定する（処置時点が1つのデータ）。"""
    return _run("run_twfe.R", data, cases, data_type)
