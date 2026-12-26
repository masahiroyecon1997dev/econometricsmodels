"""Durbin-Watson検定のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/
ols_durbin_watson_crosscheck.json）を生成する。

独立実装はR（`lmtest::dwtest`の`exact = TRUE`・`FALSE`、`benchmark/linear/references/run_dw_crosscheck.R`）。
主リファレンスのstatsmodels（`generate_ols_durbin_watson_fixtures.py`）と同じケース定義
（`benchmark/linear/constants.py`の`DW_*`）に加え、切片なしのモデル（statsmodelsと定義が
異なるためRのみ）を含める。p値は`dwtest`の厳密法（Panのアルゴリズム）と正規近似。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_ols_durbin_watson_crosscheck_fixtures
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    build_formula,
    load_frozen_dataset,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.linear.constants import (
    DW_NO_INTERCEPT_SCENARIOS,
    DW_SYNTHETIC_SCENARIOS,
    DW_WOOLDRIDGE_CASES,
)

DW_R_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "references"
    / "run_dw_crosscheck.R"
)


def _run_r_dw(csv_path: Path, formula: str) -> dict:
    proc = subprocess.run(
        [
            "Rscript",
            str(DW_R_SCRIPT),
            str(csv_path),
            formula,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        for scenario in DW_SYNTHETIC_SCENARIOS:
            df, _ = load_frozen_dataset("synthetic", scenario)
            x_cols = [c for c in df.columns if c not in ("y", "weight")]
            csv_path = tmpdir / f"{scenario}.csv"
            df.write_csv(csv_path)
            formula = build_formula("y", x_cols)
            fixtures["synthetic"][scenario] = _run_r_dw(csv_path, formula)
            if scenario in DW_NO_INTERCEPT_SCENARIOS:
                fixtures["synthetic"][f"{scenario}_no_intercept"] = _run_r_dw(
                    csv_path, f"{formula} - 1"
                )

        for case, (
            dataset,
            formula,
            time_column,
        ) in DW_WOOLDRIDGE_CASES.items():
            df = load_wooldridge(dataset).sort(time_column)
            csv_path = tmpdir / f"{case}.csv"
            df.write_csv(csv_path)
            fixtures["wooldridge"][case] = _run_r_dw(csv_path, formula)

    meta = fixtures["synthetic"]["baseline"]["_meta"]
    fixtures["_meta"] = {
        "method": "ols_durbin_watson_crosscheck",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "R lmtest::dwtest",
        "r_version": meta["r_version"],
        "lmtest_version": meta["lmtest_version"],
        "jsonlite_version": meta["jsonlite_version"],
        "note": (
            "p_values.exactはdwtest(exact = TRUE)、p_values.normalは"
            "exact = FALSE。*_no_interceptは切片なしのモデル。合成データは"
            "行順を時間順として扱い、wooldridge.phillipsはyear昇順に並べた時系列。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ols_durbin_watson_crosscheck.json",
        description=__doc__,
    )
