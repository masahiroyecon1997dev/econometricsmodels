"""Jarque-Bera検定のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/
ols_jarque_bera_crosscheck.json）を生成する。

独立実装はR（`tseries::jarque.bera.test`＋`lm`の残差、`benchmark/linear/references/
run_jb_crosscheck.R`）。主リファレンスのstatsmodels（`generate_ols_jarque_bera_fixtures.py`）と
同じケース定義（`benchmark/linear/constants.py`の`JB_*`）を使う。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_ols_jarque_bera_crosscheck_fixtures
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
    JB_NO_INTERCEPT_SCENARIOS,
    JB_SYNTHETIC_SCENARIOS,
    JB_WOOLDRIDGE_CASES,
)

JB_R_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "references"
    / "run_jb_crosscheck.R"
)


def _run_r_jb(csv_path: Path, model_formula: str) -> dict:
    proc = subprocess.run(
        ["Rscript", str(JB_R_SCRIPT), str(csv_path), model_formula],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        for scenario in JB_SYNTHETIC_SCENARIOS:
            df, _ = load_frozen_dataset("synthetic", scenario)
            x_cols = [c for c in df.columns if c not in ("y", "weight")]
            csv_path = tmpdir / f"{scenario}.csv"
            df.write_csv(csv_path)
            formula = build_formula("y", x_cols)
            fixtures["synthetic"][scenario] = _run_r_jb(csv_path, formula)
            if scenario in JB_NO_INTERCEPT_SCENARIOS:
                fixtures["synthetic"][f"{scenario}_no_intercept"] = _run_r_jb(
                    csv_path, f"{formula} - 1"
                )

        for case, (dataset, formula) in JB_WOOLDRIDGE_CASES.items():
            df = load_wooldridge(dataset)
            csv_path = tmpdir / f"{case}.csv"
            df.write_csv(csv_path)
            fixtures["wooldridge"][case] = _run_r_jb(csv_path, formula)

    meta = fixtures["synthetic"]["baseline"]["_meta"]
    fixtures["_meta"] = {
        "method": "ols_jarque_bera_crosscheck",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "R tseries::jarque.bera.test + lm",
        # 全ケースで同じRの環境で実行するため、代表として1ケース分の版情報を持つ。
        "r_version": meta["r_version"],
        "tseries_version": meta["tseries_version"],
        "jsonlite_version": meta["jsonlite_version"],
        "note": (
            "統計量はtseries::jarque.bera.testの値。p値はその統計量からpchisq"
            "(lower.tail = FALSE)で求めた値（tseries自身のp値は1 - pchisqで裾が桁落ちする"
            "ため、p_value_tseriesに別に残す）。歪度・尖度はtseriesが"
            "返さないため、中心化した標本モーメントから計算した値（定義式による確認）。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ols_jarque_bera_crosscheck.json",
        description=__doc__,
    )
