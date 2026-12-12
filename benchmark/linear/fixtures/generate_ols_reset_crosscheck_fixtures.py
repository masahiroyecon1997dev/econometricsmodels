"""RESET検定のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/
ols_reset_crosscheck.json）を生成する。

独立実装はR（`lm`に当てはめ値の冪を足して`anova`、`lmtest::resettest`は冪`2:3`の参考値、
`benchmark/linear/references/run_reset_crosscheck.R`）。主リファレンスのstatsmodels
（`generate_ols_reset_fixtures.py`）と同じケース定義（`benchmark/linear/constants.py`の
`RESET_*`）を使う。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_ols_reset_crosscheck_fixtures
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
    RESET_DEFAULT_POWERS,
    RESET_SYNTHETIC_CASES,
    RESET_WOOLDRIDGE_CASES,
)

RESET_R_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "references"
    / "run_reset_crosscheck.R"
)


def _run_r_reset(
    csv_path: Path, model_formula: str, powers: tuple[int, ...]
) -> dict:
    proc = subprocess.run(
        [
            "Rscript",
            str(RESET_R_SCRIPT),
            str(csv_path),
            model_formula,
            ",".join(str(p) for p in powers),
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

        for name, case in RESET_SYNTHETIC_CASES.items():
            df, _ = load_frozen_dataset("synthetic", case["scenario"])
            x_cols = [c for c in df.columns if c not in ("y", "weight")]
            csv_path = tmpdir / f"{name}.csv"
            df.write_csv(csv_path)
            formula = build_formula("y", x_cols)
            if not case["include_intercept"]:
                formula += " - 1"
            fixtures["synthetic"][name] = _run_r_reset(
                csv_path, formula, tuple(case["powers"])
            )

        for case, (dataset, formula) in RESET_WOOLDRIDGE_CASES.items():
            df = load_wooldridge(dataset)
            csv_path = tmpdir / f"{case}.csv"
            df.write_csv(csv_path)
            fixtures["wooldridge"][case] = _run_r_reset(
                csv_path, formula, RESET_DEFAULT_POWERS
            )

    meta = fixtures["synthetic"]["baseline"]["_meta"]
    fixtures["_meta"] = {
        "method": "ols_reset_crosscheck",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": meta["reference"],
        # 全ケースで同じRの環境で実行するため、代表として1ケース分の版情報を持つ。
        "r_version": meta["r_version"],
        "lmtest_version": meta["lmtest_version"],
        "jsonlite_version": meta["jsonlite_version"],
        "note": (
            "F・p値・自由度は、当てはめ値の冪を足したlmとの anova の値（足した列のランクで"
            "数える）。LM版はRに無いため、2つのlmの残差二乗和から計算した値。"
            "native_*はlmtest::resettestの値で、冪が2:3のケースだけ。resettestは切片ありの"
            "モデルで当てはめ値を中心化するため、連続でない冪では別の定義になる。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ols_reset_crosscheck.json",
        description=__doc__,
    )
