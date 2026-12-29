"""engine の Heckman の単体テストが持つ参照値を作り直すスクリプト。

`engine/src/nonlinear/heckman/fit/tests.rs`の定数は、`heckman/test_support.rs`の`generate`と
同じデータを R に渡した値。このスクリプトは同じデータを作り、独立な R の計算
（`run_heckman_crosscheck.R`。`classical`・`hc0`・15群のクラスター）、`sampleSelection`の two-step と
最尤推定の値を JSON に書き出す。定数への反映は手で行う（engine のテストはフィクスチャを読まない）。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.references.heckman_engine_values --output values.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import polars as pl

_HERE = Path(__file__).resolve().parent

# ケース名 → (seed, n, rho, 切片の有無, x, x_select)。
CASES: dict[str, tuple] = {
    "ordinary": (1, 200, 0.6, True, ["x1", "x2"], ["x1", "z1"]),
    "truncated_positive": (18, 120, 0.97, True, ["x1", "x2"], ["x1", "z1"]),
    "truncated_negative": (14, 120, -0.97, True, ["x1", "x2"], ["x1", "z1"]),
    "no_intercept": (2, 200, 0.6, False, ["x1", "x2"], ["x1", "z1"]),
    "narrow_selection": (1, 200, 0.6, True, ["x1", "x2"], ["z1"]),
    "wide_selection": (1, 200, 0.6, True, ["x1"], ["x1", "x2", "z1"]),
}
# 最尤推定の値を出すケース（`|ρ̂|`が境界に届かないもの）。
MLE_CASES = ("ordinary", "no_intercept", "narrow_selection", "wide_selection")
# クラスターは行番号（0始まり）を15で割った余り。
N_CLUSTERS = 15


class _Minstd:
    """engine の`test_support.rs`と同じ乗算合同法と Box-Muller 法。"""

    def __init__(self, seed: int) -> None:
        self.state = seed

    def uniform(self) -> float:
        self.state = self.state * 48271 % 2_147_483_647
        return self.state / 2_147_483_647

    def normal(self) -> float:
        u1, u2 = self.uniform(), self.uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * u2)


def generate(
    seed: int, n: int, rho: float, include_intercept: bool
) -> pl.DataFrame:
    """engine の`generate`と同じデータ（`y`は選択されない行がnull）。"""
    rng = _Minstd(seed)
    for _ in range(10):
        rng.uniform()
    selection_const, outcome_const = (
        (0.3, 1.0) if include_intercept else (0.0, 0.0)
    )
    rows = []
    for i in range(n):
        x1, x2, z1, u, v = (rng.normal() for _ in range(5))
        selected = selection_const + 0.5 * x1 + 0.8 * z1 + u > 0.0
        y = (
            outcome_const
            + 0.7 * x1
            - 0.4 * x2
            + rho * u
            + math.sqrt(1.0 - rho * rho) * v
        )
        rows.append(
            {
                "y": y if selected else None,
                "s": int(selected),
                "x1": x1,
                "x2": x2,
                "z1": z1,
                "g": i % N_CLUSTERS,
            }
        )
    return pl.DataFrame(rows)


def _run(script: str, *args: str) -> dict:
    proc = subprocess.run(
        ["Rscript", str(_HERE / script), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({script}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def build() -> dict:
    values: dict = {}
    for name, (seed, n, rho, intercept, x, x_select) in CASES.items():
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / f"{name}.csv"
            generate(seed, n, rho, intercept).write_csv(csv_path)
            args = [
                str(csv_path),
                "y",
                ",".join(x),
                "s",
                ",".join(x_select),
                "TRUE" if intercept else "FALSE",
            ]
            independent = {
                cov_type: _run(
                    "run_heckman_crosscheck.R",
                    *args,
                    cov_type,
                    "g" if cov_type == "cluster" else "NA",
                    "0.95",
                )
                for cov_type in ("classical", "hc0", "cluster")
            }
            keys = (
                "n_selected",
                "params",
                "cov_params",
                "sigma",
                "rho",
                "wald_statistic",
                "wald_p_value",
                "selection_bias_statistic",
                "selection_bias_p_value",
            )
            values[name] = {
                "independent": {
                    cov_type: {k: result[k] for k in keys}
                    for cov_type, result in independent.items()
                },
                "sample_selection": _run(
                    "run_heckman_sample_selection.R", *args
                ),
            }
            if name in MLE_CASES:
                values[name]["mle"] = _run(
                    "run_heckman_mle_sample_selection.R", *args, "g"
                )
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    output = Path(parser.parse_args().output)
    output.write_text(json.dumps(build(), indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
