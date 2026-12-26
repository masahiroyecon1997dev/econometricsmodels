"""REの`residuals`のフィクスチャ（tests/fixtures/benchmarks/re_residuals.json）を生成する。

REの`residuals`は準偏差変換後の回帰の残差（`y* - X*b`）で、`y - Xb`ではない
（`docs/methods/re.md`「Residuals」）。この定義を、2つの実装の同じ量と行ごとに比べる。

- **plm**（`random.method = "swar"`の`residuals(model)`）: 1-wayのバランス・不均衡と、
  バランスな2-way。
- **linearmodels**（`RandomEffects.fit(small_sample=True)`の`resids`）: 1-wayのバランス・不均衡。
  `linearmodels`は2-wayを持たない。

不均衡な2-wayは入れない: `plm`はその場合だけ変換前の`y - Xb`を返し、本実装の量の参照に
ならない（テストが密な`Ω^(-1/2)(y - Xb)`と比べる）。残差は`cov_type`に依らないので、
`cov_type`の軸は持たない。値はCSVの行の順に並べる。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_re_residuals_fixtures
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime

import linearmodels
import pandas as pd
import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    build_formula,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.panel.re_residuals_cases import (
    LINEARMODELS_SCENARIOS,
    SCENARIOS,
    X_COLS,
)
from benchmark.panel.references.r import run_re_residuals_plm_r


def _linearmodels_residuals(csv_path) -> list[float]:
    """1-wayのRE（`small_sample=True`）の`resids`を、CSVの行の順に返す。"""
    df = pl.read_csv(csv_path).to_pandas()
    # linearmodelsは時点の添字に数値か日付を要求するので、時点を整数の符号にする。
    df["period"] = df["time"].astype("category").cat.codes
    panel = df.set_index(["entity", "period"])
    panel["const"] = 1.0
    res = linearmodels.panel.RandomEffects(
        panel["y"], panel[["const", *X_COLS]]
    ).fit(small_sample=True)
    resids = res.resids
    assert isinstance(resids, pd.Series)
    return [
        float(resids.loc[(e, t)]) for e, t in zip(df["entity"], df["period"])
    ]


def _run_scenario(name: str, csv_name: str, effects: list[str]) -> dict:
    csv_path = DATA_DIR / f"{csv_name}.csv"
    entry: dict = {
        "plm": run_re_residuals_plm_r(
            csv_path,
            build_formula("y", X_COLS),
            two_way=len(effects) == 2,
        )
    }
    if name in LINEARMODELS_SCENARIOS:
        entry["linearmodels"] = _linearmodels_residuals(csv_path)
    return entry


def build_fixtures() -> dict:
    fixtures: dict = {
        name: _run_scenario(name, csv_name, effects)
        for name, (csv_name, effects) in SCENARIOS.items()
    }
    versions = {
        "r_version": "cat(as.character(getRversion()))",
        "plm_version": 'cat(as.character(packageVersion("plm")))',
    }
    meta = {
        key: subprocess.run(
            ["Rscript", "-e", expr],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for key, expr in versions.items()
    }
    fixtures["_meta"] = {
        "method": "re",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "plm",
        "linearmodels_version": linearmodels.__version__,
        **meta,
        "note": (
            "行ごとの`residuals`（CSVの行の順）。plmは"
            "random.method='swar'のresiduals(model)、linearmodelsは"
            "RandomEffects.fit(small_sample=True)のresids。どちらも準偏差変換後の"
            "回帰の残差で、y - Xbではない。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "re_residuals.json",
        description=__doc__,
    )
