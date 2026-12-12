"""重み付き2SLS（`IVOptions.weight`）のリファレンス値のフィクスチャ（tests/fixtures/
benchmarks/iv_weighted_crosscheck.json）を生成するスクリプト。

重み付き2SLSは、`y`・外生変数（切片を含む）・内生変数・操作変数に`sqrt(重み)`を掛けた
データへの通常の2SLSと同じで、analytic weight（誤差分散が重みに反比例）として扱う
（`docs/spec/wls-spec.md`と同じ）。重みを直接受け取る2つの実装の値を固定する。

- **linearmodels `IV2SLS(weights=...)`**（主リファレンス）: 係数・標準誤差（classical・
  hc0・hc1）・Sargan・Wooldridgeの過剰識別検定（hc0）・Wu-Hausman（classical、
  Wooldridgeの回帰ベース検定はhc0）・第一段階の部分F。
- **R `ivreg2r::ivreg2(weights=)`**（独立実装）: 係数・標準誤差（`small=TRUE`）・
  過剰識別検定（classicalはSargan、robustはHansen J）・Cragg-Donald Wald F・
  識別不足の検定（classicalはAnderson LM、robustはKleibergen-Paap rk LM）。

## データセット

- `wide`: 重みが`exp(N(0,1))`で広い範囲に散らばる（n=300）。
- `integer`: 重みが1〜39の整数（群の大きさ、n=300）。
- `grouped`: 集計データ。群ごとの平均を、群の大きさを重みにして回帰する動機の
  ケース（60群。操作変数は群の水準で決まり、微小な個票の誤差は群の平均で薄まる）。

内生変数1個（過剰識別の自由度2）と2個（自由度2）の2通りで、外生変数は`x1`・`x2`。
データはJSONに列として埋め込む（テストはCSVを読まずに再現できる）。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_weighted_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from linearmodels.iv import IV2SLS

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.iv.references.ivreg2r_weighted_ref import run_ivreg2r_weighted

X_EXOG = ["x1", "x2"]
SPECS = {
    "one_endog": {
        "x_endog": ["q1"],
        "instruments": ["z1", "z2", "z3"],
    },
    "two_endog": {
        "x_endog": ["q1", "q2"],
        "instruments": ["z1", "z2", "z3", "z4"],
    },
}
_COLUMNS = ["y", "x1", "x2", "q1", "q2", "z1", "z2", "z3", "z4", "w"]


def _micro(rng: np.random.Generator, n: int) -> pl.DataFrame:
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    z = rng.normal(size=(n, 4))
    u = rng.normal(size=n) * (0.5 + np.abs(x1))  # 不均一分散
    q1 = (
        0.7 * z[:, 0] + 0.5 * z[:, 1] + 0.3 * x1 + 0.5 * u + rng.normal(size=n)
    )
    q2 = (
        0.6 * z[:, 2] + 0.5 * z[:, 3] - 0.2 * x2 + 0.4 * u + rng.normal(size=n)
    )
    y = 1 + 0.5 * x1 - 0.3 * x2 + 0.8 * q1 + 0.4 * q2 + u
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "q1": q1,
            "q2": q2,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "z4": z[:, 3],
        }
    )


def _wide() -> pl.DataFrame:
    rng = np.random.default_rng(521)
    df = _micro(rng, 300)
    return df.with_columns(pl.Series("w", np.exp(rng.normal(size=300))))


def _integer() -> pl.DataFrame:
    rng = np.random.default_rng(522)
    df = _micro(rng, 300)
    return df.with_columns(
        pl.Series("w", rng.integers(1, 40, 300).astype(float))
    )


def _grouped() -> pl.DataFrame:
    """60群の集計データ。操作変数と外生変数の一部は群の水準で決まる。"""
    rng = np.random.default_rng(523)
    n_groups = 60
    sizes = rng.integers(20, 200, n_groups)
    rows = []
    for size in sizes:
        z = rng.normal(size=4)  # 群の水準の操作変数
        x1_level, x2_level = rng.normal(), rng.normal()
        group_u = rng.normal() * 0.5
        x1 = x1_level + rng.normal(size=size)
        x2 = x2_level + rng.normal(size=size)
        u = group_u + rng.normal(size=size) * (0.5 + np.abs(x1) * 0.3)
        q1 = (
            0.9 * z[0]
            + 0.6 * z[1]
            + 0.3 * x1
            + 0.5 * u
            + rng.normal(size=size)
        )
        q2 = (
            0.8 * z[2]
            + 0.6 * z[3]
            - 0.2 * x2
            + 0.4 * u
            + rng.normal(size=size)
        )
        y = 1 + 0.5 * x1 - 0.3 * x2 + 0.8 * q1 + 0.4 * q2 + u
        rows.append(
            [
                y.mean(),
                x1.mean(),
                x2.mean(),
                q1.mean(),
                q2.mean(),
                *z,
                float(size),
            ]
        )
    return pl.DataFrame(rows, schema=_COLUMNS, orient="row")


DATASETS = {"wide": _wide, "integer": _integer, "grouped": _grouped}


def _linearmodels(df: pl.DataFrame, spec: dict) -> dict:
    pdf = df.to_pandas()
    exog = pdf[X_EXOG].assign(const=1.0)

    def fit(cov_type: str, debiased: bool):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return IV2SLS(
                pdf["y"],
                exog,
                pdf[spec["x_endog"]],
                pdf[spec["instruments"]],
                weights=pdf["w"],
            ).fit(cov_type=cov_type, debiased=debiased)

    def table(res) -> dict:
        return {
            "params": {k: float(v) for k, v in res.params.items()},
            "std_errors": {k: float(v) for k, v in res.std_errors.items()},
        }

    classical = fit("unadjusted", True)
    hc1 = fit("robust", True)
    hc0 = fit("robust", False)
    partial_f = classical.first_stage.diagnostics["f.stat"]
    return {
        "classical": {
            **table(classical),
            "sargan": float(classical.sargan.stat),
            "wu_hausman_f": float(classical.wu_hausman().stat),
            "partial_f": {e: float(partial_f[e]) for e in spec["x_endog"]},
        },
        "hc1": table(hc1),
        "hc0": {
            **table(hc0),
            "wooldridge_overid": float(hc0.wooldridge_overid.stat),
            "wooldridge_regression": float(hc0.wooldridge_regression.stat),
        },
    }


def build_fixtures() -> dict:
    cases: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, make in DATASETS.items():
            df = make()
            csv_path = Path(tmp) / f"{name}.csv"
            df.write_csv(csv_path)
            case = {
                "data": {c: df[c].to_list() for c in _COLUMNS},
                "specs": {},
            }
            for spec_name, spec in SPECS.items():
                case["specs"][spec_name] = {
                    **spec,
                    "linearmodels": _linearmodels(df, spec),
                    "ivreg2r": run_ivreg2r_weighted(
                        csv_path,
                        "y",
                        X_EXOG,
                        spec["x_endog"],
                        spec["instruments"],
                        "w",
                    ),
                }
            cases[name] = case
    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    ivreg2r_version = subprocess.run(
        ["Rscript", "-e", 'cat(as.character(packageVersion("ivreg2r")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    import linearmodels

    return {
        "cases": cases,
        "_meta": {
            "method": "iv_weighted",
            "purpose": (
                "重み付き2SLS（analytic weight）のlinearmodels（主）と"
                "R ivreg2r（独立実装）による値"
            ),
            "generated_at": datetime.now(UTC).isoformat(),
            "r_version": r_version,
            "ivreg2r_version": ivreg2r_version,
            "linearmodels_version": linearmodels.__version__,
            "note": (
                "x_exog=[x1, x2]に切片を足したモデル。linearmodelsは重みを平均1に"
                "正規化するが、係数・標準誤差・検定統計量は重みの尺度に依らない。"
                "classicalの標準誤差はdebiased=True（本実装のclassical）、"
                "hc1はrobust+debiased=True、hc0はrobust+debiased=False。"
                "Wooldridgeの検定はhc0。ivreg2rのse_smallはsmall=TRUE。"
            ),
        },
    }


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_weighted_crosscheck.json",
        description=__doc__,
    )
