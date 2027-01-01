"""不均衡パネルの2-way REのplmクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/re_two_way_unbalanced.json）を生成するスクリプト。

## 比較する統計量（`run_plm_re_two_way_unbalanced_benchmark.R`）

- 分散成分の推定法ごと（`swamy_arora`・`wallace_hussain`・`amemiya`）: `plm`の係数と、
  `ercomp`の分散成分・水準ごとの重み。
- `dk`: Driscoll-Kraayの標準誤差・共分散行列とハウスマン検定。`plm`の分散成分から密行列の
  対称平方根で変換した列（`references/dense_two_way.py`）に、`plm`のpoolingモデルの
  `vcovSCC`を当てる。

不均衡パネルの2-wayの`plm`の`vcov`は`σ_ε²`が掛かっていないため、classical・HC・clusterの
標準誤差などは`plm`から取らない。それらはテスト側が、密行列で変換した列のstatsmodelsの
OLSと比べる（`tests/support/panel/_re_oracle.py`）。

`plm`が推定できない入力（同じ個体と時点の組の行が複数あるパネル）はフィクスチャを持たない。
時点数が傾き係数の数以下の入力（Mundlak型）は`dk`を持たない。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_re_two_way_unbalanced_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_Y,
    build_formula,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.re_two_way_cases import (
    UNBALANCED_CASES,
    WAGEPAN_UNBALANCED_CASES,
    UnbalancedCase,
    wagepan_two_way_unbalanced,
)
from benchmark.panel.references.dense_two_way import (
    inverse_symmetric_root,
    two_way_basis,
    two_way_within,
)
from benchmark.panel.references.r import (
    default_dk_bandwidth,
    run_re_two_way_unbalanced_plm_r,
)


def _dk_entry(
    df: pl.DataFrame,
    case: UnbalancedCase,
    sigma2: dict,
    bandwidth: int,
    tmp: Path,
    *,
    y_col: str,
    entity_col: str,
    time_col: str,
) -> dict:
    """`plm`の分散成分で密行列の変換をした列に、`plm`の`vcovSCC`を当てる。"""
    ecodes = np.unique(df[entity_col].to_numpy(), return_inverse=True)[1]
    tcodes = np.unique(df[time_col].to_numpy(), return_inverse=True)[1]
    root = inverse_symmetric_root(
        ecodes,
        tcodes,
        sigma2["sigma2_u"] / sigma2["sigma2_eps"],
        sigma2["sigma2_lambda"] / sigma2["sigma2_eps"],
    )
    x = np.column_stack([df[c].to_numpy().astype(float) for c in case.x_cols])
    within = two_way_within(x, two_way_basis(ecodes, tcodes))
    # within変動の無い列は、ハウスマン検定の対象にならない。
    varying = np.flatnonzero(
        np.abs(within).max(axis=0)
        > 1e-9 * np.maximum(np.abs(x).max(axis=0), 1.0)
    )
    columns = {
        "entity": df[entity_col],
        "time": df[time_col],
        "y": root @ df[y_col].to_numpy().astype(float),
        "c": root @ np.ones(df.height),
    }
    x_star = root @ x
    columns |= {f"x{j}": x_star[:, j] for j in range(x.shape[1])}
    columns |= {f"w{j}": within[:, j] for j in varying}
    path = tmp / "star.csv"
    pl.DataFrame(columns).write_csv(path)

    raw = run_re_two_way_unbalanced_plm_r(path, "", "dk", maxlag=bandwidth)
    names = {"c": "const"} | {f"x{j}": c for j, c in enumerate(case.x_cols)}

    def rename(values: dict) -> dict:
        return {names[k]: v for k, v in values.items()}

    return {
        "params": rename(raw["params"]),
        "std_errors": rename(raw["std_errors"]),
        "cov_params": {
            names[row]: rename(values)
            for row, values in raw["cov_params"].items()
        },
        "hausman_statistic": raw["hausman_statistic"],
        "hausman_df": raw["hausman_df"],
        "hausman_p_value": raw["hausman_p_value"],
        "variance_method": case.dk_method,
        "maxlag": bandwidth,
    }


def _case_entry(
    csv_path: Path,
    case: UnbalancedCase,
    tmp: Path,
    *,
    y_col: str = "y",
    entity_col: str = "entity",
    time_col: str = "time",
) -> dict:
    out: dict = {}
    for method in case.plm_methods:
        raw = run_re_two_way_unbalanced_plm_r(
            csv_path,
            build_formula(y_col, case.x_cols),
            "estimate",
            entity_col=entity_col,
            time_col=time_col,
            variance_method=method,
        )
        params = raw["params"]
        params["const"] = params.pop("(Intercept)")
        out[method] = raw
    if case.dk_method is None:
        return out
    out["dk"] = _dk_entry(
        pl.read_csv(csv_path),
        case,
        out[case.dk_method],
        default_dk_bandwidth(csv_path, time_col),
        tmp,
        y_col=y_col,
        entity_col=entity_col,
        time_col=time_col,
    )
    return out


def build_fixtures() -> dict:
    fixtures: dict = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for name, case in UNBALANCED_CASES.items():
            if not case.plm_methods:
                continue
            fixtures[name] = _case_entry(
                DATA_DIR / f"{case.dataset}.csv", case, tmp
            )

        csv_path = tmp / "wagepan_unbalanced.csv"
        wagepan_two_way_unbalanced(load_wooldridge("wagepan")).write_csv(
            csv_path
        )
        for name, case in WAGEPAN_UNBALANCED_CASES.items():
            fixtures[name] = _case_entry(
                csv_path,
                case,
                tmp,
                y_col=WAGEPAN_Y,
                entity_col=WAGEPAN_ENTITY,
                time_col=WAGEPAN_TIME,
            )

    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    plm_version = subprocess.run(
        ["Rscript", "-e", 'cat(as.character(packageVersion("plm")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    fixtures["_meta"] = {
        "method": "re_two_way_unbalanced",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "plm (R)",
        "r_version": r_version,
        "plm_version": plm_version,
        "numpy_version": np.__version__,
        "r_script": (
            "benchmark/panel/references/"
            "run_plm_re_two_way_unbalanced_benchmark.R"
        ),
        "plm_call": (
            "plm(formula, data, model='random', effect='twoways', "
            "random.method=...)"
        ),
        "note": (
            "不均衡パネルの2-way RE。分散成分の推定法ごとの値はplmの係数と"
            "ercompの分散成分・重み。dkは、plmの分散成分（`variance_method`の推定法）"
            "からnumpyの固有値分解で作った対称平方根で変換した列に、plmの"
            "poolingモデルのvcovSCC(type='sss')を当てた値。バンド幅は本実装の"
            "既定floor(4*(T/100)^(2/9))をmaxlagに渡している。"
        ),
    }
    return group_by_dataset_source(fixtures, list(WAGEPAN_UNBALANCED_CASES))


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "re_two_way_unbalanced.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "re_two_way_unbalanced_cov.json",
        cov_purpose=(
            "R plmのvcovSCCによる、不均衡パネルの2-way REの係数のDriscoll-Kraay共分散行列。標準誤差のフィクスチャre_two_way_unbalanced.jsonと同じケース。"
        ),
    )
