"""連続更新GMM（`gmm_type="cue"`）のテストフィクスチャ（tests/fixtures/benchmarks/
iv_cue.json）を生成するスクリプト。

`benchmark/iv/references/linearmodels_ref.py`の`run_gmm(cue=True)`（`linearmodels.iv.IVGMMCUE`）
を、`benchmark/iv/constants.py`の`CUE_*`が決める範囲で呼び、1つのJSONにまとめる。

- `IVGMMCUE`は`center=False`で呼ぶ（既定はモーメントを中心化して重みを作り、本実装と
  Hansen Jが一致しない。`run_gmm`のdocコメント参照）。
- `gmm_weight_type="classical"`のケースは、`IVLIML`の係数を`liml_params`として持つ（CUEは
  古典的な重みでLIMLに一致する。厳密な独立オラクル）。
- 範囲: baseline（全重み×`CUE_BASELINE_COV_TYPES`）、`CUE_SCENARIOS`、複数内生変数
  `CUE_MULTI_ENDOG_SCENARIOS`、Wooldridge card（`CUE_CARD_WEIGHT_COV_TYPES`）。丁度識別
  （just_identified）は最適化せず2SLSの解を返す経路の照合。

このスクリプト自体は`benchmark/`側に置く。生成される`iv_cue.json`は`tests/fixtures/benchmarks/`に置く。
入力データは`tests/fixtures/benchmarks/data/`に固定済みのCSVを読む（`benchmark/iv/freeze.py`参照）。
係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`iv_cue_cov.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_cue_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import linearmodels
import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    balanced_cluster_groups,
    group_by_dataset_source,
    imbalanced_cluster_groups,
    run_fixture_cli,
)
from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CUE_BASELINE_COV_TYPES,
    CUE_CARD_WEIGHT_COV_TYPES,
    CUE_CLUSTER_IMBALANCED,
    CUE_MULTI_ENDOG_SCENARIOS,
    CUE_SCENARIOS,
)
from benchmark.iv.datasets import (
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
)
from benchmark.iv.references.linearmodels_ref import run_gmm


def _run(
    dataset: str,
    weight_type: str,
    cov_type: str,
    *,
    x_exog_cols: list[str],
    x_endog_cols: list[str],
    instrument_cols: list[str],
    groups: list | None = None,
) -> dict:
    """`run_gmm(cue=True)`を1ケース呼ぶ。クラスター（重みか共分散）が要るときは、疑似グループの列を
    足した一時CSVを渡す（`generate_iv_gmm_fixtures.py`の`_run_cluster_case`と同じ発想）。
    `groups`を渡すとそのグループ（既定は均等サイズ）を使う。
    """
    needs_cluster = "cluster" in (weight_type, cov_type)
    if not needs_cluster:
        return run_gmm(
            dataset=dataset,
            x_exog_cols=x_exog_cols,
            x_endog_cols=x_endog_cols,
            instrument_cols=instrument_cols,
            weight_type=weight_type,
            cov_type=cov_type,
            cue=True,
        )
    df = pl.read_csv(DATA_DIR / f"iv_{dataset}.csv")
    grouped = df.with_columns(
        pl.Series(
            "cluster_group",
            balanced_cluster_groups(df.height) if groups is None else groups,
        )
    )
    tmp_name = f"{dataset}_cue_cluster_tmp"
    tmp_path = DATA_DIR / f"iv_{tmp_name}.csv"
    grouped.write_csv(tmp_path)
    try:
        return run_gmm(
            dataset=tmp_name,
            x_exog_cols=x_exog_cols,
            x_endog_cols=x_endog_cols,
            instrument_cols=instrument_cols,
            weight_type=weight_type,
            cov_type=cov_type,
            cluster="cluster_group",
            cue=True,
        )
    finally:
        tmp_path.unlink()


def build_fixtures() -> dict:
    fixtures: dict = {}

    def add(scenario: str, weights: dict[str, list[str]], **columns) -> None:
        for weight_type, cov_types in weights.items():
            for cov_type in cov_types:
                fixtures.setdefault(scenario, {}).setdefault(weight_type, {})[
                    cov_type
                ] = _run(scenario, weight_type, cov_type, **columns)

    def single_endog_columns(scenario: str) -> dict:
        return {
            "x_exog_cols": scenario_x_exog(scenario),
            "x_endog_cols": ["endog1"],
            "instrument_cols": scenario_instruments(scenario),
        }

    add("baseline", CUE_BASELINE_COV_TYPES, **single_endog_columns("baseline"))
    for scenario, weights in CUE_SCENARIOS.items():
        add(scenario, weights, **single_endog_columns(scenario))

    n_baseline = pl.read_csv(DATA_DIR / "iv_baseline.csv").height
    for weight_type, cov_types in CUE_CLUSTER_IMBALANCED.items():
        for cov_type in cov_types:
            fixtures.setdefault("baseline_cluster_imbalanced", {}).setdefault(
                weight_type, {}
            )[cov_type] = _run(
                "baseline",
                weight_type,
                cov_type,
                groups=imbalanced_cluster_groups(n_baseline),
                **single_endog_columns("baseline"),
            )

    for scenario, weights in CUE_MULTI_ENDOG_SCENARIOS.items():
        multi: dict = {}
        for weight_type, cov_types in weights.items():
            for cov_type in cov_types:
                multi.setdefault(weight_type, {})[cov_type] = _run(
                    f"{scenario}_multi_endog",
                    weight_type,
                    cov_type,
                    x_exog_cols=scenario_x_exog(scenario),
                    x_endog_cols=["endog1", "endog2"],
                    instrument_cols=multi_endog_instruments(scenario),
                )
        fixtures.setdefault("multi_endog", {})[scenario] = multi

    for weight_type, cov_types in CUE_CARD_WEIGHT_COV_TYPES.items():
        for cov_type in cov_types:
            fixtures.setdefault("card", {}).setdefault(weight_type, {})[
                cov_type
            ] = run_gmm(
                dataset="card",
                x_exog_cols=CARD_X_EXOG,
                x_endog_cols=CARD_X_ENDOG,
                instrument_cols=CARD_INSTRUMENTS,
                weight_type=weight_type,
                cov_type=cov_type,
                dataset_source="wooldridge",
                y_col=CARD_Y,
                cue=True,
            )

    fixtures["_meta"] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "linearmodels.iv.IVGMMCUE (center=False)",
        "linearmodels_version": linearmodels.__version__,
        "note": (
            "IVGMMCUEはcenter=Falseで呼ぶ（既定は中心化したモーメントで重みを作り、"
            "Hansen Jが本実装と一致しない）。gmm_weight_type='classical'のケースは"
            "IVLIMLの係数をliml_paramsに持つ（CUEは古典的な重みでLIMLに一致）。"
            "目的関数は最適点の近くで平坦で、linearmodelsも本実装も数値最適化なので、"
            "参照との照合の許容誤差は相対5e-5・絶対1e-5（tests/support/common/_tolerances_iv.pyのiv_cue_reference。card・LIMLは別。数値最適化同士の比較）。"
            "z分布・カイ二乗形式の検定統計量はlinearmodelsのdebiasedに依存するため、"
            "run_gmm()が係数と標準誤差から独自に計算し直す。"
            f"範囲: baseline×{'/'.join(CUE_BASELINE_COV_TYPES)}重み、"
            f"{'・'.join(CUE_SCENARIOS)}、baseline_cluster_imbalanced、multi_endog"
            f"（{'・'.join(CUE_MULTI_ENDOG_SCENARIOS)}）、card。"
            "just_identifiedは最適化せず2SLSの解を返す経路の照合。"
        ),
    }
    return group_by_dataset_source(fixtures, ["card"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_cue.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_cue_cov.json",
        cov_purpose=(
            "linearmodels主リファレンス（IVGMMCUE）による、連続更新GMMの係数の分散共分散行列"
            "（重みの種類×cov_typeごと）。標準誤差のフィクスチャiv_cue.jsonと同じケース。"
        ),
    )
