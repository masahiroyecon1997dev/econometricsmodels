"""連続更新GMM（`gmm_type="cue"`）のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/
iv_cue_crosscheck.json）を生成するスクリプト。

`iv_cue.json`（linearmodels `IVGMMCUE`、主リファレンス）とは独立な実装（R `momentfit`の
`gmmFit(type = "cue")`、`centeredVcov = FALSE`）の値。範囲と構成は`generate_iv_cue_fixtures.py`と
同じ（`benchmark/iv/constants.py`の`CUE_*`）だが、classical重みは含めない。momentfitを本実装と揃える設定は
`benchmark/iv/references/run_momentfit.R`のヘッダコメント参照。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_cue_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    balanced_cluster_groups,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CUE_BASELINE_COV_TYPES,
    CUE_CARD_WEIGHT_COV_TYPES,
    CUE_MOMENTFIT_EXCLUDED_WEIGHTS,
    CUE_MULTI_ENDOG_SCENARIOS,
    CUE_SCENARIOS,
)
from benchmark.iv.datasets import (
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
)
from benchmark.iv.fixtures.generate_iv_crosscheck_fixtures import (
    _ivreg_formula,
)
from benchmark.iv.references.r import run_momentfit_r


def _run(
    csv_path: Path,
    formula: str,
    weight_type: str,
    cov_type: str,
    tmpdir: Path,
) -> dict:
    """`run_momentfit_r(gmm_type="cue")`を1ケース呼ぶ。クラスターが要るときは疑似グループの列を足す。"""
    cluster = None
    if "cluster" in (weight_type, cov_type):
        df = pl.read_csv(csv_path)
        csv_path = tmpdir / f"{csv_path.stem}_cluster.csv"
        df.with_columns(
            pl.Series("cluster_group", balanced_cluster_groups(df.height))
        ).write_csv(csv_path)
        cluster = "cluster_group"
    return run_momentfit_r(
        csv_path,
        formula,
        weight_type,
        cov_type,
        cluster=cluster,
        gmm_type="cue",
    )


def build_fixtures() -> dict:
    synthetic: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        def add(scenario: str, weights: dict[str, list[str]]) -> None:
            formula = _ivreg_formula(
                scenario_x_exog(scenario),
                ["endog1"],
                scenario_instruments(scenario),
            )
            csv_path = DATA_DIR / f"iv_{scenario}.csv"
            for weight_type, cov_types in weights.items():
                if weight_type in CUE_MOMENTFIT_EXCLUDED_WEIGHTS:
                    continue
                for cov_type in cov_types:
                    synthetic.setdefault(scenario, {}).setdefault(
                        weight_type, {}
                    )[cov_type] = _run(
                        csv_path, formula, weight_type, cov_type, tmpdir
                    )

        add("baseline", CUE_BASELINE_COV_TYPES)
        for scenario, weights in CUE_SCENARIOS.items():
            add(scenario, weights)

        for scenario, weights in CUE_MULTI_ENDOG_SCENARIOS.items():
            formula = _ivreg_formula(
                scenario_x_exog(scenario),
                ["endog1", "endog2"],
                multi_endog_instruments(scenario),
            )
            csv_path = DATA_DIR / f"iv_{scenario}_multi_endog.csv"
            multi: dict = {}
            for weight_type, cov_types in weights.items():
                if weight_type in CUE_MOMENTFIT_EXCLUDED_WEIGHTS:
                    continue
                for cov_type in cov_types:
                    multi.setdefault(weight_type, {})[cov_type] = _run(
                        csv_path, formula, weight_type, cov_type, tmpdir
                    )
            synthetic.setdefault("multi_endog", {})[scenario] = multi

        card_csv = tmpdir / "card.csv"
        load_wooldridge("card").write_csv(card_csv)
        card_formula = _ivreg_formula(
            CARD_X_EXOG, CARD_X_ENDOG, CARD_INSTRUMENTS, y_col=CARD_Y
        )
        card: dict = {}
        for weight_type, cov_types in CUE_CARD_WEIGHT_COV_TYPES.items():
            if weight_type in CUE_MOMENTFIT_EXCLUDED_WEIGHTS:
                continue
            for cov_type in cov_types:
                card.setdefault(weight_type, {})[cov_type] = _run(
                    card_csv, card_formula, weight_type, cov_type, tmpdir
                )

    def r_output(expression: str) -> str:
        return subprocess.run(
            ["Rscript", "-e", expression],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    return {
        "synthetic": synthetic,
        "wooldridge": {"card": card},
        "_meta": {
            "method": "cue",
            "purpose": (
                "linearmodels主リファレンス（iv_cue.json）とは独立した実装"
                "（R: momentfit、gmmFit(type = 'cue')、centeredVcov = FALSE）による"
                "クロスチェック用。係数・標準誤差・z値・p値・信頼区間・nobs/df_resid・"
                "ロバストWald検定・Hansen J（過剰識別のときのみ）を含む"
            ),
            "generated_at": datetime.now(UTC).isoformat(),
            "r_version": r_output("cat(as.character(getRversion()))"),
            "momentfit_version": r_output(
                "cat(as.character(packageVersion('momentfit')))"
            ),
            "note": (
                "構成（シナリオ×重み×共分散）はiv_cue.jsonと揃えるが、classical重みは含めない"
                "（momentfitのiidの分散は残差を中心化し、本実装・LIMLと別の目的関数になる。"
                "classical重みはiv_cue.jsonのliml_paramsで検証）。optimの収束判定と数値勾配の刻みは"
                "既定より締める（run_momentfit.Rのヘッダコメント9.）。"
                "Hansen Jと共分散の重みはβ̂で作ったS（evalWeights(model, β̂, 'optimal')）。"
                "just_identifiedは丁度識別でHansen Jがnull。"
            ),
        },
    }


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_cue_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_cue_cov_crosscheck.json",
        cov_purpose=(
            "R momentfitによる、連続更新GMMの係数の分散共分散行列（重みの種類×cov_typeごと）。"
            "標準誤差のフィクスチャiv_cue_crosscheck.jsonと同じケース。"
        ),
    )
