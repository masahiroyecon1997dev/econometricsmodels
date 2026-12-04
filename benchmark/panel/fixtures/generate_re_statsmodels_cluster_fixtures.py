"""REのcluster（t検定の自由度`G-1`）のstatsmodelsクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/re_statsmodels_cluster.json）を生成するスクリプト。

`re_crosscheck.json`（plm）はREのcluster/dkの参照値だが、plmはz検定を返すため、
t統計量・p値・信頼区間とF統計量のp値の自由度（clusterで`G-1`）は
`run_plm_benchmark.R`が本実装と同じ規約で手計算している。plmが検証するのは
標準誤差（補正係数込み）までで、自由度の規約そのものは検証していない。

このフィクスチャはplmが準偏差変換した応答・設計行列にstatsmodelsのOLS
（`cov_type="cluster"`、`use_t=True`）を当て、クラスターSE・t統計量・p値・
信頼区間・推論の自由度`df_resid_inference`、傾き係数の同時F検定
（`f_statistic`/`f_p_value`/`f_df_denom`）をstatsmodelsにネイティブに計算
させたもの。DK（Driscoll-Kraay）の自由度`T-1`はstatsmodelsが同じ規約を
持たないため対象外（第2リファレンスなし）。

## entity以外の列でクラスターする境界ケース（`boundary`）

`re_crosscheck.json`の`cluster_imbalanced`（サイズ[2,3,5,10,30,50]のタイル）・
`cluster_g3`（k=1、G=3）と同じデータ・同じクラスター列を、plmの準偏差変換済み
データ上でstatsmodelsにクラスターさせる。クラスター列は元データの行順で
渡し、`export_re_transformed_r`の`source_row`で変換済みの行に対応づける。

分散成分はplm推定（本実装の1-wayのSwamy-Aroraと同じ式で、不均衡パネルでも一致する）。
many_regressorsはREの`fit()`が
`ValidationError`にする（`generate_re_crosscheck_fixtures.py`参照）ため含めない。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`re_statsmodels_cluster_cov.json`に書き出す。
行列の出どころ: plmが準偏差変換した設計行列にstatsmodelsのOLSをクラスターロバストで当てたときの`cov_params()`。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_re_statsmodels_cluster_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import statsmodels

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_X,
    WAGEPAN_Y,
    build_formula,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.cluster_cases import (
    CLUSTER_IMBALANCED_CSV,
    K1_CSV,
    cluster_g3_groups,
    cluster_imbalanced_groups,
)
from benchmark.panel.constants import (
    SCENARIO_X_COLS,
)
from benchmark.panel.re_statsmodels_cluster_cases import (
    SCENARIOS,
    shuffled_cluster_imbalanced_frame,
)
from benchmark.panel.references.r import export_re_transformed_r
from benchmark.panel.references.statsmodels_ref import run_re_cluster


def _run_synthetic(scenario: str) -> dict:
    csv_path = DATA_DIR / f"fe_{scenario}.csv"
    x_cols = SCENARIO_X_COLS.get(scenario, ["x1", "x2"])
    formula = build_formula("y", x_cols)
    return run_re_cluster(export_re_transformed_r(csv_path, formula))


def _run_shuffled_cluster_imbalanced() -> dict:
    df = shuffled_cluster_imbalanced_frame()
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "shuffled.csv"
        df.write_csv(csv_path)
        transformed = export_re_transformed_r(csv_path, "y ~ x1 + x2")
    return run_re_cluster(transformed, groups=df["cluster_group"].to_list())


def _run_with_groups(csv_name: str, formula: str, groups: list[str]) -> dict:
    transformed = export_re_transformed_r(DATA_DIR / csv_name, formula)
    return run_re_cluster(transformed, groups=groups)


def build_fixtures() -> dict:
    fixtures: dict = {s: _run_synthetic(s) for s in SCENARIOS}
    fixtures["boundary"] = {
        "cluster_imbalanced": _run_with_groups(
            CLUSTER_IMBALANCED_CSV,
            "y ~ x1 + x2",
            cluster_imbalanced_groups(),
        ),
        "cluster_imbalanced_shuffled": _run_shuffled_cluster_imbalanced(),
        "cluster_g3": _run_with_groups(K1_CSV, "y ~ x1", cluster_g3_groups()),
    }

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "wagepan.csv"
        load_wooldridge("wagepan").write_csv(csv_path)
        formula = build_formula(WAGEPAN_Y, WAGEPAN_X)
        fixtures["wagepan"] = run_re_cluster(
            export_re_transformed_r(
                csv_path,
                formula,
                entity_col=WAGEPAN_ENTITY,
                time_col=WAGEPAN_TIME,
            )
        )

    plm_version = subprocess.run(
        ["Rscript", "-e", 'cat(as.character(packageVersion("plm")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    fixtures["_meta"] = {
        "method": "re",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "statsmodels OLS on plm quasi-demeaned data",
        "statsmodels_version": statsmodels.__version__,
        "plm_version": plm_version,
        "note": (
            "plmが準偏差変換した応答・設計行列にsm.OLS(...).fit(cov_type="
            "'cluster', use_t=True)を当てた値。クラスターSE・t統計量・p値・"
            "信頼区間と推論の自由度df_resid_inference(=G-1)をstatsmodelsが"
            "ネイティブに計算する。不均衡パネル（unbalanced）も含む（本実装の"
            "1-wayのSwamy-Aroraはplmのswarと同じ式）。DKのT-1はstatsmodelsに同じ規約が"
            "無く対象外。boundaryはentity以外のクラスター列（不均衡サイズ・行順シャッフル・G=3）。"
        ),
    }
    return group_by_dataset_source(fixtures, ["wagepan"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "re_statsmodels_cluster.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "re_statsmodels_cluster_cov.json",
        cov_purpose=(
            "statsmodelsによる、REのクラスターロバスト共分散行列。標準誤差のフィクスチャre_statsmodels_cluster.jsonと同じケース。"
        ),
    )
