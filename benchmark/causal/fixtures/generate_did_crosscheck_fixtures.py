"""DIDのクロスチェック値（R `fixest`のTWFEイベントスタディ）を固定する。

処置時点が1つのデータ（`did_cases.CROSSCHECK_SCENARIOS`）を`run_twfe.R`で推定し、
`did_crosscheck.json`・`did_cov_crosscheck.json`に書く。

使用例（リポジトリルートから。先に`python -m benchmark.causal.freeze`）:
    python -m benchmark.causal.fixtures.generate_did_crosscheck_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.causal.datasets import REAL_DATASETS, load_dataset
from benchmark.causal.did_cases import CROSSCHECK_SCENARIOS, cases, data_type
from benchmark.causal.references.did_ref import run_twfe
from benchmark.common import BENCHMARKS_DIR
from benchmark.common.driver import group_by_dataset_source, run_fixture_cli

_NOTE = (
    "fixestのfeolsによるTWFEイベントスタディ（基準期を除くi(時点, 処置群)）。小標本の"
    "補正はかけない（ssc(K.adj = FALSE, G.adj = FALSE)）。robustはパネルが個体で"
    "クラスターした分散、反復クロスセクションがHC0。全体ATTは処置後の係数の平均、"
    "事前トレンド検定は係数の分散共分散行列のWald検定。"
)


def build_fixtures() -> dict:
    """全ケースのクロスチェック値。"""
    flat: dict = {}
    versions: dict = {}
    for name in CROSSCHECK_SCENARIOS:
        output = run_twfe(load_dataset(name), cases(name), data_type(name))
        for item in output["results"]:
            entry = flat.setdefault(name, {}).setdefault(item["key"], {})
            entry[item["cov_type"]] = item["result"]
        versions = {k: v for k, v in output.items() if k != "results"}
    flat["_meta"] = {
        "method": "did",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "fixest",
        **versions,
        "note": _NOTE,
    }
    real = [name for name in CROSSCHECK_SCENARIOS if name in REAL_DATASETS]
    return group_by_dataset_source(flat, real)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "did_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "did_cov_crosscheck.json",
        cov_purpose="DIDの全体ATTの分散（did_crosscheck.jsonと同じ木の葉）。",
    )
