"""DIDの参照値（R `did`）を`did.json`・`did_cov.json`に固定する。

合成データ（凍結CSV）と実データ（Wooldridge）の各ケース（`benchmark/causal/
did_cases.py`）を`run_did.R`で推定する。

使用例（リポジトリルートから。先に`python -m benchmark.causal.freeze`）:
    python -m benchmark.causal.fixtures.generate_did_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.causal.datasets import REAL_DATASETS, load_dataset
from benchmark.causal.did_cases import SCENARIOS, cases, reference_data_type
from benchmark.causal.references.did_ref import run_did
from benchmark.common import BENCHMARKS_DIR
from benchmark.common.driver import group_by_dataset_source, run_fixture_cli

_NOTE = (
    'ATT(g,t)・標準誤差・影響関数は、R didのatt_gt（base_period="universal"・'
    "bstrap=FALSE）の値。didには観測される時点の番号を渡し、観測期の間の処置時点は"
    "それ以降の最初の期にする（本パッケージの定義）。集約（全体ATT・群ごと・"
    "イベントスタディ・暦時間）とその標準誤差は、didのaggteが同じものを計算できる"
    "ケースではaggteの値。不均衡パネルはdidに相当する推定が無いので、(g,t)ごとに"
    "2期とも観測された個体をDRDID::drdid_panelに渡し、集約はrun_did.Rが定義式から"
    "計算する（同じ式がバランスパネルと反復クロスセクションでaggteと一致することを"
    "生成のたびに確かめる）。時点が不等間隔で値で数えるケースのうち、anticipationが"
    "0でないものと、基準期と別の群の推定値が同じ相対時点になるものも、定義式から"
    "計算する（didはanticipationを時点の値で数え、基準期の0も平均するため）。"
    "イベントスタディの共分散と事前トレンド検定は影響関数から計算する。共変量のある"
    'データ（dr_*）はxformlaを渡した二重頑健推定（est_method="dr"）の値で、打ち切った'
    "対照の数n_trimmedはdidが返さないのでrun_did.Rがglmで傾向スコアを推定して数える。"
    "共変量があると、didは対照群が小さいデータを受け付けないので、dr_small_nは不均衡"
    "パネルと同じく(g,t)ごとにDRDID::drdid_panelに渡す。"
    "事前トレンド"
    "検定の共分散が特異なケースは値の代わりにsingularを持つ。"
)


def build_fixtures() -> dict:
    """全ケースの参照値。"""
    flat: dict = {}
    versions: dict = {}
    for name in (*SCENARIOS, *REAL_DATASETS):
        output = run_did(
            load_dataset(name), cases(name), reference_data_type(name)
        )
        for item in output["results"]:
            entry = flat.setdefault(name, {}).setdefault(item["key"], {})
            entry[item["cov_type"]] = item["result"]
        versions = {k: v for k, v in output.items() if k != "results"}
    flat["_meta"] = {
        "method": "did",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "did",
        **versions,
        "note": _NOTE,
    }
    return group_by_dataset_source(flat, REAL_DATASETS)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "did.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "did_cov.json",
        cov_purpose="DIDの全体ATTの分散（did.jsonと同じ木の葉）。",
    )
