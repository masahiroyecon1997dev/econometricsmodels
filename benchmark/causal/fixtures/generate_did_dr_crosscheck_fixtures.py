"""共変量のあるDIDのクロスチェック値（Pythonの`differences`・`diff-diff`）を
`did_dr_crosscheck.json`に固定する。

対象は`did_cases.DR_CROSSCHECK_SCENARIOS`のデータで、パネルは`differences`、反復
クロスセクションは`diff-diff`で推定する。葉はATT(g,t)の表（基準期と推定値の無い
(g,t)を除く）。

使用例（リポジトリルートから。先に`python -m benchmark.causal.freeze`）:
    python -m benchmark.causal.fixtures.generate_did_dr_crosscheck_fixtures
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from importlib.metadata import version

from benchmark.causal.datasets import REAL_DATASETS, load_dataset
from benchmark.causal.did_cases import (
    DR_CROSSCHECK_SCENARIOS,
    data_type,
    dr_crosscheck_cases,
)
from benchmark.causal.references.python_dr_ref import (
    run_diff_diff,
    run_differences,
)
from benchmark.common import BENCHMARKS_DIR
from benchmark.common.driver import group_by_dataset_source, run_fixture_cli

_NOTE = (
    "共変量のある二重頑健推定のATT(g,t)。パネルはdifferences、反復クロスセクションは"
    "diff-diff（pscore_trimは丸めが起きない小さい値）。時点は観測される時点の順の番号で"
    "渡し、基準期はuniversal。分散は個体（行）を独立とみなすもの。パネルの標準誤差は、"
    "differencesの値が本実装・R didと相対で最大1e-5程度異なり、原因を確認していないので"
    "持たない。クラスター標準誤差と、傾向スコアの打ち切りが起きるデータは対象外。"
)


def _rows(name: str, case: dict) -> list[dict]:
    """1ケースの`group_time_effects`の表。"""
    panel = data_type(name) == "panel"
    run = run_differences if panel else run_diff_diff
    cells = run(
        load_dataset(name),
        case["covariates"],
        case["control_group"],
        case["anticipation"],
    )
    rows = []
    for (cohort, time), (effect, std_error) in sorted(cells.items()):
        # 基準期と推定値の無い(g,t)は、標準誤差が有限でない。
        if not (math.isfinite(effect) and math.isfinite(std_error)):
            continue
        if std_error == 0.0:
            continue
        row = {"cohort": cohort, "time": time, "effect": effect}
        if not panel:
            row["std_error"] = std_error
        rows.append(row)
    return rows


def build_fixtures() -> dict:
    """全ケースのクロスチェック値。"""
    flat: dict = {}
    for name in DR_CROSSCHECK_SCENARIOS:
        for case in dr_crosscheck_cases(name):
            entry = flat.setdefault(name, {}).setdefault(case["key"], {})
            entry[case["cov_type"]] = {"group_time_effects": _rows(name, case)}
    flat["_meta"] = {
        "method": "did",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "differences, diff-diff",
        "differences_version": version("differences"),
        "diff-diff_version": version("diff-diff"),
        "note": _NOTE,
    }
    real = [n for n in DR_CROSSCHECK_SCENARIOS if n in REAL_DATASETS]
    return group_by_dataset_source(flat, real)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "did_dr_crosscheck.json",
        description=__doc__,
    )
