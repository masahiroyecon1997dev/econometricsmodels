"""DIDの合成データセットをCSV（`did_<シナリオ>.csv`）として固定する。

`benchmark/regenerate_all.py`から呼ばれる。単体でも実行できる。

使用例（リポジトリルートから）:
    python -m benchmark.causal.freeze
"""

from __future__ import annotations

from pathlib import Path

from benchmark.causal.datasets import synthetic_dataset
from benchmark.causal.did_cases import SCENARIOS
from benchmark.common import DATA_DIR, run_freeze_cli


def freeze(output_dir: Path) -> None:
    """全シナリオのCSVを`output_dir`に書く。"""
    for scenario in SCENARIOS:
        synthetic_dataset(scenario).write_csv(
            output_dir / f"did_{scenario}.csv"
        )


if __name__ == "__main__":
    run_freeze_cli(
        freeze,
        str(DATA_DIR),
        "wrote frozen did datasets",
        description=__doc__,
    )
