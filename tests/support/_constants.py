"""系統によらず全テストが使う定数の集約。

`_helpers.py`/`_assertions.py`はファイル名が関数（ヘルパー・アサーション）を
示唆するため、定数はこのファイルに置く（`_tolerances.py`は`TOLERANCES`辞書専用）。

- `BENCHMARKS_DIR`: リファレンスJSON（`tests/fixtures/benchmarks/`）の置き場所。
- `DATA_DIR`: 固定済み合成データセットCSV（`tests/fixtures/benchmarks/data/`）
  の置き場所。
- `MROZ_X`: Wooldridge mrozデータセットの説明変数リスト。
- `WIDE_X`: `synthetic_baseline_wide.csv`（`wide_dataset`フィクスチャ）の説明変数
  リスト（x1..x8、真の係数は`benchmark.linear.constants.WIDE_BETA`）。
- `APPLE_X`/`APPLE_CLUSTER`: Wooldridge appleデータセットの説明変数・クラスター列。
- `MARGEFF_AT`: `marginal_effects(at=...)`で検証する`at`の全パターン
  （`check_margeff`が使う）。

`BENCHMARKS_DIR`・`DATA_DIR`・`MROZ_X`・`APPLE_X`・`APPLE_CLUSTER`・`MARGEFF_AT`は、フィクスチャ生成側と値がずれないよう
`benchmark`が定義する値をそのまま公開する（テストはこのファイルから
import する）。
"""

from __future__ import annotations

from benchmark.common import (
    APPLE_CLUSTER,
    APPLE_X,
    BENCHMARKS_DIR,
    DATA_DIR,
    MROZ_X,
)
from benchmark.linear.constants import WIDE_K
from benchmark.nonlinear.constants import MARGEFF_AT

__all__ = [
    "APPLE_CLUSTER",
    "APPLE_X",
    "BENCHMARKS_DIR",
    "DATA_DIR",
    "MARGEFF_AT",
    "MROZ_X",
    "WIDE_X",
]

WIDE_X = [f"x{j}" for j in range(1, WIDE_K + 1)]
