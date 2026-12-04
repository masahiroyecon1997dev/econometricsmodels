"""benchmark: リファレンス実装によるフィクスチャ生成ツール群（Initiative A でパッケージ化）。

フィクスチャ生成スクリプト（`python -m benchmark.<系統>.fixtures.generate_*`）として起動した
プロセスでは、線形代数のスレッド数を1に固定する。複数スレッドの計算は結果の末尾の桁が
スレッド数で変わるため、固定しないと実行するマシンのコア数で生成される数値が変わる。
numpy等がスレッド数を読む前（それらをimportする前）に設定する必要があるので、パッケージの
最初のimportで行う。`regenerate_all`から実行しても単独で実行しても同じ数値になる。
テスト等、生成スクリプト以外からのimportでは何も変えない。
"""

import os
import sys

_SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1",
}

if any(".fixtures.generate_" in arg for arg in sys.orig_argv):
    os.environ.update(_SINGLE_THREAD_ENV)
