"""REのGLS照合のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

COV_TYPES = ["classical", "cluster"]

# シナリオ -> (CSVの名前（拡張子なし）, 説明変数)。
SCENARIOS: dict[str, tuple[str, list[str]]] = {
    "unbalanced": ("fe_unbalanced", ["x1", "x2"]),
    "time_invariant_unbalanced": (
        "fe_time_invariant_unbalanced",
        ["x1", "x2", "x_invariant"],
    ),
    "time_invariant_multi_unbalanced": (
        "fe_time_invariant_multi_unbalanced",
        ["x1", "x2", "x3", "z1", "z2"],
    ),
    "baseline": ("fe_baseline", ["x1", "x2"]),
}
