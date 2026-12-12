"""パネル（FE・RE）の複数のケース定義・生成スクリプト・テストが共有する定数。

1つの主題だけが使う値は、その`*_cases.py`に置く。
"""

from __future__ import annotations

# パネルの推定量が受け付ける`cov_type`の全て。並びはフィクスチャのキーの順になる。
PANEL_COV_TYPES = ["classical", "hc1", "hc2", "hc3", "cluster", "dk"]

# ハウスマン検定の値を持つフィクスチャのキー。
HAUSMAN_KEY = "hausman"

# シナリオの説明変数。省略したシナリオは`x1`・`x2`。
SCENARIO_X_COLS: dict[str, list[str]] = {
    "many_regressors": [f"x{i}" for i in range(1, 21)],
}

DEFAULT_X_COLS = ["x1", "x2"]


def scenario_x_cols(scenario: str) -> list[str]:
    """シナリオの説明変数の列名（`SCENARIO_X_COLS`に無ければ`x1`・`x2`）。"""
    return list(SCENARIO_X_COLS.get(scenario, DEFAULT_X_COLS))
