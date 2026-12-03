"""時間不変の説明変数を持つ`RE`のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

from benchmark.common import WAGEPAN_X

SCENARIOS = [
    "zero_variance_regressor",
    "time_invariant_unbalanced",
    "time_invariant_multi_unbalanced",
    "one_dimensional_regressors",
    "absolute_year_regressor",
    "time_only_nearly_balanced",
    "small_hand_time_only",
]

# データCSVのファイル名（拡張子なし）。省略したシナリオは`fe_<シナリオ名>`。
SCENARIO_CSV: dict[str, str] = {"small_hand_time_only": "re_two_way_small"}

COV_TYPES = ["classical", "hc1", "hc2", "hc3", "cluster", "dk"]

X_COLS = ["x1", "x2", "x_invariant"]

SCENARIO_X_COLS: dict[str, list[str]] = {
    "zero_variance_regressor": X_COLS,
    "time_invariant_unbalanced": X_COLS,
    "time_invariant_multi_unbalanced": ["x1", "x2", "x3", "z1", "z2"],
    "one_dimensional_regressors": ["x1", "x2", "xi", "xt"],
    "absolute_year_regressor": ["x1", "x2", "year"],
    "time_only_nearly_balanced": ["x1", "x2", "trend"],
    "small_hand_time_only": ["x1", "xt"],
}

HAUSMAN_KEY = "hausman"

# wagepanは時間不変の`educ`・`black`・`hisp`を加える。T=8のためdkは主な統計量の
# 対象外（ハウスマン検定のdkだけ持つ）。
WAGEPAN_X_TIME_INVARIANT = [*WAGEPAN_X, "educ", "black", "hisp"]

WAGEPAN_COV_TYPES = ["classical", "hc1", "hc2", "hc3", "cluster"]

# 時点トレンド（時点列`year`の複製。時点列そのものは説明変数にできない）を加えた版。
WAGEPAN_TREND = "yr"

WAGEPAN_X_TREND = [*WAGEPAN_X_TIME_INVARIANT, WAGEPAN_TREND]
