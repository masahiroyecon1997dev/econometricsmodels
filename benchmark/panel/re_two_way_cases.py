"""二元配置の`RE`のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

from benchmark.common import (
    WAGEPAN_TREND,
    WAGEPAN_X,
)
from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)
from benchmark.panel.datasets import (
    RE_TWO_WAY_SMALL_NAME,
)

COV_TYPES = PANEL_COV_TYPES

_BASIC_X = ["x1", "x2"]

# ケース名 -> (データCSVのファイル名（拡張子なし）, 説明変数)。ケース名がフィクスチャのキー。
SYNTHETIC_CASES: dict[str, tuple[str, list[str]]] = {
    "baseline": ("baseline", _BASIC_X),
    "small_panel": ("small_panel", _BASIC_X),
    "high_variance": ("high_variance", _BASIC_X),
    "heteroskedastic": ("heteroskedastic", _BASIC_X),
    "autocorrelated": ("autocorrelated", _BASIC_X),
    "cross_sectionally_correlated": (
        "cross_sectionally_correlated",
        _BASIC_X,
    ),
    "moderate_multicollinearity": ("moderate_multicollinearity", _BASIC_X),
    "scale_variance_mild": ("scale_variance_mild", _BASIC_X),
    "outlier_regressor": ("outlier_regressor", _BASIC_X),
    "one_dimensional_all": (
        "one_dimensional_regressors",
        ["x1", "x2", "xi", "xt"],
    ),
    "one_dimensional_entity_only": (
        "one_dimensional_regressors",
        ["x1", "xi"],
    ),
    "one_dimensional_time_only": ("one_dimensional_regressors", ["x1", "xt"]),
    "one_dimensional_first": (
        "one_dimensional_regressors",
        ["xi", "xt", "x1", "x2"],
    ),
    "absolute_year": ("absolute_year_regressor", ["x1", "x2", "year"]),
    # 同じデータで年を平均で中心化した列。絶対年との差（丸め誤差の拡大）の裏付け。
    "absolute_year_centred": (
        "absolute_year_regressor",
        ["x1", "x2", "year_c"],
    ),
    "high_condition_number": ("high_condition_number", _BASIC_X),
}

# 手作りの小パネル（`re_two_way_small.csv`、6エンティティ×4時点）。構造・API・
# バリデーションのテスト（`test_re_two_way.py`）が使う小さなデータで、全`cov_type`の
# plmの値を持つ。
SMALL_PANEL_CSV = f"{RE_TWO_WAY_SMALL_NAME}.csv"

SMALL_PANEL_CASES: dict[str, list[str]] = {
    "small_hand_all": ["x1", "xi", "xt"],
    "small_hand_x1": ["x1"],
    "small_hand_x1_x2": ["x1", "x2"],
}

# wagepanの時点トレンド（`WAGEPAN_TREND`）と、個人ごとに一定の`educ`。plmの
# Swamy-Arora（2-way）は、時点平均へのbetween回帰が全係数（個人ごとに一定の列も含む）を
# 推定できる必要がある（係数の数 ≤ T = 8）ため、個人ごとに一定の列は`educ`1本に絞る。
WAGEPAN_X_TWO_WAY = [*WAGEPAN_X, "educ", WAGEPAN_TREND]
