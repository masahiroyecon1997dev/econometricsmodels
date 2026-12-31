"""`RE`の説明変数の無いモデル（`null_model=True`）のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

from dataclasses import dataclass

from benchmark.common import WAGEPAN_ENTITY, WAGEPAN_TIME, WAGEPAN_Y
from benchmark.panel.constants import PANEL_COV_TYPES

COV_TYPES = PANEL_COV_TYPES

WAGEPAN_CSV = "wagepan"


@dataclass(frozen=True)
class Case:
    """フィクスチャの1ケース。1-wayと2-wayの両方で推定する。"""

    name: str
    # データCSVのファイル名（拡張子なし）か`wagepan`。
    csv: str
    # 全ての個体と時点の組が1行ずつか。不均衡の2-wayはplmの共分散が使えないので、
    # 係数と分散成分だけをフィクスチャに持つ。
    balanced: bool

    @property
    def y_col(self) -> str:
        return WAGEPAN_Y if self.csv == WAGEPAN_CSV else "y"

    @property
    def entity_col(self) -> str:
        return WAGEPAN_ENTITY if self.csv == WAGEPAN_CSV else "entity"

    @property
    def time_col(self) -> str:
        return WAGEPAN_TIME if self.csv == WAGEPAN_CSV else "time"


# `zero_entity_variance*`は、個体効果の無いDGPで`σ_u²`の推定値が0に切り上げられる入力。
CASES = [
    Case("balanced", "fe_baseline", True),
    Case("small_unbalanced", "re_unb_small_panel", False),
    Case("high_variance_unbalanced", "re_unb_high_variance", False),
    Case("zero_entity_variance", "re_no_entity_effect", True),
    Case(
        "zero_entity_variance_unbalanced",
        "re_no_entity_effect_unbalanced",
        False,
    ),
    Case("wagepan", WAGEPAN_CSV, True),
]
