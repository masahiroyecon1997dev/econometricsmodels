"""REの`residuals`のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

# シナリオ -> (CSVの名前（拡張子なし）, `effects`)。残差は`cov_type`に依らないので、
# `cov_type`の軸は持たない。バランスな2-wayだけが対象（不均衡な2-wayは`plm`が変換前の
# `y - Xb`を返すため参照にならず、テストが密な`Ω^(-1/2)(y - Xb)`と比べる）。
SCENARIOS: dict[str, tuple[str, list[str]]] = {
    "one_way_balanced": ("fe_baseline", ["entity"]),
    "one_way_unbalanced": ("fe_unbalanced", ["entity"]),
    "two_way_balanced": ("fe_baseline", ["entity", "time"]),
}

X_COLS = ["x1", "x2"]

# linearmodelsの`RandomEffects`は1-wayだけ。
LINEARMODELS_SCENARIOS = ["one_way_balanced", "one_way_unbalanced"]
