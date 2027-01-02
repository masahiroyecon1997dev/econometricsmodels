"""二元配置の`RE`のフィクスチャのケース定義。

フィクスチャの生成スクリプトとテストが同じ定義を使う。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from benchmark.common import (
    WAGEPAN_TIME,
    WAGEPAN_TREND,
    WAGEPAN_X,
)
from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)
from benchmark.panel.datasets import (
    RE_TWO_WAY_SMALL_NAME,
)
from benchmark.panel.re_cases import wagepan_unbalanced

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
# バリデーションのテスト（`test_re_two_way_{api,validation}.py`）が使う小さなデータで、全`cov_type`の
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


# ── 不均衡パネル ─────────────────────────────────────────────────

_SWAR = "swamy_arora"
_WALHUS = "wallace_hussain"
_AMEMIYA = "amemiya"
VARIANCE_METHODS = [_SWAR, _WALHUS, _AMEMIYA]


@dataclass(frozen=True)
class UnbalancedCase:
    """不均衡パネルのケース。

    Attributes:
        dataset: データCSVのファイル名（拡張子なし）。
        x_cols: 説明変数。
        plm_methods: `plm`が推定できる分散成分の推定法。ここに無い推定法は`plm`との
            照合が無い（独立な手計算とだけ比べる）。
        dk: Driscoll-Kraayを推定できるか（時点数が傾き係数の数より多いか）。
        amemiya: `amemiya`を推定できるか（2-way within変換で分散の無い列があると
            使えない）。
    """

    dataset: str
    x_cols: list[str]
    plm_methods: tuple[str, ...] = (_SWAR, _WALHUS, _AMEMIYA)
    dk: bool = True
    amemiya: bool = True

    @property
    def methods(self) -> list[str]:
        """推定できる分散成分の推定法。"""
        return [m for m in VARIANCE_METHODS if self.amemiya or m != _AMEMIYA]

    @property
    def cov_types(self) -> list[str]:
        """推定できる`cov_type`。"""
        return [c for c in COV_TYPES if self.dk or c != "dk"]

    @property
    def dk_method(self) -> str | None:
        """`plm`のDriscoll-Kraayの参照を作るときに使う分散成分の推定法。"""
        return self.plm_methods[0] if self.dk and self.plm_methods else None


# ケース名がフィクスチャのキー。
UNBALANCED_CASES: dict[str, UnbalancedCase] = {
    "baseline": UnbalancedCase("fe_unbalanced", _BASIC_X),
    # 欠落が少ない（240行中2行）・多い（6割ほど欠ける）。
    "low_missing": UnbalancedCase("re_unb_low_missing", _BASIC_X),
    "high_missing": UnbalancedCase("fe_unbalanced_sparse", _BASIC_X),
    # 個体と時点のつながりが2つの連結成分に分かれる／1行だけでつながる。
    "disconnected": UnbalancedCase("fe_unbalanced_disconnected", _BASIC_X),
    "nearly_disconnected": UnbalancedCase(
        "re_unb_nearly_disconnected", _BASIC_X
    ),
    # 個体の観測数が2〜10に偏り、個体内で一定の列を持つ（`amemiya`は使えない）。
    "skewed_counts": UnbalancedCase(
        "fe_time_invariant_multi_unbalanced",
        ["x1", "x2", "x3", "z1", "z2"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
    **{
        name: UnbalancedCase(f"re_unb_{name}", _BASIC_X)
        for name in (
            "small_panel",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "cross_sectionally_correlated",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "outlier_regressor",
        )
    },
    # 片方の次元でしか変わらない列。
    "one_dimensional_all": UnbalancedCase(
        "re_unb_one_dimensional_regressors",
        ["x1", "xi", "xt"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
    "one_dimensional_entity_only": UnbalancedCase(
        "re_unb_one_dimensional_regressors",
        ["x1", "xi"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
    "one_dimensional_time_only": UnbalancedCase(
        "re_unb_one_dimensional_regressors",
        ["x1", "xt"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
    "absolute_year": UnbalancedCase(
        "re_unb_absolute_year_regressor",
        ["x1", "x2", "year"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
    "absolute_year_centred": UnbalancedCase(
        "re_unb_absolute_year_regressor",
        ["x1", "x2", "year_c"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
    # 説明変数がすべて片方の次元でしか変わらない（内部の2-way FEは説明変数0個）。
    "one_dimensional_only": UnbalancedCase(
        "re_unb_one_dimensional_regressors",
        ["xi", "xt"],
        (),
        amemiya=False,
    ),
    # 相関ランダム効果（Mundlak型）。`plm`の`swar`は時点平均の回帰の係数の数を別名の列を
    # 落とさずに数えるため推定できない。傾き係数の数が時点数と同じなのでDKは推定できない。
    "mundlak": UnbalancedCase(
        "re_unb_mundlak",
        ["x1", "x2", "x1_entity", "x2_entity", "x1_time", "x2_time"],
        (_WALHUS,),
        dk=False,
        amemiya=False,
    ),
    # 同じ個体と時点の組の行が複数ある。`plm`は受け付けない。
    "repeated_rows": UnbalancedCase("re_unb_repeated_rows", _BASIC_X, ()),
}

# wagepanを個体IDの4での余りで間引いた不均衡パネル（`wagepan_two_way_unbalanced`）。
# ケース名がフィクスチャのキー。
#
# 個人ごとに一定の`educ`を含むと、`plm`は2-way within変換後の`educ`が丸め誤差（約1e-8）として
# 残って`swar`のwithin回帰に入り、自由度が1つ減って`σ_ε²`が4e-4ずれる（`educ`を除いた`plm`の
# within回帰は本実装と一致する）。そのため`educ`ありは`plm`と`wallace_hussain`だけを照合し、
# `swar`の`plm`照合は`educ`なしのケースが持つ。
WAGEPAN_UNBALANCED_CASES: dict[str, UnbalancedCase] = {
    "wagepan_unbalanced": UnbalancedCase(
        "wagepan_unbalanced", WAGEPAN_X_TWO_WAY, (_WALHUS,), amemiya=False
    ),
    "wagepan_unbalanced_time_varying": UnbalancedCase(
        "wagepan_unbalanced",
        [c for c in WAGEPAN_X_TWO_WAY if c != "educ"],
        (_SWAR, _WALHUS),
        amemiya=False,
    ),
}

# 不均衡版のwagepanの時点トレンドの起点（最初の年）。
_WAGEPAN_FIRST_YEAR = 1980


def wagepan_two_way_unbalanced(df: pl.DataFrame) -> pl.DataFrame:
    """不均衡版のwagepanに時点トレンド（最初の年からの年数）を足す。

    バランス版と違い絶対年にしないのは、`plm`が不均衡パネルのbetween回帰
    （`solve(crossprod(Z))`）で絶対年の列を数値的に特異と判定して失敗するため。
    """
    return wagepan_unbalanced(df).with_columns(
        (pl.col(WAGEPAN_TIME) - _WAGEPAN_FIRST_YEAR).alias(WAGEPAN_TREND)
    )
