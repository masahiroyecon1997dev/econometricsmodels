"""複数の系統・手法で共有する文字列定数。

各手法のフィクスチャ生成スクリプトに同一のリテラルが散在していたものを集約する。
"""

from __future__ import annotations


def build_formula(y: str, x: list[str]) -> str:
    """被説明変数と説明変数の列名から、リファレンス実装に渡す回帰式を作る。"""
    return f"{y} ~ " + " + ".join(x)


# 合成データセット（x1..x3）共通の回帰式。
SYNTHETIC_FORMULA = "y ~ x1 + x2 + x3"

# 合成データセットの重み列名（WLS 用。`benchmark/linear/datasets.py` が生成）。
WEIGHT_COLUMN_NAME = "weight"

# Wooldridge mroz データセットの説明変数と、Logit/Probit の実データケースの回帰式
# （OLSは線形確率モデルとして同じ回帰式を使う）。
MROZ_X = ["nwifeinc", "educ", "exper", "expersq", "age", "kidslt6", "kidsge6"]
MROZ_FORMULA = build_formula("inlf", MROZ_X)

# Wooldridge apple データセット（Logit/Probit の多クラスター実データケース）。
# `ecolbs`（エコりんごの購入量、連続）を`ecolbs > 0`で2値化した`y`を被説明変数にし、
# 州（`state`、G=49、グループサイズ1〜66）でクラスターする。`y`は`load_apple_adoption`が
# 付与する（Wooldridgeの生データには無い）。
APPLE_X = ["ecoprc", "regprc", "faminc", "hhsize", "educ", "age", "reglbs"]
APPLE_FORMULA = build_formula("y", APPLE_X)
APPLE_CLUSTER = "state"

# Wooldridge happiness データセット（OrderedLogit の実データケース。GSS）。被説明変数は
# `happy`（文字列の3水準）を`load_happiness_ordered`が 1=not too happy・2=pretty happy・
# 3=very happy のコードに直したもの。地域（`region`、G=9）でクラスターする（G > q=6）。
HAPPINESS_X = ["educ", "female", "black", "babies", "preteen", "teens"]
HAPPINESS_CLUSTER = "region"

# Wooldridge beauty データセット（OrderedLogit の実データケース）。被説明変数は外見の評価
# `looks`（1〜5、両端のカテゴリが13・19観測と少ない）。`belavg`・`abvavg`は`looks`から
# 作られた列（looks≤2・looks≥4）で、説明変数に入れると準完全分離になる（分離のエラーパスに使う）。
BEAUTY_X = ["lwage", "educ", "exper", "female", "married", "black", "goodhlth"]

# Wooldridge alcohol データセット（多項ロジットの実データケース。就業状態`status`は
# 1=労働力でない・2=失業・3=就業の順序のないカテゴリ、n=9,822）。個体の識別子や州の列が無いので、
# クラスターのグループには年齢（35群、傾きの数 q=12 より多い）を使う（グループの列を持つ実データでの
# 動作確認で、経済学的な意味は無い）。
ALCOHOL_X = ["unemrate", "age", "educ", "married", "famsize", "white"]
ALCOHOL_CLUSTER = "age"

# Wooldridge mroz データセットの Tobit（Example 17.2）用回帰式。RHS は MROZ_FORMULA と
# 同じで、被説明変数が労働参加ダミー inlf ではなく年間労働時間 hours（0 で左打ち切り、
# 325/753 ≈ 43% が 0）。hours は生スケールのまま使う（engine 側の分離ヒューリスティックが
# 誤発火することは把握済み）。
TOBIT_MROZ_FORMULA = build_formula("hours", MROZ_X)

# Wooldridge wagepan データセット（FEの実データケース、panel-common.md
# 5.4節）の被説明変数・説明変数・エンティティ/時点列。個人賃金パネル
# （N=545人×T=8年、1980-1987、バランスパネル）。educ/black/hisp等の
# 時間不変変数はwithin変換で分散ゼロになりValidationErrorを誘発するため
# 含めない（`fe-spec.md`1章）。expersqのみ採用しexper自体を含めないのは、2-way FE
# （entity+year）だと exper_it = exper_i0 + (year_t - year_0) が
# entity効果+time効果の線形結合と完全に共線（実測でValidationError
# 「zero variance after the within-transformation」を確認済み）になるため
# （1-way単独ならexperも問題なく使えるが、1-way/2-way共通の1回帰式にするため
# 両方から除外する）。
WAGEPAN_Y = "lwage"
WAGEPAN_X = ["married", "union", "expersq"]
WAGEPAN_ENTITY = "nr"
WAGEPAN_TIME = "year"
# 時点トレンド（時点列`year`の複製。時点列そのものは説明変数にできない）の列名。
WAGEPAN_TREND = "yr"
