"""linear系統（OLS/WLS）で共有する定数。

系統横断で共有する定数は`benchmark/common/constants.py`に集約する方針だが、
本ファイルの定数はOLS/WLS固有（IVは対象外）のため、同じ「定数専用ファイルに
集約する」パターンをlinear系統の粒度で踏襲する。

参照値生成スクリプト（`references/statsmodels_ref.py`等）はこのファイルの
定数を消費する側であり、値の定義そのものは置かない。生成スクリプトを
将来編集する際に、テスト側が依存する定数を意図せず壊すリスクを避けるため。
"""

from __future__ import annotations

from benchmark.common.constants import MROZ_X, build_formula

# 数値比較する合成シナリオ（OLS・WLSの主リファレンス（statsmodels）とRクロスチェックの
# 4つのフィクスチャ生成と、テストが共有する。WLSも同じ合成データセットを使う）。
# 片方の手法だけシナリオ・cov_typeを増やすときは、この共有リストを直接編集せず
# `[*NUMERIC_SCENARIOS, "..."]`のように別名で拡張する（全フィクスチャ・テストに波及するため）。
# 完全な多重共線性・scale_varianceは参照実装との数値比較の対象外（testing-policy.md
# 「テストの3系統」参照）。完全な多重共線性はComputationErrorが発生することのみ、
# scale_variance（x1*1e6, x2*1e-3）は失敗せず、単位を揃えたデータと全体F統計量・p値が
# 一致することをテストコード側で確認する（傾き係数の分散の比は倍精度の閾値を超えるが、
# wald_f_testは相関スケール化した行列で判定するため）。
NUMERIC_SCENARIOS = [
    "baseline",
    "small_n",
    "high_variance",
    "heteroskedastic",
    "autocorrelated",
    "moderate_multicollinearity",
    "high_condition_number",
    # scale_variance（x1*1e6, x2*1e-3）より緩いスケール差（x1*1e2, x2*1e-1）の成功パス。
    # faer等の数値計算ライブラリ依存部分の将来の精度リグレッションを検知する
    # （testing-policy.md「テスト用データセット」1.）。
    "scale_variance_mild",
    # n=k+1（自由度1ちょうど）の成功パス。baselineをn=5,k=3でオーバーライドした
    # 専用データ（engine側の`k`は定数項込みでk=4になるため、df_resid=1にはn=5が必要。
    # benchmark/linear/freeze.py参照）。同じx1..x3の列構成のため、他シナリオと同じ
    # 自動フォーミュラ生成に乗る。
    "baseline_df1",
    # 高次元（説明変数k=20、列ごとに0.1〜100倍のスケール差）の成功パス。列数依存バグ
    # （インデックス誤り等）・高kでの数値的頑健性を検証する。x1..x20の列構成のため、
    # 他シナリオと同じ自動フォーミュラ生成に乗る。
    "many_regressors",
    # x1の5%をTukeyの汚染混合モデル（SD20倍）で外れ値に置き換えた成功パス。
    # 少数の高レバレッジ行での数値的頑健性を検証する。
    "outlier_regressor",
]

# OLS・WLSで全シナリオ・全検証に使う`cov_type`（クラスターを除く）。HACは
# autocorrelatedシナリオが本来の目的（他のシナリオでも動くことの確認はできるが、
# 統計的な意味は薄い）。クラスターはシナリオ非依存のため、baselineなど少数の
# ケースで個別に確認する。
COV_TYPES = ["classical", "hc0", "hc1", "hc2", "hc3", "hac"]

# 実データ（Wooldridge）で確認する`cov_type`。実データは横断面データで時系列順が
# 無く、HACは対象外（クラスターは別途個別に確認する）。
NON_HAC_COV_TYPES = [c for c in COV_TYPES if c != "hac"]

# クラスターロバスト共分散Ŝ=(X'X)⁻¹(Σ_g X_g'e_ge_g'X_g)(X'X)⁻¹は(X'X)⁻¹を他の
# cov_type（classical/HC0-3/HAC）と共有するが、この(X'X)⁻¹自体が悪条件・
# 多重共線性シナリオでは数値的に不安定になりうる。他のcov_typeは`COV_TYPES`経由で
# 全シナリオを検証するが、クラスターはシナリオ非依存のためbaselineが中心で、悪条件
# シナリオとの組み合わせはここで追加確認する。均等な疑似グループ（行番号%10）1パターンのみ
# （グルーピングパターン自体の網羅性はbaselineシナリオで確認済みのため重複させない）。
CLUSTER_ILL_CONDITIONED_SCENARIOS = [
    "high_condition_number",
    "moderate_multicollinearity",
]

# include_intercept=False・confidence_level非既定の効果は、シナリオ依存ではなく
# オプションの配線自体の動作確認が目的のため（クラスター同様、testing-policy.md
# 「テスト用データセット」3.）、baselineシナリオのみで全cov_type（`COV_TYPES`+
# cluster）と組み合わせて確認する。0.95（既定）・0.99/0.80（`test_ols_api.py`・
# `test_wls_api.py`の幅の単調性テストで使用済み）とは異なる値として0.90を選ぶ。
CONFIDENCE_LEVEL_NON_DEFAULT = 0.90

# baselineシナリオで、自動選択（`hac_auto_lag(n)`）とは別に明示指定して確認する
# `hac_lags`。0はHC0相当の境界値、1は自動選択値（n=100で4）より小さい最小の
# 非自明なラグ。フィクスチャでは`baseline.hac_lags`の下に文字列キー（"0"・"1"）で置く。
HAC_LAGS_EXPLICIT = [0, 1]

# api・列順系のテスト用の「幅のある」合成データ（`synthetic_baseline_wide.csv`、
# n=100・seed=42・x1..x8）。共有の`dataset`（説明変数2列）では列の取り違えが
# 1通りの入れ替えしか起こり得ず、3列以上が絡むバグ（x3がx5の位置に入る等）を
# 検出できないため、切片を含む9個の真の係数を全て異なる値に離して置く（どの2つも
# 差が0.75以上。標準誤差は約0.1なので、2列の取り違えは標準誤差の7倍以上のずれとして
# 現れる）。符号も混ぜる。列スケールは揃えたまま係数だけを離す（スケール差の検証は
# `many_regressors`が担う）。beta[0]が切片、beta[1:]がx1..x8の係数。
WIDE_K = 8
WIDE_BETA = [1.25, 3.0, -2.5, 2.0, -1.0, 0.5, -3.5, 4.0, -0.25]

# WLSの「説明変数に依存し範囲の広い重み」シナリオ（`synthetic_baseline_wide_regressor_weight.csv`）。
# `synthetic_baseline_wide.csv`の`weight`列だけを`exp(0.5*x1 - 0.5*x2)`に置き換えた
# 凍結データ（乱数は使わない）。heteroskedasticシナリオの重み（`1/sigma_i^2`）は最大/最小が
# 約240倍と広いが`|x1|`にしか依存せず、x1・x2との符号つきの相関は0に近い。この
# シナリオは複数の説明変数（x1・x2）と符号つきで相関し、最大/最小が約35になる重みで、
# 標準誤差・F統計量等の重み付き統計量を確認する。`NUMERIC_SCENARIOS`には入れない
# （OLS・検定系など重みを使わない手法のフィクスチャに波及させないため）。
REGRESSOR_WEIGHT_COEFS = (0.5, -0.5)
WLS_REGRESSOR_WEIGHT_DATASET = "baseline_wide_regressor_weight"

# WLSの「極端な重み」シナリオ（`with_extreme_weight`）。baseline（n=既定、k=3）の`weight`列だけを
# 1e-3〜1e3に振った専用データ。説明変数とは無関係に決まる（乱数を使わない）。
EXTREME_WEIGHT_ORDERS = 3.0
WLS_EXTREME_WEIGHT_DATASET = "baseline_extreme_weight"

# predict()のout-of-sample新規データ（x1/x2/x3、baselineシナリオのみ）。
# 学習データの実現値とは無関係に、値域内で手で選んだ値。主リファレンス
# （statsmodels、`generate_ols_fixtures.py`）とクロスチェック（R、
# `generate_ols_crosscheck_fixtures.py`）の両フィクスチャ生成が同じ新規データを
# 参照することで、同一のout-of-sample predict()を独立に検証できる。
# predict(new_data)の列名マッチング
# （列順は問わない）も合わせて確認するため、テスト側ではx3/x1/x2の順に
# 並べ替えて渡す想定。
PREDICT_NEW_DATA: dict[str, list] = {
    "x1": [1.0, -1.0, 0.0, 2.5, -2.0],
    "x2": [0.5, -0.5, 2.0, -1.5, 0.0],
    "x3": [0, 1, 2, 0, 1],
}

# WLSの`augment(new_data=..., interval="prediction")`が`PREDICT_NEW_DATA`の各行に使う
# 新規観測の重み（`weight`列）。新規観測の誤差分散が`sigma^2 / w0`になるので、1を挟んで
# 大小に振る（重みの向きの取り違えを検出するため）。クロスチェック（R、
# `predict.lm(weights=)`）のフィクスチャ生成と、テストが同じ値を参照する。
PREDICT_NEW_WEIGHT: list[float] = [1.0, 0.5, 2.0, 1.5, 4.0]

# `augment(interval=...)`のクロスチェックで確かめる信頼水準。`fit()`の既定（0.95）と
# 非既定の値（`confidence_level`の指定が効くことの確認）。非既定の水準は
# baselineシナリオだけで確かめ、他のシナリオは既定の水準だけ。
PREDICT_INTERVAL_LEVEL_DEFAULT = 0.95
PREDICT_INTERVAL_LEVEL_NON_DEFAULT = 0.9

# OLSのWooldridge実データ（横断面）: データセット名 -> (被説明変数, 説明変数)。
# 主リファレンス（statsmodels）とRクロスチェックのフィクスチャ生成と、テストが同じ定義を
# 参照する。
# mrozは被説明変数がinlf（0/1）の線形確率モデル（Logit/Probitと同じ回帰式）で、誤差の
# 分散がxに依存するため構造的に不均一分散になり、classicalとHC0-3の差が大きく出る。
# HACは横断面データのため対象外。クラスターは自然なカテゴリ列が無い（mrozの`city`はG=2で
# G<=qのため弾かれる）ため、wage1の地域ダミーから作る列だけで別に確認する。
WOOLDRIDGE_CASES: dict[str, tuple[str, list[str]]] = {
    "wage1": ("lwage", ["educ", "exper", "tenure"]),
    "gpa2": ("colgpa", ["sat", "hsperc", "tothrs"]),
    "mroz": ("inlf", MROZ_X),
}
# HACの実データ（時系列、年次昇順でn=38）。行順をそのまま時間順として使う。
WOOLDRIDGE_HAC_CASES: dict[str, tuple[str, list[str]]] = {
    "prminwge": ("lprepop", ["lmincov", "lusgnp"]),
}
# リファレンス実装に渡す回帰式（上の2つから作る）。
WOOLDRIDGE_FORMULAS = {
    name: build_formula(y, x) for name, (y, x) in WOOLDRIDGE_CASES.items()
}
WOOLDRIDGE_HAC_FORMULAS = {
    name: build_formula(y, x) for name, (y, x) in WOOLDRIDGE_HAC_CASES.items()
}

# White検定（`OLSResults.white_test()`）のベンチマーク対象。主リファレンス
# （statsmodels、`generate_ols_white_fixtures.py`）とクロスチェック（R、
# `generate_ols_white_crosscheck_fixtures.py`）の両フィクスチャ生成と、テストが
# 同じケース定義を参照する。
#
# 合成データ: `NUMERIC_SCENARIOS`のうち補助回帰が成立するもの＋説明変数1個の
# `baseline_k1`（交差項が空になる最小ケース）。`baseline_df1`（n=5）は補助回帰の列数
# （定数込み10列）に対して観測数が足りず`ValidationError`になるため含めない（エラーパス
# として`test_ols_white.py`で確認する）。`scale_variance`・`perfect_multicollinearity`は
# 元の`fit()`が`ComputationError`になるため対象外。
WHITE_SYNTHETIC_SCENARIOS = [
    "baseline",
    "baseline_k1",
    *(s for s in NUMERIC_SCENARIOS if s not in ("baseline", "baseline_df1")),
]

# Wooldridge実データ: ケース名 -> (データセット名, 回帰式)。`wage1_dummies`は
# ダミー変数（female, married）を含み、補助回帰でダミーの二乗が元のダミーと
# 同一の列になる（重複列を除きランクに基づく自由度を使う挙動の実データでの確認）。
# `wage1_polynomial`は利用者が二乗列（expersq・tenursq）をモデルに入れたケースで、補助回帰の
# `exper^2`・`tenure^2`がそれらと重複する（多項式回帰という最も典型的な使い方）。
# `wage1_region`は排他的な地域ダミー（northcen・south・west）で、ダミー同士の積が全て0に
# なる（定数列として除かれる）。`mroz`は線形確率モデル（被説明変数が0/1で、誤差の分散がxに
# 依存する）で、モデルに入っている`expersq`と補助回帰の`exper^2`が重複する。
_DIAGNOSTIC_WOOLDRIDGE_CASES: dict[str, tuple[str, str]] = {
    "wage1": ("wage1", WOOLDRIDGE_FORMULAS["wage1"]),
    "gpa2": ("gpa2", WOOLDRIDGE_FORMULAS["gpa2"]),
    "wage1_dummies": (
        "wage1",
        "lwage ~ educ + exper + tenure + female + married",
    ),
    "wage1_polynomial": (
        "wage1",
        "lwage ~ educ + exper + expersq + tenure + tenursq",
    ),
    "wage1_region": (
        "wage1",
        "lwage ~ educ + exper + northcen + south + west",
    ),
    "mroz": ("mroz", WOOLDRIDGE_FORMULAS["mroz"]),
}

# White検定は上に`401ksubs_polynomial`を足す。`incsq`が保存時に丸められていて、補助回帰の
# `inc^2`が`incsq`とほぼ従属になる実データ（Jarque-Bera・RESETには関係しないので、
# 共有の`_DIAGNOSTIC_WOOLDRIDGE_CASES`ではなくWhiteだけに足す）。
WHITE_WOOLDRIDGE_CASES: dict[str, tuple[str, str]] = {
    **_DIAGNOSTIC_WOOLDRIDGE_CASES,
    "401ksubs_polynomial": (
        "401ksubs",
        "nettfa ~ inc + incsq + age + agesq + male + e401k",
    ),
}

# 補助回帰の項のうち、他の項とほぼ従属（重複ではない）になるためRの`lm`がエイリアスにする項。
# statsmodelsの`het_white`はこの項も残すので、主リファレンスの照合は、この項を除いた補助回帰を
# `OLS`で当てはめて行う（Rと同じ項の集合）。`401ksubs`の`incsq`は保存時に丸められていて
# `inc^2`と最大で相対6e-8違い、`inc^2`が`incsq`とほぼ従属になる。
WHITE_NEAR_DEPENDENT_TERMS: dict[str, list[str]] = {
    "401ksubs_polynomial": ["inc^2"],
}

# Breusch-Godfrey検定（`OLSResults.breusch_godfrey_test()`）のベンチマーク対象。主リファレンス
# （statsmodels、`generate_ols_breusch_godfrey_fixtures.py`）とクロスチェック（R、
# `generate_ols_breusch_godfrey_crosscheck_fixtures.py`）の両フィクスチャ生成と、テストが
# 同じケース定義を参照する。
#
# 合成データには時間列が無いため、行順を時間順として扱う（テスト側は`with_row_time`で時間列を足す）。
# シナリオはWhite検定と同じ（`baseline_df1`はn=5でラグ付き補助回帰に足りない）。
BG_SYNTHETIC_SCENARIOS = WHITE_SYNTHETIC_SCENARIOS
BG_NLAGS = [1, 4]
# 観測数の境界（`n = k + nlags + 1`、F検定の`df_denom = 1`）の成功パス。`small_n`（n=20、
# k=4）で`nlags=15`が境界になる。ラグ次数が観測数に迫る場合の0埋めと自由度の数え方を、
# statsmodels・Rの両方と照合する。
BG_NLAGS_BOUNDARY = {"small_n": 15}


def bg_nlags(scenario: str) -> list[int]:
    """シナリオごとのラグ次数のリスト（共通の`BG_NLAGS`＋境界ケースがあればそれ）。"""
    return [
        *BG_NLAGS,
        *(
            [BG_NLAGS_BOUNDARY[scenario]]
            if scenario in BG_NLAGS_BOUNDARY
            else []
        ),
    ]


# 切片なしのモデル。statsmodelsは切片なしのモデルでだけ補助回帰に定数を足すため定義が
# 異なり（R・Greeneは足さない）、Rのみで照合する。
BG_NO_INTERCEPT_SCENARIOS = ["baseline", "autocorrelated"]

# Wooldridge実データ（時系列）: ケース名 -> (データセット名, 回帰式, 時間列)。
# `phillips`は1948〜2003年の失業率とインフレ率で、自己相関のある実データ。
BG_WOOLDRIDGE_CASES: dict[str, tuple[str, str, str]] = {
    "phillips": ("phillips", "inf ~ unem", "year"),
}

# Jarque-Bera検定（`OLSResults.jarque_bera_test()`）のベンチマーク対象。主リファレンス
# （statsmodels、`generate_ols_jarque_bera_fixtures.py`）とクロスチェック（R、
# `generate_ols_jarque_bera_crosscheck_fixtures.py`）の両フィクスチャ生成と、テストが
# 同じケース定義を参照する。残差だけから計算するので、補助回帰の列数を気にする必要がなく、
# 観測数がぎりぎりの`baseline_df1`（n=5）も含める。Wooldridge実データはWhite検定と同じ
# （`mroz`は被説明変数が0/1で残差が強く非正規、`wage1`は水準で右に歪む）。
JB_SYNTHETIC_SCENARIOS = [*WHITE_SYNTHETIC_SCENARIOS, "baseline_df1"]
JB_WOOLDRIDGE_CASES = _DIAGNOSTIC_WOOLDRIDGE_CASES
# 切片なしのモデル（残差の平均が0とは限らず、平均で中心化する定義の確認になる）。
JB_NO_INTERCEPT_SCENARIOS = ["baseline", "autocorrelated"]

# RESET検定（`OLSResults.reset_test()`）のベンチマーク対象。主リファレンス（statsmodels
# `linear_reset`、`generate_ols_reset_fixtures.py`）とクロスチェック（R、
# `generate_ols_reset_crosscheck_fixtures.py`）の両フィクスチャ生成と、テストが同じケース定義を
# 参照する。
#
# 合成データ: White検定と同じシナリオを既定の冪`(2, 3)`で検定する（`baseline_df1`はn=5で、
# 説明変数3つ＋定数＋冪2つに観測数が足りず`ValidationError`になるため含めない）。`baseline`は
# 冪の組を変えたケース（1つだけ・連続でない冪・3つ以上）、切片なしのモデルでも検定する
# （冪が連続でない冪では、Rの`resettest`が切片ありのモデルの当てはめ値を中心化するため
# statsmodelsとずれる。Rのクロスチェックは当てはめ値の冪を足した`lm`に`anova`をかける形で
# 照合し、`resettest`は`2:3`の参考値として別に残す）。
RESET_DEFAULT_POWERS = (2, 3)
RESET_SYNTHETIC_CASES: dict[str, dict] = {
    **{
        scenario: {
            "scenario": scenario,
            "powers": RESET_DEFAULT_POWERS,
            "include_intercept": True,
        }
        for scenario in WHITE_SYNTHETIC_SCENARIOS
    },
    "baseline_power_2": {
        "scenario": "baseline",
        "powers": (2,),
        "include_intercept": True,
    },
    "baseline_powers_2_4": {
        "scenario": "baseline",
        "powers": (2, 4),
        "include_intercept": True,
    },
    "baseline_powers_3_4_5": {
        "scenario": "baseline",
        "powers": (3, 4, 5),
        "include_intercept": True,
    },
    "baseline_powers_2_3_4": {
        "scenario": "baseline",
        "powers": (2, 3, 4),
        "include_intercept": True,
    },
    "baseline_no_intercept": {
        "scenario": "baseline",
        "powers": RESET_DEFAULT_POWERS,
        "include_intercept": False,
    },
    "autocorrelated_no_intercept": {
        "scenario": "autocorrelated",
        "powers": RESET_DEFAULT_POWERS,
        "include_intercept": False,
    },
}
# Wooldridge実データ（既定の冪）。White検定と同じケース。
RESET_WOOLDRIDGE_CASES = _DIAGNOSTIC_WOOLDRIDGE_CASES

# Breusch-Pagan検定（`OLSResults.breusch_pagan_test()`）のベンチマーク対象。主リファレンス
# （statsmodels、`generate_ols_breusch_pagan_fixtures.py`）とクロスチェック（R、
# `generate_ols_breusch_pagan_crosscheck_fixtures.py`）の両フィクスチャ生成と、テストが
# 同じケース定義を参照する。
#
# ケースのキー: `scenario`（合成データのシナリオ）または`dataset`+`formula`
# （Wooldridge）、`x`（モデルの説明変数。省略すると`y`・`weight`以外の全列）、
# `variables`（不均一分散の変数`Z`。省略するとモデルの`x`）、`include_intercept`
# （既定True）、`extra_columns`（定数列`one`・`x1`の複製`x1_copy`・`x1`の絶対値`abs_x1`・`x1`とほぼ従属な`x1_near`を足す）、
# `reference_variables`（statsmodelsに渡す`Z`。省略すると`variables`。statsmodelsの
# `het_breuschpagan`はLMのp値の自由度を列数-1で数え、列のランクを見ないため、定数・重複列を
# 含むケースでは除いた後の列を渡す。ほぼ従属な列も同じ。落とす挙動そのものはRと照合する）。
#
# 合成データ: 既定（`Z`＝モデルのx）は`NUMERIC_SCENARIOS`のうち補助回帰が成立するもの
# （White検定と同じ。`baseline_df1`はn=5で`q=3`のため`n = q + 2`、`df_denom = 1`の成功パスに
# なる〔White検定では補助回帰の列数が足りず対象外〕）。`baseline`は`Z`をモデルの一部・
# モデル外の列にしたケース、切片なし、定数列・重複列を含むケースも持つ。`heteroskedastic`は
# 誤差分散が`|x1|`に比例して増え`x1`には対称なため、`Z`をモデルのxにすると棄却されない。
# `Z = |x1|`のケースで検定が実際に棄却する経路（裾のp値）を確認する。
BP_SYNTHETIC_CASES: dict[str, dict] = {
    **{
        scenario: {"scenario": scenario}
        for scenario in WHITE_SYNTHETIC_SCENARIOS
    },
    "baseline_df1": {"scenario": "baseline_df1"},
    "heteroskedastic_abs_x1": {
        "scenario": "heteroskedastic",
        "extra_columns": True,
        "variables": ["abs_x1"],
    },
    "heteroskedastic_no_intercept": {
        "scenario": "heteroskedastic",
        "include_intercept": False,
    },
    "baseline_subset": {"scenario": "baseline", "variables": ["x1"]},
    "baseline_outside_model": {
        "scenario": "baseline",
        "x": ["x1"],
        "variables": ["x2", "x3"],
    },
    "baseline_no_intercept": {
        "scenario": "baseline",
        "include_intercept": False,
    },
    "baseline_no_intercept_outside_model": {
        "scenario": "baseline",
        "x": ["x1"],
        "variables": ["x2", "x3"],
        "include_intercept": False,
    },
    "baseline_constant_and_duplicate": {
        "scenario": "baseline",
        "extra_columns": True,
        "variables": ["one", "x1", "x2", "x1_copy"],
        "reference_variables": ["x1", "x2"],
    },
    # `x1`にほぼ従属な列（`x1_near`、相対1e-9の変動）を含む`Z`。Rは`lm`の許容誤差（1e-7）で
    # エイリアスにし、本実装も列順で後ろの`x1_near`を除く。statsmodelsの`het_breuschpagan`は
    # 残すので、除いた後の列を渡す。
    "baseline_near_dependent": {
        "scenario": "baseline",
        "extra_columns": True,
        "variables": ["x1", "x2", "x1_near"],
        "reference_variables": ["x1", "x2"],
    },
}

# Wooldridge実データ。`hprice1`・`hprice1_log`は教科書（Wooldridge, Introductory
# Econometrics, 例8.4）の住宅価格モデルで、価格の水準では不均一分散が強く（LM≈14.09）、
# 対数にすると弱まる（LM≈4.22）。`wage1_outside_model`はモデルに入れていない列（`tenure`・
# `female`）を`Z`にするケース。`mroz`は線形確率モデル（被説明変数が0/1で、誤差の分散がxに
# 依存する）。
BP_WOOLDRIDGE_CASES: dict[str, dict] = {
    "hprice1": {
        "dataset": "hprice1",
        "formula": "price ~ lotsize + sqrft + bdrms",
    },
    "hprice1_log": {
        "dataset": "hprice1",
        "formula": "lprice ~ llotsize + lsqrft + bdrms",
    },
    "wage1": {"dataset": "wage1", "formula": WOOLDRIDGE_FORMULAS["wage1"]},
    "wage1_outside_model": {
        "dataset": "wage1",
        "formula": "lwage ~ educ + exper",
        "variables": ["tenure", "female"],
    },
    "mroz": {"dataset": "mroz", "formula": WOOLDRIDGE_FORMULAS["mroz"]},
}

# Durbin-Watson検定（`OLSResults.durbin_watson_test()`）のベンチマーク対象。主リファレンス
# （statsmodels `durbin_watson`、統計量のみ。`generate_ols_durbin_watson_fixtures.py`）と
# クロスチェック（R `lmtest::dwtest`、p値も。`generate_ols_durbin_watson_crosscheck_fixtures.py`）
# の両フィクスチャ生成と、テストが同じケース定義を参照する。合成データは行順を時間順として、
# `wooldridge.phillips`は`year`昇順に並べた時系列として扱う。
DW_SYNTHETIC_SCENARIOS = BG_SYNTHETIC_SCENARIOS
DW_NO_INTERCEPT_SCENARIOS = ["baseline", "autocorrelated"]
DW_WOOLDRIDGE_CASES = BG_WOOLDRIDGE_CASES


# ── WLSの事後診断（`WLSResults.white_test()`等。重み付き残差`sqrt(w)*u`で検定する） ──
# 主リファレンス（statsmodels）とRクロスチェックの生成スクリプトと、テストが同じ定義を参照する。
# 合成データは、OLSのWhite検定のシナリオに、重みが説明変数に依存し範囲が広いシナリオと極端な重み
# のシナリオを足したもの。`weight`列を重みに使う。切片なしは`baseline`と、重みが説明変数に依存する
# シナリオ。Breusch-Godfrey・Durbin-Watsonは行順を時間順とみなす（合成データは行順がそのまま時間順）。
WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS = [
    *WHITE_SYNTHETIC_SCENARIOS,
    WLS_REGRESSOR_WEIGHT_DATASET,
    WLS_EXTREME_WEIGHT_DATASET,
]
WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS = [
    "baseline",
    WLS_REGRESSOR_WEIGHT_DATASET,
]
# Breusch-Godfreyのラグ次数。
WLS_DIAGNOSTIC_NLAGS = [1, 4]
# Wooldridge実データ: ケース名 -> (データセット, 式)。重みは`1 / inc`（`WLS`の実データテストと同じ
# `inv_inc`、`fsize == 1`に絞る）。横断面なので、Breusch-Godfrey・Durbin-Watsonは行順を時間順と
# みなした数値の照合に留まる（検定としての意味は無い）。Durbin-Watsonは`n`が大きいので
# 正規近似（`method="normal"`）だけを照合する（厳密なp値は`O(n^3)`）。
WLS_DIAGNOSTIC_WOOLDRIDGE_CASES: dict[str, tuple[str, str]] = {
    "401ksubs": (
        "401ksubs",
        "nettfa ~ inc + age + male + e401k",
    ),
    # Wooldridge Example 8.5・8.6と同じ変数構成。`incsq`が保存時に丸められていて補助回帰の
    # `inc^2`が`incsq`とほぼ従属になる（Whiteで除かれる。`WHITE_NEAR_DEPENDENT_TERMS`）。
    "401ksubs_polynomial": (
        "401ksubs",
        "nettfa ~ inc + incsq + age + agesq + male + e401k",
    ),
}

# Durbin-Watsonの厳密なp値（`O(n^3)`）を照合する観測数の上限。これを超えるケース（実データ）は
# 正規近似だけを照合する。
WLS_DIAGNOSTIC_DW_EXACT_MAX_N = 1000

# 切片なしのケースの名前に付ける接尾辞（`<シナリオ>_no_intercept`）。
WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX = "_no_intercept"

# 既定以外のオプションの照合。
# - `breusch_pagan_test(variables=...)`: 補助回帰の説明変数を指定する。合成データは、モデルに無い列
#   `z_extra`・`z_extra2`（`with_wls_diagnostic_extra_column`）だけ、モデルの列との組合せ、全説明変数の
#   並べ替え。Wooldridge実データは、モデルに無い実列`marr`だけと、モデルの列`inc`との組合せ。補助変数に
#   重みを掛けないことを確かめるため、重みが一定でないケースで比べる。
# - `reset_test(powers=...)`: 既定の`(2, 3)`と異なる冪（検定する項の数・連続でない冪も含む）。
WLS_DIAGNOSTIC_EXTRA_COLUMN = "z_extra"
WLS_DIAGNOSTIC_EXTRA_COLUMN_2 = "z_extra2"
WLS_DIAGNOSTIC_BP_SYNTHETIC_SET_NAMES = [
    "outside",
    "mixed",
    "two_outside",
    "reordered_all",
]
WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS = {
    "outside": ["marr"],
    "mixed": ["inc", "marr"],
}
WLS_DIAGNOSTIC_RESET_EXTRA_POWERS = [(2,), (2, 4), (2, 3, 4)]


def wls_diagnostic_bp_variable_sets(x_cols: list[str]) -> dict[str, list[str]]:
    """合成データのケースの`breusch_pagan_test(variables=...)`に渡す列の組（名前 -> 列名）。

    Args:
        x_cols: モデルの説明変数（`x1`...）。

    Returns:
        `WLS_DIAGNOSTIC_BP_SYNTHETIC_SET_NAMES`をキーとする辞書。
    """
    return {
        "outside": [WLS_DIAGNOSTIC_EXTRA_COLUMN],
        "mixed": [x_cols[0], WLS_DIAGNOSTIC_EXTRA_COLUMN],
        "two_outside": [
            WLS_DIAGNOSTIC_EXTRA_COLUMN,
            WLS_DIAGNOSTIC_EXTRA_COLUMN_2,
        ],
        "reordered_all": list(reversed(x_cols)),
    }


def wls_diagnostic_synthetic_cases() -> list[str]:
    """WLSの事後診断の合成データのケース名（シナリオ名と、切片なしの`<シナリオ>_no_intercept`）。

    フィクスチャのキーと、テストのパラメータ化が同じ並びを使う。
    """
    return [
        *WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS,
        *(
            f"{scenario}{WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX}"
            for scenario in WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS
        ),
    ]
