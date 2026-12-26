"""linear系統（OLS/WLS）テスト用の合成データセット生成スクリプト。

`.claude/rules/testing-policy.md` で定めるデータセットバリエーション（小標本、
高分散、不均一分散、自己相関、多重共線性、スケール差・高条件数等の境界値・
悪条件ケース）を持つデータを生成する。

系統非依存のクラスターラベル生成（`imbalanced_cluster_groups`）は
`benchmark/common/`へ分離した（他系統からも使われるため）。凍結（CSV固定）は
`benchmark/linear/freeze.py`が担当する。実データ（401ksubs）に疑似グループ列を
足す補助関数（`add_age_bin`）と、検定ケースの補助関数もここに置く。

使用例:
    from benchmark.linear.datasets import generate_linear_dataset

    df, true_beta = generate_linear_dataset("heteroskedastic", n=500, seed=42)
    # df の列: y, x1, x2, x3, weight
    df.write_csv("heteroskedastic.csv")  # Rベンチマーク用にCSV出力する場合
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from benchmark.common import (
    apply_perfect_multicollinearity,
    correlated_design_matrix,
    linear_predictor,
    validate_choice,
)
from benchmark.common.dgp_constants import (
    AUTOCORRELATED_RHO,
    HETEROSKEDASTIC_SIGMA_BASE,
    HETEROSKEDASTIC_SIGMA_SLOPE,
    SCALE_VARIANCE_X1_SCALE,
    SCALE_VARIANCE_X2_SCALE,
)
from benchmark.linear.constants import (
    WLS_DIAGNOSTIC_EXTRA_COLUMN,
    WLS_DIAGNOSTIC_EXTRA_COLUMN_2,
)

SCENARIOS = [
    "baseline",
    "small_n",
    "high_variance",
    "heteroskedastic",
    "autocorrelated",
    "moderate_multicollinearity",
    "perfect_multicollinearity",
    "scale_variance",
    "scale_variance_mild",
    "high_condition_number",
    "many_regressors",
    "outlier_regressor",
]

# `SCENARIOS`のうち、リファレンス実装との数値比較の対象にしないもの（エラーの発生確認や、
# 単位を揃えたデータとの一致の確認に使う。数値比較する一覧は`constants.NUMERIC_SCENARIOS`）。
ERROR_PATH_SCENARIOS = ["perfect_multicollinearity", "scale_variance"]

# many_regressorsシナリオで固定する説明変数の数（実務でのミクロ計量の
# 上限規模を想定した値）。
MANY_REGRESSORS_K = 20

# many_regressorsシナリオで列ごとに持たせるスケール差の範囲（log10、
# 0.1〜100倍の3桁）。scale_variance_mild（2列限定、1e3差）と同じ発想を
# 列全体に広げたもの。誤差項の分布・構造は変えない
# （1シナリオ=1構造的特徴という既存方針を踏襲。外れ値・裾の重い分布は
# 別シナリオとして検討する）。
_MANY_REGRESSORS_LOG_SCALE_RANGE = (-1.0, 2.0)

# outlier_regressorシナリオでx1に混入させる外れ値（Tukeyの汚染混合モデル、
# (1-p)*N(0,1) + p*N(0,scale^2)）。列全体をスケールする（many_regressors・
# scale_variance系）のとは異なり、少数の観測だけが極端な値を持つ設計行列
# （高レバレッジ行）での数値的頑健性を検証する。誤差項の分布は変えない
# （1シナリオ=1構造的特徴という既存方針を踏襲）。
# n=500・seed 0〜199で実測（ComputationErrorなし、statsmodelsと
# 最大相対誤差5e-13で一致、条件数は概ね3〜7で健全）。
_OUTLIER_REGRESSOR_CONTAM_PROB = 0.05
_OUTLIER_REGRESSOR_CONTAM_SCALE = 20.0


def with_wage1_region(df: pl.DataFrame) -> pl.DataFrame:
    """Wooldridge wage1に、地域ダミー（`northcen`・`south`・`west`）から作った
    実カテゴリ列`region`（文字列、いずれも0の行は`northeast`の4グループ、不均衡サイズ）を
    足す。実データでのクラスターロバストSEのグループ列として、フィクスチャ生成と
    テストが共有する。
    """
    return df.with_columns(
        pl.when(pl.col("northcen") == 1)
        .then(pl.lit("northcen"))
        .when(pl.col("south") == 1)
        .then(pl.lit("south"))
        .when(pl.col("west") == 1)
        .then(pl.lit("west"))
        .otherwise(pl.lit("northeast"))
        .alias("region")
    )


def _require_min_k(scenario: str, k: int, minimum: int) -> None:
    """シナリオが要求する`k`（説明変数の数）の下限を満たさなければ`ValueError`。"""
    if k < minimum:
        raise ValueError(f"{scenario} requires k >= {minimum}")


def generate_linear_dataset(
    scenario: str,
    n: int = 500,
    k: int = 3,
    seed: int = 42,
    beta: np.ndarray | None = None,
) -> tuple[pl.DataFrame, np.ndarray]:
    """指定シナリオに沿った合成データセットを生成する。

    Args:
        scenario: SCENARIOSのいずれか。
        n: サンプルサイズ（"small_n"シナリオでは20に強制される）。
        k: 説明変数の数（x1..xk）。"perfect_multicollinearity"はk>=3が必要。
            "many_regressors"では`MANY_REGRESSORS_K`（20）に強制される。
        seed: 乱数シード（再現性のため固定する）。
        beta: 真の係数ベクトル（切片含む、長さk+1）。Noneならランダムに生成。

    Returns:
        (df, true_beta) のタプル。
        df は列 y, x1..xk, weight を持つpolars DataFrame。
        weight はWLSテスト用（heteroskedasticシナリオでは分散の逆数に近い値、
        それ以外は0.5〜1.5の一様乱数）。

    Raises:
        ValueError: 未知のscenario、またはk不足の場合。
    """
    validate_choice(scenario, SCENARIOS, "scenario")

    rng = np.random.default_rng(seed)

    if scenario == "small_n":
        n = 20

    if scenario == "many_regressors":
        k = MANY_REGRESSORS_K

    if beta is None:
        if scenario == "many_regressors":
            # 列取り違えバグを検出しやすくするため、係数の絶対値を列ごとに
            # 意図的にずらす（隣接インデックス間で最低0.5の間隔を保証）。
            magnitudes = 1.0 + 0.5 * np.arange(k)
            signs = rng.choice([-1.0, 1.0], size=k)
            beta = np.concatenate(([rng.uniform(-3, 3)], signs * magnitudes))
        else:
            beta = rng.uniform(-3, 3, size=k + 1)  # beta[0] = intercept

    # --- 説明変数 ---
    if scenario in ("moderate_multicollinearity", "high_condition_number"):
        _require_min_k(scenario, k, 2)
    X = correlated_design_matrix(rng, scenario, n, k)

    if scenario == "many_regressors":
        # 列ごとに分散（スケール）を大きくばらつかせる（0.1〜100倍、3桁の
        # スケール差）。高次元での数値的頑健性（faerのcol_piv_qr等）を
        # 検証する成功パス。
        col_scales = np.logspace(*_MANY_REGRESSORS_LOG_SCALE_RANGE, k)
        X = X * col_scales

    if scenario == "perfect_multicollinearity":
        _require_min_k(scenario, k, 3)
        apply_perfect_multicollinearity(X)

    if scenario == "scale_variance":
        _require_min_k(scenario, k, 2)
        # 変数間のスケールが極端に異なるケース（x1は10^6オーダー、
        # x2は10^-3オーダー）。傾き係数の同時共分散部分行列の条件数が
        # 倍精度の限界を超え、全cov_typeで数値的に特異になる
        # （ComputationErrorパス専用、数値比較の対象外）。
        X[:, 0] *= SCALE_VARIANCE_X1_SCALE
        X[:, 1] *= SCALE_VARIANCE_X2_SCALE

    if scenario == "scale_variance_mild":
        _require_min_k(scenario, k, 2)
        # scale_varianceより緩いスケール差（x1は10^2オーダー、x2は10^-1
        # オーダー、スケール比1e3程度）。条件数は倍精度の限界より十分低く
        # 成功パスになるため、faer等の数値計算ライブラリ依存部分の将来の
        # 精度リグレッションを検知する成功パスケースとして使う
        # （testing-policy.md「テスト用データセット」1.）。
        X[:, 0] *= 1e2
        X[:, 1] *= 1e-1

    if scenario == "outlier_regressor":
        # x1の一部（5%）だけをTukeyの汚染混合モデルで外れ値に置き換える
        # （SD20倍、少数の高レバレッジ行）。列全体のスケールを変える
        # many_regressors/scale_variance系とは異なる軸の悪条件シナリオ。
        is_outlier = rng.uniform(size=n) < _OUTLIER_REGRESSOR_CONTAM_PROB
        outlier_vals = rng.normal(0.0, _OUTLIER_REGRESSOR_CONTAM_SCALE, size=n)
        X[:, 0] = np.where(is_outlier, outlier_vals, X[:, 0])

    # --- 誤差項 ---
    sigma_i = None  # heteroskedasticの場合のみ使用（weight算出に流用）
    if scenario == "high_variance":
        errors = rng.normal(0, 10.0, size=n)
    elif scenario == "heteroskedastic":
        sigma_i = (
            HETEROSKEDASTIC_SIGMA_BASE
            + HETEROSKEDASTIC_SIGMA_SLOPE * np.abs(X[:, 0])
        )  # 分散がx1に依存
        errors = rng.normal(0, 1, size=n) * sigma_i
    elif scenario == "autocorrelated":
        rho = AUTOCORRELATED_RHO  # AR(1): e_t = rho * e_{t-1} + u_t
        u = rng.normal(0, 1, size=n)
        errors = np.zeros(n)
        errors[0] = u[0]
        for t in range(1, n):
            errors[t] = rho * errors[t - 1] + u[t]
    else:
        errors = rng.normal(0, 1.0, size=n)

    y = linear_predictor(X, beta) + errors

    weight = (
        (1.0 / (sigma_i**2))
        if sigma_i is not None
        else rng.uniform(0.5, 1.5, size=n)
    )

    data: dict[str, np.ndarray] = {"y": y}
    for j in range(k):
        data[f"x{j + 1}"] = X[:, j]
    data["weight"] = weight

    return pl.DataFrame(data), beta


if __name__ == "__main__":
    from benchmark.common import preview_dataset

    scenario_arg = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    preview_dataset(scenario_arg, generate_linear_dataset)


def with_regressor_weight(
    df: pl.DataFrame, coefs: tuple[float, ...]
) -> pl.DataFrame:
    """`weight`列を`exp(coefs[0]*x1 + coefs[1]*x2 + ...)`に置き換える。

    WLSの「説明変数に依存し範囲の広い重み」シナリオ用。乱数を使わないので、
    元のデータ（`y`・`x1..xk`）は変わらない。重みは常に正になる。

    Args:
        df: `generate_linear_dataset()`の出力（`weight`と`x1..`を持つ）。
        coefs: `x1`から順に掛ける係数。

    Returns:
        `weight`だけを置き換えたDataFrame（列順は元のまま）。
    """
    index = sum(
        (c * pl.col(f"x{j + 1}") for j, c in enumerate(coefs)),
        start=pl.lit(0.0),
    )
    return df.with_columns(index.exp().alias("weight"))


def with_extreme_weight(df: pl.DataFrame, orders: float = 3.0) -> pl.DataFrame:
    """`weight`列を`10 ** (orders * sin(0.7 * i))`（`i`は行番号）に置き換える。

    WLSの「極端な重み」シナリオ用。重みは`10**-orders`から`10**orders`の範囲（既定で
    1e-3〜1e3）を行ごとに行き来し、説明変数とは無関係に決まる。乱数を使わないので、
    元のデータ（`y`・`x1..xk`）は変わらない。重みは常に正になる。

    Args:
        df: `generate_linear_dataset()`の出力。
        orders: 重みの桁数（常用対数の振幅）。

    Returns:
        `weight`だけを置き換えたDataFrame（列順は元のまま）。
    """
    row = pl.int_range(pl.len()).cast(pl.Float64)
    exponent = orders * (0.7 * row).sin() * math.log(10.0)
    return df.with_columns(exponent.exp().alias("weight"))


def with_wls_diagnostic_extra_column(df: pl.DataFrame) -> pl.DataFrame:
    """WLSの事後診断の`variables=`の照合用に、モデルに無い列`z_extra`・`z_extra2`を足す。

    行番号だけから決まる決定的な値（`[-0.5, 0.5)`の擬似乱数風の2列。法が異なり互いに独立に見える）で、
    乱数も凍結データも使わない
    （生成スクリプトとテストが同じ式で作る）。重みや説明変数とは無関係な値なので、補助回帰に
    重みを掛けて渡すと統計量が変わる。

    Args:
        df: 合成データ。

    Returns:
        `z_extra`・`z_extra2`列を末尾に足したDataFrame。
    """
    row = pl.int_range(pl.len())
    z = ((row * 37 + 11) % 97).cast(pl.Float64) / 97.0 - 0.5
    z2 = ((row * 53 + 7) % 89).cast(pl.Float64) / 89.0 - 0.5
    return df.with_columns(
        z.alias(WLS_DIAGNOSTIC_EXTRA_COLUMN),
        z2.alias(WLS_DIAGNOSTIC_EXTRA_COLUMN_2),
    )


def wls_diagnostic_wooldridge_frame(dataset: str) -> pl.DataFrame:
    """WLSの事後診断ベンチマーク用のWooldridge実データ（重みの列`weight`を足したもの）。

    生成スクリプト（statsmodels・R）とテストが同じ式で作る（Wooldridgeのデータは
    CSVとして固定しない）。`401ksubs`は世帯人数1（`fsize == 1`）に絞り、`weight = 1 / inc`
    （`WLS`の実データのテストと同じ重み）にする。

    Args:
        dataset: Wooldridgeのデータセット名。

    Returns:
        元の列に`weight`を足したDataFrame。
    """
    from benchmark.common.load_wooldridge import load as load_wooldridge

    df = load_wooldridge(dataset)
    if dataset == "401ksubs":
        return df.filter(pl.col("fsize") == 1).with_columns(
            (1.0 / pl.col("inc")).alias("weight")
        )
    raise ValueError(f"no WLS diagnostic weight defined for {dataset!r}")


def with_bp_extra_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Breusch-Pagan検定のベンチマーク用の列を足す: 定数列`one`、`x1`の複製`x1_copy`、
    `x1`の絶対値`abs_x1`、
    `x1`とほぼ従属な`x1_near`。

    `one`・`x1_copy`は、補助回帰の変数に定数列・重複列が入ったときそれらを落として自由度を
    ランクで数える挙動（`baseline_constant_and_duplicate`）の確認用。`abs_x1`は
    `heteroskedastic`シナリオの誤差分散が`|x1|`に比例して増える（`x1`の符号に対して対称
    なので`x1`そのものでは検出できない）ため、検定が実際に棄却する経路
    （`heteroskedastic_abs_x1`）の確認用。`x1_near`は、重複ではないが`x1`にほぼ従属な列を
    落とす挙動（`baseline_near_dependent`）の確認用。ジェネレータとテストが同じ列を作るためここに置く。
    """
    return df.with_columns(
        pl.lit(1.0).alias("one"),
        pl.col("x1").alias("x1_copy"),
        pl.col("x1").abs().alias("abs_x1"),
        # `x1`に相対1e-9程度の決定的な変動を足した列。同一の列ではない（重複の許容誤差1e-12を
        # 超える）が、`x1`とほぼ従属で、Rの`lm`のエイリアスと同じ許容誤差（1e-7）で落ちる。
        (
            pl.col("x1")
            + 1e-9 * (pl.int_range(pl.len()).cast(pl.Float64) * 0.7).sin()
        ).alias("x1_near"),
    )


def resolve_bp_case(
    case: dict, df: pl.DataFrame
) -> tuple[pl.DataFrame, list[str], list[str] | None]:
    """Breusch-Pagan検定のケース定義から、データ・モデルの`x`・`Z`を決める。

    Args:
        case: `benchmark.linear.constants`の`BP_*_CASES`の1ケース。
        df: ケースのデータ（`extra_columns`を足す前）。

    Returns:
        `(データ, モデルの説明変数, Z)`。`Z`が`None`のときはモデルの説明変数を使う。
    """
    x_cols = case.get("x") or [
        c for c in df.columns if c not in ("y", "weight")
    ]
    if case.get("extra_columns"):
        df = with_bp_extra_columns(df)
    return df, x_cols, case.get("variables")


def add_age_bin(df: pl.DataFrame, n_bins: int = 8) -> pl.DataFrame:
    """`age`を分位点で`n_bins`個にビン化した`age_bin`列を追加する。

    401ksubsには地域等の自然なカテゴリ列が無いため（marr/maleのような
    2値変数のみ）、実データでのクラスターロバストSE検証（testing-policy.md
    「実データでのグループ列も検証する」）用に、実データの分布から作る
    疑似グループとして年齢の分位ビンを使う（G=8、q=6の説明変数より十分大きい）。
    """
    return df.with_columns(
        pl.col("age")
        .qcut(n_bins, allow_duplicates=True)
        .alias("age_bin")
        .cast(pl.Utf8)
    )
