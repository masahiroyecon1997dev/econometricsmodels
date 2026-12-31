"""nonlinear系統（Logit/Probit/Tobit）のベンチマーク用合成データセット生成スクリプト。

- `generate_binary_choice_dataset`: 真の二値選択DGP（リンク関数(Xβ)からのベルヌーイ
  乱数）で2値yを持つデータ（Logit/Probit）。
- `generate_censored_regression_dataset`: 潜在回帰 `y* = Xβ + ε` を左/右/両側に
  打ち切った連続yを持つデータ（Tobit）。打ち切り比率を変えた複数シナリオ
  ＋誤差項構造（高分散・不均一分散）＋構造的な悪条件シナリオを持つ。詳細は同関数の
  docstring参照。

以下のモジュールdocstringは`generate_binary_choice_dataset`（Logit/Probit）の設計経緯。

元々`generate_logit_datasets.py`としてLogit専用に実装していたが、Probit追加
にあたり、シナリオ・X生成ロジック（`moderate_multicollinearity`/
`high_condition_number`/`perfect_multicollinearity`/`scale_variance`等）が
リンク関数に一切依存せず完全に共有できることが分かったため、`link`引数
（`"logit"`または`"probit"`）を追加して一般化した（`benchmark/nonlinear/references/statsmodels_ref.py`が
`--weight-col`でOLS/WLSを共有している設計と同じ発想。ユーザー確認済み）。

`benchmark/linear/datasets.py`（OLS/WLS用）と同型の設計だが、OLSの9シナリオの
うち誤差項の分散構造（不均一分散・自己相関）に依存するもの（heteroskedastic/
autocorrelated/high_variance）は2値DGPに直接転用できないため、Logit/Probit向けに
再設計している（`docs/spec/logit-spec.md`参照）。**Tobitは潜在変数 `y*` が連続の
線形回帰なのでこの制約が無く**、`generate_censored_regression_dataset` は
`high_variance` / `heteroskedastic` を OLS と同じ発想で持つ（不均一分散は Tobit MLE
の等分散仮定に対する誤設定になるため、ロバスト共分散 opg/hc0/hc1 の検証価値が上がる。
点推定は3実装とも同じ擬似真値へ収束する）。自己相関は Tobit に HAC cov_type が
無いためシナリオ化しない。

`scale_variance`（変数間のスケールが極端に異なるケース）は誤差項構造とは無関係
（設計行列のスケールの問題）なため、上記3つとは扱いを分けている。素直にOLSの
実装（`X[:,0]*=1e6, X[:,1]*=1e-3`をp計算の前に適用）を移植すると、リンク関数の
非線形性によりx1（1e6倍）が線形予測子を支配し、ほぼ完全分離を起こしてしまい
（near_separationと交絡し、設計行列のスケール自体を検証する意図が果たせない）、
本来の目的を果たせないことが実装時に判明した。そのため、**真のDGP（p・yの生成）
は未スケーリングのXで行い、出力直前にのみ列をスケーリングする**設計にした
（yを生成する線形予測子`Xβ`の値は変えず、推定側が読む設計行列のみ極端な
スケール差を持つようにする）。真の係数`true_beta`もスケールに合わせて
逆スケーリングして返す（`x_scaled @ beta_scaled == x_raw @ beta_raw`が成立する
ように）。

`near_separation`はlogit/probit特有の病理（準完全分離）を突く専用シナリオ。x1の
係数を極端に大きくすることで、x1の値域のほとんどでp≈0/1になる状況を作る（収束は
するが標準誤差が大きく膨らむ、成功パスの数値比較対象）。**較正値`_NEAR_SEPARATION_BETA1`
はリンク関数ごとに異なる**（標準正規分布のΦはロジスティック分布のΛより裾が薄く、
同じベータ値でもΦの方が0/1に速く飽和するため、probitの較正値はlogitより小さい値で
同程度の「収束するが標準誤差が大きく膨らむ」挙動になる。ベンチマーク作成時に実測
確認済み: logitはbeta1=20、probitはbeta1=10で、いずれもengine・statsmodelsの推定値が
完全一致し、既定`tol=1e-6`でも収束することを確認した上で採用）。

`quasi_complete_separation`（真の準完全分離）は`x3`を2値ダミーにし、ダミーが1の観測は全て
`y=1`にする（ダミーが0の観測の`y`は混在）。完全分離ではないが、ダミーの係数が+∞へ発散し
有限MLEが存在しない。`complete_separation`と同型（数値比較の対象外、`ComputationError`の
発生確認のみ）。

`complete_separation`（真の完全分離）は`y`を`x1`の符号で決定論的に生成する
（`near_separation`のようにベルヌーイ乱数を介さない。有限MLEが数学的に存在しない
データ）。`perfect_multicollinearity`と同型（数値比較の対象外、基底クラス
`ComputationError`の発生確認のみ）。分離は収束後に`nonlinear::separation`（線形計画による
厳密な判定、`docs/spec/logit-spec.md`参照）が検出するため、サンプルサイズに依らず
（`n=k+1`の極小標本でも）`method`（newton/bfgs/lbfgs）を問わず`ComputationError`になる
（bfgs/lbfgsは分離検出に至る前にソルバー自身が`NonConvergence`等で失敗することもある）。
かつて検出に使っていた標準化パラメータのノルム基準は、小標本で分離を見逃し、強い多重
共線性で正常なデータを誤って棄却するため廃止した。なお、`raise_on_non_convergence=False`時の
挙動確認等、`n_iter`を確定的に制御したいテストは引き続き`LogitOptions(max_iter=1)`/
`ProbitOptions(max_iter=1)`の人為的な打ち切り（`tests/nonlinear/
test_logit_validation.py`/`test_probit_validation.py`）を使う。

使用例:
    from benchmark.nonlinear.datasets import generate_binary_choice_dataset

    df, true_beta = generate_binary_choice_dataset(
        "baseline", link="logit", n=500, seed=42
    )
    df, true_beta = generate_binary_choice_dataset(
        "baseline", link="probit", n=500, seed=42
    )
    # df の列: y（0.0/1.0）, x1, x2, x3
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl
from scipy.stats import norm

from benchmark.common import (
    apply_perfect_multicollinearity,
    correlated_design_matrix,
    linear_predictor,
    validate_choice,
)
from benchmark.common.dgp_constants import (
    SCALE_VARIANCE_X1_SCALE as _SCALE_VARIANCE_X1_SCALE,
)
from benchmark.common.dgp_constants import (
    SCALE_VARIANCE_X2_SCALE as _SCALE_VARIANCE_X2_SCALE,
)

SCENARIOS = [
    "baseline",
    "small_n",
    "moderate_multicollinearity",
    "high_condition_number",
    "near_separation",
    "complete_separation",
    "quasi_complete_separation",
    "perfect_multicollinearity",
    "scale_variance",
    "many_regressors",
    "outlier_regressor",
]

# `SCENARIOS`のうち、Logit/Probitで数値比較の対象にしないもの（`ComputationError`等の
# 発生確認のみ。testing-policy.md「テストの3系統」）。
BINARY_ERROR_PATH_SCENARIOS = [
    "perfect_multicollinearity",
    "complete_separation",
    "quasi_complete_separation",
]

# Logit/Probitで数値比較するシナリオ。主リファレンス（statsmodels）とRクロスチェックの
# フィクスチャ生成と、テストが同じ定義を参照する。hc1の`n/(n-k)`補正とOPG・HC0の挙動は
# Rだけが参照になるので、クロスチェックも同じシナリオを通す。
BINARY_NUMERIC_SCENARIOS = [
    "baseline",
    "small_n",
    "moderate_multicollinearity",
    "high_condition_number",
    # 準完全分離。収束するが標準誤差が大きく膨らむ境界値ケース。係数の較正値は
    # Logit（beta1=20）とProbit（beta1=10）で異なる。
    "near_separation",
    # 変数間のスケールが極端に異なるケース（真のDGPは未スケーリングのXで計算済みの
    # ため成功パス）。
    "scale_variance",
    # 高次元（説明変数k=20、列ごとに0.1〜100倍のスケール差）の成功パス（OLSの同種
    # ケース相当）。係数の大きさは分離を避けるためOLSよりずっと小さく較正済み。
    "many_regressors",
    # x1の5%を外れ値に置き換えた成功パス（OLSの同種ケース相当）。少数の観測のみが
    # 極端な値を持つため分離を起こさず、OLSと同じ較正値をそのまま使える。
    "outlier_regressor",
]

# near_separationでx1の係数を上書きする値。ベンチマーク作成時の実測確認（モジュール
# docstring参照）: logitはbeta1=20、probitはbeta1=10でいずれも収束するが標準誤差が
# 大きく膨らむ（成功パス、数値比較対象）。
_NEAR_SEPARATION_BETA1 = {"logit": 20.0, "probit": 10.0}

# quasi_complete_separationでx3（標準正規）を2値ダミーに変換する閾値。0.5なら約31%が1になる。
_QUASI_COMPLETE_DUMMY_THRESHOLD = 0.5

# scale_varianceで出力直前に列へ適用するスケール（OLSのbenchmark/linear/datasets.py
# と同じ倍率、実体はbenchmark/common/dgp_constants.pyに集約済み）。x1は1e6倍、x2は1e-3倍。

# many_regressorsシナリオで固定する説明変数の数（benchmark/linear/datasets.pyの
# 同名シナリオと同じ発想）。OLSと異なりlogit/probit
# は線形予測子の分散がkに応じて大きくなると分離を起こしやすいため、係数の大きさは
# OLSよりずっと小さく較正する（下記_MANY_REGRESSORS_SLOPE_MAGNITUDE参照）。
MANY_REGRESSORS_K = 20

# many_regressorsの係数の大きさ（絶対値、切片を除く傾き係数）。0.10刻みで
# 0.10〜0.48まで列ごとにずらし（符号はランダム）、列取り違えバグを検出しやすくしつつ、
# 線形予測子|z|が実測でおよそ4〜5程度に収まる（完全分離を起こさない）よう較正した
# （n=500・seed 0〜49で実測、モジュールdocstring参照）。
_MANY_REGRESSORS_SLOPE_MAGNITUDE_BASE = 0.1
_MANY_REGRESSORS_SLOPE_MAGNITUDE_STEP = 0.02

# many_regressorsで出力直前に列へ適用するスケール範囲（log10、0.1〜100倍の3桁）。
# OLSのmany_regressorsと同じ発想（scale_variance系と同じく、真のDGPは未スケーリングの
# Xで計算し、出力直前にのみスケーリングする設計。モジュールdocstring参照）。
_MANY_REGRESSORS_LOG_SCALE_RANGE = (-1.0, 2.0)

# outlier_regressorでx1に混入させる外れ値（OLSのbenchmark/linear/datasets.pyと
# 同じTukeyの汚染混合モデル、同じ較正値）。many_regressorsと異なりkが増えず
# 少数の観測（5%）だけが極端な値を持つため、線形予測子の分散は残り95%の観測に
# 支配され分離を起こさない（実測確認済み: n=500・seed 0〜99でlogit/probitとも
# ComputationErrorなし、statsmodelsと最大相対誤差1e-8程度で一致）。そのため
# many_regressorsのような「未スケーリングのXでDGP計算→出力時のみスケーリング」の
# 工夫は不要で、OLSと同じくXを直接汚染してから p・y を計算する。
_OUTLIER_REGRESSOR_CONTAM_PROB = 0.05
_OUTLIER_REGRESSOR_CONTAM_SCALE = 20.0

_LINK_CDF = {
    "logit": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "probit": norm.cdf,
}


def generate_binary_choice_dataset(
    scenario: str,
    link: str,
    n: int = 500,
    k: int = 3,
    seed: int = 42,
    beta: np.ndarray | None = None,
) -> tuple[pl.DataFrame, np.ndarray]:
    """指定シナリオ・リンク関数に沿った、2値yを持つ合成データセットを生成する。

    Args:
        scenario: SCENARIOSのいずれか。
        link: `"logit"`または`"probit"`。yの生成に使う逆リンク関数
            （ロジスティック分布のΛ、または標準正規分布のΦ）を切り替える。
        n: サンプルサイズ（"small_n"シナリオでは40に強制される）。
        k: 説明変数の数（x1..xk）。"perfect_multicollinearity"はk>=3、
            "scale_variance"はk>=2が必要。"many_regressors"では
            `MANY_REGRESSORS_K`（20）に強制される。
        seed: 乱数シード（再現性のため固定する）。
        beta: 真の係数ベクトル（切片含む、長さk+1）。Noneならランダムに生成。

    Returns:
        (df, true_beta) のタプル。
        df は列 y（0.0/1.0）, x1..xk を持つpolars DataFrame。
        true_beta は実際にyの生成に使った係数（near_separationはx1の係数を上書き済みの
        値。complete_separationは`y`がx1の符号のみで決定論的に決まりbetaを使わないため、
        返す値はランダムに生成されたまま未使用）。

    Raises:
        ValueError: 未知のscenario/link、またはk不足の場合。
    """
    validate_choice(scenario, SCENARIOS, "scenario")
    validate_choice(link, list(_LINK_CDF), "link")

    rng = np.random.default_rng(seed)

    if scenario == "small_n":
        n = 40

    if scenario == "many_regressors":
        k = MANY_REGRESSORS_K

    if beta is None:
        if scenario == "many_regressors":
            # 列取り違えバグを検出しやすくするため係数の絶対値を列ごとに
            # ずらす（OLSのmany_regressorsと同じ発想）。ただしlogit/probitは
            # kが増えると線形予測子の分散も増え分離しやすくなるため、
            # OLSよりずっと小さい大きさに較正する（上記定数のコメント参照）。
            magnitudes = _MANY_REGRESSORS_SLOPE_MAGNITUDE_BASE + (
                _MANY_REGRESSORS_SLOPE_MAGNITUDE_STEP * np.arange(k)
            )
            signs = rng.choice([-1.0, 1.0], size=k)
            beta = np.concatenate(
                ([rng.uniform(-0.5, 0.5)], signs * magnitudes)
            )
        else:
            beta = rng.uniform(-1.0, 1.0, size=k + 1)  # beta[0] = intercept

    multicollinear = ("moderate_multicollinearity", "high_condition_number")
    if scenario in multicollinear and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")
    X = correlated_design_matrix(rng, scenario, n, k)

    if scenario == "perfect_multicollinearity":
        if k < 3:
            raise ValueError(f"{scenario} requires k >= 3")
        apply_perfect_multicollinearity(X)

    if scenario == "near_separation":
        beta = beta.copy()
        beta[1] = _NEAR_SEPARATION_BETA1[link]

    if scenario == "quasi_complete_separation":
        if k < 3:
            raise ValueError(f"{scenario} requires k >= 3")
        # x3を2値ダミーに置き換える（約31%が1）。
        X[:, 2] = (X[:, 2] > _QUASI_COMPLETE_DUMMY_THRESHOLD).astype(
            np.float64
        )

    if scenario == "scale_variance" and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")

    if scenario == "outlier_regressor":
        # x1の一部（5%）だけをTukeyの汚染混合モデルで外れ値に置き換える
        # （OLSのoutlier_regressorと同じ発想。p・yはこの汚染後のXから計算する
        # ——分離を起こさないことを実測確認済み、上記定数のコメント参照）。
        is_outlier = rng.uniform(size=n) < _OUTLIER_REGRESSOR_CONTAM_PROB
        outlier_vals = rng.normal(0.0, _OUTLIER_REGRESSOR_CONTAM_SCALE, size=n)
        X[:, 0] = np.where(is_outlier, outlier_vals, X[:, 0])

    if scenario == "complete_separation":
        # 真の完全分離: yをベルヌーイ乱数を介さずx1の符号のみで決定論的に生成する
        # （有限MLEが数学的に存在しないデータ、上記モジュールdocstring参照）。
        y = (X[:, 0] > 0.0).astype(np.float64)
    elif scenario == "quasi_complete_separation":
        # 真の準完全分離: x3を2値ダミー（約3割が1）にし、ダミーが1の観測は全て
        # y=1にする。ダミーが0の観測のyはベルヌーイ乱数のままで0と1が混在するため
        # 完全分離ではないが、ダミーの係数が+∞へ発散する（有限MLEが存在しない）。
        # 標準誤差が極端に大きいだけで収束したように見え、実務で最もよく現れる分離。
        y = np.where(
            X[:, 2] == 1.0,
            1.0,
            rng.binomial(1, _LINK_CDF[link](linear_predictor(X, beta))),
        ).astype(np.float64)
    else:
        p = _LINK_CDF[link](linear_predictor(X, beta))
        y = rng.binomial(1, p).astype(np.float64)

    if scenario == "scale_variance":
        # p・yは上ですでに未スケーリングのXから計算済み（モジュールdocstring参照）。
        # ここから先はデータフレーム出力用に列とtrue_betaをスケーリングするのみ。
        X = X.copy()
        X[:, 0] *= _SCALE_VARIANCE_X1_SCALE
        X[:, 1] *= _SCALE_VARIANCE_X2_SCALE
        beta = beta.copy()
        beta[1] /= _SCALE_VARIANCE_X1_SCALE
        beta[2] /= _SCALE_VARIANCE_X2_SCALE

    if scenario == "many_regressors":
        # p・yは上ですでに未スケーリングのXから計算済み（scale_varianceと同じ設計）。
        # ここから先はデータフレーム出力用に列全体とtrue_betaをスケーリングする。
        col_scales = np.logspace(*_MANY_REGRESSORS_LOG_SCALE_RANGE, k)
        X = X * col_scales
        beta = beta.copy()
        beta[1:] /= col_scales

    data: dict[str, np.ndarray] = {"y": y}
    for j in range(k):
        data[f"x{j + 1}"] = X[:, j]

    return pl.DataFrame(data), beta


# ─────────────────────────────────────────────────────────────────────
# Tobit（打ち切り回帰）用のDGP
# ─────────────────────────────────────────────────────────────────────

TOBIT_SCENARIOS = [
    # 打ち切り比率を変えた左打ち切りシナリオ（本DGPの主眼）。
    "light_censoring",
    "moderate_censoring",
    "heavy_censoring",
    # 打ち切り方向のバリエーション（engineは lower/upper 両対応）。
    "right_censoring",
    "interval_censoring",
    # 両側打ち切りで、非打ち切り区間が線形予測子の散らばりよりずっと狭い（両端に計90%）。
    # 区間より遥か下/上に線形予測子が来る観測が多く、限界効果・予測値の両側の裾
    # （標準化した下限 za>=3 かつ上限 zb 有限、および zb<=-3 かつ za 有限）を通す。
    "interval_wide_spread",
    # 誤差項構造のバリエーション（左打ち切り30%固定、設計行列は無相関）。high_variance は
    # 誤差 SD を大きくした成功パス、heteroskedastic は σ_i が x1 に依存する誤設定ケース
    # （ロバスト共分散の検証用）。OLS（benchmark/linear/datasets.py）と同じ発想。
    "high_variance",
    "heteroskedastic",
    # 構造的な悪条件シナリオ（generate_binary_choice_datasetと同じ設計行列生成を流用。
    # 左打ち切り30%を一律に課す）。
    "small_n",
    "moderate_multicollinearity",
    "high_condition_number",
    "scale_variance_mild",
    "scale_variance",
    "perfect_multicollinearity",
    # 高次元（説明変数k=20、列ごとに0.1〜100倍のスケール差）の成功パス
    # （OLS/Logit/Probitの同種ケース相当）。
    # 打ち切り境界は y* の経験分位点で決まるため、kが増えても左打ち切り30%は
    # そのまま維持される。
    "many_regressors",
    # x1の5%を外れ値に置き換えた成功パス（OLS/Logit/Probitの同種ケース相当）。
    # 打ち切り境界は y* の経験分位点で
    # 決まるため左打ち切り30%を維持する。
    "outlier_regressor",
    # n = k + 1（定数項と傾き1個で3観測、残差自由度0）。非打ち切りが2件・左打ち切りが1件で、
    # 有限のMLEが存在する。小標本補正が定義できないので、数値比較は`TOBIT_BOUNDARY_COV_TYPES`
    # （classical・hc0）だけで行う。
    "boundary_df0",
]

# 全`cov_type`を回す数値比較（`NUMERIC_SCENARIOS`）の対象外にして、専用のケースで確かめる
# シナリオ（観測数が総パラメータ数に等しく、hc1・cluster・opgが定義できない）。
TOBIT_BOUNDARY_SCENARIOS = ("boundary_df0",)

# 参照実装との数値比較の対象外のシナリオ。perfect_multicollinearity は ComputationError の
# 発生確認のみ。scale_variance は失敗せず、単位を揃えたデータと全体 Wald 統計量・p 値が
# 一致することをテストコード側で確認する（Tobit の Wald 検定は OLS の F 検定と同じく
# 相関スケール化した行列で判定するため。Logit/Probit は LR 検定でこの反転が不要なので
# 成功パス扱い）。scale_variance_mild（スケール比 1e3）が数値リグレッション検知用の
# 成功パス。
TOBIT_ERROR_PATH_SCENARIOS = ("perfect_multicollinearity", "scale_variance")

# 各シナリオの打ち切り方向（kind）と目標打ち切り比率（frac）。実際の打ち切り境界値は
# 潜在変数 y* の経験分位点として決めるため、目標比率を（境界ちょうどの同値を除けば）
# ほぼ正確に達成する。生成された境界値は benchmark/nonlinear/freeze.py が
# tests/fixtures/benchmarks/data/tobit_censoring_bounds.json に固定し、フィクスチャ生成・
# pytest 双方がそれを読む（datasets.py を直接呼ばない、benchmark-fixtures.md
# 「ベンチマーク値のフィクスチャ化」）。
_TOBIT_SCENARIO_CONFIG: dict[str, dict[str, object]] = {
    "light_censoring": {"kind": "left", "frac": 0.15},
    "moderate_censoring": {"kind": "left", "frac": 0.35},
    "heavy_censoring": {"kind": "left", "frac": 0.60},
    "right_censoring": {"kind": "right", "frac": 0.35},
    "interval_censoring": {
        "kind": "interval",
        "frac_lower": 0.20,
        "frac_upper": 0.20,
    },
    "interval_wide_spread": {
        "kind": "interval",
        "frac_lower": 0.45,
        "frac_upper": 0.45,
    },
    "high_variance": {"kind": "left", "frac": 0.30, "err": "high_variance"},
    "heteroskedastic": {
        "kind": "left",
        "frac": 0.30,
        "err": "heteroskedastic",
    },
    "small_n": {"kind": "left", "frac": 0.30},
    "moderate_multicollinearity": {"kind": "left", "frac": 0.30},
    "high_condition_number": {"kind": "left", "frac": 0.30},
    "scale_variance_mild": {
        "kind": "left",
        "frac": 0.30,
        "col_scale": (1e2, 1e-1),
    },
    "scale_variance": {
        "kind": "left",
        "frac": 0.30,
        "col_scale": (_SCALE_VARIANCE_X1_SCALE, _SCALE_VARIANCE_X2_SCALE),
    },
    "perfect_multicollinearity": {"kind": "left", "frac": 0.30},
    "many_regressors": {"kind": "left", "frac": 0.30},
    "outlier_regressor": {"kind": "left", "frac": 0.30},
    "boundary_df0": {"kind": "left", "frac": 1.0 / 3.0},
}

# boundary_df0（n=3）の固定seed。3観測では打ち切り観測の位置によってσ→0に退化する
# seedが多いので、本実装・AER::tobit・censRegがそろって収束するseedを選んだ。
_TOBIT_BOUNDARY_DF0_SEED = 22

# many_regressorsの傾き係数の大きさ（絶対値、OLSのmany_regressorsと同じ発想・
# 同じ値）。Tobitは連続な潜在変数y*の線形回帰なのでlogit/probitのような分離の
# 心配が無く、OLSと同じ較正で問題ない（打ち切り境界はy*の分位点で決まるため
# 係数の大きさに関わらず左打ち切り30%を維持する）。
_TOBIT_MANY_REGRESSORS_SLOPE_MAGNITUDE_BASE = 1.0
_TOBIT_MANY_REGRESSORS_SLOPE_MAGNITUDE_STEP = 0.5

# 潜在回帰 y* = Xβ + ε の誤差項の標準偏差（＝真の sigma）。Tobit の主要な推定量の
# 一つなので、丸い値に固定して真値との突き合わせを容易にする。
_TOBIT_ERROR_SD = 1.0

# high_variance シナリオの誤差 SD（OLS の high_variance と同じ 10.0）。
_TOBIT_HIGH_VARIANCE_SD = 10.0

# heteroskedastic シナリオの乗法的不均一分散 σ_i = _TOBIT_ERROR_SD · exp(SLOPE · x1)
# の対数線形スロープ。x1 ~ N(0,1) に対し σ_i がおよそ 0.2〜5 倍に広がる。
_TOBIT_HETEROSKEDASTIC_LOG_SLOPE = 0.5


def _apply_censoring(
    y_star: np.ndarray, config: dict[str, object]
) -> tuple[float | None, float | None, np.ndarray]:
    """潜在変数 y* を config の方向・目標比率で打ち切り、`(lower, upper, y)` を返す。

    境界値は y* の経験分位点を小数 6 桁に丸めた値。丸めにより実際の打ち切り比率は
    目標から僅かにずれうるが、フィクスチャ生成・テストは固定 CSV と固定境界 JSON を
    読むため、比率の厳密さ自体は要件ではない。
    """
    kind = config["kind"]
    if kind == "left":
        lower = round(float(np.quantile(y_star, config["frac"])), 6)
        return lower, None, np.maximum(y_star, lower)
    if kind == "right":
        upper = round(float(np.quantile(y_star, 1.0 - config["frac"])), 6)
        return None, upper, np.minimum(y_star, upper)
    if kind == "interval":
        lower = round(float(np.quantile(y_star, config["frac_lower"])), 6)
        upper = round(
            float(np.quantile(y_star, 1.0 - config["frac_upper"])), 6
        )
        return lower, upper, np.clip(y_star, lower, upper)
    raise ValueError(f"unknown censoring kind: {kind!r}")


def generate_censored_regression_dataset(
    scenario: str,
    n: int = 500,
    k: int = 3,
    seed: int = 42,
    beta: np.ndarray | None = None,
) -> tuple[pl.DataFrame, np.ndarray, tuple[float | None, float | None]]:
    """指定シナリオに沿った、打ち切り従属変数 y を持つ合成データセットを生成する。

    潜在回帰 ``y* = β0 + Σ βⱼ xⱼ + ε``（既定は ``ε ~ N(0, _TOBIT_ERROR_SD²)``）を作り、
    シナリオごとの方向（左/右/両側）に ``y*`` の経験分位点で打ち切って観測値 y を得る。
    誤差項構造のバリエーション（``high_variance`` は ``ε ~ N(0, 10²)``、
    ``heteroskedastic`` は ``ε_i ~ N(0, (exp(0.5·x_{i1}))²)`` の乗法的不均一分散）と、
    構造的な悪条件シナリオ（``small_n`` / ``moderate_multicollinearity`` /
    ``high_condition_number`` / ``scale_variance`` / ``perfect_multicollinearity``）は
    ``generate_binary_choice_dataset`` と同じ設計行列生成ロジックを流用し、左打ち切り
    30% を一律に課す（打ち切り比率そのものではなく誤差構造・設計行列の病理を検証する
    シナリオ）。``heteroskedastic`` は Tobit MLE の等分散仮定に対する誤設定で、点推定は
    擬似真値へ収束しつつロバスト共分散（opg/hc0/hc1）と classical が乖離する。

    Args:
        scenario: ``TOBIT_SCENARIOS`` のいずれか。
        n: サンプルサイズ（``small_n`` シナリオでは 40 に強制される）。
        k: 説明変数の数（x1..xk）。``moderate_multicollinearity`` /
            ``high_condition_number`` は k>=2、``perfect_multicollinearity`` は k>=3、
            ``scale_variance`` / ``scale_variance_mild`` は k>=2 が必要。
            ``many_regressors`` では ``MANY_REGRESSORS_K``（20）に強制される。
        seed: 乱数シード（再現性のため固定する）。
        beta: 真の係数ベクトル（切片含む、長さ k+1）。None ならランダムに生成。

    Returns:
        ``(df, true_beta, (lower, upper))`` のタプル。df は列 y, x1..xk を持つ polars
        DataFrame。``lower`` / ``upper`` は打ち切り境界（打ち切りが無い側は None）で、
        ``TobitOptions`` およびリファレンス実装へそのまま渡す値。``true_beta`` は
        ``scale_variance`` では列スケーリングに合わせて逆スケーリング済み。

    Raises:
        ValueError: 未知の scenario、または k 不足の場合。
    """
    validate_choice(scenario, TOBIT_SCENARIOS, "scenario")
    config = _TOBIT_SCENARIO_CONFIG[scenario]

    if scenario == "boundary_df0":
        seed = _TOBIT_BOUNDARY_DF0_SEED
        n = 3
        k = 1
    rng = np.random.default_rng(seed)

    if scenario == "small_n":
        n = 40

    if scenario == "many_regressors":
        k = MANY_REGRESSORS_K

    if beta is None:
        if scenario == "many_regressors":
            # 列取り違えバグを検出しやすくするため係数の絶対値を列ごとに
            # ずらす（OLSのmany_regressorsと同じ発想・同じ較正値）。
            magnitudes = _TOBIT_MANY_REGRESSORS_SLOPE_MAGNITUDE_BASE + (
                _TOBIT_MANY_REGRESSORS_SLOPE_MAGNITUDE_STEP * np.arange(k)
            )
            signs = rng.choice([-1.0, 1.0], size=k)
            beta = np.concatenate(
                ([rng.uniform(-2.0, 2.0)], signs * magnitudes)
            )
        else:
            beta = rng.uniform(-2.0, 2.0, size=k + 1)  # beta[0] = intercept

    multicollinear = ("moderate_multicollinearity", "high_condition_number")
    if scenario in multicollinear and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")
    X = correlated_design_matrix(rng, scenario, n, k)

    if scenario == "perfect_multicollinearity":
        if k < 3:
            raise ValueError(f"{scenario} requires k >= 3")
        apply_perfect_multicollinearity(X)

    col_scale = config.get("col_scale")
    if col_scale is not None and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")

    if scenario == "outlier_regressor":
        # x1の一部（5%）だけをTukeyの汚染混合モデルで外れ値に置き換える
        # （OLS/Logit/Probitのoutlier_regressorと同じ発想・同じ較正値）。
        is_outlier = rng.uniform(size=n) < _OUTLIER_REGRESSOR_CONTAM_PROB
        outlier_vals = rng.normal(0.0, _OUTLIER_REGRESSOR_CONTAM_SCALE, size=n)
        X[:, 0] = np.where(is_outlier, outlier_vals, X[:, 0])

    err_kind = config.get("err")
    if err_kind == "high_variance":
        eps = rng.normal(0.0, _TOBIT_HIGH_VARIANCE_SD, size=n)
    elif err_kind == "heteroskedastic":
        # σ_i は未スケーリングの x1 に依存させる（col_scale シナリオと排他なので
        # ここで X[:, 0] を直接使ってよい）。
        sigma_i = _TOBIT_ERROR_SD * np.exp(
            _TOBIT_HETEROSKEDASTIC_LOG_SLOPE * X[:, 0]
        )
        eps = rng.normal(0.0, 1.0, size=n) * sigma_i
    else:
        eps = rng.normal(0.0, _TOBIT_ERROR_SD, size=n)

    y_star = linear_predictor(X, beta) + eps

    lower, upper, y = _apply_censoring(y_star, config)

    if col_scale is not None:
        # y* / y は未スケーリングの X で計算済み（generate_binary_choice_dataset の
        # scale_variance と同じ設計）。ここから先は出力用に列と true_beta を
        # スケーリングするのみ（x_scaled @ beta_scaled == x_raw @ beta_raw）。
        x1_scale, x2_scale = col_scale
        X = X.copy()
        X[:, 0] *= x1_scale
        X[:, 1] *= x2_scale
        beta = beta.copy()
        beta[1] /= x1_scale
        beta[2] /= x2_scale

    if scenario == "many_regressors":
        # y*・yは上ですでに未スケーリングのXから計算済み（col_scaleと同じ設計）。
        # ここから先はデータフレーム出力用に列全体とtrue_betaをスケーリングする。
        col_scales = np.logspace(*_MANY_REGRESSORS_LOG_SCALE_RANGE, k)
        X = X * col_scales
        beta = beta.copy()
        beta[1:] /= col_scales

    data: dict[str, np.ndarray] = {"y": y}
    for j in range(k):
        data[f"x{j + 1}"] = X[:, j]

    return pl.DataFrame(data), beta, (lower, upper)


# ─────────────────────────────────────────────────────────────────────
# 順序選択モデル（OrderedLogit/OrderedProbit）用のDGP
# ─────────────────────────────────────────────────────────────────────

# 2値モデルと共通のシナリオ（`SCENARIOS`。同じ名前・同じ目的で、数値比較の対象は
# `ORDERED_ERROR_PATH_SCENARIOS`以外）と、順序モデル固有のシナリオ。
ORDERED_SCENARIOS = [
    *SCENARIOS,
    "k_min",
    "k_max",
    "sparse_category",
    "boundary_df1",
    "large_means",
    "heteroskedastic",
    # n = k + K - 1（k=1・K=3で3観測、残差自由度0）。`x`と`y`の順序が単調でなく、分離せず
    # 有限のMLEが存在する。小標本補正・OPGが定義できないので、数値比較は
    # `ORDERED_BOUNDARY_COV_TYPES`（classical・hc0）だけで行う。
    "boundary_df0",
]

# 全`cov_type`を回す数値比較（`NUMERIC_SCENARIOS`）の対象外にして、専用のケースで確かめる
# シナリオ（観測数が総パラメータ数以下で、hc1・cluster・opgが定義できない）。
ORDERED_BOUNDARY_SCENARIOS = ("boundary_df0",)

# 有限のMLEが存在しない、または設計行列が特異なシナリオ（参照との照合はせず、
# ComputationErrorの確認だけに使う）。
ORDERED_ERROR_PATH_SCENARIOS = [
    "perfect_multicollinearity",
    "complete_separation",
    "quasi_complete_separation",
]

# k_maxのカテゴリ数（順序モデルが受け付ける上限）。n=500で1カテゴリ約17観測。
ORDERED_K_MAX = 30

# near_separationでx1の係数を上書きする値。2値モデル（logit 20）より小さいのは、
# 順序モデルではK-1個の閾値のそれぞれの近くで分離に近づき、同じ係数でも準完全分離に
# 早く達するため。logit 8で、LPが分離と判定せず、statsmodels（newton）と本実装が
# 収束しSEが大きく膨らむ（x1のSEがbaselineの約9倍）ことを確認して採用した。probitは
# 同じ程度にSEが膨らむ6（約9.5倍。4では約4.4倍）で、同じく分離せず収束する。
_ORDERED_NEAR_SEPARATION_BETA1 = {"logit": 8.0, "probit": 6.0}

# sparse_categoryのカテゴリの母集団比率。最上位カテゴリが約1%（n=500で約5観測）で、
# 最上位の閾値が他より大きく離れ、確率の裾（数値安定化した対数確率）を通る。
_ORDERED_SPARSE_PROBS = (0.33, 0.33, 0.33, 0.01)

# large_meansの列の平均（標準偏差1に対して大きい）。中心化しないとHessianの条件数が
# 悪くなる状況で、標準化（平均を引く）の逆変換を検証する。
_ORDERED_LARGE_MEANS = (50.0, -20.0, 100.0)

# heteroskedasticの潜在誤差の尺度 σ_i = exp(SLOPE · x1)（Tobitのheteroskedasticと
# 同じ形・同じ傾き）。順序モデルは誤差の尺度を識別できないので、等分散を仮定した
# モデルの誤設定になり、ロバストSE（opg/hc0/hc1）がclassicalと実質的に異なる。
_ORDERED_HETEROSKEDASTIC_LOG_SLOPE = 0.5

# boundary_df1（n = k + K = 4、df_resid = 1）の固定seed（リンクごと）。4観測では
# 多くのseedが分離するので、LPが分離と判定せずstatsmodels（newton）が収束するseedを
# 選んだ（logitのseed 4はprobitでは分離する）。
_ORDERED_BOUNDARY_DF1_SEED = {"logit": 4, "probit": 7}

# boundary_df0（n = k + K - 1 = 3）の固定seed（リンクごと）。3観測では`x`と`y`の順序が
# 単調だと分離するので、非単調で、本実装・statsmodels・polrがそろって収束するseedを選んだ。
_ORDERED_BOUNDARY_DF0_SEED = {"logit": 37, "probit": 23}

_LINK_PPF = {
    "logit": lambda p: np.log(p / (1.0 - p)),
    "probit": norm.ppf,
}

_LINK_ERROR = {
    "logit": lambda rng, n: rng.logistic(0.0, 1.0, size=n),
    "probit": lambda rng, n: rng.normal(0.0, 1.0, size=n),
}

# 潜在誤差の分散（logit: π²/3、probit: 1）。閾値の較正に使う。
_LINK_ERROR_VAR = {"logit": np.pi**2 / 3.0, "probit": 1.0}


def _true_cutpoints(
    eta: np.ndarray, link: str, probs: tuple[float, ...]
) -> np.ndarray:
    """カテゴリの比率がおよそ`probs`になる真の閾値を返す。

    潜在変数`y* = η + ε`の分布を、平均`mean(η)`・分散`var(η) + var(ε)`の
    リンクの分布で近似し、累積比率の分位点に閾値を置く。閾値は`X`と`β`だけで
    決まり`ε`に依らないので、真の値として固定できる。
    """
    scale = np.sqrt(
        (np.var(eta) + _LINK_ERROR_VAR[link]) / _LINK_ERROR_VAR[link]
    )
    cum = np.cumsum(probs)[:-1]
    return np.mean(eta) + scale * _LINK_PPF[link](cum)


def generate_ordered_choice_dataset(
    scenario: str,
    link: str,
    n: int = 500,
    k: int = 3,
    n_categories: int = 4,
    seed: int = 42,
) -> tuple[pl.DataFrame, np.ndarray]:
    """順序のある被説明変数（コード`1..K`）を持つ合成データセットを生成する。

    潜在変数`y* = Xβ + ε`（`ε`はロジスティックまたは標準正規。切片は閾値が担うので
    持たない）を真の閾値`τ_1 < … < τ_{K-1}`で切り、`y = j ⇔ τ_{j-1} < y* ≤ τ_j`。
    閾値は各カテゴリの比率がおよそ等しく（`sparse_category`は最上位が約1%）なるよう
    `_true_cutpoints`で決める。2値モデルと共通のシナリオは
    `generate_binary_choice_dataset`と同じ`X`の作り方（`scale_variance`・
    `many_regressors`は未スケーリングの`X`で`y`を作り、出力直前に列と`β`を
    スケーリングする）。

    Args:
        scenario: `ORDERED_SCENARIOS`のいずれか。
        link: `"logit"`または`"probit"`（潜在誤差の分布）。
        n: サンプルサイズ（`small_n`は40、`boundary_df1`は`k + K`に強制）。
        k: 説明変数の数（`many_regressors`は20、`boundary_df1`は1に強制）。
        n_categories: カテゴリ数`K`（`small_n`・`k_min`・`boundary_df1`は3、
            `k_max`は30に強制）。
        seed: 乱数シード（`boundary_df1`は`_ORDERED_BOUNDARY_DF1_SEED`のリンクの値に強制）。

    Returns:
        `(df, true_params)`。`df`は列`y`（Int64、`1..K`）と`x1..xk`。
        `true_params`は`[β_1..β_k, τ_1..τ_{K-1}]`（本実装の`params`の並び）。
        分離・共線のシナリオでは、`y`の生成に`β`を使わない（または一部を
        上書きする）ので、返す値は参考値。

    Raises:
        ValueError: 未知のscenario/link、またはk不足の場合。
    """
    validate_choice(scenario, ORDERED_SCENARIOS, "scenario")
    validate_choice(link, list(_LINK_ERROR), "link")

    if scenario == "boundary_df1":
        seed = _ORDERED_BOUNDARY_DF1_SEED[link]
    if scenario == "boundary_df0":
        seed = _ORDERED_BOUNDARY_DF0_SEED[link]
    rng = np.random.default_rng(seed)

    if scenario in ("small_n", "k_min"):
        n_categories = 3
    if scenario == "k_max":
        n_categories = ORDERED_K_MAX
    if scenario == "small_n":
        n = 40
    if scenario == "many_regressors":
        k = MANY_REGRESSORS_K
    if scenario == "boundary_df1":
        k = 1
        n_categories = 3
        n = k + n_categories
    if scenario == "boundary_df0":
        k = 1
        n_categories = 3
        n = k + n_categories - 1

    if scenario == "many_regressors":
        # 2値モデルのmany_regressorsと同じ較正（列ごとに大きさをずらした小さな係数）。
        magnitudes = _MANY_REGRESSORS_SLOPE_MAGNITUDE_BASE + (
            _MANY_REGRESSORS_SLOPE_MAGNITUDE_STEP * np.arange(k)
        )
        beta = rng.choice([-1.0, 1.0], size=k) * magnitudes
    else:
        beta = rng.uniform(-1.0, 1.0, size=k)

    multicollinear = ("moderate_multicollinearity", "high_condition_number")
    if scenario in multicollinear and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")
    X = correlated_design_matrix(rng, scenario, n, k)

    if scenario == "perfect_multicollinearity":
        if k < 3:
            raise ValueError(f"{scenario} requires k >= 3")
        apply_perfect_multicollinearity(X)

    if scenario == "near_separation":
        beta[0] = _ORDERED_NEAR_SEPARATION_BETA1[link]

    if scenario == "quasi_complete_separation":
        if k < 3:
            raise ValueError(f"{scenario} requires k >= 3")
        X[:, 2] = (X[:, 2] > _QUASI_COMPLETE_DUMMY_THRESHOLD).astype(
            np.float64
        )

    if scenario == "scale_variance" and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")

    if scenario == "outlier_regressor":
        is_outlier = rng.uniform(size=n) < _OUTLIER_REGRESSOR_CONTAM_PROB
        outlier_vals = rng.normal(0.0, _OUTLIER_REGRESSOR_CONTAM_SCALE, size=n)
        X[:, 0] = np.where(is_outlier, outlier_vals, X[:, 0])

    if scenario == "large_means":
        if k > len(_ORDERED_LARGE_MEANS):
            raise ValueError(
                f"{scenario} requires k <= {len(_ORDERED_LARGE_MEANS)}"
            )
        X = X + np.asarray(_ORDERED_LARGE_MEANS[:k])

    eta = X @ beta
    probs = (
        _ORDERED_SPARSE_PROBS
        if scenario == "sparse_category"
        else tuple([1.0 / n_categories] * n_categories)
    )
    if len(probs) != n_categories:
        raise ValueError(f"{scenario} requires {len(probs)} categories")
    cutpoints = _true_cutpoints(eta, link, probs)

    eps = _LINK_ERROR[link](rng, n)
    if scenario == "heteroskedastic":
        eps = eps * np.exp(_ORDERED_HETEROSKEDASTIC_LOG_SLOPE * X[:, 0])

    if scenario == "complete_separation":
        # 真の完全分離: カテゴリをx1の区間だけで決定論的に決める（誤差を介さない）。
        edges = np.quantile(X[:, 0], np.arange(1, n_categories) / n_categories)
        y = np.searchsorted(edges, X[:, 0], side="left") + 1
    else:
        # searchsorted(side="left")は τ_{j-1} < y* ≤ τ_j のとき j-1 を返す。
        y = np.searchsorted(cutpoints, eta + eps, side="left") + 1
        if scenario == "quasi_complete_separation":
            # 真の準完全分離: ダミーが1の観測は全て最上位カテゴリにする（ダミーが0の
            # 観測は全カテゴリが混在）。ダミーの係数が+∞へ発散する。
            y = np.where(X[:, 2] == 1.0, n_categories, y)

    if scenario == "scale_variance":
        X = X.copy()
        X[:, 0] *= _SCALE_VARIANCE_X1_SCALE
        X[:, 1] *= _SCALE_VARIANCE_X2_SCALE
        beta = beta.copy()
        beta[0] /= _SCALE_VARIANCE_X1_SCALE
        beta[1] /= _SCALE_VARIANCE_X2_SCALE

    if scenario == "many_regressors":
        col_scales = np.logspace(*_MANY_REGRESSORS_LOG_SCALE_RANGE, k)
        X = X * col_scales
        beta = beta / col_scales

    data: dict[str, np.ndarray] = {"y": y.astype(np.int64)}
    for j in range(k):
        data[f"x{j + 1}"] = X[:, j]

    return pl.DataFrame(data), np.concatenate((beta, cutpoints))


MULTINOMIAL_SCENARIOS = [
    *SCENARIOS,
    "k_min",
    "k_max",
    "sparse_category",
    "large_means",
    "heteroskedastic",
]

# 有限のMLEが存在しない、または設計行列が特異なシナリオ（参照との照合はせず、
# ComputationErrorの確認だけに使う）。
MULTINOMIAL_ERROR_PATH_SCENARIOS = BINARY_ERROR_PATH_SCENARIOS

# 参照実装と数値比較するシナリオ。主リファレンスとRクロスチェックが同じ定義を参照する。
MULTINOMIAL_NUMERIC_SCENARIOS = [
    s
    for s in MULTINOMIAL_SCENARIOS
    if s not in MULTINOMIAL_ERROR_PATH_SCENARIOS
]

# 参照実装（R）を尺度を戻したデータで回すシナリオと、凍結CSVの列に掛かっている倍率
# （`benchmark/nonlinear/references/multinomial.py`の`x_scales`）。
MULTINOMIAL_X_SCALES = {
    "scale_variance": {
        "x1": _SCALE_VARIANCE_X1_SCALE,
        "x2": _SCALE_VARIANCE_X2_SCALE,
    },
}

# k_maxのカテゴリ数（多項ロジットが受け付ける上限）。n=500で1カテゴリ約50観測。
MULTINOMIAL_K_MAX = 10

# near_separationで最後のカテゴリのx1の係数を上書きする値。分離せず、x1のSEがbaselineより
# 大きく膨らむ。
_MULTINOMIAL_NEAR_SEPARATION_BETA1 = 8.0

# sparse_categoryで最後のカテゴリの切片に足す値（比率が数%になる）。
_MULTINOMIAL_SPARSE_SHIFT = -3.5


def generate_multinomial_choice_dataset(
    scenario: str,
    n: int = 500,
    k: int = 3,
    n_categories: int = 4,
    seed: int = 42,
) -> tuple[pl.DataFrame, np.ndarray]:
    """順序のないカテゴリの被説明変数（コード`1..J`）を持つ合成データセットを生成する。

    効用`U_j = a_j + x'b_j + ε_j`（`ε_j`は独立な標準Gumbel。コード1が基準で`a_1 = 0`・
    `b_1 = 0`）の最大のカテゴリを`y`にする。これは多項ロジットの確率を持つ。2値モデルと
    共通のシナリオは`generate_binary_choice_dataset`と同じ`X`の作り方（`scale_variance`・
    `many_regressors`は未スケーリングの`X`で`y`を作り、出力直前に列と係数をスケーリングする）。

    Args:
        scenario: `MULTINOMIAL_SCENARIOS`のいずれか。
        n: サンプルサイズ（`small_n`は60に強制）。
        k: 説明変数の数（`many_regressors`は20、`k_min`は1に強制）。
        n_categories: カテゴリ数`J`（`small_n`・`k_min`は3、`k_max`は10に強制）。
        seed: 乱数シード。

    Returns:
        `(df, true_params)`。`df`は列`y`（Int64、`1..J`）と`x1..xk`。`true_params`は
        基準以外のカテゴリを外側にした`[a_j, b_j1..b_jk]`の並び（本実装の`params`の並び）。
        分離・共線のシナリオでは、`y`の生成に係数を使わない（または一部を上書きする）ので、
        返す値は参考値。

    Raises:
        ValueError: 未知のscenario、またはk不足の場合。
    """
    validate_choice(scenario, MULTINOMIAL_SCENARIOS, "scenario")
    rng = np.random.default_rng(seed)

    if scenario in ("small_n", "k_min"):
        n_categories = 3
    if scenario == "k_max":
        n_categories = MULTINOMIAL_K_MAX
    if scenario == "small_n":
        n = 60
    if scenario == "k_min":
        k = 1
    if scenario == "many_regressors":
        k = MANY_REGRESSORS_K
    n_equations = n_categories - 1

    if scenario == "many_regressors":
        magnitudes = _MANY_REGRESSORS_SLOPE_MAGNITUDE_BASE + (
            _MANY_REGRESSORS_SLOPE_MAGNITUDE_STEP * np.arange(k)
        )
        slopes = rng.choice([-1.0, 1.0], size=(n_equations, k)) * magnitudes
    else:
        slopes = rng.uniform(-1.0, 1.0, size=(n_equations, k))
    intercepts = rng.uniform(-0.5, 0.5, size=n_equations)

    multicollinear = ("moderate_multicollinearity", "high_condition_number")
    if scenario in multicollinear and k < 2:
        raise ValueError(f"{scenario} requires k >= 2")
    X = correlated_design_matrix(rng, scenario, n, k)

    needs_three = ("perfect_multicollinearity", "quasi_complete_separation")
    if scenario in needs_three and k < 3:
        raise ValueError(f"{scenario} requires k >= 3")
    if scenario == "perfect_multicollinearity":
        apply_perfect_multicollinearity(X)
    if scenario == "near_separation":
        slopes[-1, 0] = _MULTINOMIAL_NEAR_SEPARATION_BETA1
    if scenario == "quasi_complete_separation":
        X[:, 2] = (X[:, 2] > _QUASI_COMPLETE_DUMMY_THRESHOLD).astype(
            np.float64
        )
    if scenario == "sparse_category":
        intercepts[-1] += _MULTINOMIAL_SPARSE_SHIFT
    if scenario == "outlier_regressor":
        is_outlier = rng.uniform(size=n) < _OUTLIER_REGRESSOR_CONTAM_PROB
        outlier_vals = rng.normal(0.0, _OUTLIER_REGRESSOR_CONTAM_SCALE, size=n)
        X[:, 0] = np.where(is_outlier, outlier_vals, X[:, 0])

    utility = np.column_stack([np.zeros(n), intercepts + X @ slopes.T])
    noise = rng.gumbel(size=(n, n_categories))
    if scenario == "heteroskedastic":
        noise = noise * np.exp(_ORDERED_HETEROSKEDASTIC_LOG_SLOPE * X[:, :1])
    y = np.argmax(utility + noise, axis=1) + 1

    if scenario == "complete_separation":
        # カテゴリをx1の区間だけで決定論的に決める。
        edges = np.quantile(X[:, 0], np.arange(1, n_categories) / n_categories)
        y = np.searchsorted(edges, X[:, 0], side="left") + 1
    if scenario == "quasi_complete_separation":
        # ダミーが1の観測は全て最後のカテゴリ（ダミーが0の観測は全カテゴリが混在）。
        y = np.where(X[:, 2] == 1.0, n_categories, y)

    if scenario == "large_means":
        if k > len(_ORDERED_LARGE_MEANS):
            raise ValueError(
                f"{scenario} requires k <= {len(_ORDERED_LARGE_MEANS)}"
            )
        # `y`は中心化した列で作り、列をずらした分は切片に入れる。
        means = np.asarray(_ORDERED_LARGE_MEANS[:k])
        X = X + means
        intercepts = intercepts - slopes @ means
    if scenario == "scale_variance":
        if k < 2:
            raise ValueError(f"{scenario} requires k >= 2")
        X = X.copy()
        X[:, 0] *= _SCALE_VARIANCE_X1_SCALE
        X[:, 1] *= _SCALE_VARIANCE_X2_SCALE
        slopes = slopes.copy()
        slopes[:, 0] /= _SCALE_VARIANCE_X1_SCALE
        slopes[:, 1] /= _SCALE_VARIANCE_X2_SCALE
    if scenario == "many_regressors":
        col_scales = np.logspace(*_MANY_REGRESSORS_LOG_SCALE_RANGE, k)
        X = X * col_scales
        slopes = slopes / col_scales

    data: dict[str, np.ndarray] = {"y": y.astype(np.int64)}
    for j in range(k):
        data[f"x{j + 1}"] = X[:, j]
    true_params = np.column_stack([intercepts, slopes]).ravel()
    return pl.DataFrame(data), true_params


if __name__ == "__main__":
    from functools import partial

    from benchmark.common import preview_dataset

    link_arg = sys.argv[1] if len(sys.argv) > 1 else "logit"
    scenario_arg = sys.argv[2] if len(sys.argv) > 2 else "baseline"

    if link_arg == "tobit":
        scenario = (
            "moderate_censoring"
            if scenario_arg == "baseline"
            else scenario_arg
        )
        preview_df, preview_beta, (preview_lower, preview_upper) = (
            generate_censored_regression_dataset(scenario)
        )
        n_censored = 0
        if preview_lower is not None:
            n_censored += int((preview_df["y"] == preview_lower).sum())
        if preview_upper is not None:
            n_censored += int((preview_df["y"] == preview_upper).sum())
        print(f"scenario={scenario}, true_beta={preview_beta}")
        print(
            f"lower={preview_lower}, upper={preview_upper}, "
            f"censored fraction={n_censored / preview_df.height:.3f}"
        )
        print(preview_df.head())
    else:
        preview_dataset(
            scenario_arg,
            partial(generate_binary_choice_dataset, link=link_arg),
            extra_info_fn=lambda df: (
                f"link={link_arg}, y mean (class balance): {df['y'].mean():.3f}"
            ),
        )


# ── Heckman（標本選択モデル） ─────────────────────────────────────────
#
# 選択 `s = 1(γ0 + z'γ + u > 0)`、アウトカム `y = β0 + x'β + σ(ρu + √(1-ρ²)v)`（`u`・`v`は
# 独立な標準正規）。`y`は選択されない行で欠損にする。変数名は`x*`が`x`の列、`z*`が選択式だけの列
# （除外制約）。

# 基準の構成。各シナリオはここからの差分だけを持つ。
_HECKMAN_BASE: dict[str, object] = {
    "n": 500,
    "rho": 0.6,
    "sigma": 1.0,
    "selection_const": 0.3,
    "outcome_const": 1.0,
    "gamma": {"x1": 0.5, "z1": 0.8},
    "beta": {"x1": 0.7, "x2": -0.4},
    "seed": 42,
}

_HECKMAN_SCENARIO_CONFIG: dict[str, dict[str, object]] = {
    "baseline": {},
    "negative_rho": {"rho": -0.7},
    "rho_zero": {"rho": 0.0},
    # 両方の式の切片が0。切片なし（`include_intercept=False`）のケースに使う。
    "zero_intercepts": {"selection_const": 0.0, "outcome_const": 0.0},
    "small_n": {"n": 60},
    "high_variance": {"sigma": 10.0},
    "heteroskedastic": {},
    "moderate_multicollinearity": {},
    "high_condition_number": {},
    # 列の単位の差は`10^6`まで。`10^9`（`x1`は`10^6`倍、`x2`は`10^-3`倍）では、参照の R の
    # 3実装がどれも`solve()`で特異になる。大きな単位の差は`tests/cross_method/
    # test_unit_invariance.py`（`10^9`倍・`10^-9`倍）が確かめる。
    "scale_variance_mild": {},
    # 除外制約が弱く、逆ミルズ比が`x`とほぼ線形従属になる。
    "weak_exclusion": {"n": 1000, "gamma": {"x1": 1.0, "z1": 0.05}},
    "outlier_regressor": {},
    "many_regressors": {
        "n": 1000,
        "gamma": {
            **{f"x{j}": 0.15 for j in range(1, 6)},
            "z1": 0.5,
            "z2": -0.4,
            "z3": 0.3,
        },
        # 列の取り違えが見つかるように、間隔を空けた係数にする。
        "beta": {f"x{j}": 0.1 * j * (-1) ** j for j in range(1, 16)},
    },
    "light_selection": {"selection_const": 1.6},
    "heavy_selection": {"selection_const": -0.9, "n": 800},
    # 2つの式が列を共有しない。
    "separate_regressors": {"gamma": {"z1": 0.8, "z2": -0.5}},
    # アウトカム式の全列が選択式にも入り、除外制約の列が2つ。
    "shared_regressors": {
        "gamma": {"x1": 0.5, "x2": 0.3, "z1": 0.8, "z2": -0.5}
    },
    # `ρ̂`が`[-1, 1]`の外に出て丸められる（`generate_heckman_*fixtures.py`が生成時に確かめる）。
    "truncated_positive": {"n": 80, "rho": 0.98, "seed": 1},
    "truncated_negative": {"n": 80, "rho": -0.98, "seed": 1},
    # 選択された行が`[X, λ]`の列数より1つだけ多い（2段目の残差の自由度が1）。
    "boundary_df1": {
        "n": 40,
        "gamma": {"z1": 0.8},
        "beta": {"x1": 0.7},
        "n_selected": 4,
        "seed": 2,
    },
}

HECKMAN_SCENARIOS = list(_HECKMAN_SCENARIO_CONFIG)

_HECKMAN_HETEROSKEDASTIC_LOG_SLOPE = 0.5


def heckman_columns(scenario: str) -> tuple[list[str], list[str]]:
    """シナリオの`(x, x_select)`の列名。"""
    validate_choice(scenario, HECKMAN_SCENARIOS, "scenario")
    config = {**_HECKMAN_BASE, **_HECKMAN_SCENARIO_CONFIG[scenario]}
    return list(config["beta"]), list(config["gamma"])


def heckman_true_params(scenario: str) -> list[float]:
    """シナリオの真の係数（`[β, γ, ρσ]`の並び。切片を含む）。

    `scale_variance_mild`は列の単位を変える前の値。
    """
    validate_choice(scenario, HECKMAN_SCENARIOS, "scenario")
    config = {**_HECKMAN_BASE, **_HECKMAN_SCENARIO_CONFIG[scenario]}
    return [
        config["outcome_const"],
        *config["beta"].values(),
        config["selection_const"],
        *config["gamma"].values(),
        config["rho"] * config["sigma"],
    ]


def generate_heckman_scaling_dataset(
    n: int, k: int, seed: int
) -> pl.DataFrame:
    """性能比較用に、行数と説明変数の数を指定してHeckmanのデータを生成する。

    選択式の説明変数はアウトカム式の`x1..xk`と、選択式だけの`z1`（除外制約）。
    傾きは`1/√k`に比例させ、`k`を変えても選択される行の割合（約6割）と
    アウトカムの当てはまりが変わらないようにする。

    Args:
        n: 全行数。
        k: アウトカム式の説明変数の数。
        seed: 乱数シード。

    Returns:
        列`y`（選択されない行はnull）・`s`（0/1の選択の指示）・`x1..xk`・`z1`。
    """
    config = _HECKMAN_BASE
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    z = rng.standard_normal(n)
    u = rng.standard_normal(n)
    v = rng.standard_normal(n)

    signs = np.where(np.arange(k) % 2 == 0, 1.0, -1.0)
    gamma = signs * 0.5 / np.sqrt(k)
    beta = signs * 0.7 / np.sqrt(k)
    selected = config["selection_const"] + x @ gamma + 0.8 * z + u > 0
    rho = config["rho"]
    error = config["sigma"] * (rho * u + np.sqrt(1.0 - rho**2) * v)
    outcome = config["outcome_const"] + x @ beta + error

    frame = pl.DataFrame(
        {
            "y": outcome,
            "s": selected.astype(np.int64),
            **{f"x{j + 1}": x[:, j] for j in range(k)},
            "z1": z,
        }
    )
    return frame.with_columns(y=pl.when(pl.col("s") == 1).then(pl.col("y")))


def generate_heckman_dataset(scenario: str) -> pl.DataFrame:
    """Heckmanの標本選択モデルの合成データセットを生成する。

    Args:
        scenario: `HECKMAN_SCENARIOS`のいずれか。

    Returns:
        列`y`（選択されない行はnull）・`s`（0/1の選択の指示）と、`x`・`x_select`の列。

    Raises:
        ValueError: 未知のscenarioの場合。
    """
    x_names, x_select_names = heckman_columns(scenario)
    config = {**_HECKMAN_BASE, **_HECKMAN_SCENARIO_CONFIG[scenario]}
    n = config["n"]
    rng = np.random.default_rng(config["seed"])

    design = correlated_design_matrix(rng, scenario, n, len(x_names))
    if scenario == "outlier_regressor":
        is_outlier = rng.uniform(size=n) < _OUTLIER_REGRESSOR_CONTAM_PROB
        outliers = rng.normal(0.0, 5.0, size=n)
        design[:, 0] = np.where(is_outlier, outliers, design[:, 0])
    columns = {name: design[:, j] for j, name in enumerate(x_names)}
    for name in x_select_names:
        if name not in columns:
            columns[name] = rng.standard_normal(n)

    u = rng.standard_normal(n)
    v = rng.standard_normal(n)
    index = sum(g * columns[name] for name, g in config["gamma"].items())
    latent_selection = config["selection_const"] + index + u
    if "n_selected" in config:
        # 選択の潜在変数が大きい順に`n_selected`行を選ぶ（切片をずらした閾値と同じ）。
        order = np.argsort(latent_selection)[::-1][: config["n_selected"]]
        selected = np.zeros(n, dtype=bool)
        selected[order] = True
    else:
        selected = latent_selection > 0

    rho = config["rho"]
    error = config["sigma"] * (rho * u + np.sqrt(1.0 - rho**2) * v)
    if scenario == "heteroskedastic":
        error = error * np.exp(
            _HECKMAN_HETEROSKEDASTIC_LOG_SLOPE * columns[x_names[0]]
        )
    outcome = config["outcome_const"] + error
    outcome += sum(b * columns[name] for name, b in config["beta"].items())

    # 列の単位だけを変える（`y`と選択は変えない）。
    if scenario == "scale_variance_mild":
        columns["x1"] = columns["x1"] * 1e3
        columns["x2"] = columns["x2"] * 1e-3

    frame = pl.DataFrame(
        {"y": outcome, "s": selected.astype(np.int64), **columns}
    )
    return frame.with_columns(y=pl.when(pl.col("s") == 1).then(pl.col("y")))
