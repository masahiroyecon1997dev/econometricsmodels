"""MultinomialLogitの実行時間・メモリ使用量を statsmodels と比較するベンチマークスクリプト。

CLAUDE.md 2章「計算コアはRustで実装し高速化」の狙いを定量的に裏付けるため、
`MultinomialLogit(...).fit()` 全体（Python API呼び出し、Arrow変換・PyO3オーバーヘッド
込みのエンドツーエンド）を計測する。

計測ハーネス（サブプロセス隔離・ウォームアップ＋中央値・ピークRSS・releaseビルド
検知・スレッド数の固定）は `performance/_perf_harness.py` に共通化してある。本
ファイルは MultinomialLogit 固有のアダプタのみを定義する。

## リファレンス実装と計測範囲の対称性（重要）

リファレンスは statsmodels の `MNLogit`（正確性検証の主リファレンスと同じ）。

- **遅延評価プロパティ**: engine は係数・標準誤差と同じ呼び出しで、対数尤度・
  切片だけのモデルの対数尤度・尤度比統計量・そのp値・McFadden擬似R²・AIC・BIC
  まで常に一括計算する。`_fit_once_statsmodels` は `.fit()` 直後に `llf`/`llnull`/
  `llr`/`llr_pvalue`/`prsquared`/`aic`/`bic` へ明示的にアクセスする。
- **statsmodels の時間の大半は `llnull` になる**: `MNLogit` の `llnull` は切片だけの
  モデルを数値最適化で推定し直す（engine はカテゴリの度数から閉形式で求める）。
  この推定は本体の推定より重いことが多く、速度比は「同じ出力を得るまでの時間」の
  比で、推定の計算コアだけの比ではない（内訳は
  `docs/performance/multinomial_logit.md`）。engine が一括計算する標準誤差・z・
  p値・信頼区間に対応する `bse`/`pvalues`/`conf_int` は共分散行列から作るだけなので
  アクセスしない（Probit と同じ）。
- **モデルの組み立て**: formula ではなく `MNLogit(endog, exog)` で組み立てる
  （formula の解析は推定と関係が無い）。定数列の追加は計測区間の外、モデルの生成
  （カテゴリの検査を含む）は engine の入力検証と対になるので計測区間に含める。

## 最適化器と収束条件

engine・statsmodels とも Newton-Raphson（engine は `solver="newton"`、statsmodels は
`method="newton"`）で、収束条件は両者の既定値を使う。

## 軸と cov_type の範囲

- **データ**: `generate_multinomial_choice_dataset("baseline")`、カテゴリ数は
  `J=4`（n・k・cov 軸と bfgs/lbfgs で固定）。
- **n 軸**（k=5、classical）: 10,000 / 100,000 を statsmodels と比較する。
  200,000 / 1,000,000 は engine 単独。
- **k 軸**（n=10,000、classical）: k=5・20。
- **cov 軸**（n=100,000・k=5）: `classical`・`opg`・`hc0`・`hc1`、cluster の 2×2。
  `opg` と `hc1` は engine 単独（statsmodels の `MNLogit` は `opg` を持たず、`hc1` は
  `hc0` と同じ値を返す）。

## method 軸（solver と、カテゴリの多い2点）

`PerfAdapter.extra_methods` に、solver の違い（`bfgs`・`lbfgs`、J=4）に加えて、
カテゴリ数を変えた2点を置く（FE が method でパネルの形を変えるのと同じ仕組み）。
カテゴリ数が増えると通る経路の重みが変わり、J=4 だけでは退行が見えないため。

- **`ten_categories`**（J=10、k=5、n=100,000。statsmodels と比較）: 方程式が9個の
  ときの勾配・Hessian。
- **`ten_categories_many_regressors`**（J=10、k=20、n=10,000。engine 単独）: 係数が
  189個のときの分離検出（多項ロジット専用の双対単体法）。J=4・k=5 では分離検出が
  時間のごく一部で、2倍遅くなっても退行チェックの閾値に届かないが、この点では
  大きな割合を占める（開発機の内訳計測による。CI では未確認）。statsmodels は
  この大きさでメモリを数GB使うので測らない。

どちらも solver は newton。限界効果は他の手法と同じく計測しない。

## n 軸の大標本点（classical・engine 単独のみ n=200,000 / 1,000,000）

- statsmodels は n=1,000,000 の1回が10秒以上かかるので、比較は n=100,000 までにし、
  大標本は engine 単独で測る（`compare_ordered_logit.py` と同じ形）。
- **n=1,000,000 は大標本での健全性の回帰ガード**。`_perf_harness._run_isolated` は
  `check=True` なので、engine の `.fit()` が例外を投げれば benchmark ジョブが失敗
  する。分離の判定（LP）も収束後に毎回走る。
- **反復回数の上限**（`max_n_iter`）: n=1,000,000・newton の `n_iter` が7を超えると
  benchmark ジョブが失敗する（実測5反復）。二次収束が崩れて反復が増える退行
  （Hessian・初期値の誤り等）が対象。**補償和と `BelowCostResolution` を戻しても
  反復数は5のまま**で、この2つは検知できない（`compare_ordered_logit.py` 等とは
  違う。実測は `docs/performance/multinomial_logit.md`「既知の限界」）。

使用例（リポジトリルートから）:
    # 一括実行（全軸、結果をJSONに保存）
    python -m performance.compare_multinomial_logit \
        --output docs/performance/results/multinomial_logit.json

    # 単体計測（デバッグ用）。一括実行と条件を揃えるにはスレッド数を1に固定する
    # （一括実行では `_perf_harness._run_isolated` が自動で設定する）。
    RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python -m performance.compare_multinomial_logit \
        --worker --library engine --cov-case cluster_g50_random --n 1000 --k 5
"""

from __future__ import annotations

from functools import partial

import polars as pl
import statsmodels

from benchmark.nonlinear.datasets import generate_multinomial_choice_dataset
from performance._perf_harness import (
    CovCase,
    FitContext,
    PerfAdapter,
    ReferenceInput,
    cluster_cases,
    run_cli,
)

_ENGINE_COV_TYPES = ("classical", "opg", "hc0", "hc1")

_N_CATEGORIES = 4
_MANY_CATEGORIES = 10

# method 軸のうち、solver ではなくデータの形（カテゴリ数・大きさ）を変える点。
_TEN_CATEGORIES = "ten_categories"
_TEN_CATEGORIES_MANY_REGRESSORS = "ten_categories_many_regressors"
_SOLVERS = ("newton", "bfgs", "lbfgs")

_COV_CASES = (
    CovCase("classical", "classical"),
    # statsmodels の MNLogit は opg を持たず、hc1 は hc0 と同じ値を返すので、
    # この2つは engine 単独で測る。
    CovCase("opg", "opg", libraries=("engine",)),
    CovCase("hc0", "hc0"),
    CovCase("hc1", "hc1", libraries=("engine",)),
    *cluster_cases(),
)

# statsmodels の `cov_type` の名前（classical は既定の "nonrobust"）。
_STATSMODELS_COV_TYPES = {
    "classical": "nonrobust",
    "hc0": "HC0",
    "cluster": "cluster",
}


def _build_dataframe(
    n: int, k: int, seed: int, n_categories: int = _N_CATEGORIES
) -> pl.DataFrame:
    df, _ = generate_multinomial_choice_dataset(
        "baseline", n=n, k=k, n_categories=n_categories, seed=seed
    )
    return df


def _solver(method: str) -> str:
    """method 軸の名前から solver を決める（データの形の点は newton）。"""
    return method if method in _SOLVERS else "newton"


def _fit_once_engine(ctx: FitContext):
    from econometricsmodels import MultinomialLogit, MultinomialLogitOptions

    solver = _solver(ctx.method)
    if ctx.cov_type in _ENGINE_COV_TYPES:
        options = MultinomialLogitOptions(cov_type=ctx.cov_type, solver=solver)
    elif ctx.cov_type == "cluster":
        options = MultinomialLogitOptions(
            cov_type="cluster",
            cluster=ctx.cluster,
            solver=solver,
        )
    else:
        raise ValueError(f"unknown cov_type: {ctx.cov_type!r}")
    return MultinomialLogit(
        ctx.df, y=ctx.y_col, x=ctx.x_cols, options=options
    ).fit()


def _build_reference_input(ctx: FitContext) -> ReferenceInput:
    import statsmodels.api as sm

    data = ctx.pandas_df
    return ReferenceInput(
        model={
            "endog": data[ctx.y_col].to_numpy(),
            "exog": sm.add_constant(data[ctx.x_cols].to_numpy()),
        },
        groups=None if ctx.cluster is None else data[ctx.cluster].to_numpy(),
    )


def _fit_once_statsmodels(ctx: FitContext):
    import statsmodels.api as sm

    if ctx.cov_type not in _STATSMODELS_COV_TYPES:
        raise ValueError(f"unknown cov_type: {ctx.cov_type!r}")
    fit_kwargs: dict = {
        "method": _solver(ctx.method),
        "disp": 0,
        "cov_type": _STATSMODELS_COV_TYPES[ctx.cov_type],
    }
    if ctx.cov_type == "cluster":
        fit_kwargs["cov_kwds"] = {"groups": ctx.reference.groups}
    res = sm.MNLogit(**ctx.reference.model).fit(**fit_kwargs)
    # engine と計測範囲を揃えるため、遅延評価プロパティを明示的に確定させる
    # （モジュール docstring「計測範囲の対称性」参照）。
    _ = (
        res.llf,
        res.llnull,
        res.llr,
        res.llr_pvalue,
        res.prsquared,
        res.aic,
        res.bic,
    )
    return res


def _fit_once(ctx: FitContext):
    if ctx.library == "engine":
        return _fit_once_engine(ctx)
    if ctx.library == "statsmodels":
        return _fit_once_statsmodels(ctx)
    raise ValueError(f"unknown library: {ctx.library!r}")


MULTINOMIAL_LOGIT_ADAPTER = PerfAdapter(
    method="multinomial_logit",
    module="performance.compare_multinomial_logit",
    libraries=("engine", "statsmodels"),
    cov_cases=_COV_CASES,
    reference_versions=lambda: {
        "statsmodels_version": statsmodels.__version__
    },
    build_dataframe=_build_dataframe,
    build_reference_input=_build_reference_input,
    fit_once=_fit_once,
    # statsmodels 比較は n=100,000 まで（n=1,000,000 は1回が10秒以上）。
    n_sweep=(10_000, 100_000),
    n_sweep_engine_only=(200_000, 1_000_000),
    # 反復回数の上限（実測5。docstring「反復回数の上限」参照）。
    max_n_iter={("newton", 1_000_000): 7},
    extra_methods=(
        "bfgs",
        "lbfgs",
        _TEN_CATEGORIES,
        _TEN_CATEGORIES_MANY_REGRESSORS,
    ),
    method_dataframes={
        name: partial(_build_dataframe, n_categories=_MANY_CATEGORIES)
        for name in (_TEN_CATEGORIES, _TEN_CATEGORIES_MANY_REGRESSORS)
    },
    method_sizes={_TEN_CATEGORIES_MANY_REGRESSORS: (10_000, 20)},
    method_libraries={_TEN_CATEGORIES_MANY_REGRESSORS: ("engine",)},
)


if __name__ == "__main__":
    run_cli(MULTINOMIAL_LOGIT_ADAPTER, doc=__doc__)
