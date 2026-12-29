"""Heckman の実行時間・ピークRSS を計測するベンチマークスクリプト（engine 単独）。

`Heckman(...).fit()` 全体（Python API 呼び出し、Arrow 変換・PyO3 オーバーヘッド込みの
エンドツーエンド）を計測する。n・k 軸の推定量は two-step（選択式の Probit と、逆ミルズ比を
加えた最小二乗、両方の段階を反映した共分散）。最尤推定は method 軸（`classical`）と、cov 軸の
`opg`（最尤推定だけの標準誤差）で測る。

計測ハーネス（サブプロセス隔離・ウォームアップ＋中央値・ピークRSS・release ビルド
検知・スレッド数の固定）は `performance/_perf_harness.py` に共通化してある。本
ファイルは Heckman 固有のアダプタのみを定義する。

## engine 単独で計測する

正確性検証の参照実装は R の `sampleSelection` だが、共通ハーネスは同じ Python
プロセス内で推定を繰り返して測るので、R は測れない。statsmodels 0.15.0 に
Heckman は無い。statsmodels の Probit と OLS を組み合わせても、補正した標準誤差を
計算しない分だけ処理範囲が狭く、比較にならない。

## データと軸

`k` はアウトカム式の説明変数の数（`x1..xk`）。選択式はこれに除外制約の列 `z1` を
足した `k + 1` 個で、`n` は選択されない行を含む全行数（選択される行は約6割）。

- **n 軸**（k=5 固定、newton）: classical のみ n=10,000・100,000 と、大標本点
  200,000・1,000,000。
- **k 軸**（n=10,000 固定、newton）: k=5・20、classical のみ。
- **cov 軸**（n=100,000・k=5、newton）: `classical`・`hc0`・`hc1`、cluster の 2×2
  （G=50 / G=n/10 × random / sorted）、最尤推定の `opg`。
- **method 軸**: 選択式の Probit の solver（`bfgs`・`lbfgs`）と、最尤推定（`mle_newton`）
  を代表点1つ（classical・k=5・n=100,000）で計測する。

大標本点でジョブが失敗するのは、`.fit()` が例外を投げたときだけ（実行時間とピークRSSの
退行は、前の版との比較の警告で見る）。反復回数の上限（`max_n_iter`）は持たない。選択式の Probit は `compare_probit.py` と
同じソルバーで、そちらの上限が同じ経路を検査する。

使用例（リポジトリルートから）:
    # 一括実行（全軸、結果をJSONに保存）
    python -m performance.compare_heckman \\
        --output docs/performance/results/heckman.json

    # 単体計測（デバッグ用）。一括実行と条件を揃えるにはスレッド数を1に固定する
    # （一括実行では `_perf_harness._run_isolated` が自動で設定する）。
    RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python -m performance.compare_heckman \\
        --worker --library engine --cov-case cluster_g50_random --n 1000 --k 5
"""

from __future__ import annotations

from benchmark.nonlinear.datasets import generate_heckman_scaling_dataset
from performance._perf_harness import (
    CovCase,
    FitContext,
    PerfAdapter,
    cluster_cases,
    run_cli,
)

_ENGINE_COV_TYPES = ("classical", "opg", "hc0", "hc1")
_MLE_METHOD = "mle_newton"

_COV_CASES = (
    CovCase("classical", "classical"),
    CovCase("hc0", "hc0"),
    CovCase("hc1", "hc1"),
    *cluster_cases(),
    # `opg`は最尤推定だけが受け付ける。
    CovCase("mle_opg", "opg", method=_MLE_METHOD),
)


def _fit_once(ctx: FitContext):
    from econometricsmodels import Heckman, HeckmanOptions

    # method は two-step の選択式の solver か、最尤推定（solver は newton）。
    if ctx.method == _MLE_METHOD:
        estimator, solver = "mle", "newton"
    else:
        estimator, solver = "two_step", ctx.method
    if ctx.cov_type in _ENGINE_COV_TYPES:
        cluster = None
    elif ctx.cov_type == "cluster":
        cluster = ctx.cluster
    else:
        raise ValueError(f"unknown cov_type: {ctx.cov_type!r}")
    options = HeckmanOptions(
        estimator=estimator,
        cov_type=ctx.cov_type,
        cluster=cluster,
        solver=solver,
    )
    return Heckman(
        ctx.df,
        y=ctx.y_col,
        x=ctx.x_cols,
        selected="s",
        x_select=[*ctx.x_cols, "z1"],
        options=options,
    ).fit()


HECKMAN_ADAPTER = PerfAdapter(
    method="heckman",
    module="performance.compare_heckman",
    # インプロセス計測できるリファレンス実装が無いため engine 単独
    # （module docstring「engine 単独で計測する」参照）。
    libraries=("engine",),
    cov_cases=_COV_CASES,
    # engine は git ハッシュで足りるため記録するリファレンス版は無い。
    reference_versions=dict,
    build_dataframe=generate_heckman_scaling_dataset,
    fit_once=_fit_once,
    # Probit・Tobit と n の刻み・method 軸の代表点（n=100,000）を揃える。
    n_sweep=(10_000, 100_000),
    n_sweep_engine_only=(200_000, 1_000_000),
    extra_methods=("bfgs", "lbfgs", _MLE_METHOD),
)


if __name__ == "__main__":
    run_cli(HECKMAN_ADAPTER, doc=__doc__)
