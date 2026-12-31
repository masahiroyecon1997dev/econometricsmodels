"""OrderedProbitの実行時間・メモリ使用量を statsmodels と比較するベンチマークスクリプト。

CLAUDE.md 2章「計算コアはRustで実装し高速化」の狙いを定量的に裏付けるため、
`OrderedProbit(...).fit()` 全体（Python API呼び出し、Arrow変換・PyO3オーバーヘッド込みの
エンドツーエンド）を計測する。

計測ハーネス（サブプロセス隔離・ウォームアップ＋中央値・ピークRSS・releaseビルド
検知・スレッド数の固定）は `performance/_perf_harness.py` に共通化してある。本
ファイルは OrderedProbit 固有のアダプタのみを定義する。リンク以外は
`compare_ordered_logit.py` と同じ形（軸の取り方・大標本点・method 軸は
`compare_probit.py` と同型）。

## リファレンス実装と計測範囲の対称性（重要）

リファレンスは statsmodels の `OrderedModel`（`distr="probit"`、正確性検証の主
リファレンスと同じ。`benchmark/nonlinear/references/ordered.py`）。

- **statsmodels のスコア・Hessian は数値微分**: `OrderedModel` は
  `GenericLikelihoodModel` の `approx_fprime`/`approx_hess` を使う。Hessian は
  パラメータ数 `p = k + K - 1` の2乗に比例する回数の対数尤度評価で作るため、
  statsmodels の時間は `k`・`K` に強く依存する。engine は解析的なスコア・Hessian
  なので、この比較には「Rust か Python か」に加えて「解析微分か数値微分か」の
  違いが混ざる（statsmodels に解析微分の経路は無い）。
- **遅延評価プロパティ**: engine は係数・標準誤差と同じ呼び出しで、対数尤度・
  閾値だけのモデルの対数尤度・尤度比統計量・そのp値・McFadden擬似R²・AIC・BIC
  まで常に一括計算する。statsmodels はこれらを遅延評価にしているので、
  `_fit_once_statsmodels` は `.fit()` 直後に `llf`/`llnull`/`llr`/`llr_pvalue`/
  `prsquared`/`aic`/`bic` へ明示的にアクセスする。`OrderedModel` の `llnull` は
  2値モデルと違い再 fit せず、開始値（観測された累積比率から作る閾値、傾きは0。
  閾値だけのモデルの MLE そのもの）での対数尤度を1回評価するだけなので、この
  アクセスで増える時間は小さい。engine が一括計算する標準誤差・z・p値・信頼区間
  に対応する statsmodels の `bse`/`pvalues`/`conf_int` は、共分散行列から O(p)
  で作るだけで数秒の fit に対して無視できるので、アクセスしない（Probit と同じ）。
- **閾値の尺度**: statsmodels は閾値を `τ_1` と `log(τ_j - τ_{j-1})` で推定する。
  正確性検証のアダプタが行う直接の `τ` への変換（デルタ法）は本実装の出力に
  合わせるための後処理で、statsmodels の推定そのものではないので計測に含めない。
- **モデルの組み立て**: formula ではなく `OrderedModel(endog, exog)` で組み立てる
  （正確性検証のアダプタと同じ。`OrderedModel.from_formula` は切片の扱いに注意が
  要り、formula の解析は推定と関係が無い）。列の選択は計測区間の外、モデルの生成
  （カテゴリの検査を含む）は engine の入力検証と対になるので計測区間に含める。

## 最適化器と収束条件

engine・statsmodels とも Newton-Raphson（engine は `solver="newton"`、statsmodels は
`method="newton"`）で、収束条件は**両者の既定値**を使う（statsmodels は `tol=1e-8`
のパラメータ変化、engine は勾配ノルム）。statsmodels の既定の最適化器 `nm`
（Nelder-Mead）は収束が遅く公平な比較にならないので使わない。

正確性検証のアダプタは statsmodels の `tol` を `1e-14` に締めているが、性能比較では
使わない: 数値 Hessian のノイズでパラメータ変化が `1e-14` を下回らず、n=10,000・
k=5・K=4 でも200反復で収束しない（約16.5秒。OrderedLogit は n=10,000 なら67反復で
収束し、n=100,000 で収束しなかったので、probit の方が厳しい）。既定の `tol`
なら engine 5反復・statsmodels 6反復で収束し、対数尤度の差は絶対値で1e-10未満
（2026-11-29のスポット計測。`docs/performance/ordered_probit.md`「計測方法」参照）。

## 軸と cov_type の範囲

- **データ**: `generate_ordered_choice_dataset("baseline", link="probit")`、
  カテゴリ数は既定の `K=4`（全軸で固定）。K の掃引は行わない（engine の時間は
  K にほぼ依らない。`docs/performance/ordered_probit.md`「考察」参照）。
- **n 軸**（k=5、classical）: 10,000 / 100,000 を statsmodels と比較する。
  大標本点は下記。
- **k 軸**（n=10,000、classical）: k=5・20。
- **cov 軸**（n=100,000・k=5、newton）: 標準誤差の種類を全て回す。`classical`・
  `opg`・`hc0`・`hc1`、cluster の 2×2（G=50 / G=n/10 × random / sorted）。
  **`opg` と `hc1` は engine 単独で測る**: statsmodels の `OrderedModel` は
  `cov_type="opg"` を受け付けず（`ValueError`）、`hc1` には小標本補正が無い（実体が
  `hc0` と同じ。`benchmark/nonlinear/references/ordered.py`）。OPG の共分散は
  結果の別属性 `covjac`/`bsejac`（数値微分のスコアから作る）として持つが、
  `cov_type` の経路ではなく既定の共分散に上乗せして計算するものなので、計測しない。

## n 軸の大標本点（classical・engine 単独のみ n=200,000 / 1,000,000）

- statsmodels は n=1,000,000 で1回の fit が約55秒（n=100,000 の実測約5.5秒から
  n に比例するとして外挿）かかるので、比較は n=100,000 までにし、大標本は engine
  単独で測る（`compare_probit.py`・`compare_ordered_logit.py` と同じ形）。
- **n=1,000,000 は大標本での健全性の回帰ガード**。`_perf_harness._run_isolated` は
  `check=True` なので、engine の `.fit()` が例外を投げれば benchmark ジョブが失敗
  する。分離の判定（LP）も収束後に毎回走るので、
  その時間・ピークRSS もこの点に含まれる。
- **n=200,000 は n スケーリングのデータ点＋安価な早期警告**。
- **反復回数の上限**（`max_n_iter`）: n=1,000,000・newton の `n_iter` が7を超えると
  benchmark ジョブが失敗する（実測5反復・約2秒）。「収束はするが反復・cost評価が
  増えて遅くなる」退行は、例外を投げず `check=True` を通るためこの上限で捕捉する。
  **OrderedLogit と違い、この上限は補償和と `BelowCostResolution` の退行を検知
  しない**: コストの対数尤度の総和を補償和にした対応と、予測減少量がコストの
  分解能以下ならコスト比較を省く対応を、片方でも両方でも戻して測ると、この点
  （seed=42）では `n_iter` は5のままだった（両方戻すと時間は約1.2倍。OrderedLogit
  は同じ実験で5→10反復）。seed を変えると両方戻しで6反復になるものもあったが、
  ガードの点は増やさない。この2つの対応の回帰ガードは engine の単体テストと、
  OrderedLogit・Probit・Tobit の `max_n_iter` が担う（コストの総和と Newton の
  ステップは順序モデルの両リンクで共有）。上限は OrderedLogit と同じ実測+2反復で、
  反復数が倍になるような粗い退行を捕捉する。CPU・libm の違いで反復数が1〜2ずれても
  誤検知しない。誤検知したときは、上限を上げる前に CI 上の実測 `n_iter` を確認する。
- このガードの限界（単一 seed=42・リリース単位で発火・silently-wrong な収束は
  対象外）は `compare_tobit.py`「## n 軸の大標本点」と同じ。

## method（オプティマイザ）の範囲

n/k スイープは newton で回す。加えて `bfgs`/`lbfgs` を **method 軸**として
代表点1つ（classical・k=5・n=100,000）で計測する（`PerfAdapter.extra_methods`）。
statsmodels も同じ名前の method（scipy の BFGS / L-BFGS-B、既定の収束条件）で
測る。**statsmodels の bfgs/lbfgs は engine より手前で止まる**: 代表点で engine
newton との傾きの最大相対差が bfgs 約8e-7・lbfgs 約1e-5（engine の bfgs/lbfgs は
2e-9 以内。OrderedLogit の statsmodels の約2e-4・2e-5より小さい）なので、method
軸の statsmodels の時間は、緩い停止条件の分だけ短く出ている
（`docs/performance/ordered_probit.md`「計測方法」参照）。収束条件は既定のままに
する（Logit/Probit と同じ。締めると数値微分の勾配のノイズで止まらなくなりうる）。

使用例（リポジトリルートから）:
    # 一括実行（全軸、結果をJSONに保存）
    python -m performance.compare_ordered_probit \\
        --output docs/performance/results/ordered_probit.json

    # 単体計測（デバッグ用）。一括実行と条件を揃えるにはスレッド数を1に固定する
    # （一括実行では `_perf_harness._run_isolated` が自動で設定する）。
    RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python -m performance.compare_ordered_probit \\
        --worker --library engine --cov-case cluster_g50_random --n 1000 --k 5
"""

from __future__ import annotations

import statsmodels

from benchmark.nonlinear.datasets import generate_ordered_choice_dataset
from performance._perf_harness import (
    CovCase,
    FitContext,
    PerfAdapter,
    ReferenceInput,
    cluster_cases,
    run_cli,
)

_ENGINE_COV_TYPES = ("classical", "opg", "hc0", "hc1")

_COV_CASES = (
    CovCase("classical", "classical"),
    # statsmodels の OrderedModel は cov_type="opg" を受け付けず（OPG は別属性の
    # covjac/bsejac で、cov_type の経路ではない）、hc1 には小標本補正が無い
    # （実体が hc0 と同じ。`benchmark/nonlinear/references/ordered.py` 参照）
    # ため、この2つは engine 単独で測る（モジュール docstring「軸と cov_type」）。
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


def _build_dataframe(n: int, k: int, seed: int):
    df, _ = generate_ordered_choice_dataset(
        "baseline", link="probit", n=n, k=k, seed=seed
    )
    return df


def _fit_once_engine(ctx: FitContext):
    from econometricsmodels import OrderedProbit, OrderedProbitOptions

    if ctx.cov_type in _ENGINE_COV_TYPES:
        options = OrderedProbitOptions(
            cov_type=ctx.cov_type, solver=ctx.method
        )
    elif ctx.cov_type == "cluster":
        options = OrderedProbitOptions(
            cov_type="cluster",
            cluster=ctx.cluster,
            solver=ctx.method,
        )
    else:
        raise ValueError(f"unknown cov_type: {ctx.cov_type!r}")
    return OrderedProbit(
        ctx.df, y=ctx.y_col, x=ctx.x_cols, options=options
    ).fit()


def _build_reference_input(ctx: FitContext) -> ReferenceInput:
    data = ctx.pandas_df
    return ReferenceInput(
        model={
            "endog": data[ctx.y_col].to_numpy(),
            "exog": data[ctx.x_cols].to_numpy(),
        },
        groups=None if ctx.cluster is None else data[ctx.cluster].to_numpy(),
    )


def _fit_once_statsmodels(ctx: FitContext):
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    if ctx.cov_type not in _STATSMODELS_COV_TYPES:
        raise ValueError(f"unknown cov_type: {ctx.cov_type!r}")
    fit_kwargs: dict = {
        "method": ctx.method,
        "disp": False,
        "cov_type": _STATSMODELS_COV_TYPES[ctx.cov_type],
    }
    if ctx.cov_type == "cluster":
        fit_kwargs["cov_kwds"] = {"groups": ctx.reference.groups}
    model = OrderedModel(**ctx.reference.model, distr="probit")
    res = model.fit(**fit_kwargs)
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


ORDERED_PROBIT_ADAPTER = PerfAdapter(
    method="ordered_probit",
    module="performance.compare_ordered_probit",
    libraries=("engine", "statsmodels"),
    cov_cases=_COV_CASES,
    reference_versions=lambda: {
        "statsmodels_version": statsmodels.__version__
    },
    build_dataframe=_build_dataframe,
    build_reference_input=_build_reference_input,
    fit_once=_fit_once,
    # statsmodels 比較は n=100,000 まで（n=1,000,000 は外挿で1回約55秒）。
    n_sweep=(10_000, 100_000),
    # classical・engine 単独のみ追加する大標本点。n=1,000,000 は大標本での
    # 健全性（収束・分離の LP を含む時間とピークRSS）の回帰ガード、n=200,000 は
    # n スケーリングのデータ点＋早期警告。詳細・限界は docstring
    # 「## n 軸の大標本点」参照。
    n_sweep_engine_only=(200_000, 1_000_000),
    # 反復回数の上限（実測5。補償和と BelowCostResolution を両方戻しても5の
    # ままで、それらの退行は検知しない。粗い退行のガード。docstring
    # 「反復回数の上限」参照）。
    max_n_iter={("newton", 1_000_000): 7},
    # method 軸: bfgs/lbfgs を代表点（classical・k=5・n=100,000）で計測する。
    extra_methods=("bfgs", "lbfgs"),
)


if __name__ == "__main__":
    run_cli(ORDERED_PROBIT_ADAPTER, doc=__doc__)
