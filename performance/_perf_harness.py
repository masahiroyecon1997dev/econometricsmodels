"""手法非依存の性能比較ハーネス（サブプロセス隔離・タイミング・ピークRSS計測）。

各 `performance/compare_<method>.py` は、手法固有の「変わる部分」を
`PerfAdapter` にまとめてこのモジュールの `run_cli()` に渡す。ハーネス側は
以下の「手法によらず共通の骨格」を担う。

- **`engine` は必ずreleaseビルドで計測する**: `uv run maturin develop`（デフォルト、
  debugビルド）と `--release` とで実行時間が最大140倍変わることを実測で確認済み
  （`docs/performance/ols.md`「最重要の教訓」）。debugビルドのままだと
  「engineがリファレンス実装より大幅に遅い」という誤った結論に至る。実行前に必ず
  `uv run maturin develop --release` を実行すること。`_worker()` 内で `.so` ファイル
  サイズによる簡易チェックを行い、debugビルドの疑いがある場合は警告を出す。
- **メモリ計測に `tracemalloc` は使わない**: `tracemalloc` はPythonのpymallocフックのみを
  追跡するため、`engine` 内部（faerの行列確保等、Rustのヒープ）やnumpy配列のバッファの
  ようなネイティブメモリ確保を捕捉できない（設計行列だけで80MB相当のケースでも
  3.8KB程度しか検知しないことを実測で確認）。リファレンス実装側も同様に過小評価される
  ため公平な比較にならない。→ **プロセス単位のピークRSS**
  （`resource.getrusage(RUSAGE_SELF).ru_maxrss`）を使う。
- **サブプロセス隔離**: 1計測点＝1サブプロセス。同一プロセス内で複数ライブラリ・
  複数計測点を連続実行すると、アロケータが解放済みメモリを保持したままになり
  （OSに返却されない）後続の計測のRSSが汚染される。サブプロセスならピークRSSが
  その計測点だけの値になる。
- **ウォームアップ**: 計測対象のライブラリ・cov_typeで1回ウォームアップ実行してから
  タイミング計測に入る（初回呼び出し特有の一回性オーバーヘッドを除外するため）。
- **ピークRSSは最初の推定（ウォームアップ）の直後に読む**: 1回推定したプロセスの値に
  する。参照実装の結果オブジェクトはモデルとデータを抱えるので、繰り返しの後に読むと
  「1回分の推定＋前の結果」になる。時間の計測中にウォームアップの結果を解放して避ける
  方法は、アロケータ（glibc）のメモリの再利用が変わって実行時間まで変わるので採らない
  （WLS の engine が約1.3倍遅く出た）。
- **実行時間**: ウォームアップ後、`repeats` 回実行し中央値を採用する
  （`time.perf_counter()`。外れ値の影響を避けるため平均ではなく中央値）。
- **DataFrame→pandas変換は計測区間の外**: リファレンス実装（statsmodels/linearmodels）に
  渡すには `df.to_pandas()` が必要だが、これはライブラリ本体の
  仕事ではなく変換コストなので、`_worker()` が計測ループの外で1回だけ実施し、
  `FitContext.pandas_df` として渡す（`.claude/rules/performance-benchmarking.md`「パフォーマンス
  比較（ベンチマーク）の方法論」）。**単純な`to_pandas()`だけでは足りない手法
  （linearmodelsがMultiIndex(entity, time)を要求するパネル系のFE/RE等）は、
  `PerfAdapter.build_pandas_df`でこの変換ステップ自体を差し替えられる**——
  MultiIndex構築（・REの切片用定数列追加）も実務上は一度きりのデータ準備段階で
  行うものであり、`to_pandas()`と同じ性質のコストのため計測区間の外に置く
  （`performance/compare_fe.py`/`compare_re.py`参照）。
- **参照実装に渡す行列の準備も計測区間の外**: 列の選択・定数列の追加・クラスター id
  の取り出しは `PerfAdapter.build_reference_input` が1回だけ行い、計測区間では
  モデルの生成・推定・統計量の取得だけを行う。渡す形は statsmodels が NumPy 配列、
  linearmodels が pandas（理由は `.claude/rules/performance-benchmarking.md`
  「パフォーマンス比較（ベンチマーク）の方法論」）。engine の時間には、同じ準備
  （polars からの列の取り出し・定数列の追加・入力検証）が `.fit()` の一部として含まれる。
- **HACのラグ数を明示的に揃える**: ライブラリごとに自動ラグ選択式が異なりうるため、
  `benchmark.common.hac_auto_lag(n)`（engineの自動選択式と同じ）で計算した同一の
  ラグ数を `FitContext.hac_lags` で渡す。ラグ選択方式自体の違いではなく、
  Newey-West計算そのものの性能差を見るため。
- **スレッド数を1に固定する**: `_run_isolated()` がワーカーサブプロセスの環境変数で
  engine・リファレンス実装（numpy/BLAS）とも1スレッドに固定する
  （`_SINGLE_THREAD_ENV`）。engine 側は faer のグローバル並列度を
  常時 `Par::Seq` にした（`engine::shared::parallelism::ensure_serial`）ため
  `RAYON_NUM_THREADS` は実質効かないが、リファレンス実装と対称（両者とも逐次）に
  するため環境変数の設定は維持している。対応前は engine の classical
  n=1,000,000 が全コア並列＋負荷下で中央値24.9秒（単一スレッド比 約190倍）に
  膨れ上がる現象があった（`docs/performance/ols.md`「既知の限界」）。単一スレッドに
  揃えることで「Rustコアの計算効率 vs Python+BLAS」という比較の主目的を、
  スレッドプール挙動の環境差から切り離す。リファレンス実装を1スレッドに固定する
  ことがユーザー実環境（マルチスレッドBLAS）を歪めないかは実測で確認済み——
  tall-skinny な設計行列（`k` が数個〜数十）では OpenBLAS のマルチスレッド化も
  逆効果で、statsmodels も1スレッドの方が速い（`docs/performance/ols.md`
  「マルチスレッド環境での挙動」）。

## 既知の限界

- 単一スレッド固定のため、線形代数バックエンドのマルチスレッド化による高速化は
  この比較には現れない（多コアでの実利用の性能特性とは別軸）。ただし engine の
  設計行列は tall-skinny 中心で faer の暗黙並列化はそもそも高速化せず逆効果だった
  ため、グローバル並列度を `Par::Seq` に固定済み（対応済み）。
  リファレンス実装（statsmodels/numpy）も同じ形状ではマルチスレッドで悪化する
  ことを実測で確認済み（`docs/performance/ols.md`「マルチスレッド環境での挙動」）。
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from benchmark.common import hac_auto_lag
from performance import _regression

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]

# debugビルドの `_lib*.so` は約900MB、releaseビルドは約33MBだった（実測）。
# 大きな余裕を持ってこの間の閾値でdebugビルドの疑いを警告する。
_DEBUG_BUILD_SO_SIZE_THRESHOLD_BYTES = 200 * 1024 * 1024

# ワーカーサブプロセスに渡す、線形代数バックエンドのスレッド数を1に固定する
# 環境変数（モジュール docstring「スレッド数を1に固定する」参照）。numpy が MKL /
# OpenBLAS / Accelerate のどれとリンクされていても効くよう主要な変数を網羅する。
_SINGLE_THREAD_ENV = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1",
}


# HACの時間順序列として、ハーネスが全手法の計測用DataFrameに足す行番号の列名。
HAC_TIME_COL = "hac_time_index"

# ハーネスが cluster 計測点で `df` に足すクラスター id 列の名前。手法側のアダプタは
# 列を作らず、`FitContext.cluster` で受け取る（パネル系は entity 列を自前で使う）。
CLUSTER_COL = "cluster_group"

CLUSTER_LAYOUTS = ("random", "sorted")

# cov 軸の cluster ケースが使うクラスター数 G と、1クラスターあたりの観測数
# （G = n / 10 の「大きな G」）。Gが小さい場合と大きい場合で支配的なコストが変わる
# ため、両方を測る。
CLUSTER_N_GROUPS = 50
CLUSTER_SIZE = 10

# 計測軸の名前。`--axes` で選べる。
AXES = ("n", "k", "cov", "method")


@dataclass(frozen=True)
class CovCase:
    """cov 軸の1ケース（標準誤差の種類と、必要ならクラスターの作り方）。

    Attributes:
        label: 結果行の `cov_case` に入る名前。`--cov-filter` と worker の
            `--cov-case` もこの値で指定する。adapter 内で一意。
        cov_type: 手法の `cov_type` オプションの値（"classical"・"hc1"・
            "cluster" 等）。同じ `cov_type` が複数ケースに現れてよい（cluster の
            G・レイアウト違い）。
        n_clusters: クラスター数 G を固定値で指定する。`cluster_size` とどちらか
            一方だけ。
        cluster_size: 1クラスターあたりの観測数（G = n // cluster_size）。
        cluster_layout: ハーネスがクラスター id 列（`CLUSTER_COL`）を作るときの
            行の並び。"random" はクラスターの行が散らばる並び、"sorted" は
            クラスターごとに連続した並び。クラスター累積の速さは行の並びに依存
            しうるため、明示して両方を測る。`None` ならハーネスは列を作らない
            （cluster 以外のケース、およびパネル系の entity クラスター）。
        libraries: このケースを計測するライブラリ。`None` なら adapter の
            `libraries` 全て。リファレンスに同等の cov_type が無いケース
            （linearmodels に無い HC2/HC3 等）で `("engine",)` にする。
        method: このケースを計測する推定 method（`FitContext.method`）。`None`
            なら adapter の `default_method`。IV の GMM ケース等、標準誤差と
            推定 method の組で見たいケースで使う。adapter の `extra_methods` に
            含まれる値であること。
        variant: 手法側の `fit_once` だけが解釈する識別子（`FitContext.variant`）。
            標準誤差の種類・method だけでは区別できない設定（IV の GMM の
            重み行列・反復方式）を、ハーネスに手法固有の語彙を持ち込まずに
            渡すために使う。
    """

    label: str
    cov_type: str
    n_clusters: int | None = None
    cluster_size: int | None = None
    cluster_layout: str | None = None
    libraries: Sequence[str] | None = None
    method: str | None = None
    variant: str | None = None

    def __post_init__(self) -> None:
        has_size = (self.n_clusters is not None) + (
            self.cluster_size is not None
        )
        if self.cluster_layout is None:
            if has_size:
                raise ValueError(
                    f"{self.label}: n_clusters/cluster_size need cluster_layout"
                )
            return
        if self.cluster_layout not in CLUSTER_LAYOUTS:
            raise ValueError(
                f"{self.label}: cluster_layout must be one of "
                f"{CLUSTER_LAYOUTS}, got {self.cluster_layout!r}"
            )
        if has_size != 1:
            raise ValueError(
                f"{self.label}: give exactly one of n_clusters/cluster_size"
            )

    def groups_for(self, n: int) -> int | None:
        """サンプルサイズ n でのクラスター数 G（ハーネスが列を作らないなら None）。"""
        if self.cluster_layout is None:
            return None
        if self.n_clusters is not None:
            return self.n_clusters
        return max(2, n // self.cluster_size)


def cluster_cases(cov_type: str = "cluster") -> tuple[CovCase, ...]:
    """cluster の 2×2 ケース（G=50 / G=n/10 × random / sorted）を返す。"""
    return tuple(
        CovCase(
            label=f"{cov_type}_{size_name}_{layout}",
            cov_type=cov_type,
            cluster_layout=layout,
            **size_kwargs,
        )
        for size_name, size_kwargs in (
            ("g50", {"n_clusters": CLUSTER_N_GROUPS}),
            ("s10", {"cluster_size": CLUSTER_SIZE}),
        )
        for layout in CLUSTER_LAYOUTS
    )


def make_cluster_ids(
    n: int, n_groups: int, layout: str, seed: int
) -> np.ndarray:
    """サイズが揃った n_groups 個のクラスター id を layout の並びで作る。

    "sorted" はクラスターごとに連続した並び、"random" は同じ id の多重集合を
    seed 固定で並べ替えた並び（クラスターの行が散らばる）。
    """
    ids = np.arange(n, dtype=np.int64) * n_groups // n
    if layout == "sorted":
        return ids
    return np.random.default_rng(seed).permutation(ids)


@dataclass(frozen=True)
class ReferenceInput:
    """参照実装に渡す、組み立て済みの入力（計測区間の外で1回だけ作る）。

    Attributes:
        model: モデルのコンストラクタに渡すキーワード引数（被説明変数・定数列を含む
            設計行列・重み・操作変数等）。
        groups: クラスター id。クラスターを計測しない点では `None`。
    """

    model: Mapping[str, object]
    groups: object | None = None


@dataclass(frozen=True)
class FitContext:
    """`PerfAdapter.fit_once` に渡す、手法によらず固定のシグネチャ。

    Attributes:
        library: 計測対象ライブラリ（"engine" またはリファレンス実装名）。
        df: `PerfAdapter.build_dataframe` が生成した計測用DataFrame。
            engine にはこれをそのまま（ゼロコピーのArrow経由で）渡す。
        pandas_df: `df.to_pandas()` の結果。ハーネスが計測区間の外で1回だけ
            変換する。`library == "engine"` のときは `None`。
        x_cols: 説明変数の列名（["x1", ..., "xk"]）。
        y_col: 被説明変数の列名。
        cov_type: 計測対象の分散推定タイプ。
        hac_lags: `hac_auto_lag(n)` の値。cov_type が HAC 以外なら無視してよい。
        hac_time: HAC の時間順序列名（`HAC_TIME_COL`）。ハーネスが計測区間の外で
            行番号の列として `df` に足す（`hac_time` は必須で行順を暗黙には使わない
            ため。リファレンス実装は行順をそのまま時間順として使うので、同じ順序）。
            cov_type が HAC 以外なら無視してよい。
        cluster: クラスターロバスト用のグループ列名。cov ケースが
            `cluster_layout` を持つならハーネスが作る `CLUSTER_COL`、そうでなければ
            `PerfAdapter.cluster`（パネル系の entity 列等）。使わない手法・
            cov_type では `None`。
        weight_col: WLS の重み列名。重みを使わない手法（OLS/Logit 等）では
            `None`。
        method: 推定 method。Logit/Probit の "newton"/"bfgs"/"lbfgs"、IV の
            "2sls"/"gmm" 等。n/k スイープでは `PerfAdapter.default_method`、
            method 軸では `PerfAdapter.extra_methods` の各値が入る。method 軸を
            持たない手法では常に `default_method`（`fit_once` 側で無視してよい）。
        variant: `CovCase.variant`。使わない手法・ケースでは `None`。
        reference: `PerfAdapter.build_reference_input` の結果。`library ==
            "engine"` のときと、フックを持たない手法では `None`。
    """

    library: str
    df: pl.DataFrame
    pandas_df: object | None
    x_cols: list[str]
    y_col: str
    cov_type: str
    hac_lags: int
    hac_time: str
    cluster: str | None
    weight_col: str | None
    method: str
    variant: str | None
    reference: ReferenceInput | None = None


@dataclass(frozen=True)
class PerfAdapter:
    """1手法分の性能比較の「変わる部分」をまとめたアダプタ。

    ハーネス（本モジュール）が持つ計測ロジック（サブプロセス隔離・ウォームアップ＋
    中央値・ピークRSS・n/k スイープ）に対して、手法ごとのデータ生成・ライブラリ別
    fit 呼び出し・軸の刻みを注入する。既存の `benchmark.common.driver.run_fixture_cli`
    と同じ「callable＋設定を渡す」スタイル。

    Attributes:
        method: 手法名（"ols" 等）。レポートのタイトル・`_meta`・
            `docs/performance/<method>.md` のパス生成に使う。
        module: このアダプタを所有するスクリプトのドット付きモジュールパス
            （"performance.compare_ols"）。1計測点をサブプロセスで再実行する際の
            `python -m <module> --worker ...` の呼び出し先。
        libraries: 計測対象ライブラリ。先頭は必ず "engine"。以降は
            `docs/guide/verification.md` のリファレンス表の primary reference
            （OLS/WLS/Logit/Probit: "statsmodels"、IV: "linearmodels"）。主リファレンスが
            インプロセスで呼べず、同じ推定量を持つ Python の実装が複数ある手法は、
            それらを並べる（DID: "differences"・"diff-diff"）。
            インプロセス計測できるリファレンス実装が無い手法は `("engine",)` の
            単独指定でよい（Tobit: 主リファレンスの R `AER::tobit` は共通ハーネス
            のインプロセス計測に乗らず、代替の py4etrics も撤去したため engine 単独。
            `performance/compare_tobit.py` docstring 参照）。engine 単独の場合は
            n/k/method の全軸が engine のみで回り、レポートは相対比較ではなく
            engine の絶対値・スケーリングの推移になる。
        cov_cases: cov 軸で計測するケース（`CovCase`）。その手法が対応する標準誤差を
            全て並べる（リファレンスに同等物が無いものは `CovCase.libraries` で
            engine 単独にする）。既定の標準誤差（`default_cov_case`）を必ず含める。
            n・k・method 軸は既定ケースだけ、cov 軸は全ケースを
            `cov_sweep_n`・`n_sweep_fixed_k` で回す。
        default_cov_case: n・k・method 軸で使う `cov_cases` のラベル。
        reference_versions: `{"statsmodels_version": "0.14.6", ...}` を返す
            callable。`_meta` に記録する（testing-policy.md「必須事項」）。
            engine 分は git ハッシュで足りるため不要。
        build_dataframe: `(n, k, seed) -> pl.DataFrame`。cluster 列など手法側で
            必要な派生列の付与もここで行う。
        method_dataframes: method ごとに別のデータを使う手法の
            `{method: (n, k, seed) -> pl.DataFrame}`。ここに無い method は
            `build_dataframe` を使うので、method でデータが変わらない手法は
            指定不要（FE の不均衡パネル・3次元の固定効果のように、method が
            パネルの形そのものを決める場合に使う）。キーは `default_method` か
            `extra_methods` の値であること。
        build_pandas_df: `pl.DataFrame -> object`。`library != "engine"` のとき
            `_worker()` がこれを呼んで `FitContext.pandas_df` を作る。既定は単純な
            `df.to_pandas()`（OLS/WLS/Logit/Probit/IV/Tobitはこのまま使う）。
            linearmodelsがMultiIndex(entity, time)を要求するパネル系（FE/RE）等、
            単純な変換だけでは足りない手法はこれを上書きする（モジュールdocstring
            「DataFrame→pandas変換は計測区間の外」参照）。
        build_reference_input: `FitContext -> ReferenceInput`。`library !=
            "engine"` のとき、`_worker()` が計測区間の外で1回だけ呼んで
            `FitContext.reference` に入れる。`fit_once` の参照実装側は、列の選択や
            定数列の追加をせずにこれを使う。参照実装を持たない手法は `None`。
        fit_once: `FitContext -> object`。1回の推定を実行する（計測区間内で
            呼ばれる）。返り値は使われないが、**リファレンス実装が結果を遅延評価
            （lazy property）で計算する設計の場合、この関数内で明示的にアクセスして
            計算を確定させること**（engine は係数・標準誤差と同じ呼び出しで適合度
            統計量まで常に一括計算するため、揃えないと不公平な比較になる）。
        cov_sweep_n: cov 軸スイープで固定する n（k は `n_sweep_fixed_k`、method は
            `default_method`）。
        n_sweep / n_sweep_fixed_k: n 軸スイープの n の刻みと、その際固定する k。
        n_sweep_extra_k: n 軸を `n_sweep_fixed_k` に加えてこの k でも回す
            （既定の標準誤差・`default_method`・`n_sweep` の全点）。k で計算の経路が
            変わる手法（DIDは共変量の有無で推定方法が変わる）で、両方の経路の
            スケーリングを測るために使う。cov 軸・method 軸は `n_sweep_fixed_k`
            のまま。
        k_sweep / k_sweep_fixed_n: k 軸スイープの k の刻みと、その際固定する n。
        cluster: `FitContext.cluster` に渡す列名。cluster を計測しない
            手法では `None` のまま。
        weight_col: `FitContext.weight_col` に渡す列名。WLS のみ設定する
            （`build_dataframe` がその列を含む DataFrame を返す前提）。
        default_method: n/k スイープで使う既定 method（`FitContext.method` に
            入る）。Logit/Probit は "newton"、IV は "2sls"。method 軸を持たない
            手法でも `fit_once` がこの値を無視すれば影響はない。
        extra_methods: method 軸で追加計測する method（Logit/Probit の
            `("bfgs", "lbfgs")`、IV の `("gmm",)` 等）。`default_method` は n/k
            スイープに含まれるため列挙しない。空なら method 軸なし。method 軸は
            既定の標準誤差・k=n_sweep_fixed_k・n=n_sweep[-1] の1点でのみ
            回す（performance-benchmarking.md「方法論」＝代表点で足りる）。
        method_libraries: method 軸で、method ごとに計測するライブラリを絞る
            `{method: ライブラリ}`。ここに無い method は既定のケースのライブラリ
            全て。リファレンス実装が持たない method（REの2-wayは linearmodels に
            無い）を engine 単独にするために使う。キーは `extra_methods` の値で、
            値は `libraries` の部分集合であること。
        method_sizes: method 軸で、method ごとに計測点の `(n, k)` を上書きする
            `{method: (n, k)}`。ここに無い method は n=n_sweep[-1]・
            k=n_sweep_fixed_k。代表点と違う大きさでないと現れないコストがある
            手法で使う（多項ロジットの係数が多いときの分離検出）。キーは
            `extra_methods` の値であること。
        k_sweep_libraries: k 軸スイープでのみ使うライブラリの部分集合。`None`
            なら `libraries` をそのまま使う。リファレンス実装が k を増やすと
            計測不能になる手法で、k 軸だけ engine 単独に絞るために使う。n 軸・
            method 軸には影響しない。`libraries=("engine",)` の手法では指定不要。
        n_sweep_engine_only: n 軸に追加する engine 単独計測点の n の刻み。
            リファレンス実装が大 n で計測不能（または高コスト）だが、engine の
            大標本での健全性（収束すること・実行時間）は回帰検知したい場合に使う。
            標準誤差は既定のもののみ・
            method は `default_method` のみ・library は engine のみ。`_run_isolated`
            は `check=True` なので、engine の `.fit()` が例外を投げれば benchmark
            ジョブが失敗する（例: Tobit で大標本 Hessian 特異エラーが
            再発した場合）。空なら追加なし。
        max_n_iter: n 軸の engine の行（`n_sweep`・`n_sweep_engine_only`、既定の
            標準誤差）に課す反復回数 `n_iter` の上限。`{(method, n): 上限}`（method は
            `default_method`）。「収束はするが反復が増えて遅くなる」退行は
            `.fit()` が例外を投げないため `check=True` では捕捉できない。反復回数は
            時間と違い共有 CI ランナーの速度のばらつきに依らない（同一環境では
            決定的。CPU・libm の違いで浮動小数点の丸めが変わると1ずれうる）ので、
            超過は警告ではなくジョブの失敗（`_meta["failures"]`・非0終了）にする。
            上限は実測値に余裕を足して固定値で決める。検知したい退行（修正を
            戻したときの実測）より小さくすること。誤検知したときは、上限を上げる前に
            CI 上の実測 `n_iter` を確認する（上げると検知したい退行が通る）。
            空なら検査なし。`fit_once` が返す結果が
            `n_iter` を持つ engine 専用（リファレンス実装の行は対象外）。
        check_report: `report dict -> list[str]`。全スイープ完了後に呼ばれ、
            返した文字列は `_meta["warnings"]` に格納されて job summary に
            `> [!WARNING]` として表示される（`render_performance_summary`）。
            実時間の絶対値ではなく**同一ジョブ内の比**（例: engine の
            lbfgs/newton）を見て、共有 CI ランナーの速度ばらつきに影響されずに
            デグレ・パフォーマンス悪化を早期検知するためのソフトチェック
            （CI failure にはしない）。`None` ならチェックなし。
        default_repeats / default_seed: CLI 引数のデフォルト。
    """

    method: str
    module: str
    libraries: Sequence[str]
    cov_cases: Sequence[CovCase]
    reference_versions: Callable[[], dict[str, str]]
    build_dataframe: Callable[[int, int, int], pl.DataFrame]
    fit_once: Callable[[FitContext], object]
    default_cov_case: str = "classical"
    cov_sweep_n: int = 100_000

    build_pandas_df: Callable[[pl.DataFrame], object] = lambda df: (
        df.to_pandas()
    )
    build_reference_input: Callable[[FitContext], ReferenceInput] | None = None
    method_dataframes: Mapping[
        str, Callable[[int, int, int], pl.DataFrame]
    ] = field(default_factory=dict)

    n_sweep: Sequence[int] = (10_000, 100_000, 1_000_000)
    n_sweep_fixed_k: int = 5
    n_sweep_extra_k: Sequence[int] = ()
    n_sweep_engine_only: Sequence[int] = ()
    max_n_iter: Mapping[tuple[str, int], int] = field(default_factory=dict)
    k_sweep: Sequence[int] = (5, 20)
    k_sweep_fixed_n: int = 10_000
    method_libraries: Mapping[str, Sequence[str]] = field(default_factory=dict)
    method_sizes: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    k_sweep_libraries: Sequence[str] | None = None
    cluster: str | None = None
    weight_col: str | None = None
    default_method: str = "newton"
    extra_methods: Sequence[str] = ()
    check_report: Callable[[dict], list[str]] | None = None
    default_repeats: int = 3
    default_seed: int = 42

    def __post_init__(self) -> None:
        n_axis_ks = [self.n_sweep_fixed_k, *self.n_sweep_extra_k]
        if len(set(n_axis_ks)) != len(n_axis_ks):
            raise ValueError(
                f"{self.method}: n_sweep_extra_k has duplicates or repeats "
                "n_sweep_fixed_k"
            )
        labels = [case.label for case in self.cov_cases]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{self.method}: duplicate cov case labels")
        if self.default_cov_case not in labels:
            raise ValueError(
                f"{self.method}: default_cov_case "
                f"{self.default_cov_case!r} is not in cov_cases"
            )
        methods = {self.default_method, *self.extra_methods}
        unknown_methods = set(self.method_dataframes) - methods
        if unknown_methods:
            raise ValueError(
                f"{self.method}: method_dataframes keys "
                f"{sorted(unknown_methods)} are neither default_method nor "
                "in extra_methods"
            )
        for method, libraries in self.method_libraries.items():
            if method not in self.extra_methods:
                raise ValueError(
                    f"{self.method}: method_libraries key {method!r} is not "
                    "in extra_methods"
                )
            if set(libraries) - set(self.libraries):
                raise ValueError(
                    f"{self.method}: method_libraries[{method!r}] "
                    f"{sorted(libraries)} are not in the adapter's libraries"
                )
        unknown_sizes = set(self.method_sizes) - set(self.extra_methods)
        if unknown_sizes:
            raise ValueError(
                f"{self.method}: method_sizes keys {sorted(unknown_sizes)} "
                "are not in extra_methods"
            )
        n_axis_ns = {*self.n_sweep, *self.n_sweep_engine_only}
        for method, n in self.max_n_iter:
            if method != self.default_method or n not in n_axis_ns:
                raise ValueError(
                    f"{self.method}: max_n_iter key {(method, n)!r} must be "
                    f"(default_method={self.default_method!r}, n in the n "
                    f"axis {sorted(n_axis_ns)})"
                )
        for case in self.cov_cases:
            unknown = set(case.libraries or ()) - set(self.libraries)
            if unknown:
                raise ValueError(
                    f"{self.method}/{case.label}: libraries {sorted(unknown)} "
                    "are not in the adapter's libraries"
                )
            if case.method is not None and case.method not in methods:
                raise ValueError(
                    f"{self.method}/{case.label}: method {case.method!r} is "
                    "neither default_method nor in extra_methods"
                )


def _warn_if_debug_build() -> None:
    """`_lib` のインストール済み `.so` サイズからdebugビルドの疑いを警告する。

    モジュール docstring「engineは必ずreleaseビルドで計測する」参照。誤検知を
    許容するヒューリスティックなチェックであり、確実な判定ではないため警告に
    留め、実行は止めない。
    """
    from econometricsmodels import _lib

    so_path = Path(_lib.__file__)
    size = so_path.stat().st_size
    if size > _DEBUG_BUILD_SO_SIZE_THRESHOLD_BYTES:
        print(
            f"WARNING: {so_path} is {size / 1024 / 1024:.0f}MB, which looks "
            "like a debug build (release build is ~33MB). Run "
            "`uv run maturin develop --release` before benchmarking, "
            "otherwise timing results will be misleadingly slow.",
            file=sys.stderr,
        )


def _find_case(adapter: PerfAdapter, label: str) -> CovCase:
    for case in adapter.cov_cases:
        if case.label == label:
            return case
    raise ValueError(f"unknown cov case: {label!r}")


def _default_case(adapter: PerfAdapter) -> CovCase:
    """n・k・method 軸で回す既定の標準誤差のケース。"""
    return _find_case(adapter, adapter.default_cov_case)


def _case_libraries(
    adapter: PerfAdapter,
    case: CovCase,
    only: Sequence[str] | None = None,
) -> list[str]:
    """ケースで計測するライブラリ（`adapter.libraries` の順）。

    `case.libraries` と、あれば `only`（k 軸・method 軸の絞り込み）の両方に
    含まれるものだけを返す。
    """
    return [
        lib
        for lib in adapter.libraries
        if (case.libraries is None or lib in case.libraries)
        and (only is None or lib in only)
    ]


def _worker(
    adapter: PerfAdapter,
    library: str,
    cov_case: str,
    n: int,
    k: int,
    seed: int,
    repeats: int,
    method: str,
) -> dict:
    case = _find_case(adapter, cov_case)
    build_dataframe = adapter.method_dataframes.get(
        method, adapter.build_dataframe
    )
    df = build_dataframe(n, k, seed).with_columns(
        pl.int_range(pl.len()).alias(HAC_TIME_COL)
    )
    cluster = adapter.cluster
    n_clusters = case.groups_for(df.height)
    if n_clusters is not None:
        cluster_ids = make_cluster_ids(
            df.height, n_clusters, case.cluster_layout, seed
        )
        df = df.with_columns(pl.Series(CLUSTER_COL, cluster_ids))
        cluster = CLUSTER_COL
    x_cols = [f"x{j + 1}" for j in range(k)]
    pandas_df = None if library == "engine" else adapter.build_pandas_df(df)
    ctx = FitContext(
        library=library,
        df=df,
        pandas_df=pandas_df,
        x_cols=x_cols,
        y_col="y",
        cov_type=case.cov_type,
        hac_lags=hac_auto_lag(n),
        hac_time=HAC_TIME_COL,
        cluster=cluster,
        weight_col=adapter.weight_col,
        method=method,
        variant=case.variant,
    )
    if library != "engine" and adapter.build_reference_input is not None:
        ctx = replace(ctx, reference=adapter.build_reference_input(ctx))

    if library == "engine":
        _warn_if_debug_build()

    warmup_result = adapter.fit_once(ctx)  # warmup
    # ピークRSSは1回推定した直後の値（モジュール docstring参照）。
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        adapter.fit_once(ctx)
        times.append(time.perf_counter() - t0)

    return {
        "time_median_s": statistics.median(times),
        "time_all_s": times,
        "peak_rss_kb": peak_rss_kb,
        "n_clusters": n_clusters,
        # 反復回数は決定的なので計測前のウォームアップ実行の値を使う。反復最適化を
        # 持たない手法・リファレンス実装の行は None（`PerfAdapter.max_n_iter`）。
        "n_iter": (
            getattr(warmup_result, "n_iter", None)
            if library == "engine"
            else None
        ),
    }


def _run_isolated(
    adapter: PerfAdapter,
    library: str,
    cov_case: str,
    n: int,
    k: int,
    seed: int,
    repeats: int,
    method: str | None,
    python: str = sys.executable,
    root: Path = REPO_ROOT,
) -> dict:
    """1計測点をサブプロセスで実行する（プロセスRSS隔離のため、モジュール docstring参照）。

    `python`・`root` に別のツリーのものを渡すと、そのツリーの版を測る
    （ワーカーの引数は版をまたいで同じである必要がある）。`method` が `None`
    なら `--method` を渡さず、ワーカーの既定で測る。
    """
    # ワーカーは `-m` でリポジトリルートを cwd にして起動する。DGP 等を
    # `import benchmark.*` で解決するため、
    # ファイルパス直接起動だと解決できない。cwd=リポジトリルートなら `-m` が
    # ルートを sys.path に載せるため PYTHONPATH に依存しない。
    proc = subprocess.run(
        [
            python,
            "-m",
            adapter.module,
            "--worker",
            "--library",
            library,
            "--cov-case",
            cov_case,
            "--n",
            str(n),
            "--k",
            str(k),
            "--seed",
            str(seed),
            "--repeats",
            str(repeats),
            *([] if method is None else ["--method", method]),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(root),
        env={**os.environ, **_SINGLE_THREAD_ENV},
    )
    return json.loads(proc.stdout)


@dataclass(frozen=True)
class MeasurePoint:
    """1計測点（サブプロセス1回）を決める値。

    n・k がともに int なので、取り違えないようキーワードで組み立てる。
    """

    axis: str
    n: int
    k: int
    case: CovCase
    library: str
    method: str


def _measure_point(
    adapter: PerfAdapter, point: MeasurePoint, repeats: int, seed: int
) -> dict:
    case = point.case
    measured = _run_isolated(
        adapter,
        point.library,
        case.label,
        point.n,
        point.k,
        seed,
        repeats,
        point.method,
    )
    row = {
        "axis": point.axis,
        "n": point.n,
        "k": point.k,
        "cov_type": case.cov_type,
        "cov_case": case.label,
        "cluster_layout": case.cluster_layout,
        "method": point.method,
        "library": point.library,
        **measured,
    }
    print(
        f"[{point.axis}-sweep] n={point.n} k={point.k} "
        f"cov_case={case.label} method={point.method} "
        f"library={point.library}: time_median={row['time_median_s']:.4f}s "
        f"peak_rss={row['peak_rss_kb'] / 1024:.1f}MB",
        file=sys.stderr,
    )
    return row


def _measure_all(
    adapter: PerfAdapter,
    points: Sequence[MeasurePoint],
    repeats: int,
    seed: int,
) -> list[dict]:
    return [_measure_point(adapter, p, repeats, seed) for p in points]


def _n_points(adapter: PerfAdapter) -> list[MeasurePoint]:
    """n 軸の計測点（k は `adapter.n_sweep_fixed_k` と `n_sweep_extra_k`、
    既定の標準誤差のみ）。

    `adapter.n_sweep_engine_only` が設定されていれば、その n では engine 単独・
    既定の標準誤差のみ追加で計測する（リファレンス実装が大 n で計測不能な手法の
    大標本回帰検知。`PerfAdapter` docstring 参照）。
    """
    case = _default_case(adapter)
    k = adapter.n_sweep_fixed_k
    method = adapter.default_method
    points = [
        MeasurePoint("n", n, each_k, case, library, method)
        for each_k in (k, *adapter.n_sweep_extra_k)
        for n in adapter.n_sweep
        for library in _case_libraries(adapter, case)
    ]
    points += [
        MeasurePoint("n", n, k, case, "engine", method)
        for n in adapter.n_sweep_engine_only
    ]
    return points


def _k_points(adapter: PerfAdapter) -> list[MeasurePoint]:
    """k 軸の計測点（n は `adapter.k_sweep_fixed_n` 固定、既定の標準誤差のみ）。

    `adapter.k_sweep_libraries` が設定されていればそのライブラリのみを回す
    （リファレンス実装が k 軸で計測不能な手法向け。`PerfAdapter` docstring 参照）。
    """
    case = _default_case(adapter)
    libraries = _case_libraries(
        adapter, case, only=adapter.k_sweep_libraries or None
    )
    return [
        MeasurePoint(
            "k",
            adapter.k_sweep_fixed_n,
            k,
            case,
            library,
            adapter.default_method,
        )
        for k in adapter.k_sweep
        for library in libraries
    ]


def _cov_points(
    adapter: PerfAdapter, cov_filter: Sequence[str] | None = None
) -> list[MeasurePoint]:
    """cov 軸の計測点（全 `cov_cases` を `cov_sweep_n`・k=`n_sweep_fixed_k` の1点で）。

    method は `CovCase.method`（`None` なら `default_method`）。ケースごとに
    `CovCase.libraries` で絞ったライブラリを回す。`cov_filter` があればそのラベルの
    ケースだけを回す。
    """
    return [
        MeasurePoint(
            "cov",
            adapter.cov_sweep_n,
            adapter.n_sweep_fixed_k,
            case,
            library,
            case.method or adapter.default_method,
        )
        for case in _cov_axis_cases(adapter, cov_filter)
        for library in _case_libraries(adapter, case)
    ]


def _cov_axis_cases(
    adapter: PerfAdapter, cov_filter: Sequence[str] | None
) -> list[CovCase]:
    if cov_filter is None:
        return list(adapter.cov_cases)
    return [c for c in adapter.cov_cases if c.label in cov_filter]


def _method_points(adapter: PerfAdapter) -> list[MeasurePoint]:
    """method 軸の計測点（`adapter.extra_methods` を代表点1つで）。

    既定の標準誤差で、追加 method（bfgs/lbfgs、gmm 等）× ライブラリを回す。
    大きさは k=n_sweep_fixed_k・n=n_sweep[-1] の1点で、`method_sizes` にある
    method はその `(n, k)` で測る。`default_method` は n/k スイープに含まれる
    ため対象外。`extra_methods` が空なら点は無い。
    """
    if not adapter.extra_methods:
        return []
    case = _default_case(adapter)
    representative = (adapter.n_sweep[-1], adapter.n_sweep_fixed_k)
    return [
        MeasurePoint(
            "method",
            *adapter.method_sizes.get(method, representative),
            case,
            library,
            method,
        )
        for method in adapter.extra_methods
        for library in _case_libraries(
            adapter, case, only=adapter.method_libraries.get(method)
        )
    ]


def check_n_iter_limits(adapter: PerfAdapter, report: dict) -> list[str]:
    """`adapter.max_n_iter` を超えた（または検査できなかった）点の失敗文を返す。

    対象は n 軸の engine の行（既定の標準誤差）。n 軸を回していないレポート
    （`--axes` で絞った場合）は検査しない。上限を決めた点の行が無い・`n_iter` が
    無い場合は、検査が黙って無効になるのを防ぐため失敗として扱う。
    """
    if not adapter.max_n_iter or "n" not in report["_meta"]["axes"]:
        return []
    default_case = adapter.default_cov_case
    failures: list[str] = []
    for (method, n), limit in sorted(adapter.max_n_iter.items()):
        rows = [
            r
            for r in report["results"]
            if r["axis"] == "n"
            and r["library"] == "engine"
            and r["cov_case"] == default_case
            and r["k"] == adapter.n_sweep_fixed_k
            and r["n"] == n
            and r["method"] == method
        ]
        point = f"{adapter.method} method={method} n={n:,}"
        if not rows:
            failures.append(
                f"{point}: 計測行が無く、反復回数の上限 {limit} を"
                f"検査できなかった。"
            )
            continue
        counts = [r.get("n_iter") for r in rows]
        if any(c is None for c in counts):
            failures.append(
                f"{point}: 結果に n_iter が無く、反復回数の上限 {limit} を"
                f"検査できなかった。"
            )
            continue
        n_iter = max(counts)
        if n_iter > limit:
            failures.append(
                f"{point}: n_iter={n_iter} が上限 {limit} を超えた。収束が"
                f"遅くなる退行の可能性（`PerfAdapter.max_n_iter` 参照）。"
            )
    return failures


def _case_meta(case: CovCase) -> dict:
    return {
        "label": case.label,
        "cov_type": case.cov_type,
        "n_clusters": case.n_clusters,
        "cluster_size": case.cluster_size,
        "cluster_layout": case.cluster_layout,
        "libraries": None if case.libraries is None else list(case.libraries),
        "method": case.method,
        "variant": case.variant,
    }


def build_report(
    adapter: PerfAdapter,
    repeats: int,
    seed: int,
    axes: Sequence[str] = AXES,
    cov_filter: Sequence[str] | None = None,
) -> dict:
    """指定した軸を計測してレポート dict を作る（`axes` は `AXES` の部分集合）。"""
    results: list[dict] = []
    if "n" in axes:
        results += _measure_all(adapter, _n_points(adapter), repeats, seed)
    if "k" in axes:
        results += _measure_all(adapter, _k_points(adapter), repeats, seed)
    if "cov" in axes:
        results += _measure_all(
            adapter, _cov_points(adapter, cov_filter), repeats, seed
        )
    if "method" in axes:
        results += _measure_all(
            adapter, _method_points(adapter), repeats, seed
        )
    # リファレンス実装（`libraries` の "engine" 以降）が無い手法（Tobit）では
    # 相対比較ではなく engine 単独の推移を記録する。
    reference_libs = "/".join(adapter.libraries[1:])
    purpose = (
        f"{adapter.method}の推定のエンドツーエンド実行時間・ピークRSSを"
        + (
            f"{reference_libs}と比較する"
            if reference_libs
            else "engine 単独で計測する"
        )
    )
    cov_axis_cases = _cov_axis_cases(adapter, cov_filter)
    report = {
        "_meta": {
            "report_schema": 2,
            "method": adapter.method,
            "purpose": purpose,
            "generated_at": datetime.now(UTC).isoformat(),
            **adapter.reference_versions(),
            "axes": list(axes),
            "n_sweep": list(adapter.n_sweep),
            "n_sweep_fixed_k": adapter.n_sweep_fixed_k,
            "n_sweep_extra_k": list(adapter.n_sweep_extra_k),
            "n_sweep_engine_only": list(adapter.n_sweep_engine_only),
            "k_sweep": list(adapter.k_sweep),
            "k_sweep_fixed_n": adapter.k_sweep_fixed_n,
            "default_cov_case": adapter.default_cov_case,
            "cov_sweep_n": adapter.cov_sweep_n if cov_axis_cases else None,
            "cov_cases": [_case_meta(c) for c in cov_axis_cases],
            "libraries": list(adapter.libraries),
            "default_method": adapter.default_method,
            "extra_methods": list(adapter.extra_methods),
            "method_sweep_n": (
                adapter.n_sweep[-1] if adapter.extra_methods else None
            ),
            "method_sizes": {
                m: list(size) for m, size in adapter.method_sizes.items()
            },
            "repeats": repeats,
            "seed": seed,
        },
        "results": results,
    }
    if adapter.check_report is not None:
        report_warnings = adapter.check_report(report)
        report["_meta"]["warnings"] = report_warnings
        for warning in report_warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
    failures = check_n_iter_limits(adapter, report)
    report["_meta"]["failures"] = failures
    for failure in failures:
        print(f"ERROR: {failure}", file=sys.stderr)
    return report


def build_comparison_report(
    adapter: PerfAdapter,
    baseline_dir: Path,
    baseline_label: str,
    repeats: int,
    seed: int,
    axes: Sequence[str] = AXES,
    cov_filter: Sequence[str] | None = None,
    time_threshold: float = _regression.DEFAULT_TIME_THRESHOLD,
    rss_threshold: float = _regression.DEFAULT_RSS_THRESHOLD,
) -> dict:
    """engine の計測点を基準の版と比べたレポート dict を作る。

    基準の版にこの手法の性能比較が無ければ（後から足した手法）、比べた点が
    空のレポートを返す。
    """
    script = Path(*adapter.module.split(".")).with_suffix(".py")
    new_method = not (baseline_dir / script).exists()

    points: list[MeasurePoint] = []
    if not new_method:
        if "n" in axes:
            points += _n_points(adapter)
        if "k" in axes:
            points += _k_points(adapter)
        if "cov" in axes:
            points += _cov_points(adapter, cov_filter)
        if "method" in axes:
            points += _method_points(adapter)
        points = [p for p in points if p.library == "engine"]
        from econometricsmodels import _lib

        _regression.check_release_build(
            Path(_lib.__file__), _DEBUG_BUILD_SO_SIZE_THRESHOLD_BYTES
        )
        python = str(
            _regression.baseline_python(
                baseline_dir, _DEBUG_BUILD_SO_SIZE_THRESHOLD_BYTES
            )
        )

    def measure(point: MeasurePoint, is_baseline: bool) -> dict:
        tree = {"python": python, "root": baseline_dir} if is_baseline else {}

        def run(method: str | None) -> dict:
            return _run_isolated(
                adapter,
                point.library,
                point.case.label,
                point.n,
                point.k,
                seed,
                repeats,
                method,
                **tree,
            )

        try:
            try:
                return run(point.method)
            except subprocess.CalledProcessError as error:
                # method 軸を持たない版は既定の method 名が違うことがある
                # （REは "newton" だった）。その版の既定で測る。
                if (
                    is_baseline
                    and point.method == adapter.default_method
                    and "argument --method: invalid choice" in error.stderr
                ):
                    return run(None)
                raise
        except subprocess.CalledProcessError as error:
            error.from_baseline = is_baseline
            if not is_baseline:
                print(error.stderr, file=sys.stderr)
            raise

    rows, skipped, failed = _regression.compare_points(
        points, measure, time_threshold, rss_threshold
    )
    return {
        "_meta": {
            "kind": "baseline_comparison",
            "method": adapter.method,
            "generated_at": datetime.now(UTC).isoformat(),
            "baseline": baseline_label,
            "new_method": new_method,
            "time_threshold": time_threshold,
            "rss_threshold": rss_threshold,
            "confirm_rounds": _regression.DEFAULT_CONFIRM_ROUNDS,
            "repeats": repeats,
            "seed": seed,
        },
        "results": rows,
        "skipped": skipped,
        "failed": failed,
    }


def _run_comparison(
    adapter: PerfAdapter,
    args: argparse.Namespace,
    axes: Sequence[str],
    cov_filter: Sequence[str] | None,
) -> None:
    """`--baseline-dir` 指定時の実行。退行があっても成功で終わる（警告のみ）。"""
    baseline_dir = Path(args.baseline_dir).resolve()
    report = build_comparison_report(
        adapter,
        baseline_dir,
        args.baseline_label or baseline_dir.name,
        args.repeats,
        args.seed,
        axes,
        cov_filter,
        args.time_threshold,
        args.rss_threshold,
    )
    _write_report(report, args.output)
    rows = report["results"]
    flagged = sum(r["slower"] or r["heavier"] for r in rows)
    # GitHub Actions のアノテーション。標準出力にJSONを出すときは混ぜない。
    if flagged and args.output:
        print(
            f"::warning::{adapter.method}: {flagged} of {len(rows)} points "
            f"regressed against {report['_meta']['baseline']}"
        )
    if report["failed"] and args.output:
        print(
            f"::warning::{adapter.method}: the baseline failed on "
            f"{len(report['failed'])} points"
        )
    if report["_meta"]["new_method"] and args.output:
        print(f"::notice::{adapter.method}: not in the baseline, not compared")
    # 1点も比べられていないのに成功すると、比較が壊れても気づけない。
    if not rows and not report["_meta"]["new_method"]:
        raise SystemExit("no point could be compared with the baseline")


def _write_report(report: dict, output: str | None) -> None:
    """レポートを `output` に書く。無ければ標準出力へ出す。"""
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if not output:
        print(text)
        return
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text)
    print(f"wrote {output_path}", file=sys.stderr)


def _csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _csv_ints(text: str) -> list[int]:
    return [int(item) for item in _csv(text)]


def _apply_overrides(
    parser: argparse.ArgumentParser,
    adapter: PerfAdapter,
    args: argparse.Namespace,
) -> tuple[PerfAdapter, list[str], list[str] | None]:
    """絞り込み用の CLI 引数を adapter・軸・cov フィルタへ反映する。

    ローカルで一部の点だけを素早く回すための上書き。`--n-sweep` を指定すると
    n 軸全体を上書きするため `n_sweep_engine_only` と、n 軸の点に紐づく
    `max_n_iter` も空にする（上限の検査は無効になる）。`method_sizes` の点は
    上書きしない。
    """
    axes = _csv(args.axes) if args.axes else list(AXES)
    for axis in axes:
        if axis not in AXES:
            parser.error(f"--axes: unknown axis {axis!r} (choose from {AXES})")

    changes: dict = {}
    if args.n_sweep:
        changes["n_sweep"] = _csv_ints(args.n_sweep)
        changes["n_sweep_engine_only"] = ()
        changes["max_n_iter"] = {}
    if args.k_sweep:
        changes["k_sweep"] = _csv_ints(args.k_sweep)
    if args.cov_sweep_n:
        changes["cov_sweep_n"] = args.cov_sweep_n
    if args.libraries:
        libraries = _csv(args.libraries)
        for library in libraries:
            if library not in adapter.libraries:
                parser.error(
                    f"--libraries: {library!r} not in {list(adapter.libraries)}"
                )
        if libraries[0] != "engine":
            parser.error("--libraries: the first library must be 'engine'")
        changes["libraries"] = tuple(libraries)

    cov_filter = None
    if args.cov_filter:
        cov_filter = _csv(args.cov_filter)
        known = {c.label for c in adapter.cov_cases}
        for label in cov_filter:
            if label not in known:
                parser.error(
                    f"--cov-filter: unknown cov case {label!r} "
                    f"(choose from {sorted(known)})"
                )
    return replace(adapter, **changes), axes, cov_filter


def run_cli(
    adapter: PerfAdapter,
    doc: str | None = None,
    argv: list[str] | None = None,
) -> None:
    """各 `compare_<method>.py` の `__main__` から呼ぶエントリポイント。

    `--worker` 指定時は1計測点をこのプロセス内で実行し JSON を標準出力する
    （標準出力は JSON のみ。警告等は標準エラーへ）。それ以外はスイープを
    実行し、`--output` があればそこへ、無ければ標準出力へレポート JSON を書く。
    `--axes`・`--n-sweep`・`--k-sweep`・`--cov-sweep-n`・`--cov-filter`・
    `--libraries` で計測する点を絞れる（出力形式は絞り込みなしと同じ）。
    """
    parser = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="内部用: 1計測点をこのプロセス内で実行しJSONを標準出力する",
    )
    parser.add_argument("--library", choices=list(adapter.libraries))
    parser.add_argument(
        "--cov-case",
        dest="cov_case",
        choices=[c.label for c in adapter.cov_cases],
        help="内部用(--worker): 計測する cov ケースのラベル",
    )
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--seed", type=int, default=adapter.default_seed)
    parser.add_argument("--repeats", type=int, default=adapter.default_repeats)
    parser.add_argument(
        "--method",
        default=adapter.default_method,
        choices=[adapter.default_method, *adapter.extra_methods],
    )
    parser.add_argument(
        "--output",
        default=None,
        help="結果JSONの出力先。省略時は標準出力のみ",
    )
    narrowing = parser.add_argument_group(
        "計測点の絞り込み（ローカルで素早く回す用。CIは指定しない）"
    )
    narrowing.add_argument(
        "--axes",
        help=f"回す軸のカンマ区切り（{','.join(AXES)}。既定は全軸）",
    )
    narrowing.add_argument(
        "--n-sweep",
        help=(
            "n 軸の n をカンマ区切りで上書き"
            "（n_sweep_engine_only・max_n_iter も空にする）"
        ),
    )
    narrowing.add_argument("--k-sweep", help="k 軸の k をカンマ区切りで上書き")
    narrowing.add_argument(
        "--cov-sweep-n", type=int, help="cov 軸で固定する n を上書き"
    )
    narrowing.add_argument(
        "--cov-filter",
        help="cov 軸で回すケースのラベルをカンマ区切りで指定（既定は全ケース）",
    )
    narrowing.add_argument(
        "--libraries",
        help="計測するライブラリのカンマ区切り（例: engine で engine 単独）",
    )
    comparison = parser.add_argument_group(
        "基準の版との比較（`_regression` 参照。engine だけを測る）"
    )
    comparison.add_argument(
        "--baseline-dir",
        help="基準の版をビルド済みのツリー（`.venv` を持つ git worktree 等）",
    )
    comparison.add_argument(
        "--baseline-label", help="レポートに出す基準の版の名前（タグ等）"
    )
    comparison.add_argument(
        "--time-threshold",
        type=float,
        default=_regression.DEFAULT_TIME_THRESHOLD,
        help="退行とする実行時間の比（現在 / 基準）",
    )
    comparison.add_argument(
        "--rss-threshold",
        type=float,
        default=_regression.DEFAULT_RSS_THRESHOLD,
        help="退行とするピークRSSの比（現在 / 基準）",
    )
    args = parser.parse_args(argv)

    if args.worker:
        output = _worker(
            adapter,
            args.library,
            args.cov_case,
            args.n,
            args.k,
            args.seed,
            args.repeats,
            args.method,
        )
        print(json.dumps(output))
        return

    adapter, axes, cov_filter = _apply_overrides(parser, adapter, args)
    if args.baseline_dir:
        _run_comparison(adapter, args, axes, cov_filter)
        return
    report = build_report(adapter, args.repeats, args.seed, axes, cov_filter)
    _write_report(report, args.output)
    # レポートを書いた後に落とす（CI は結果 JSON と job summary を残せる）。
    if report["_meta"]["failures"]:
        raise SystemExit(1)
