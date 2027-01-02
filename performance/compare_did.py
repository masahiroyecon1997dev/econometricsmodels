"""DIDの実行時間・メモリ使用量を differences・diff-diff と比較するスクリプト。

`DID(...).fit()` 全体（Python API呼び出し、Arrow変換・PyO3オーバーヘッド込みの
エンドツーエンド）を計測する。計測ハーネス（サブプロセス隔離・ウォームアップ＋
中央値・ピークRSS・releaseビルド検知・スレッド数の固定）は
`performance/_perf_harness.py` に共通化してある。本ファイルは DID 固有のアダプタ
（データ生成・ライブラリ別 `fit_once`）のみを定義する。

## 比較先

Callaway–Sant'Anna の推定量を持つ Python の2つのパッケージ`differences`と
`diff-diff`。主リファレンスの R `did` は、共通ハーネスのインプロセス計測に乗らない
ので比較しない（`docs/performance/did.md`「比較先」）。

## k は共変量の数

k=0 は共変量なし、k>0 は二重頑健推定。計算の経路が違うので、n 軸は k=0 と k=5 の
両方で回す（`n_sweep_extra_k`）。k 軸は k=5・20（n=10,000）。cov 軸と method 軸は
k=0。

## データ

期数`T`を固定して個体数を n // T にする（n は行数）。処置される群は 0.4T・0.6T・
0.8T 期に始まる3つ（T=10 なら 4・6・8 期）で、処置されない群と合わせて4群が
同じ大きさ。クラスターは個体を `_N_CLUSTERS` 個にまとめた列（個体内で一定）で、
ハーネスの行ごとのクラスター列は使わない（DIDは個体内で変わるクラスターを受け
付けない）。共変量は時点で変わる連続値で、処置群の平均を少しずらす。ずれは
`_SHIFT / sqrt(k)` にして、k を増やしても傾向スコアの重なりが変わらないようにする。

## method 軸

| method | データ | n |
|---|---|---|
| `rcs` | 反復クロスセクション（行ごとに別の個体） | 1,000,000 |
| `rcs_covariates` | 同じく、共変量5列（二重頑健推定はパネルと別の推定量） | 1,000,000 |
| `unbalanced` | 均衡パネルの行を確率0.8で残す（各個体の最初と最後の期は必ず残す） | 1,000,000 の約84% |
| `not_yet_treated` | 均衡パネル、`control_group="not_yet_treated"` | 1,000,000 |
| `many_periods` | 均衡パネル、T=50 | 1,000,000 |
| `rcs_many_periods` | 反復クロスセクション、T=50 | 1,000,000 |

cov 軸と method 軸は、`rcs_covariates` を除いて k=0。3者が同じ推定をする条件だから
（共変量のあるパネルは `diff-diff` が別の式になる。下の「値の一致」）。

`unbalanced` で各個体の最初と最後の期を残すのは、`differences` が、処置期より前に
観測が終わる個体を処置されない群に移し、最初の観測ですでに処置されている個体を
落とすため。そうした個体があると、engine と対照群・標本が違う。

`rcs_many_periods` は、イベントスタディの共分散が「抽出の単位（行）× 相対時点数」の
密な行列になる条件。`differences` の反復クロスセクションは1回が長く、(g,t) が約5倍の
この条件はジョブの時間に見合わない見込みなので測らない。

## 計測範囲

engine の `fit()` は、(g,t) ごとの効果、全体・群ごと・イベントスタディ・暦時間の
集約、イベントスタディの共分散を常に計算する。参照実装は次を呼ぶ。

| ライブラリ | 呼ぶもの |
|---|---|
| `differences` | `fit` と、`aggregate` の cohort（全体と群ごと）・event・time |
| `diff-diff` | `fit` と、`aggregate` の group・event_study |

- `diff-diff` には暦時間の集約が無いので、その分は少ない。`diff-diff` の `att` は
  (g,t) を群の大きさと期数で重み付けした値（`simple`）で、engine の全体 ATT
  （群ごとに平均してから群の大きさで重み付け）とは定義が違う。
- `differences` はモデルを formula の文字列で受け取る（配列を渡す API が無い）ので、
  その解釈は計測区間に含まれる。
- 参照実装に渡す DataFrame は、使う列だけにする。
- 参照実装の import は `fit_once` の中で行い、各プロセスのピーク RSS に他方の
  参照実装が入らないようにする。

## 値の一致

(g,t) ごとの効果と標準誤差を、20,000行のこのデータで本アダプタの呼び出しから取り出して
照合した（differences 0.3.0・diff-diff 4.2.0）。下の表に無い条件は機械精度で一致する
（共変量ありの `differences` の標準誤差は相対1e-8程度）。一致しない条件も、実行時間は
比較する。

| 条件 | ライブラリ | 違い |
|---|---|---|
| 共変量ありのパネル | `diff-diff` | 別の式（`benchmark/causal/references/python_dr_ref.py`）。処置前の(g,t)の効果が大きく違い、処置後はわずかに違う |
| 共変量ありの反復クロスセクション | `differences` | 効果は一致し、標準誤差が最大1%程度違う（原因は未調査。`diff-diff`は一致する） |
| `cluster` | `diff-diff` | 標準誤差が `sqrt(G/(G-1))` 倍（小標本の補正の有無） |
| `cluster` | `differences` | `cluster_var` を指定すると例外になるので測らない |

使用例（リポジトリルートから）:
    python -m performance.compare_did \\
        --output docs/performance/results/did.json

    # 単体計測（デバッグ用）。一括実行と条件を揃えるにはスレッド数を1に固定する。
    RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python -m performance.compare_did \\
        --worker --library engine --cov-case robust --n 10000 --k 5 \\
        --method panel
"""

from __future__ import annotations

from importlib.metadata import version

import numpy as np
import polars as pl

from performance._perf_harness import (
    CovCase,
    FitContext,
    PerfAdapter,
    ReferenceInput,
    run_cli,
)

_N_PERIODS = 10
_N_PERIODS_MANY = 50
# 処置が始まる期（期数に対する割合）。
_COHORT_STARTS = (0.4, 0.6, 0.8)
_N_CLUSTERS = 50
_CLUSTER_COL = "cl"
_SHIFT = 0.5
# 不均衡パネルで行を残す確率。
_KEEP_PROB = 0.8
# 行を間引く乱数列を、データ生成の乱数列と分ける。
_UNBALANCED_STREAM = 1

_RCS_METHODS = ("rcs", "rcs_covariates", "rcs_many_periods")

_COV_CASES = (
    CovCase("robust", "robust"),
    # `differences`は`cluster_var`を指定すると例外になる（モジュール docstring）。
    CovCase("cluster", "cluster", libraries=("engine", "diff-diff")),
)


def _generate(n: int, k: int, seed: int, n_periods: int) -> pl.DataFrame:
    """均衡パネル（個体、時点の順）。`start`は対照群でnull、`g`は対照群で0。"""
    rng = np.random.default_rng(seed)
    n_units = n // n_periods
    starts = [round(share * n_periods) for share in _COHORT_STARTS]
    cohorts = np.array([*starts, 0])
    g = cohorts[rng.permutation(np.arange(n_units) % len(cohorts))]
    unit = np.repeat(np.arange(n_units), n_periods)
    t = np.tile(np.arange(1, n_periods + 1), n_units)
    row_g = g[unit]
    treated = row_g > 0
    effect = np.where(treated & (t >= row_g), 1.0 + 0.3 * (t - row_g), 0.0)
    y = rng.normal(0.0, 2.0, n_units)[unit] + 0.2 * t + effect
    y += rng.normal(size=len(unit))
    covariates = {}
    for j in range(k):
        shift = _SHIFT / np.sqrt(k) * (g > 0)
        x = rng.normal(shift, 1.0)[unit] + 0.4 * rng.normal(size=len(unit))
        covariates[f"x{j + 1}"] = x
        y += 0.1 / np.sqrt(k) * t * x
    return pl.DataFrame(
        {
            "id": unit,
            "t": t,
            "y": y,
            "d": treated.astype(np.int64),
            "g": row_g,
            _CLUSTER_COL: unit % _N_CLUSTERS,
            **covariates,
        }
    ).with_columns(
        start=pl.when(pl.col("g") > 0).then(pl.col("g")).otherwise(None)
    )


def _build_dataframe(n: int, k: int, seed: int) -> pl.DataFrame:
    return _generate(n, k, seed, _N_PERIODS)


def _as_repeated_cross_section(df: pl.DataFrame) -> pl.DataFrame:
    """行ごとに別の個体にする（参照実装は個体の列を要求する）。"""
    return df.with_columns(id=pl.int_range(pl.len()))


def _build_rcs_dataframe(n: int, k: int, seed: int) -> pl.DataFrame:
    return _as_repeated_cross_section(_generate(n, k, seed, _N_PERIODS))


def _build_unbalanced_dataframe(n: int, k: int, seed: int) -> pl.DataFrame:
    df = _generate(n, k, seed, _N_PERIODS)
    rng = np.random.default_rng([seed, _UNBALANCED_STREAM])
    # 各個体の最初と最後の期は残す（モジュール docstring「method 軸」）。
    ends = df["t"].is_in([1, _N_PERIODS])
    return df.filter(pl.Series(rng.random(df.height) < _KEEP_PROB) | ends)


def _build_many_periods_dataframe(n: int, k: int, seed: int) -> pl.DataFrame:
    return _generate(n, k, seed, _N_PERIODS_MANY)


def _build_rcs_many_periods_dataframe(
    n: int, k: int, seed: int
) -> pl.DataFrame:
    return _as_repeated_cross_section(_generate(n, k, seed, _N_PERIODS_MANY))


def _control_group(method: str) -> str:
    return (
        "not_yet_treated" if method == "not_yet_treated" else "never_treated"
    )


def _fit_once_engine(ctx: FitContext):
    from econometricsmodels import DID, DIDOptions

    rcs = ctx.method in _RCS_METHODS
    options = DIDOptions(
        cov_type=ctx.cov_type,
        cluster=ctx.cluster if ctx.cov_type == "cluster" else None,
        control_group=_control_group(ctx.method),
        repeated_cross_section=rcs,
        covariates=ctx.x_cols,
    )
    res = DID(
        ctx.df,
        y=ctx.y_col,
        treated="d",
        treatment_time="start",
        entity=None if rcs else "id",
        time="t",
        options=options,
    ).fit()
    # 表は参照時にPythonの形へ変換されるので、参照実装の表の組み立てと揃える。
    _ = (
        res.params,
        res.std_errors,
        res.group_time_effects,
        res.event_study,
        res.cohort_effects,
        res.calendar_effects,
    )
    return res


def _build_reference_input(ctx: FitContext) -> ReferenceInput:
    cluster = [_CLUSTER_COL] if ctx.cov_type == "cluster" else []
    columns = ["id", "t", ctx.y_col, "g", *ctx.x_cols, *cluster]
    data = ctx.pandas_df[columns].copy()
    if ctx.library == "differences":
        # 処置されない個体は欠損値で示し、(個体, 時点)をインデックスにする。
        data["g"] = data["g"].where(data["g"] > 0, np.nan)
        data = data.set_index(["id", "t"])
    return ReferenceInput(model={"data": data})


def _fit_once_differences(ctx: FitContext):
    from differences import ATTgt

    model = ATTgt(
        ctx.reference.model["data"],
        cohort_column="g",
        base_period="universal",
    )
    formula = f"{ctx.y_col} ~ {' + '.join(ctx.x_cols) or '1'}"
    model.fit(
        formula,
        est_method="dr",
        control_group=_control_group(ctx.method),
        # 省略すると、不均衡パネルは反復クロスセクションとして推定される（別の
        # 推定量になる）ので、常に明示する。
        as_repeated_cross_section=ctx.method in _RCS_METHODS,
        progress_bar=False,
    )
    return (
        model.aggregate("cohort", overall=True),
        model.aggregate("cohort"),
        model.aggregate("event"),
        model.aggregate("time"),
    )


def _fit_once_diff_diff(ctx: FitContext):
    from diff_diff import CallawaySantAnna

    model = CallawaySantAnna(
        control_group=_control_group(ctx.method),
        base_period="universal",
        estimation_method="dr",
        cluster=ctx.cluster if ctx.cov_type == "cluster" else None,
        panel=ctx.method not in _RCS_METHODS,
        cband=False,
    )
    res = model.fit(
        ctx.reference.model["data"],
        outcome=ctx.y_col,
        unit="id",
        time="t",
        first_treat="g",
        covariates=ctx.x_cols or None,
    )
    _ = (res.att, res.se, res.group_time_effects)
    return res.aggregate("group"), res.aggregate("event_study")


def _fit_once(ctx: FitContext):
    if ctx.library == "engine":
        return _fit_once_engine(ctx)
    if ctx.library == "differences":
        return _fit_once_differences(ctx)
    if ctx.library == "diff-diff":
        return _fit_once_diff_diff(ctx)
    raise ValueError(f"unknown library: {ctx.library!r}")


DID_ADAPTER = PerfAdapter(
    method="did",
    module="performance.compare_did",
    libraries=("engine", "differences", "diff-diff"),
    cov_cases=_COV_CASES,
    default_cov_case="robust",
    reference_versions=lambda: {
        "differences_version": version("differences"),
        "diff-diff_version": version("diff-diff"),
    },
    build_dataframe=_build_dataframe,
    build_reference_input=_build_reference_input,
    fit_once=_fit_once,
    n_sweep_fixed_k=0,
    n_sweep_extra_k=(5,),
    cluster=_CLUSTER_COL,
    default_method="panel",
    extra_methods=(
        "rcs",
        "rcs_covariates",
        "unbalanced",
        "not_yet_treated",
        "many_periods",
        "rcs_many_periods",
    ),
    method_dataframes={
        "rcs": _build_rcs_dataframe,
        "rcs_covariates": _build_rcs_dataframe,
        "unbalanced": _build_unbalanced_dataframe,
        "many_periods": _build_many_periods_dataframe,
        "rcs_many_periods": _build_rcs_many_periods_dataframe,
    },
    method_libraries={"rcs_many_periods": ("engine", "diff-diff")},
    method_sizes={"rcs_covariates": (1_000_000, 5)},
)


if __name__ == "__main__":
    run_cli(DID_ADAPTER, doc=__doc__)
