"""FEIV（FE-2SLS・FE-GMM）の実データ（`wooldridge`パッケージ）のケース定義。

Wooldridgeのデータは、原典の著作権が教科書側にある可能性があるため、リポジトリにCSVとして固定しない
（`benchmark/common/load_wooldridge.py`）。そのため、ケースの`csv_path`は、ロードしたデータから
導出した列を一時ディレクトリのCSVに書いたものを指す（プロセスごとに1回。リポジトリには残らない）。
生成スクリプトとテストは、合成データと同じく`Case.csv_path`を読む。

列は合成データの慣習に揃える: `entity`（固定効果の列）・`time`・`y`。説明変数・操作変数の列名は
元のデータのまま。

- `crime4`: ノースカロライナ州の郡パネル（Cornwell and Trumbull）。90郡 × 1981〜87年 = 630行、釣り合い、欠損なし。
  被説明変数は犯罪率の対数、内生変数は逮捕確率の対数、操作変数は税収の対数と犯罪の構成の対数。
  内生変数1個・操作変数2個で過剰識別（自由度1）。
- `jtrain`: ミシガン州の企業パネル（研修助成金）。157社 × 1987〜89年のうち、スクラップ率の対数が観測される
  行（完全な行140行）から、単一観測の企業1社を除いた139行・47社（3年そろうのは45社、不釣り合い）。
  被説明変数はスクラップ率の対数、内生変数は従業員あたりの研修時間、操作変数は助成金とその前年の値。
  内生変数1個・操作変数2個で過剰識別（自由度1）。単一観測の群は本実装がエラーにするので、手で除く。

DK（Driscoll-Kraay）は、時点数が傾き係数の数以下（`crime4`は7時点で傾き10個、`jtrain`は3時点で傾き3個）で
全体の検定の部分行列が特異になるので、どちらも作らない。時点でのクラスターも同じ理由で作らない。
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
import threading
from functools import cache
from pathlib import Path
from typing import NamedTuple

import polars as pl

from benchmark.common.load_wooldridge import load as load_wooldridge


class RealSpec(NamedTuple):
    """実データ1つの列の指定。`source`は`wooldridge`パッケージのデータ名。"""

    name: str
    source: str
    y: str
    entity: str
    time: str
    x_exog: tuple[str, ...]
    x_endog: tuple[str, ...]
    instruments: tuple[str, ...]


CRIME4 = RealSpec(
    name="crime4",
    source="crime4",
    y="lcrmrte",
    entity="county",
    time="year",
    x_exog=(
        "lprbconv",
        "lprbpris",
        "lavgsen",
        "ldensity",
        "d83",
        "d84",
        "d85",
        "d86",
        "d87",
    ),
    x_endog=("lprbarr",),
    instruments=("ltaxpc", "lmix"),
)

JTRAIN = RealSpec(
    name="jtrain",
    source="jtrain",
    y="lscrap",
    entity="fcode",
    time="year",
    x_exog=("d88", "d89"),
    x_endog=("hrsemp",),
    instruments=("grant", "grant_1"),
)

REAL_SPECS: dict[str, RealSpec] = {s.name: s for s in (CRIME4, JTRAIN)}
REAL_DATASETS = tuple(REAL_SPECS)


def real_columns(name: str) -> dict[str, list[str]]:
    """合成データの`scenario_columns`と同じ形の、実データの説明変数・内生変数・操作変数の列。"""
    spec = REAL_SPECS[name]
    return {
        "x_exog": list(spec.x_exog),
        "x_endog": list(spec.x_endog),
        "instruments": list(spec.instruments),
    }


@cache
def real_frame(name: str) -> pl.DataFrame:
    """実データの、推定に使う行と列（`entity`・`time`・`y`と、説明変数・操作変数）。"""
    spec = REAL_SPECS[name]
    needed = [
        spec.y,
        spec.entity,
        spec.time,
        *spec.x_exog,
        *spec.x_endog,
        *spec.instruments,
    ]
    df = (
        load_wooldridge(spec.source)
        .select(*dict.fromkeys(needed))
        .drop_nulls()
    )
    # 単一観測の群は、本実装が自動では落とさずエラーにするので、手で除く。
    df = df.filter(pl.len().over(spec.entity) >= 2)
    return df.select(
        pl.col(spec.entity).cast(pl.Int64).alias("entity"),
        pl.col(spec.time).cast(pl.Int64).alias("time"),
        pl.col(spec.y).alias("y"),
        *[pl.col(c) for c in (*spec.x_exog, *spec.x_endog, *spec.instruments)],
    ).sort("entity", "time")


@cache
def _directory() -> Path:
    path = Path(tempfile.mkdtemp(prefix="feiv_real_"))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


@cache
def _write_real_csv(name: str) -> Path:
    path = _directory() / f"{name}.csv"
    real_frame(name).write_csv(path)
    return path


_csv_lock = threading.Lock()


def real_csv_path(name: str) -> Path:
    """実データの一時CSV（プロセスごとに1回書く。複数のスレッドから呼べる）。"""
    # `functools.cache`は同時の呼び出しを直列化しないので、ロックが無いと、他のスレッドが
    # 書き直している途中のファイルを読むことがある。
    with _csv_lock:
        return _write_real_csv(name)


def real_dimensions(name: str) -> tuple[int, int]:
    """個体数と時点数。"""
    df = real_frame(name)
    return df["entity"].n_unique(), df["time"].n_unique()
