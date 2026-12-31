"""Wooldridge教科書データセットのロードヘルパー。

`wooldridge` PyPIパッケージ（pip install wooldridge）を使用する。同パッケージは
pandas DataFrameを返すため、ここでpolarsに変換する。
※ この変換はテストデータの読み込み時のみに使うものであり、econometricsmodels
本体のAPI（データ入力はpolars限定、CLAUDE.md 2章）とは無関係。

使用例:
    from benchmark.common.load_wooldridge import load

    df = load("wage1")
    print(df.columns)
"""

from __future__ import annotations

import polars as pl


def load(dataset_name: str) -> pl.DataFrame:
    """Wooldridgeデータセットをpolars DataFrameとして読み込む。

    Args:
        dataset_name: wooldridgeパッケージ内のデータセット名（例: "wage1"）。
            利用可能な一覧は `wooldridge.dataWoo("<name>")` や
            https://justinmshea.github.io/wooldridge/ を参照。

    Returns:
        polars DataFrame。
    """
    import wooldridge  # pip install wooldridge

    pandas_df = wooldridge.data(dataset_name)
    return pl.from_pandas(pandas_df)


def load_apple_adoption() -> pl.DataFrame:
    """Wooldridge `apple`に、`ecolbs > 0`の2値`y`（0.0/1.0）を足して返す。

    Logit/Probitの多クラスター実データケース用（州`state`でG=49）。Wooldridgeデータは
    CSVとして固定しないため、`y`はロードの都度ここで導出する。
    """
    return load("apple").with_columns(
        (pl.col("ecolbs") > 0).cast(pl.Float64).alias("y")
    )


# happiness の`happy`（文字列）から順序のコードへの対応。
_HAPPY_CODES = {"not too happy": 1, "pretty happy": 2, "very happy": 3}


def load_happiness_ordered() -> pl.DataFrame:
    """Wooldridge `happiness`を、OrderedLogit の実データケースの形にして返す。

    `happy`（文字列の3水準）を順序のコード`y`（1〜3、Int64）に直し、`y`・
    `HAPPINESS_X`・`HAPPINESS_CLUSTER`のいずれかが欠損の行を除く（本パッケージは
    欠損値を自動で除かないため）。
    """
    from benchmark.common.constants import HAPPINESS_CLUSTER, HAPPINESS_X

    df = load("happiness").with_columns(
        pl.col("happy").replace_strict(_HAPPY_CODES, default=None).alias("y")
    )
    return df.select(["y", *HAPPINESS_X, HAPPINESS_CLUSTER]).drop_nulls()


def load_alcohol_status() -> pl.DataFrame:
    """Wooldridge `alcohol`を、多項ロジットの実データケースの形にして返す。

    `status`を被説明変数`y`にし、`ALCOHOL_X`だけを残す（クラスターのグループに使う
    `ALCOHOL_CLUSTER`は`ALCOHOL_X`に含まれる）。
    """
    from benchmark.common.constants import ALCOHOL_X

    return load("alcohol").select(pl.col("status").alias("y"), *ALCOHOL_X)


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "wage1"
    print(load(name).head())
