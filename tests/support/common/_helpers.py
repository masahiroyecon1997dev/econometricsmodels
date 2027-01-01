"""テストデータ生成・ロードの共通ヘルパー。

複数のテストファイルが共有する以下を置く。

- `with_cluster_groups`: 「行番号%N」の疑似クラスターラベル付与。
  `benchmark/common/dgp.py`の`imbalanced_cluster_groups`（不均衡クラスタ版）とは
  役割が近いが、これは均等サイズ版でテスト専用のロジックのため、`benchmark/`とは
  ライフサイクルが異なる`tests/`側に置く（`.claude/rules/testing-policy.md`
  「テストの分離」参照）。
- `load_wooldridge_dataset`: Wooldridgeデータセットのロード。`benchmark/
  load_wooldridge.py`の`load`を呼ぶだけの`wooldridge.data(name)`→
  `pl.from_pandas`を1箇所にまとめたもの。
- `CASE_SPELLINGS` / `respell`: 文字列オプションの大文字小文字の綴りバリアント
  （`test_*_is_case_insensitive`が全手法で同じ網羅性になるよう共有する）。
- `name_collision_frame`: 列名`const`・`sigma`が自動追加される合成パラメータ名と
  衝突する`ValidationError`テスト用の、`y`と衝突列だけの小さなDataFrame
  （IVは列構成が違うため`_iv_helpers.py`の`iv_name_collision_frame`）。
- `levels_to_dict` / `effects_by_label`: 固定効果・θの表を参照値と比べる辞書にする。

このファイルは複数の系統が使うものを置く。系統専用のものは`_nonlinear_helpers.py`・
`_panel_helpers.py`・`_ols_helpers.py`・`_iv_helpers.py`・`_fe_helpers.py`・
`_re_helpers.py`に、`hac_time`に関するものは`_hac_helpers.py`に置く。定数
（`DATA_DIR`・`MROZ_X`）は`_constants.py`に置く。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from benchmark.common import balanced_cluster_groups


def name_collision_frame(
    y: Sequence[float], collided: str = "const"
) -> pl.DataFrame:
    """`y`と、自動追加される合成パラメータ名（`"const"`・`"sigma"`）と同名の列
    `collided`だけを持つ、列名衝突の`ValidationError`テスト用のDataFrame。

    衝突列は`y`と同じ行数で、最後の値だけ0.5ずらした1, 2, 3, ...（定数列にならず、
    `y`とも一致しない）。衝突は入力の列名だけで判定されるため、値は問わない。
    """
    n = len(y)
    values = [float(i + 1) for i in range(n)]
    values[-1] += 0.5
    return pl.DataFrame({"y": list(y), collided: values})


def _alternating_case(label: str) -> str:
    return "".join(
        char.upper() if i % 2 else char.lower() for i, char in enumerate(label)
    )


# 文字列オプション（`cov_type`・`gmm_weight_type`等）の大文字小文字の綴り方。
# 正規形（小文字）・全大文字・先頭のみ大文字・大小交互の4通りで、
# `test_*_is_case_insensitive`が全ての値に同じ網羅性で適用する。
CASE_SPELLINGS = {
    "lower": str.lower,
    "upper": str.upper,
    "title": str.title,
    "alternating": _alternating_case,
}


def respell(label: str, spelling: str) -> str:
    """`label`を`CASE_SPELLINGS[spelling]`の綴りに変換する。"""
    return CASE_SPELLINGS[spelling](label)


def with_cluster_groups(
    df: pl.DataFrame, n_groups: int, col: str = "cluster_group"
) -> pl.DataFrame:
    """行番号を`n_groups`で割った余りを疑似クラスターラベル（整数）として付与する
    （`benchmark.common.balanced_cluster_groups`と同じラベル）。

    統計的な意味はなく、クラスターロバストSEの実装の動作確認用
    （`.claude/rules/testing-policy.md`「テスト用データセット」3.）。
    """
    return df.with_columns(
        pl.Series(
            col, balanced_cluster_groups(df.height, n_groups), dtype=pl.Int64
        )
    )


def levels_to_dict(table: pl.DataFrame | None) -> dict[str, float] | None:
    """固定効果・θの表（水準の列と値の列の2列）を`{水準の文字列: 値}`にする（参照値との照合用）。
    水準の文字列は本体が水準を区別するのに使う表現（polarsの文字列へのキャスト）で、行の順（水準の
    昇順）を保つ。1-wayの`theta_time`の`None`はそのまま返す。"""
    if table is None:
        return None
    assert table.width == 2
    assert table.columns[1] in ("effect", "theta")
    levels = table.to_series(0).cast(pl.String)
    result = dict(zip(levels, table.to_series(1), strict=True))
    # 同じ水準の行が2つあると辞書では1つにまとまり、件数の検査をすり抜ける。
    assert len(result) == table.height
    return result


def effects_by_label(result: Any) -> dict[str, dict[str, float]]:
    """`fixed_effects`の表を、`{列名: {水準の文字列: 効果}}`にする（`levels_to_dict`）。"""
    return {
        column: levels_to_dict(table)
        for column, table in result.fixed_effects.items()
    }


def load_wooldridge_dataset(name: str) -> pl.DataFrame:
    """指定したWooldridgeデータセット1件をpolars DataFrameとしてロードする。

    `wooldridge`はtest依存グループの必須の依存で、標準CIで常にインストールされる。
    インストールされていない環境（test依存グループを経由しないpytest実行等）では、
    スキップせず`ImportError`で失敗する。Wooldridgeデータはデータの再配布ライセンスが
    未確認のためCSVとして固定せず（`benchmark/linear/freeze.py`のdocstring参照）、
    都度ロードする。
    """
    from benchmark.common.load_wooldridge import load

    return load(name)
