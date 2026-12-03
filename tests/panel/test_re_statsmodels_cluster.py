"""RE の cluster（t検定の自由度 `G-1`）の statsmodels によるクロスチェック。

`test_re_crosscheck.py`（plm）はREのcluster/dkの参照値だが、plmはz検定を返す
ため、t統計量・p値・信頼区間の自由度（clusterで`G-1`）は
`run_plm_benchmark.R`が本実装と同じ規約で手計算している。plmが検証するのは
標準誤差（補正係数込み）までで、自由度の規約そのものは検証していない。

ここでは`tests/fixtures/benchmarks/re_statsmodels_cluster.json`
（`benchmark/panel/fixtures/generate_re_statsmodels_cluster_fixtures.py`で生成）
を用いる。plmが準偏差変換した応答・設計行列にstatsmodelsのOLS
（`cov_type="cluster"`、`use_t=True`）を当てた値で、statsmodelsが自前で
クラスターSE・t統計量・p値・信頼区間・推論の自由度・傾き係数の同時F検定を
計算する。

## 検証範囲

`cov_type="cluster"`のみ（バランス・不均衡パネルのentityクラスターに加え、entity以外の
クラスター列による境界ケース: 不均衡サイズ・G=3）。分散成分はplmの推定値で、本実装の
1-wayのSwamy-Aroraと同じ式なので不均衡パネルでも一致する。DK（Driscoll-Kraay）の自由度`T-1`は
statsmodelsが同じ規約を持たず（`hac-groupsum`の`df_resid_inference`は`T-1`に
ならない）、第2リファレンスがない（`docs/guide/verification.md`参照）。

役割分担:
    - plm（REのcluster/dk、標準誤差・F統計量まで）: `test_re_crosscheck.py`
    - statsmodels（REのclusterの自由度`G-1`、標準誤差・p値・信頼区間）:
      このファイル
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close, assert_inference_close
from _constants import DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _helpers import load_wooldridge_dataset
from _panel_helpers import x_columns
from _tolerances import TOLERANCES
from econometricsmodels import RE, REOptions

from benchmark.common import WAGEPAN_ENTITY, WAGEPAN_X, WAGEPAN_Y
from benchmark.panel.cluster_cases import (
    CLUSTER_IMBALANCED_CSV,
    K1_CSV,
    cluster_g3_groups,
    cluster_imbalanced_groups,
)
from benchmark.panel.fixtures.generate_re_statsmodels_cluster_fixtures import (
    SCENARIOS,
    shuffled_cluster_imbalanced_frame,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "benchmarks"
    / "re_statsmodels_cluster.json"
)

RTOL = TOLERANCES["re_statsmodels_cluster"]["rtol"]
ATOL = TOLERANCES["re_statsmodels_cluster"]["atol"]
ATOL_P_VALUE = TOLERANCES["re_statsmodels_cluster"]["atol_p_value"]
RTOL_P_VALUE = TOLERANCES["re_statsmodels_cluster"]["rtol_p_value"]

_assert_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_assert_dict_close = partial(assert_dict_close, rtol=RTOL, atol=ATOL)
# p値は絶対誤差の下限を設けず相対誤差だけで比較する（`test_fe_crosscheck.py`と
# 同じ理由）。
_assert_p_close = partial(assert_close, rtol=RTOL_P_VALUE, atol=ATOL_P_VALUE)
_assert_p_dict_close = partial(
    assert_dict_close, rtol=RTOL_P_VALUE, atol=ATOL_P_VALUE
)


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


def _check(res, ref: dict, n_clusters: int, label: str) -> None:
    # 参照値の自由度がG-1であること（statsmodelsがネイティブに決めた値）。
    # 本実装が同じ自由度を使っていることは、下のp値・信頼区間の一致が示す。
    assert ref["df_resid_inference"] == n_clusters - 1, label
    assert ref["f_df_denom"] == n_clusters - 1, label
    assert res.stat_df == n_clusters - 1, label
    assert res.f_df_denom == n_clusters - 1, label

    assert_inference_close(
        res,
        ref,
        label,
        rtol=RTOL,
        atol=ATOL,
        p_value_check=_assert_p_dict_close,
    )

    _assert_close(res.f_statistic, ref["f_statistic"], f"{label}/f_statistic")
    _assert_p_close(res.f_p_value, ref["f_p_value"], f"{label}/f_p_value")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_cluster_matches_statsmodels(reference, scenario):
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    x_cols = x_columns(df)
    res = RE(
        df,
        y="y",
        x=x_cols,
        effects=["entity"],
        options=REOptions(cov_type="cluster", cluster="entity"),
    ).fit()

    _check(
        res,
        reference["synthetic"][scenario],
        df["entity"].n_unique(),
        f"{scenario}/cluster",
    )


def _fit_with_cluster_column(csv_name: str, x_cols: list[str], groups):
    df = pl.read_csv(DATA_DIR / csv_name).with_columns(
        pl.Series("cluster_group", groups)
    )
    return RE(
        df,
        y="y",
        x=x_cols,
        effects=["entity"],
        options=REOptions(cov_type="cluster", cluster="cluster_group"),
    ).fit()


def test_cluster_imbalanced_matches_statsmodels(reference):
    """クラスター不均衡（サイズ[2,3,5,10,30,50]のタイル、entityとは無関係な
    専用クラスター列、G=12）。自由度はentity数ではなくクラスター数`G-1`。"""
    groups = cluster_imbalanced_groups()
    res = _fit_with_cluster_column(
        CLUSTER_IMBALANCED_CSV, ["x1", "x2"], groups
    )

    _check(
        res,
        reference["synthetic"]["boundary"]["cluster_imbalanced"],
        len(set(groups)),
        "boundary/cluster_imbalanced",
    )


def test_cluster_imbalanced_shuffled_rows_matches_statsmodels(reference):
    """`cluster_imbalanced`と同じデータを、行順をシャッフルして与える。
    ソート済みの入力では参照側の行対応づけ（`source_row`）の取り違えを検出
    できないため、行順が崩れた入力でも本実装とstatsmodelsが一致することを
    確認する。"""
    df = shuffled_cluster_imbalanced_frame()
    res = RE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=REOptions(cov_type="cluster", cluster="cluster_group"),
    ).fit()

    _check(
        res,
        reference["synthetic"]["boundary"]["cluster_imbalanced_shuffled"],
        df["cluster_group"].n_unique(),
        "boundary/cluster_imbalanced_shuffled",
    )


def test_cluster_g3_boundary_matches_statsmodels(reference):
    """クラスター数の境界の成功パス（k=1、G=3、自由度2）。"""
    groups = cluster_g3_groups()
    res = _fit_with_cluster_column(K1_CSV, ["x1"], groups)

    _check(
        res,
        reference["synthetic"]["boundary"]["cluster_g3"],
        len(set(groups)),
        "boundary/cluster_g3",
    )


def test_wagepan_cluster_matches_statsmodels(reference):
    df = load_wooldridge_dataset("wagepan")
    res = RE(
        df,
        y=WAGEPAN_Y,
        x=WAGEPAN_X,
        effects=[WAGEPAN_ENTITY],
        options=REOptions(cov_type="cluster", cluster=WAGEPAN_ENTITY),
    ).fit()

    _check(
        res,
        reference["wooldridge"]["wagepan"],
        df[WAGEPAN_ENTITY].n_unique(),
        "wagepan/cluster",
    )
