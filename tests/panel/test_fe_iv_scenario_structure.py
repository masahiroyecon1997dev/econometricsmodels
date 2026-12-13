"""FE-2SLS（`FEIV`）の凍結データの構造: 連結成分が複数の不均衡パネルと、2-wayの自由度の境界。

`unbalanced_disconnected`は個体と時点のつながりが2つの連結成分に分かれ、`df1_boundary_two_way`は2-wayの
固定効果（`n_absorbed = N + T − 1`）を入れた第一段階の残差自由度がちょうど1になる。シナリオの意図が
CSVに残っていること（ジェネレータが変わっても、凍結CSVの性質が変わらないこと）を確かめる。ダミー変数2SLSの
参照（`dummy_2sls_ref.py`）が、連結成分の数だけ落とすダミーの列数も、ここで固定する。
"""

from __future__ import annotations

import polars as pl
import pytest
from _constants import BENCHMARKS_DIR
from _errors import raises_error
from econometricsmodels import FEIV, FEIVOptions

from benchmark.panel.fe_iv_cases import _dimensions, scenario_columns
from benchmark.panel.fe_iv_datasets import SCENARIOS
from benchmark.panel.references.dummy_2sls_ref import (
    dummy_matrix,
    n_absorbed_count,
    n_dropped_dummies,
)

DATA_DIR = BENCHMARKS_DIR / "data"
_DISCONNECTED = "unbalanced_disconnected"
_TWO_WAY = ("entity", "time")
_CONNECTED_SCENARIOS = [s for s in SCENARIOS if s != _DISCONNECTED]


def _load(scenario: str) -> pl.DataFrame:
    return pl.read_csv(DATA_DIR / f"fe_iv_{scenario}.csv")


def _components(df: pl.DataFrame) -> list[list[int]]:
    """個体と時点を頂点、行を辺とするグラフの連結成分ごとの行の添字（union-find）。"""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for entity, time in zip(df["entity"], df["time"], strict=True):
        parent[find(f"e:{entity}")] = find(f"t:{time}")
    groups: dict[str, list[int]] = {}
    for row, entity in enumerate(df["entity"]):
        groups.setdefault(find(f"e:{entity}"), []).append(row)
    return list(groups.values())


def test_unbalanced_disconnected_has_two_sizeable_components() -> None:
    df = _load(_DISCONNECTED)
    components = _components(df)
    assert len(components) == 2
    cols = scenario_columns(_DISCONNECTED)
    k = len(cols["x_exog"]) + len(cols["x_endog"])
    for rows in components:
        part = df[rows]
        # 各成分は複数の個体・時点を持ち、傾きを識別できるだけの行がある。
        assert part["entity"].n_unique() >= 2
        assert part["time"].n_unique() >= 2
        assert part.height > k
    # 全ての行がどちらかの成分に入る（成分の外に孤立した行が無い）。
    assert sum(len(rows) for rows in components) == df.height


def test_unbalanced_disconnected_is_unbalanced() -> None:
    df = _load(_DISCONNECTED)
    assert df.group_by("entity").len()["len"].n_unique() > 1
    assert df.group_by("entity").len()["len"].min() >= 2
    assert df.group_by("time").len()["len"].min() >= 2


@pytest.mark.parametrize("scenario", _CONNECTED_SCENARIOS)
def test_the_other_scenarios_are_connected(scenario: str) -> None:
    # 連結成分の数えが、成分の有無を区別できることの対比（`unbalanced`を含む）。
    assert len(_components(_load(scenario))) == 1


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dropped_dummies_equal_the_number_of_extra_components(
    scenario: str,
) -> None:
    """ダミー変数2SLSが2-wayで落とす冗長な列は、連結成分の数 − 1。`n_absorbed`は連結成分を引かない。"""
    df = _load(scenario).to_pandas()
    expected = 1 if scenario == _DISCONNECTED else 0
    assert n_dropped_dummies(df, _TWO_WAY) == expected
    # `n_absorbed`は水準数の合計 − 1（連結成分・ネストを引かない）を、ここで独立に数える。
    levels = df["entity"].nunique() + df["time"].nunique()
    assert n_absorbed_count(df, _TWO_WAY) == levels - 1
    assert dummy_matrix(df, _TWO_WAY).shape[1] == levels - 1 - expected


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_case_dimensions_match_the_frozen_csv(scenario: str) -> None:
    """`cov_type`のケースを決める`_dimensions`が、凍結CSVの個体数・時点数と一致する。"""
    df = _load(scenario)
    assert _dimensions(scenario) == (
        df["entity"].n_unique(),
        df["time"].n_unique(),
    )


def test_df1_boundary_two_way_leaves_one_first_stage_degree_of_freedom() -> (
    None
):
    scenario = "df1_boundary_two_way"
    df = _load(scenario)
    n_entities, n_periods = df["entity"].n_unique(), df["time"].n_unique()
    assert (n_entities, n_periods) == (3, 3)
    assert df.height == n_entities * n_periods
    cols = scenario_columns(scenario)
    # 第一段階の列は、外生変数と除外操作変数。構造式の列は、外生変数と内生変数。
    first_stage = len(cols["x_exog"]) + len(cols["instruments"])
    structural = len(cols["x_exog"]) + len(cols["x_endog"])
    n_absorbed = n_entities + n_periods - 1
    assert df.height - n_absorbed - first_stage == 1
    assert df.height - n_absorbed - structural == 2


def test_cluster_weight_c_statistic_is_undefined_with_more_moments_than_clusters() -> (
    None
):
    """3個体の`df1_boundary_two_way`で、内生変数を操作変数側に移す検定は、モーメントが4つでクラスター（個体）
    が3つなので重み行列が特異になる。`c_stat_cases()`はこのケースを作らず、ここで未定義になることを確かめる。
    除外操作変数だけを外す検定は、モーメントが3つで計算できる。"""
    df = _load("df1_boundary_two_way")
    result = FEIV(
        df,
        y="y",
        x_exog=["x1"],
        x_endog=["endog1"],
        instruments=["z1", "z2"],
        effects=["entity", "time"],
        options=FEIVOptions(
            estimator="gmm", gmm_weight_type="cluster", cluster="entity"
        ),
    ).fit()
    with raises_error("C_STATISTIC_UNDEFINED"):
        result.c_stat(variables=["endog1"])
    assert result.c_stat(instruments=["z2"]).statistic > 0.0
