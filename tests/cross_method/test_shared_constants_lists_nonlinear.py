"""突き合わせる相手がない一覧のテスト: 非線形モデル（全体の方針は`test_shared_constants.py`）。

意図して一部だけにした一覧、実データのケース、定数から導出していて相手と一緒に減る一覧は、
期待値をこのファイルに直接書く。フィクスチャJSONは同じ定数から生成するので、相手にならない
（定数を減らして再生成すると、JSONからも消える）。一覧を変えるときは両方を直す。
"""

from __future__ import annotations

import pytest

from benchmark.nonlinear import constants as nonlinear_constants
from benchmark.nonlinear.constants import BOUNDARY_COV_TYPES

# ── 突き合わせる相手がない一覧 ────────────────────────────────────────


PINNED_LISTS = {
    "mle.STATSMODELS_COV_TYPES": (
        nonlinear_constants.STATSMODELS_COV_TYPES,
        ["classical", "opg", "hc0"],
    ),
    "ordered.ORDERED_STATSMODELS_COV_TYPES": (
        nonlinear_constants.ORDERED_STATSMODELS_COV_TYPES,
        ["classical", "hc0"],
    ),
    "multinomial.MULTINOMIAL_STATSMODELS_COV_TYPES": (
        nonlinear_constants.MULTINOMIAL_STATSMODELS_COV_TYPES,
        ["classical", "hc0"],
    ),
}


@pytest.mark.parametrize("name", list(PINNED_LISTS))
def test_list_without_an_independent_source_is_unchanged(name):
    actual, expected = PINNED_LISTS[name]
    assert actual == expected


def test_boundary_cov_types_exclude_the_ones_that_need_the_sample_size():
    # hc1・clusterは小標本補正、opgはスコアの外積和（階数が`n`以下）が観測数に依る。
    assert BOUNDARY_COV_TYPES == ["classical", "hc0"]
