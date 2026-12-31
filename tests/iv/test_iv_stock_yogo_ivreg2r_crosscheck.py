"""Stock-Yogo（2005）の臨界値表の独立実装（R: ivreg2r）とのクロスチェックテスト。

`CraggDonaldResult.tsls_bias_critical_values`・`tsls_size_critical_values`を、
`tests/fixtures/benchmarks/iv_stock_yogo_ivreg2r_crosscheck.json`
（`benchmark/iv/fixtures/generate_iv_stock_yogo_ivreg2r_crosscheck_fixtures.py`で生成）の、
`ivreg2r`が`diagnostics()`で返す臨界値と全セルで比べる。

臨界値は内生変数の数`n`と除外操作変数の数`K2`だけで決まり、データに依らない。各セル
（`STOCK_YOGO_MAX_N_ENDOG`・`STOCK_YOGO_MAX_EXCLUDED`の範囲で`K2 >= n`）で、識別される
合成データに2SLSを当て、`cragg_donald()`の臨界値を読む。表に無いセル（相対バイアスは`K2 < n + 2`、
サイズは`n > 2`）は、本実装が`None`を返し、`ivreg2r`も行を出さない（フィクスチャでは`null`）ことを
確かめる。`K2 > 30`は本実装の表の範囲外（`ivreg2r`は100まで持つ）なので比べない。

`ivreg2r`のStata `ivreg2`由来の表と、本実装の表（Stock-Yogoの章の転記）が同じ値であることを確かめる
独立な照合。表の転記の検証（NBERのワーキングペーパーとの一致、単調性）は`engine`の単体テスト。
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _tolerances import TOLERANCES
from econometricsmodels import IV

from benchmark.iv.constants import (
    STOCK_YOGO_MAX_EXCLUDED,
    STOCK_YOGO_MAX_N_ENDOG,
)

_TOL = TOLERANCES["iv_stock_yogo_ivreg2r_crosscheck"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

_N_OBS = 500
_BIAS_LEVELS = [0.05, 0.10, 0.20, 0.30]
_SIZE_LEVELS = [0.10, 0.15, 0.20, 0.25]
_CELLS = [
    (n, k2)
    for n in range(1, STOCK_YOGO_MAX_N_ENDOG + 1)
    for k2 in range(n, STOCK_YOGO_MAX_EXCLUDED + 1)
]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    path = BENCHMARKS_DIR / "iv_stock_yogo_ivreg2r_crosscheck.json"
    return json.loads(path.read_text())["synthetic"]["stock_yogo"]


def _data(n_endog: int, n_excluded: int) -> pl.DataFrame:
    """識別される合成データ。内生変数jは操作変数j（`K2`より多ければ巡回）と誤差に依る。
    臨界値はデータに依らないので、フィクスチャを作ったRのデータとは別のデータ（別の乱数）でよい。
    識別されない（階数が足りない）データなら`fit()`か`cragg_donald()`が失敗するので、表の不一致と
    取り違えることはない。"""
    rng = np.random.default_rng(1000 * n_endog + n_excluded)
    z = rng.standard_normal((_N_OBS, n_excluded))
    u = rng.standard_normal(_N_OBS)
    cols: dict[str, np.ndarray] = {"x1": rng.standard_normal(_N_OBS)}
    cols.update({f"z{i + 1}": z[:, i] for i in range(n_excluded)})
    for j in range(n_endog):
        cols[f"endog{j + 1}"] = (
            0.6 * z[:, j % n_excluded]
            + 0.3 * rng.standard_normal(_N_OBS)
            + 0.3 * u
        )
    cols["y"] = 0.5 * cols["x1"] + u
    return pl.DataFrame(cols)


def _critical_values(n_endog: int, n_excluded: int):
    return (
        IV(
            _data(n_endog, n_excluded),
            y="y",
            x_exog=["x1"],
            x_endog=[f"endog{j + 1}" for j in range(n_endog)],
            instruments=[f"z{i + 1}" for i in range(n_excluded)],
        )
        .fit()
        .cragg_donald()
    )


def _check(
    ours: dict[float, float] | None,
    ref: dict[str, float | None],
    levels: list[float],
    label: str,
) -> None:
    values = [ref[str(level)] for level in levels]
    if all(v is None for v in values):
        assert ours is None, label
        return
    # 水準ごとに欠けることはない（セルの全水準が出るか、全水準が無いか）。
    assert None not in values, label
    assert ours is not None, label
    assert list(ours) == levels, label
    for level, expected in zip(levels, values, strict=True):
        _close(ours[level], expected, f"{label}/{level}")


def test_the_fixture_has_exactly_the_cells_of_the_grid(fixtures) -> None:
    found = [(int(n), int(k2)) for n in fixtures for k2 in fixtures[n]]
    assert sorted(found) == sorted(_CELLS)


def test_the_fixture_has_the_cells_the_tables_are_known_to_have(
    fixtures,
) -> None:
    # 参照が全セル`null`では、何も確かめないテストになる。相対バイアスは`K2 >= n + 2`、サイズは
    # `n <= 2`のセルが値を持つ。
    has_bias = [
        (n, k2)
        for n, k2 in _CELLS
        if None not in fixtures[str(n)][str(k2)]["bias"].values()
    ]
    has_size = [
        (n, k2)
        for n, k2 in _CELLS
        if None not in fixtures[str(n)][str(k2)]["size"].values()
    ]
    assert has_bias == [(n, k2) for n, k2 in _CELLS if k2 >= n + 2]
    assert has_size == [(n, k2) for n, k2 in _CELLS if n <= 2]


@pytest.mark.parametrize(
    ("n_endog", "n_excluded"),
    _CELLS,
    ids=[f"n{n}_k2_{k2}" for n, k2 in _CELLS],
)
def test_critical_values_match_ivreg2r(fixtures, n_endog, n_excluded) -> None:
    ref = fixtures[str(n_endog)][str(n_excluded)]
    result = _critical_values(n_endog, n_excluded)
    label = f"n={n_endog}/k2={n_excluded}"

    _check(result.tsls_bias_critical_values, ref["bias"], _BIAS_LEVELS, label)
    _check(result.tsls_size_critical_values, ref["size"], _SIZE_LEVELS, label)


@pytest.mark.parametrize("n_endog", range(1, STOCK_YOGO_MAX_N_ENDOG + 1))
def test_there_are_no_critical_values_above_the_tabulated_instruments(
    n_endog,
) -> None:
    # `ivreg2r`は100まで持つが、本実装の表は`STOCK_YOGO_MAX_EXCLUDED`まで。それより多いと`None`。
    result = _critical_values(n_endog, STOCK_YOGO_MAX_EXCLUDED + 1)
    assert result.tsls_bias_critical_values is None
    assert result.tsls_size_critical_values is None
