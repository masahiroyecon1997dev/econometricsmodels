"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の`c_stat()`の数値照合。

`tests/fixtures/benchmarks/fe_iv_gmm_cue_c_statistic.json`
（`benchmark/panel/fixtures/generate_fe_iv_gmm_cue_c_statistic_fixtures.py`で生成。within変換後の
データへのnumpy・scipyのオラクル）を読み、`benchmark/panel/fe_iv_gmm_cases.py`の
`cue_c_stat_cases()`と`real_c_stat_cases()`の全ケースで比べる。オラクルは、本実装と同じ手順
（`J_e`・`J_c`を2段階GMMの推定値から局所最小化し、`J_c`は`J_e`の最小点での値を上限にする）を、
別の最適化アルゴリズムで解く。大域の最小値との照合ではない。CUE版のC統計量を返す外部の
パッケージは無い。

## ケース

`cue_cases()`の構造（自由度の境界と偏ったクラスターを除く）× 重み（classical・robust・cluster）×
検定（内生変数だけ・除外操作変数だけ・両方）、操作変数を外しても過剰識別のモデル（内生変数1個・
操作変数3本）と、実データ（`crime4`・`jtrain`）。上限が効くデータ（`_cue_cap_data.py`）は、
オラクルをテスト内で直接当てる。

## 比べる量

統計量・p値・自由度・`J_e`・`J_c`。`classical`・`robust`重みは`(n − n_absorbed)/n`倍した尺度。
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _cue_cap_data import cap_frame
from _fe_iv_gmm_helpers import fit_c_stat_case, leaf
from _fe_iv_helpers import real_leaf_paths
from _tolerances import TOLERANCES
from econometricsmodels import FEIV, FEIVOptions

from benchmark.iv.references.c_statistic_oracle import c_statistic
from benchmark.panel.fe_iv_gmm_cases import (
    cue_c_stat_cases,
    real_c_stat_cases,
)

_TOL = TOLERANCES["fe_iv_gmm_cue_c_statistic"]

_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_p_close = partial(
    assert_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)

CASES = [*cue_c_stat_cases(), *real_c_stat_cases()]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_gmm_cue_c_statistic.json"
    return json.loads(path.read_text())


def test_the_cases_drop_instruments_from_an_overidentified_set() -> None:
    """操作変数を外した後も過剰識別（`J_c > 0`）のケースがあること。"""
    assert any(
        c.instruments
        and len(c.base.instruments) - len(c.instruments) > len(c.base.x_endog)
        for c in CASES
    )


# ── 凍結フィクスチャとの数値照合（合成データ・実データ） ──────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_c_stat_matches_the_numpy_oracle(fixtures, case) -> None:
    res = fit_c_stat_case(case, gmm_type="cue")
    ref = leaf(fixtures, case)
    label = case.label

    assert res.df == ref["df"], label
    assert res.variables == list(case.variables), label
    assert res.instruments == list(case.instruments), label
    _close(res.statistic, ref["statistic"], f"{label}/statistic")
    _p_close(res.p_value, ref["p_value"], f"{label}/p_value")
    _close(res.j_with_tested, ref["j_with_tested"], f"{label}/j_with_tested")
    _close(
        res.j_without_tested,
        ref["j_without_tested"],
        f"{label}/j_without_tested",
    )


def test_the_fixture_holds_exactly_the_real_data_leaves(fixtures) -> None:
    """実データの葉が、ケースと過不足なく一致すること。"""
    assert real_leaf_paths(fixtures) == {
        c.path for c in CASES if c.base.is_real
    }


# ── `J_c`の上限 ────────────────────────────────────────────────


def test_c_stat_caps_j_c_at_the_value_at_the_full_model_estimate() -> None:
    """`J_c`の局所最小化が`J_e`の最小点での値より高く止まるとき、その値を`J_c`にする。

    上限の値にも`S`の倍率（`(n − n_absorbed)/n`）が掛かる。
    """
    n_entities, n_periods = 10, 5
    df = cap_frame(581, n_entities=n_entities, n_periods=n_periods)
    n = df.height
    columns = ["y", "d", "z1", "z2", "z3"]
    within = df.select(pl.col(columns) - pl.col(columns).mean().over("entity"))
    ref = c_statistic(
        within["y"].to_numpy(),
        np.empty((n, 0)),
        within[["d"]].to_numpy(),
        within[["z1", "z2", "z3"]].to_numpy(),
        tested_endog=[],
        tested_instruments=[2],
        weight="robust",
        cue=True,
    )
    scale = (n - n_entities) / n
    # 前提: 上限が無ければ`J_c`が`J_e`を超え、統計量が0になるデータ。
    assert ref.j_without_tested_minimum is not None
    assert ref.j_without_tested_minimum > ref.j_with_tested
    assert ref.j_without_tested < ref.j_without_tested_minimum

    options = FEIVOptions(
        estimator="gmm", gmm_type="cue", gmm_weight_type="robust"
    )
    res = FEIV(
        df,
        y="y",
        x_exog=[],
        x_endog=["d"],
        instruments=["z1", "z2", "z3"],
        effects=["entity"],
        options=options,
    ).fit()
    got = res.c_stat(instruments=["z3"])

    close = partial(assert_close, rtol=_TOL["rtol_cap"], atol=_TOL["atol"])
    close(got.j_with_tested, ref.j_with_tested * scale, "j_with_tested")
    close(
        got.j_without_tested, ref.j_without_tested * scale, "j_without_tested"
    )
