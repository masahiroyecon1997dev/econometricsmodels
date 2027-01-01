"""IVの連続更新GMM（`gmm_type="cue"`）の`c_stat()`の数値照合。

参照はnumpy・scipyのオラクル（`benchmark/iv/references/c_statistic_oracle.py`の`cue=True`）を
テスト内で直接当てたもの。本実装と同じ手順（`J_e`・`J_c`を2段階GMMの推定値から局所最小化し、
`J_c`は`J_e`の最小点での値を上限にする）を、別の最適化アルゴリズムで解く。大域の最小値との
照合ではない。CUE版のC統計量を返す外部のパッケージは無い。オラクルの自己検証は
`test_c_statistic_oracle.py`。

## ケース

`iv_cue.json`と同じシナリオ（`CUE_SCENARIOS`・複数内生変数・偏ったクラスター・Wooldridge card）×
重み（classical・robust・cluster・hac）× 検定と、操作変数を外しても過剰識別のモデル。そのモデルと
上限が効くデータは`_cue_cap_data.py`。

## 比べる量

統計量・p値・自由度・`J_e`・`J_c`。
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _constants import DATA_DIR
from _cue_cap_data import cap_frame, overidentified_frame
from _hac_helpers import ROW_TIME, with_row_time
from _helpers import load_wooldridge_dataset
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions

from benchmark.common import (
    balanced_cluster_groups,
    imbalanced_cluster_groups,
)
from benchmark.iv.constants import (
    C_STAT_CARD_TESTS,
    C_STAT_MULTI_ENDOG_TESTS,
    C_STAT_SINGLE_ENDOG_TESTS,
    C_STAT_SINGLE_ENDOG_TESTS_JUST_IDENTIFIED,
    CARD_INSTRUMENTS,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CUE_MULTI_ENDOG_SCENARIOS,
    CUE_SCENARIOS,
)
from benchmark.iv.datasets import (
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
)
from benchmark.iv.references.c_statistic_oracle import (
    CStatistic,
    c_statistic,
)

_TOL = TOLERANCES["iv_cue_c_statistic"]
_LAGS = 2
_CLUSTER = "cluster_group"
_WEIGHTS = ["classical", "robust", "cluster", "hac"]
# ケース数（黙って減らないように固定する）。
_N_CASES = 104
_OVERIDENTIFIED_TESTS = {
    "overid_orthogonality": ([], ["z4"]),
    "overid_two_instruments": ([], ["z3", "z4"]),
    "overid_both": (["d"], ["z4"]),
}


class _Case(NamedTuple):
    """`dataset`は`iv_<dataset>.csv`の名前か`card`。`variables`・`instruments`が検定の対象。"""

    dataset: str
    weight: str
    test: str
    y: str
    x_exog: list[str]
    x_endog: list[str]
    z: list[str]
    variables: list[str]
    instruments: list[str]
    imbalanced: bool = False

    @property
    def label(self) -> str:
        cluster = "/imbalanced" if self.imbalanced else ""
        return f"{self.dataset}{cluster}/{self.weight}/{self.test}"

    @property
    def n_groups(self) -> int:
        return len(set(_cluster_labels(self)))


def _frame(dataset: str) -> pl.DataFrame:
    if dataset == "overidentified":
        return overidentified_frame()
    if dataset == "card":
        return load_wooldridge_dataset("card")
    return pl.read_csv(DATA_DIR / f"iv_{dataset}.csv")


def _cluster_labels(case: _Case) -> list:
    labels = (
        imbalanced_cluster_groups
        if case.imbalanced
        else balanced_cluster_groups
    )
    return labels(_frame(case.dataset).height)


def _cases() -> list[_Case]:
    specs: list[tuple[str, str, list, list, list, dict, bool]] = []
    for scenario in ("baseline", *CUE_SCENARIOS):
        tests = (
            C_STAT_SINGLE_ENDOG_TESTS_JUST_IDENTIFIED
            if scenario == "just_identified"
            else C_STAT_SINGLE_ENDOG_TESTS
        )
        specs.append(
            (
                scenario,
                "y",
                scenario_x_exog(scenario),
                ["endog1"],
                scenario_instruments(scenario),
                tests,
                False,
            )
        )
    specs.append((*specs[0][:-1], True))
    for scenario in CUE_MULTI_ENDOG_SCENARIOS:
        specs.append(
            (
                f"{scenario}_multi_endog",
                "y",
                scenario_x_exog(scenario),
                ["endog1", "endog2"],
                multi_endog_instruments(scenario),
                C_STAT_MULTI_ENDOG_TESTS,
                False,
            )
        )
    # 操作変数を外しても過剰識別のモデル（内生変数1個・除外操作変数4本）。
    specs.append(
        (
            "overidentified",
            "y",
            ["x1"],
            ["d"],
            ["z1", "z2", "z3", "z4"],
            _OVERIDENTIFIED_TESTS,
            False,
        )
    )
    specs.append(
        (
            "card",
            CARD_Y,
            CARD_X_EXOG,
            CARD_X_ENDOG,
            CARD_INSTRUMENTS,
            C_STAT_CARD_TESTS,
            False,
        )
    )

    cases = []
    for dataset, y, x_exog, x_endog, z, tests, imbalanced in specs:
        for weight in _WEIGHTS:
            if imbalanced and weight != "cluster":
                continue
            for name, (variables, instruments) in tests.items():
                case = _Case(
                    dataset,
                    weight,
                    name,
                    y,
                    x_exog,
                    x_endog,
                    z,
                    list(variables),
                    list(instruments),
                    imbalanced,
                )
                # クラスター重みは、クラスターの数がモーメント条件（定数項・外生変数・検定する内生変数・
                # 操作変数）の数より多いものだけ（同じ数だと目的関数が定数になり、少ないと重み行列が特異）。
                moments = 1 + len(x_exog) + len(variables) + len(z)
                if weight == "cluster" and moments >= case.n_groups:
                    continue
                cases.append(case)
    return cases


CASES = _cases()


def _oracle(case: _Case, df: pl.DataFrame) -> CStatistic:
    def columns(names: list[str]) -> np.ndarray:
        if not names:
            return np.empty((df.height, 0))
        return df.select(names).to_numpy().astype(float)

    const = np.ones((df.height, 1))
    return c_statistic(
        columns([case.y])[:, 0],
        np.hstack([const, columns(case.x_exog)]),
        columns(case.x_endog),
        columns(case.z),
        tested_endog=[case.x_endog.index(v) for v in case.variables],
        tested_instruments=[case.z.index(v) for v in case.instruments],
        weight=case.weight,
        groups=df[_CLUSTER].to_numpy() if case.weight == "cluster" else None,
        lags=_LAGS if case.weight == "hac" else None,
        cue=True,
    )


def _options(weight: str) -> IVOptions:
    kwargs: dict = {}
    if weight == "cluster":
        kwargs["cluster"] = _CLUSTER
    if weight == "hac":
        kwargs["hac_time"] = ROW_TIME
        kwargs["hac_bandwidth"] = _LAGS
    return IVOptions(
        estimator="gmm", gmm_type="cue", gmm_weight_type=weight, **kwargs
    )


def test_the_cases_cover_every_dataset_and_weight() -> None:
    datasets = {c.dataset for c in CASES}
    assert datasets == {
        "baseline",
        *CUE_SCENARIOS,
        *(f"{s}_multi_endog" for s in CUE_MULTI_ENDOG_SCENARIOS),
        "overidentified",
        "card",
    }
    assert {c.weight for c in CASES} == set(_WEIGHTS)
    assert any(c.imbalanced for c in CASES)
    assert any(
        c.instruments and len(c.z) - len(c.instruments) > len(c.x_endog)
        for c in CASES
    )
    # クラスター重みは、`many_regressors`（モーメント条件がクラスター数の10以上）だけ作れない。
    assert {c.dataset for c in CASES if c.weight == "cluster"} == (
        datasets - {"many_regressors"}
    )
    assert len(CASES) == _N_CASES


# ── ライブ numpy・scipyのオラクル との照合 ──────────────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_c_stat_matches_the_numpy_oracle(case: _Case) -> None:
    df = with_row_time(
        _frame(case.dataset).with_columns(
            pl.Series(_CLUSTER, _cluster_labels(case))
        )
    )
    res = IV(
        df,
        y=case.y,
        x_exog=case.x_exog,
        x_endog=case.x_endog,
        instruments=case.z,
        options=_options(case.weight),
    ).fit()
    got = res.c_stat(
        variables=case.variables or None,
        instruments=case.instruments or None,
    )
    ref = _oracle(case, df)

    close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
    label = case.label
    assert got.df == ref.df, label
    close(got.statistic, ref.statistic, f"{label}/statistic")
    assert_close(
        got.p_value,
        ref.p_value,
        f"{label}/p_value",
        rtol=_TOL["rtol_p_value"],
        atol=_TOL["atol_p_value"],
    )
    close(got.j_with_tested, ref.j_with_tested, f"{label}/j_with_tested")
    close(
        got.j_without_tested,
        ref.j_without_tested,
        f"{label}/j_without_tested",
    )


# ── `J_c`の上限 ────────────────────────────────────────────────


def test_c_stat_caps_j_c_at_the_value_at_the_full_model_estimate() -> None:
    """`J_c`の局所最小化が`J_e`の最小点での値より高く止まるとき、その値を`J_c`にする。"""
    df = cap_frame(628, n_entities=40, n_periods=1)
    case = _Case(
        "cap",
        "robust",
        "orthogonality",
        "y",
        [],
        ["d"],
        ["z1", "z2", "z3"],
        [],
        ["z3"],
    )
    ref = _oracle(case, df)
    # 前提: 上限が無ければ`J_c`が`J_e`を超え、統計量が0になるデータ。
    assert ref.j_without_tested_minimum is not None
    assert ref.j_without_tested_minimum > ref.j_with_tested
    assert ref.j_without_tested < ref.j_without_tested_minimum

    res = IV(
        df,
        y="y",
        x_exog=[],
        x_endog=["d"],
        instruments=["z1", "z2", "z3"],
        options=_options("robust"),
    ).fit()
    got = res.c_stat(instruments=["z3"])

    close = partial(assert_close, rtol=_TOL["rtol_cap"], atol=_TOL["atol"])
    close(got.j_with_tested, ref.j_with_tested, "j_with_tested")
    close(got.j_without_tested, ref.j_without_tested, "j_without_tested")
