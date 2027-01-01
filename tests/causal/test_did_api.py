"""DIDのPythonラッパー（`DID`・`DIDResults`）の構造のテスト。

推定の配線とエラーは`test_did_binding.py`が`_lib`を直接呼んで確かめる。ここではラッパーが足す
形（係数名をキーにした`dict`、事前トレンド検定の結果型、推論の値が`None`のときの表示と表）を
確かめる。推定の数値の照合はしない。
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import polars as pl
import pytest
from _errors import raises_error
from econometricsmodels import (
    DID,
    ChiSquareFResult,
    DIDOptions,
    DIDResults,
    ErrorCode,
    PreTrendTestResult,
    _lib,
)

# 個体0-5は処置されず、6-11は時点4から処置。時点は1..6。
N_UNITS = 12
TIMES = range(1, 7)


def panel(noise: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6})):
    """`noise`の時点だけに個体ごとの揺らぎがあるパネル。

    揺らぎの無い2時点の差は群内で一定になるので、その比較の標準誤差は0になる。
    """
    rng = np.random.default_rng(3)
    rows = []
    for unit in range(N_UNITS):
        treated = unit >= N_UNITS // 2
        for t in TIMES:
            y = 10.0 * unit + t + (2.0 if treated and t >= 4 else 0.0)
            if t in noise:
                y += rng.normal()
            rows.append((unit, t, y, int(treated), 4 if treated else None))
    return pl.DataFrame(
        rows, schema=["id", "t", "y", "d", "start"], orient="row"
    )


def fit(data: pl.DataFrame, **options: object) -> DIDResults:
    return DID(
        data,
        y="y",
        treated="d",
        treatment_time="start",
        entity="id",
        time="t",
        options=DIDOptions(**options),
    ).fit()


# ── 成功パス・結果型 ──────────────────────────────────────────────


def test_fit_succeeds_and_returns_did_results() -> None:
    res = fit(panel())

    assert isinstance(res, DIDResults)
    assert res.param_names == ["att"]
    assert (res.n_obs, res.n_entities) == (72, 12)
    assert (res.stat_dist, res.stat_df) == ("normal", None)


def test_default_options_use_robust_never_treated() -> None:
    res = DID(panel(), "y", "d", "start", "id", "t").fit()

    assert (res.cov_type, res.control_group) == ("robust", "never_treated")
    assert (res.anticipation, res.relative_time) == (0, "periods")
    assert res.confidence_level == 0.95
    assert (res.cluster_used, res.n_clusters) == (None, None)


def test_repeated_cross_section_has_no_entities() -> None:
    data = panel()

    res = DID(
        data,
        "y",
        "d",
        "start",
        None,
        "t",
        options=DIDOptions(repeated_cross_section=True),
    ).fit()

    assert (res.n_obs, res.n_entities) == (72, None)
    assert res.params.keys() == {"att"}
    assert res.pre_trend_test().relative_times == [-3, -2]


# ── API構造 ──────────────────────────────────────────────────────


# 設定の控えがすべて既定と違う値になるオプション。
NON_DEFAULT = {
    "cov_type": "cluster",
    "cluster": "id",
    "confidence_level": 0.9,
    "control_group": "not_yet_treated",
    "anticipation": 1,
    "relative_time": "values",
}


@pytest.mark.parametrize(
    "options", [{}, NON_DEFAULT], ids=["default", "non_default"]
)
def test_properties_are_the_values_of_the_binding(
    options: dict[str, object],
) -> None:
    data = panel()
    raw = _lib.fit_did(
        data, "y", "d", "start", "id", "t", DIDOptions(**options)
    )

    res = fit(data, **options)

    for name in (
        "param_names",
        "n_obs",
        "n_entities",
        "n_clusters",
        "cluster_used",
        "cov_type",
        "confidence_level",
        "control_group",
        "anticipation",
        "relative_time",
        "stat_dist",
        "stat_df",
    ):
        assert getattr(res, name) == getattr(raw, name), name

    assert res.params == {"att": raw.params[0]}
    assert res.std_errors == {"att": raw.std_errors[0]}
    assert res.test_stats == {"att": raw.test_stats[0]}
    assert res.p_values == {"att": raw.p_values[0]}
    assert res.conf_int == {"att": (raw.conf_lower[0], raw.conf_upper[0])}
    assert res.cov_params == {"att": {"att": raw.cov_params[0][0]}}
    assert res.group_time_effects == raw.group_time_effects
    assert res.event_study == raw.event_study
    assert res.cohort_effects == raw.cohort_effects
    assert res.calendar_effects == raw.calendar_effects
    assert res.event_study_cov == raw.event_study_cov
    assert res.dep_var_name == "y"


@pytest.mark.parametrize(
    "roundtrip",
    [lambda r: pickle.loads(pickle.dumps(r)), copy.copy, copy.deepcopy],
    ids=["pickle", "copy", "deepcopy"],
)
def test_results_survive_pickle_and_copy(roundtrip) -> None:
    res = fit(panel(), cov_type="cluster", cluster="id")

    again = roundtrip(res)

    assert again.params == res.params
    assert again.event_study == res.event_study
    assert again.cohort_effects == res.cohort_effects
    assert again.pre_trend_test() == res.pre_trend_test()


# ── オプションの反映 ──────────────────────────────────────────────


def test_settings_are_echoed_back() -> None:
    res = fit(panel(), **NON_DEFAULT)

    assert (res.cov_type, res.cluster_used, res.n_clusters) == (
        "cluster",
        "id",
        12,
    )
    assert (res.control_group, res.anticipation) == ("not_yet_treated", 1)
    assert (res.relative_time, res.confidence_level) == ("values", 0.9)


# ── 推論の値が無い結果 ────────────────────────────────────────────


def test_inference_without_variation_is_none() -> None:
    """揺らぎが無ければ全体ATTの標準誤差は0で、推論の値は`None`（推定値は返る）。"""
    res = fit(panel(noise=frozenset()))

    assert res.params["att"] is not None
    assert res.std_errors == {"att": None}
    assert res.test_stats == {"att": None}
    assert res.p_values == {"att": None}
    assert res.conf_int == {"att": (None, None)}
    assert res.cov_params == {"att": {"att": None}}
    (row,) = res.params_table()
    assert row["param"] == res.params["att"]
    assert [
        row[key]
        for key in (
            "std_error",
            "test_stat",
            "p_value",
            "conf_lower",
            "conf_upper",
        )
    ] == [None] * 5


def test_repr_shows_a_missing_standard_error_as_none() -> None:
    res = fit(panel(noise=frozenset()))

    last = repr(res).splitlines()[-1].split()

    assert (last[0], last[-1]) == ("att", "None")


# ── 事前トレンド検定 ──────────────────────────────────────────────


def test_pre_trend_test_returns_the_values_of_the_binding() -> None:
    data = panel()
    raw = _lib.fit_did(
        data, "y", "d", "start", "id", "t", DIDOptions()
    ).pre_trend_test()

    test = fit(data).pre_trend_test()

    assert isinstance(test, PreTrendTestResult)
    assert isinstance(test, ChiSquareFResult)
    assert test.to_dict() == {
        "statistic": raw.statistic,
        "p_value": raw.p_value,
        "df": 2,
        "df_denom": None,
        "distribution": "chi2",
        "relative_times": [-3, -2],
        "excluded": [],
    }


def test_pre_trend_test_lists_the_left_out_coefficients() -> None:
    """時点2と基準期（時点3）に揺らぎが無いので、相対時点−2の係数は検定できない。"""
    test = fit(panel(noise=frozenset({1, 4, 5, 6}))).pre_trend_test()

    assert (test.relative_times, test.df) == ([-3], 1)
    assert test.excluded == [{"relative_time": -2, "reason": "zero_std_error"}]


def test_pre_trend_test_without_a_testable_coefficient_raises() -> None:
    res = fit(panel(noise=frozenset()))

    with raises_error(
        ErrorCode.PRE_TREND_COEFFICIENTS_ALL_EXCLUDED,
        relative_times=["-3", "-2"],
    ):
        res.pre_trend_test()


def test_pre_trend_test_without_a_period_before_the_base_raises() -> None:
    """時点2から処置すると、処置前は基準期（時点1）だけになる。"""
    data = panel().with_columns(
        start=pl.when(pl.col("d") == 1).then(pl.lit(2, dtype=pl.Int64))
    )

    res = fit(data)

    with raises_error(ErrorCode.PRE_TREND_PERIODS_EMPTY):
        res.pre_trend_test()


def test_pre_trend_test_to_dict_returns_copies() -> None:
    test = fit(panel(noise=frozenset({1, 4, 5, 6}))).pre_trend_test()

    copied = test.to_dict()
    copied["relative_times"].append(0)
    copied["excluded"][0]["reason"] = "changed"

    assert test.relative_times == [-3]
    assert test.excluded[0]["reason"] == "zero_std_error"
