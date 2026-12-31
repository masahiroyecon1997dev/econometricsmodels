"""`effects`の水準ごとの表（FE・FEIVの`fixed_effects`、REの`theta_entity`・`theta_time`）の
列名・型・行の順序と、表と`first_stage`を読むときのキャッシュの扱い。

値の正しさは、各手法の参照値との照合（`tests/panel/`）が文字列キーに直して確かめる。
"""

from __future__ import annotations

import copy
import datetime as dt
import pickle

import numpy as np
import polars as pl
import pytest
from _assertions import assert_dict_close, indexed
from _tolerances import TOLERANCES
from econometricsmodels import FE, FEIV, IV, RE, FEIVOptions
from polars.testing import assert_frame_equal

_TOL = TOLERANCES["level_tables"]

N_GROUPS = 4
N_PERIODS = 6


def _frame(seed: int = 0) -> pl.DataFrame:
    """`g`（0〜3の個体番号）・`t`（0〜5の時点番号）のバランスパネル。`endog`は内生変数。"""
    rng = np.random.default_rng(seed)
    n = N_GROUPS * N_PERIODS
    g = np.repeat(np.arange(N_GROUPS), N_PERIODS)
    t = np.tile(np.arange(N_PERIODS), N_GROUPS)
    x = rng.normal(size=n)
    z1, z2, u = rng.normal(size=(3, n))
    endog = z1 + z2 + 0.5 * u + rng.normal(size=n)
    y = x + endog + g + 0.3 * t + u
    return pl.DataFrame(
        {"y": y, "x": x, "endog": endog, "z1": z1, "z2": z2, "g": g, "t": t}
    )


def _labelled(values: list, dtype: pl.DataType | None = None) -> pl.Expr:
    """番号の列（`g`・`t`）を、`values`の対応する水準に置き換える式。"""
    return pl.lit(pl.Series(values, dtype=dtype, strict=False)).gather(
        pl.col("g" if len(values) == N_GROUPS else "t")
    )


def _fe():
    return FE(_frame(), y="y", x=["x"], effects=["g", "t"]).fit()


def _feiv(estimator: str = "2sls"):
    return FEIV(
        _frame(),
        y="y",
        x_exog=["x"],
        x_endog=["endog"],
        instruments=["z1", "z2"],
        effects=["g"],
        options=FEIVOptions(estimator=estimator),
    ).fit()


def _fe_enum_date():
    df = _frame().with_columns(
        firm=_labelled(["w", "z", "x", "y"], pl.Enum(["z", "y", "x", "w"])),
        month=_labelled([dt.date(2021, m, 1) for m in range(1, 7)]),
    )
    return FE(df, y="y", x=["x"], effects=["firm", "month"]).fit()


def _iv():
    return IV(
        _frame(),
        y="y",
        x_exog=["x"],
        x_endog=["endog"],
        instruments=["z1", "z2"],
    ).fit()


# (dtype, 番号順に与える水準, 表に並ぶはずの順)
_LEVELS = {
    "int": (pl.Int64, [10, 2, 33, 4], [2, 4, 10, 33]),
    "uint8": (pl.UInt8, [10, 2, 33, 4], [2, 4, 10, 33]),
    "float": (pl.Float64, [1.5, -2.0, 10.0, 0.0], [-2.0, 0.0, 1.5, 10.0]),
    "string": (pl.String, ["10", "2", "b", "a"], ["10", "2", "a", "b"]),
    "categorical": (
        pl.Categorical,
        ["d", "a", "c", "b"],
        ["a", "b", "c", "d"],
    ),
    "enum": (
        pl.Enum(["z", "y", "x", "w"]),
        ["w", "z", "x", "y"],
        ["z", "y", "x", "w"],
    ),
    "date": (
        pl.Date,
        [dt.date(2021, m, 1) for m in (3, 1, 4, 2)],
        [dt.date(2021, m, 1) for m in (1, 2, 3, 4)],
    ),
    "bool": (pl.Boolean, [True, False, True, False], [False, True]),
    "datetime": (
        pl.Datetime("ms"),
        [dt.datetime(2021, 1, 1, h) for h in (10, 2, 23, 4)],
        [dt.datetime(2021, 1, 1, h) for h in (2, 4, 10, 23)],
    ),
}


# ── 表の列・型・順序 ────────────────────────────────────────────


@pytest.mark.parametrize("case", _LEVELS)
def test_fixed_effects_table_keeps_the_dtype_and_sorts_the_levels(
    case: str,
) -> None:
    dtype, values, expected = _LEVELS[case]
    df = _frame().with_columns(id=_labelled(values, dtype))
    assert df["id"].dtype == dtype

    result = FE(df, y="y", x=["x"], effects=["id"]).fit()
    table = result.fixed_effects["id"]

    assert list(result.fixed_effects) == ["id"]
    assert table.columns == ["id", "effect"]
    assert table["id"].dtype == dtype
    assert table["effect"].dtype == pl.Float64
    assert table["id"].to_list() == expected
    # 元のデータに結合して残差が復元できる（水準と効果の対応が崩れていない）。
    joined = df.join(table, on="id", how="left", maintain_order="left")
    fitted = result.params["x"] * joined["x"] + joined["effect"]
    assert_dict_close(
        indexed(joined["y"] - fitted),
        indexed(result.residuals),
        "residuals",
        rtol=0.0,
        atol=_TOL["atol_residual"],
    )


def test_two_way_tables_follow_the_effects_order_and_the_time_order() -> None:
    months = [dt.date(2021, m, 1) for m in (5, 1, 6, 2, 4, 3)]
    df = _frame().with_columns(
        firm=_labelled(["d", "a", "c", "b"]), month=_labelled(months)
    )
    effects = (
        FE(df, y="y", x=["x"], effects=["firm", "month"]).fit().fixed_effects
    )

    assert list(effects) == ["firm", "month"]
    assert effects["month"].columns == ["month", "effect"]
    assert effects["month"]["month"].to_list() == sorted(months)
    # 基準は時間順で最初の時点。
    assert effects["month"]["effect"][0] == 0.0


def test_third_column_table_is_sorted_by_value_not_by_the_reference() -> None:
    """3列目以降の基準は文字列順で最初の水準（`"10"`が`"2"`より前）で、表は値の順。"""
    df = _frame().with_columns(
        k=(pl.col("g") + pl.col("t") * 2)
        .mod(3)
        .replace_strict([0, 1, 2], [2, 10, 33])
    )
    result = FE(df, y="y", x=["x"], effects=["g", "t", "k"]).fit()
    table = result.fixed_effects["k"]

    assert table["k"].to_list() == [2, 10, 33]
    assert table["effect"][1] == 0.0
    assert table["effect"][0] != 0.0
    joined = df
    for column, effects in result.fixed_effects.items():
        joined = joined.join(
            effects.rename({"effect": f"effect_{column}"}),
            on=column,
            how="left",
            maintain_order="left",
        )
    fitted = result.params["x"] * joined["x"] + sum(
        joined[f"effect_{column}"] for column in ("g", "t", "k")
    )
    assert_dict_close(
        indexed(joined["y"] - fitted),
        indexed(result.residuals),
        "residuals",
        rtol=0.0,
        atol=_TOL["atol_residual"],
    )


@pytest.mark.parametrize("order", [[0.0, -0.0], [-0.0, 0.0]])
def test_signed_zero_periods_keep_the_time_order(order: list[float]) -> None:
    """`-0.0`は`0.0`より前の別の時点で、行の現れ方によらず表の先頭（基準）になる。"""
    periods = [*order, 1.0, 2.0, 3.0, 4.0]
    df = _frame().with_columns(period=_labelled(periods))
    table = (
        FE(df, y="y", x=["x"], effects=["g", "period"])
        .fit()
        .fixed_effects["period"]
    )
    assert [str(v) for v in table["period"][:2]] == ["-0.0", "0.0"]
    assert table["effect"][0] == 0.0
    assert table["effect"][1] != 0.0


def test_level_column_name_is_taken_literally() -> None:
    """polarsの式では正規表現になる名前の列でも、そのまま列名として扱う。"""
    df = _frame().rename({"g": "^g$"})
    table = FE(df, y="y", x=["x"], effects=["^g$"]).fit().fixed_effects["^g$"]
    assert table.columns == ["^g$", "effect"]
    assert table["^g$"].to_list() == list(range(N_GROUPS))


def test_tables_read_the_data_kept_at_fit() -> None:
    df = _frame()
    result = FE(df, y="y", x=["x"], effects=["g"]).fit()
    df.replace_column(
        df.get_column_index("g"), pl.Series("g", [0] * df.height)
    )
    assert result.fixed_effects["g"]["g"].to_list() == list(range(N_GROUPS))


@pytest.mark.parametrize("case", ["int", "enum", "date"])
def test_theta_tables_keep_the_dtype_and_sort_the_levels(case: str) -> None:
    dtype, values, expected = _LEVELS[case]
    # 個体ごとの観測数を変えて、重みと水準の対応が分かるようにする。
    df = _frame().with_columns(id=_labelled(values, dtype))[list(range(1, 24))]
    result = RE(df, y="y", x=["x"], effects=["id"]).fit()
    table = result.theta_entity

    assert table.columns == ["id", "theta"]
    assert table["id"].dtype == dtype
    assert table["theta"].dtype == pl.Float64
    assert table["id"].to_list() == expected
    assert result.theta_time is None
    # 観測が1つ少ない個体（番号0）だけ重みが小さい。
    smallest = table.sort("theta")["id"][0]
    assert smallest == values[0]


def test_two_way_theta_tables_are_named_after_their_columns() -> None:
    df = _frame().with_columns(year=pl.col("t") + 2000)
    result = RE(df, y="y", x=["x"], effects=["g", "year"]).fit()
    assert result.theta_entity.columns == ["g", "theta"]
    assert result.theta_time is not None
    assert result.theta_time.columns == ["year", "theta"]
    assert result.theta_time["year"].to_list() == list(range(2000, 2006))


# ── 読むときのキャッシュ ────────────────────────────────────────


_CACHED_DICTS = {
    "IV.first_stage": (_iv, "first_stage"),
    "FE.fixed_effects": (_fe, "fixed_effects"),
    "FEIV.first_stage": (_feiv, "first_stage"),
    "FEIV.fixed_effects": (_feiv, "fixed_effects"),
    "FEIV_gmm.fixed_effects": (lambda: _feiv("gmm"), "fixed_effects"),
}


@pytest.mark.parametrize("case", _CACHED_DICTS)
def test_reading_again_returns_the_same_values_in_a_new_dict(
    case: str,
) -> None:
    fit, name = _CACHED_DICTS[case]
    result = fit()
    first = getattr(result, name)
    keys = list(first)
    first.clear()
    second = getattr(result, name)
    third = getattr(result, name)

    assert list(second) == keys
    assert second is not third
    assert all(second[key] is third[key] for key in keys)


def test_reading_theta_again_returns_the_same_table() -> None:
    result = RE(_frame(), y="y", x=["x"], effects=["g", "t"]).fit()
    assert result.theta_entity is result.theta_entity
    assert result.theta_time is result.theta_time


_CACHING_RESULTS = {
    "IV": (_iv, ["first_stage"]),
    "FE": (_fe, ["fixed_effects"]),
    # 整数でない水準の型も、往復した結果で保たれる。
    "FE_enum_date": (_fe_enum_date, ["fixed_effects"]),
    "FEIV": (_feiv, ["first_stage", "fixed_effects"]),
    "RE": (
        lambda: RE(_frame(), y="y", x=["x"], effects=["g", "t"]).fit(),
        ["theta_entity", "theta_time"],
    ),
}


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy, pickle.dumps])
@pytest.mark.parametrize("case", _CACHING_RESULTS)
def test_the_cache_is_not_copied_or_pickled(case: str, copier) -> None:
    fit, names = _CACHING_RESULTS[case]
    result = fit()
    before = copier(result)
    for name in names:
        getattr(result, name)
    after = copier(result)

    if copier is pickle.dumps:
        assert len(after) == len(before)
        after = pickle.loads(after)
    assert set(vars(after)) == {"_raw"}
    # 利用者が足した属性は残る。
    result.label = "kept"
    assert vars(copy.copy(result))["label"] == "kept"
    assert vars(pickle.loads(pickle.dumps(result)))["label"] == "kept"
    # 読み直しても同じ内容になる。
    for name in names:
        original, restored = getattr(result, name), getattr(after, name)
        if isinstance(original, pl.DataFrame):
            assert_frame_equal(restored, original)
            continue
        assert list(restored) == list(original)
        for key, value in original.items():
            if isinstance(value, pl.DataFrame):
                assert_frame_equal(restored[key], value)
            else:
                assert restored[key].params == value.params


def test_a_pickle_that_stored_the_cache_is_read_without_it() -> None:
    """`theta_*`の`dict`のキャッシュを状態に含むpickleは、キャッシュを捨てて表を作り直す。"""
    result = RE(_frame(), y="y", x=["x"], effects=["g"]).fit()
    state = {"_raw": result._raw, "_theta_entity": {"0": 1.0}}
    restored = type(result).__new__(type(result))
    restored.__setstate__(state)
    assert_frame_equal(restored.theta_entity, result.theta_entity)
