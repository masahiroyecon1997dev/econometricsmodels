"""DIDのテストが共有するヘルパー。

- `fit_panel`・`staggered_panel`・`noisy_panel`: 手で作る小さなパネルと、その推定
  （`_api.py`・`_validation.py`）。
- `fit_case`: 参照値のケース（`benchmark/causal/did_cases.py`）の推定
  （`_reference.py`・`_crosscheck.py`）。
- `assert_rows_close`・`assert_event_study_cov_close`・`check_pre_trend_test`: 参照値の表・
  共分散・事前トレンド検定との比較。
"""

from __future__ import annotations

import numpy as np
import polars as pl
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_p_value_close,
)
from _errors import raises_error
from econometricsmodels import DID, DIDOptions, DIDResults, ErrorCode

from benchmark.causal.datasets import load_dataset
from benchmark.causal.did_cases import data_type

# ── 手で作るパネル ────────────────────────────────────────────────

# `staggered_panel`の個体の処置時点。個体0-7は処置されず、8-13は時点3、14-17は時点4、
# 18-26は時点5から処置。
TREATMENT = [None] * 8 + [3] * 6 + [4] * 4 + [5] * 9
TIMES = range(1, 7)


def staggered_panel() -> pl.DataFrame:
    """27個体×6期の、処置時点がそろわないパネル。`cl`は個体の番号を7で割った余り。"""
    rows = []
    for unit, g in enumerate(TREATMENT):
        for t in TIMES:
            effect = 2.0 if g is not None and t >= g else 0.0
            y = (unit * 7 + t * 13 + unit * t * 3) % 17 + effect
            rows.append((unit, t, y, int(g is not None), g, unit % 7))
    return pl.DataFrame(
        rows,
        schema=["id", "year", "y", "d", "adopt", "cl"],
        orient="row",
    )


def noisy_panel(
    noise: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6}),
    n_units: int = 12,
) -> pl.DataFrame:
    """処置時点が1つのパネル。前半の個体は処置されず、後半は時点4から処置。

    `noise`の時点だけに個体ごとの揺らぎがある。揺らぎの無い2時点の差は群内で一定になるので、
    その比較の標準誤差は0になる。
    """
    rng = np.random.default_rng(3)
    rows = []
    for unit in range(n_units):
        treated = unit >= n_units // 2
        for t in TIMES:
            y = 10.0 * unit + t + (2.0 if treated and t >= 4 else 0.0)
            if t in noise:
                y += rng.normal()
            rows.append((unit, t, y, int(treated), 4 if treated else None))
    return pl.DataFrame(
        rows, schema=["id", "year", "y", "d", "adopt"], orient="row"
    )


def fit_panel(
    data: pl.DataFrame, entity: str | None = "id", **options: object
) -> DIDResults:
    """`staggered_panel`・`noisy_panel`の列名で推定する。"""
    return DID(
        data,
        y="y",
        treated="d",
        treatment_time="adopt",
        entity=entity,
        time="year",
        options=DIDOptions(**options),
    ).fit()


# ── 参照値のケース ────────────────────────────────────────────────


def fit_case(name: str, case: dict) -> DIDResults:
    """参照値のケース`case`を、データ`name`で推定する。"""
    rcs = data_type(name) == "rcs"
    options: dict[str, object] = {
        key: case[key]
        for key in (
            "control_group",
            "anticipation",
            "relative_time",
            "cov_type",
            "confidence_level",
            "covariates",
        )
    }
    if case["cov_type"] == "cluster":
        options["cluster"] = "cl"
    if rcs:
        options["repeated_cross_section"] = True
    return DID(
        load_dataset(name),
        y="y",
        treated="d",
        treatment_time="start",
        entity=None if rcs else "id",
        time="t",
        options=DIDOptions(**options),
    ).fit()


def assert_p_values_close(
    ours: dict[str, float],
    ref: dict[str, float],
    label: str,
    *,
    rtol: float,
) -> None:
    """全体ATTのp値を相対誤差だけで比べる。"""
    assert list(ours) == list(ref), label
    for name, value in ref.items():
        assert_p_value_close(ours[name], value, f"{label}/{name}", rtol=rtol)


def assert_rows_close(
    ours: list[dict],
    ref: list[dict],
    label: str,
    *,
    rtol: float,
    atol: float,
    p_value_rtol: float | None = None,
) -> None:
    """推定結果の表を、参照値の表と行の順に比べる。

    参照値にある列を比べる。浮動小数の列は許容誤差で、件数・時点等と`None`は一致で比べる。
    p値は相対誤差だけで比べる（`p_value_rtol`を省略すると`rtol`）。
    """
    assert len(ours) == len(ref), f"{label}: {len(ours)} rows, ref {len(ref)}"
    for i, (row, expected) in enumerate(zip(ours, ref, strict=True)):
        for key, value in expected.items():
            where = f"{label}[{i}]/{key}"
            if value is None or row[key] is None:
                assert row[key] is None and value is None, (
                    f"{where}: ours={row[key]!r}, ref={value!r}"
                )
            elif key == "p_value" and value == 0.0:
                # z値が大きくp値がアンダーフローする行（相対誤差が定義できない）。
                # 大きさは同じ行の`test_stat`の比較が確かめる。
                assert row[key] == 0.0, f"{where}: ours={row[key]!r}, ref=0"
            elif key == "p_value":
                assert_p_value_close(
                    row[key], value, where, rtol=p_value_rtol or rtol
                )
            # R側の丸い値はJSONの整数になるので、型は本実装の値で判定する。
            elif isinstance(row[key], float):
                assert_close(row[key], value, where, rtol=rtol, atol=atol)
            else:
                assert row[key] == value, (
                    f"{where}: ours={row[key]!r}, ref={value!r}"
                )


def assert_event_study_cov_close(
    res: DIDResults, ref: dict, label: str, *, rtol: float
) -> None:
    """`event_study_cov`を、行・列の相対時点の並びと値で比べる。"""
    assert_cov_params_close(
        res.event_study_cov,
        ref["event_study_cov"],
        f"{label}/event_study_cov",
        rtol=rtol,
    )


def check_pre_trend_test(
    res: DIDResults,
    ref: dict | None,
    label: str,
    *,
    rtol: float,
    p_value_rtol: float | None = None,
) -> None:
    """事前トレンド検定を参照値と比べる。

    参照値が`None`なら検定する係数が無く、`singular`を持つなら共分散が特異で、どちらも
    本実装はエラーにする。
    """
    if ref is None:
        with raises_error(ErrorCode.PRE_TREND_PERIODS_EMPTY):
            res.pre_trend_test()
        return
    if ref.get("singular"):
        with raises_error(
            ErrorCode.PRE_TREND_COVARIANCE_SINGULAR,
            n_coefficients=ref["df"],
        ):
            res.pre_trend_test()
        return
    test = res.pre_trend_test()
    where = f"{label}/pre_trend_test"
    assert_close(
        test.statistic,
        ref["statistic"],
        f"{where}/statistic",
        rtol=rtol,
        atol=0.0,
    )
    assert_p_value_close(
        test.p_value,
        ref["p_value"],
        f"{where}/p_value",
        rtol=p_value_rtol or rtol,
    )
    assert (test.df, test.df_denom, test.distribution) == (
        ref["df"],
        None,
        "chi2",
    ), where
    assert test.relative_times == ref["relative_times"], where
    # `fixest`の参照値は`excluded`を持たない（除く係数が無い）。
    assert test.excluded == ref.get("excluded", []), where
