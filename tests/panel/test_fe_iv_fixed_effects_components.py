"""FE-2SLS（`FEIV`）の`fixed_effects`の独立な照合: 連結成分が複数のパネルを含む2-way・1-way。

`fixed_effects`は`α_i = ȳ_i − x̄_i'β̂`の形で復元し（`β̂`は構造の係数、`X`は実際の内生変数）、2つ目以降の
次元は連結成分ごとに最小の水準を0にして基準化する。連結成分が複数あると、ダミー変数の和は成分ごとに1つ
識別されないので、次のように比べる。

- 行ごとの効果の和（個体の効果 + 時点の効果）は基準化に依らず識別される。構造残差`y − Xβ̂`をダミー変数
  （全水準。最小ノルムの最小二乗）へ射影した値と一致する。
- 基準化: 2つ目以降の次元の、連結成分ごとの最小の水準（ラベル順）の効果が0。
- 1-way: 個体の効果は、個体ごとの`y − Xβ̂`の平均。

係数`β̂`は`FEIVResults.params`（`fixest`・ダミー変数2SLSとの一致は別のテストが確かめる）。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close
from _constants import BENCHMARKS_DIR
from _fe_iv_helpers import connected_components
from _helpers import effects_by_label
from _tolerances import TOLERANCES
from econometricsmodels import FEIV

_TOL = TOLERANCES["fe_iv_fixed_effects"]
RTOL, ATOL = _TOL["rtol"], _TOL["atol"]

DATA_DIR = BENCHMARKS_DIR / "data"
# 連結成分が複数のパネルと、対比の連結したパネル（不均衡・均衡・自由度の境界）。
_SCENARIOS = [
    "unbalanced_disconnected",
    "unbalanced",
    "baseline",
    "df1_boundary_two_way",
]
_X_EXOG, _X_ENDOG, _INSTRUMENTS = ["x1"], ["endog1"], ["z1", "z2"]


def _fit(df: pl.DataFrame, effects: list[str]):
    return FEIV(
        df,
        y="y",
        x_exog=_X_EXOG,
        x_endog=_X_ENDOG,
        instruments=_INSTRUMENTS,
        effects=effects,
    ).fit()


def _structural_residual(
    df: pl.DataFrame, params: dict[str, float]
) -> np.ndarray:
    """`y − Xβ̂`（`X`は実際の外生変数・内生変数）。"""
    fitted = sum(params[name] * df[name].to_numpy() for name in params)
    return df["y"].to_numpy() - fitted


def _dummies(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return np.column_stack(
        [
            (df[column].to_numpy() == level).astype(float)
            for column in columns
            for level in sorted(df[column].unique())
        ]
    )


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_two_way_effects_add_up_to_the_projection_on_the_dummies(
    scenario: str,
) -> None:
    df = pl.read_csv(DATA_DIR / f"fe_iv_{scenario}.csv")
    res = _fit(df, ["entity", "time"])
    effects = effects_by_label(res)
    resid = _structural_residual(df, res.params)
    dummies = _dummies(df, ["entity", "time"])
    projected = dummies @ np.linalg.lstsq(dummies, resid, rcond=None)[0]
    row_sum = np.array(
        [
            effects["entity"][e] + effects["time"][t]
            for e, t in zip(df["entity"], df["time"], strict=True)
        ]
    )
    for row in range(df.height):
        assert_close(
            row_sum[row],
            projected[row],
            f"{scenario}/row{row}",
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_two_way_time_effects_are_zero_at_the_first_level_of_each_component(
    scenario: str,
) -> None:
    df = pl.read_csv(DATA_DIR / f"fe_iv_{scenario}.csv")
    effects = effects_by_label(_fit(df, ["entity", "time"]))["time"]
    components = connected_components(df)
    for rows in components:
        levels = sorted(df["time"][rows].unique())
        assert_close(
            effects[levels[0]],
            0.0,
            f"{scenario}/{levels[0]}",
            rtol=0.0,
            atol=ATOL,
        )
    # 基準化されるのは成分ごとに1水準だけ（他の水準は0に固定されない）。
    zeros = [t for t, value in effects.items() if abs(value) <= ATOL]
    assert len(zeros) == len(components)


def test_the_disconnected_panel_has_a_baseline_in_each_component() -> None:
    df = pl.read_csv(DATA_DIR / "fe_iv_unbalanced_disconnected.csv")
    assert len(connected_components(df)) == 2


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_one_way_effects_are_the_entity_means_of_the_structural_residual(
    scenario: str,
) -> None:
    df = pl.read_csv(DATA_DIR / f"fe_iv_{scenario}.csv")
    res = _fit(df, ["entity"])
    resid = _structural_residual(df, res.params)
    expected = (
        df.with_columns(pl.Series("resid", resid))
        .group_by("entity")
        .agg(pl.col("resid").mean())
    )
    assert_dict_close(
        effects_by_label(res)["entity"],
        dict(zip(expected["entity"], expected["resid"], strict=True)),
        f"{scenario}/entity",
        rtol=RTOL,
        atol=ATOL,
    )
