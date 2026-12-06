"""REの`residuals`（準偏差変換後の回帰の残差）の照合。

`residuals`は`y* - X*b = σ_ε·Ω^(-1/2)(y - Xb)`（`Ω`は`σ_ε²`を含む誤差の共分散行列）で、推定した変量効果を除いた値であり、
`y - Xb`ではない（`docs/methods/re.md`「Residuals」）。

- plm（1-wayのバランス・不均衡、バランスな2-way）とlinearmodels（1-wayのバランス・不均衡）の
  `residuals`・`resids`と、行ごとに比べる（`re_residuals.json`）。
- 不均衡な2-wayは`plm`が変換前の`y - Xb`を返すため参照にならない。密な
  `Ω = I + (σ_u²/σ_ε²) D_u D_u' + (σ_λ²/σ_ε²) D_λ D_λ'`から`Ω^(-1/2)(y - Xb)`を作って比べる。
- どの場合も`residuals`は`y - Xb`と異なる（変量効果を除くため）。

フィクスチャ: `tests/fixtures/benchmarks/re_residuals.json`
（`benchmark/panel/fixtures/generate_re_residuals_fixtures.py`で生成）。
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _tolerances import TOLERANCES
from econometricsmodels import RE, REOptions

from benchmark.panel.re_residuals_cases import (
    LINEARMODELS_SCENARIOS,
    SCENARIOS,
    X_COLS,
)

_TOL = TOLERANCES["re_residuals"]
RTOL = _TOL["rtol"]
ATOL = _TOL["atol"]


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads((BENCHMARKS_DIR / "re_residuals.json").read_text())


def _fit(csv_name: str, effects: list[str]):
    df = pl.read_csv(DATA_DIR / f"{csv_name}.csv")
    # plm側のフィクスチャは`random.method = "swar"`なので、既定に頼らず明示する。
    options = REOptions(variance_method="swamy_arora")
    return df, RE(df, y="y", x=X_COLS, effects=effects, options=options).fit()


def _original_residuals(df: pl.DataFrame, res) -> np.ndarray:
    """`y - Xb`（切片`const`を含む）。"""
    beta = np.array([res.params["const"], *(res.params[c] for c in X_COLS)])
    x = np.column_stack([np.ones(df.height), df.select(X_COLS).to_numpy()])
    return df["y"].to_numpy() - x @ beta


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_residuals_match_plm(reference, scenario):
    csv_name, effects = SCENARIOS[scenario]
    _, res = _fit(csv_name, effects)
    ref = reference["synthetic"][scenario]["plm"]
    assert len(res.residuals.to_list()) == len(ref)
    for row, (ours, theirs) in enumerate(
        zip(res.residuals.to_list(), ref, strict=True)
    ):
        assert_close(
            ours, theirs, f"{scenario}/plm/{row}", rtol=RTOL, atol=ATOL
        )


@pytest.mark.parametrize("scenario", LINEARMODELS_SCENARIOS)
def test_residuals_match_linearmodels(reference, scenario):
    csv_name, effects = SCENARIOS[scenario]
    _, res = _fit(csv_name, effects)
    ref = reference["synthetic"][scenario]["linearmodels"]
    assert len(res.residuals.to_list()) == len(ref)
    for row, (ours, theirs) in enumerate(
        zip(res.residuals.to_list(), ref, strict=True)
    ):
        assert_close(
            ours,
            theirs,
            f"{scenario}/linearmodels/{row}",
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_residuals_differ_from_original_scale_residuals(scenario):
    """変量効果を除くので、`residuals`は`y - Xb`と一致しない。"""
    csv_name, effects = SCENARIOS[scenario]
    df, res = _fit(csv_name, effects)
    original = _original_residuals(df, res)
    assert np.max(np.abs(np.array(res.residuals.to_list()) - original)) > 1e-3


@pytest.mark.parametrize("csv_name", ["fe_unbalanced_two_way", "fe_baseline"])
def test_two_way_residuals_equal_gls_transform_of_original_residuals(csv_name):
    """2-wayの`residuals`は、バランス・不均衡とも`Ω^(-1/2)(y - Xb)`
    （`Ω`は誤差の共分散を`σ_ε²`で割ったもの）。不均衡では`plm`が参照にならないので、
    密な行列で独立に作る。"""
    df, res = _fit(csv_name, ["entity", "time"])
    n = df.height
    entity = df["entity"].to_numpy()
    time = df["time"].to_numpy()

    def dummies(codes):
        return (codes[:, None] == np.unique(codes)[None, :]).astype(float)

    d_u, d_l = dummies(entity), dummies(time)
    omega = (
        np.eye(n)
        + res.sigma2_u / res.sigma2_eps * d_u @ d_u.T
        + res.sigma2_lambda / res.sigma2_eps * d_l @ d_l.T
    )
    values, vectors = np.linalg.eigh(omega)
    root_inverse = vectors @ np.diag(values**-0.5) @ vectors.T
    expected = root_inverse @ _original_residuals(df, res)
    for row, (ours, theirs) in enumerate(
        zip(res.residuals.to_list(), expected, strict=True)
    ):
        assert_close(
            ours, theirs, f"{csv_name}/dense/{row}", rtol=RTOL, atol=ATOL
        )
