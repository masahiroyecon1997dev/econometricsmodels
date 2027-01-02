"""緩い`tol`で最尤解から遠い点に止まった推定は、収束にしない（MLEの全手法）。

ソルバーの停止基準（勾配の閾値`tol`）を満たしても、停止点の最尤解までの推定距離が標準誤差の
0.01倍を超えれば`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`にする。距離の計算と閾値は全手法で共有し、
engineの`nonlinear/common/optimizer/solver.rs`のテストが境界を確かめる。ここでは各手法が判定を
呼んでいること、距離の値、`raise_on_non_convergence=False`の挙動、分離と特異行列のエラーが
先に出ることを確かめる。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _errors import ErrorCode, raises_error
from _tolerances import TOLERANCES
from econometricsmodels import (
    Heckman,
    HeckmanOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    Tobit,
    TobitOptions,
)

from benchmark.nonlinear.constants import MLE_SOLVERS

N_OBS = 300
# 初期値のままで停止基準を満たす`tol`（`newton`は総和、`bfgs`/`lbfgs`は観測あたりの勾配）。
LOOSE_TOL = 1e6

CLASSES = {
    "Logit": (Logit, LogitOptions),
    "Probit": (Probit, ProbitOptions),
    "Tobit": (Tobit, TobitOptions),
    "OrderedLogit": (OrderedLogit, OrderedLogitOptions),
    "OrderedProbit": (OrderedProbit, OrderedProbitOptions),
    "MultinomialLogit": (MultinomialLogit, MultinomialLogitOptions),
}
NAMES = (*CLASSES, "Heckman")
# 分離を最適化の後で調べる手法（Tobit・Heckmanは前に調べる）。
SEPARATION_AFTER_SOLVER = (
    "Logit",
    "Probit",
    "OrderedLogit",
    "OrderedProbit",
    "MultinomialLogit",
)


def _data(name: str) -> pl.DataFrame:
    rng = np.random.default_rng(863)
    x1, x2, z1, u, e = rng.normal(size=(5, N_OBS))
    latent = 0.8 * x1 - 0.5 * x2 + e
    columns: dict[str, Any] = {"x1": x1, "x2": x2, "z1": z1}
    if name in ("Logit", "Probit"):
        columns["y"] = (latent > 0).astype(int)
    elif name == "Tobit":
        columns["y"] = np.maximum(0.0, 0.5 + latent)
    elif name == "Heckman":
        selected = 0.3 + 0.5 * x1 + 0.8 * z1 + u > 0
        outcome = 1.0 + latent + 0.5 * u
        columns["s"] = selected.astype(int)
        columns["y"] = [
            float(v) if keep else None for v, keep in zip(outcome, selected)
        ]
    else:
        columns["y"] = np.digitize(latent, [-0.6, 0.6])
    return pl.DataFrame(columns)


def _fit(name: str, data: pl.DataFrame, **options: Any):
    if name == "Heckman":
        options.setdefault("estimator", "mle")
        return Heckman(
            data,
            "y",
            ["x1", "x2"],
            "s",
            ["x1", "z1"],
            options=HeckmanOptions(**options),
        ).fit()
    estimator, options_class = CLASSES[name]
    return estimator(
        data, "y", ["x1", "x2"], options=options_class(**options)
    ).fit()


# ── 最尤解から遠い停止点 ──


@pytest.mark.parametrize("solver", MLE_SOLVERS)
@pytest.mark.parametrize("name", NAMES)
def test_a_stop_far_from_the_maximum_is_not_converged(
    name: str, solver: str
) -> None:
    data = _data(name)
    with raises_error(
        ErrorCode.OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM, n_iter=0, limit=0.01
    ) as info:
        _fit(name, data, solver=solver, tol=LOOSE_TOL)
    # 一致の比較ではなく、報告する距離が上限を超えていることの確認。
    assert info.value.params["distance"] > 0.01

    result = _fit(
        name,
        data,
        solver=solver,
        tol=LOOSE_TOL,
        raise_on_non_convergence=False,
    )
    assert result.converged is False
    assert result.n_iter == 0
    assert _fit(name, data, solver=solver).converged is True


def test_heckman_two_step_reports_the_selection_probit() -> None:
    """two-stepの`tol`は選択式のProbitに効く。"""
    data = _data("Heckman")
    with raises_error(
        ErrorCode.OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM,
        stage="SELECTION_EQUATION",
    ):
        _fit("Heckman", data, estimator="two_step", tol=LOOSE_TOL)
    result = _fit(
        "Heckman",
        data,
        estimator="two_step",
        tol=LOOSE_TOL,
        raise_on_non_convergence=False,
    )
    assert result.converged is False


# ── 反復した後の停止点 ──


def test_the_distance_is_the_newton_decrement_at_the_stopping_point() -> None:
    """反復してから遠くで止まった点の`distance`を、返る係数から独立に計算して照合する。"""
    data = _data("Logit")
    result = _fit("Logit", data, tol=1.0, raise_on_non_convergence=False)
    assert result.converged is False
    assert result.n_iter == 2

    x = np.column_stack(
        [np.ones(N_OBS), data["x1"].to_numpy(), data["x2"].to_numpy()]
    )
    beta = np.array([result.params[name] for name in result.param_names])
    prob = 1.0 / (1.0 + np.exp(-x @ beta))
    score = x.T @ (data["y"].to_numpy() - prob)
    information = (x * (prob * (1.0 - prob))[:, None]).T @ x
    expected = float(np.sqrt(score @ np.linalg.solve(information, score)))

    with raises_error(
        ErrorCode.OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM, n_iter=2
    ) as info:
        _fit("Logit", data, tol=1.0)
    assert_close(
        info.value.params["distance"],
        expected,
        "distance",
        **TOLERANCES["mle_loose_tol"],
    )


def test_a_loose_stop_close_to_the_maximum_is_converged() -> None:
    """`tol`が緩くても、停止点が最尤解に近ければ収束とする（判定は`tol`ではなく距離による）。"""
    data = _data("Logit")
    loose = _fit("Logit", data, tol=0.1)
    assert loose.converged is True
    assert loose.n_iter < _fit("Logit", data).n_iter


# ── 特異なHessianとの区別 ──


@pytest.mark.parametrize("solver", ["bfgs", "lbfgs"])
def test_a_singular_hessian_is_not_reported_as_a_distance(solver: str) -> None:
    """尤度が閾値の方向にほぼ平らな点は、距離ではなく特異行列のエラーにする（`tol`を締めても
    直らないため）。"""
    x = np.r_[
        np.linspace(-1.0, -0.1, 5),
        np.linspace(0.1, 1.0, 5),
        [-0.001, 0.001],
        np.linspace(8.0, 9.0, 5),
    ]
    y = np.r_[np.zeros(5), np.ones(5), [1, 0], np.full(5, 2)].astype(int)
    data = pl.DataFrame({"x": x, "y": y})
    options = OrderedProbitOptions(solver=solver)
    with raises_error(ErrorCode.MATRIX_NEAR_SINGULAR, matrix="HESSIAN"):
        OrderedProbit(data, "y", ["x"], options=options).fit()


# ── 分離との順序 ──


@pytest.mark.parametrize("name", SEPARATION_AFTER_SOLVER)
def test_separation_is_reported_before_the_distance(name: str) -> None:
    """分離データは距離が上限を超えても、分離のエラーにする。"""
    data = _data(name)
    cuts = [0.0] if name in ("Logit", "Probit") else [-0.6, 0.6]
    data = data.with_columns(y=pl.Series(np.digitize(data["x1"], cuts)))
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        _fit(name, data, tol=LOOSE_TOL)
