"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の成功パス・オプションの検証・事後診断。

数値の照合は`test_fe_iv_gmm_cue_reference.py`（linearmodels `IVGMMCUE`）と
`test_fe_iv_gmm_cue_crosscheck.py`（R `momentfit`）。ここは構造・配線・エラーを確かめる。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close
from _errors import approx_param, raises_error
from _tolerances import TOLERANCES
from econometricsmodels import (
    FEIV,
    ErrorCode,
    FEIVOptions,
)

N_ENTITIES = 20
N_PERIODS = 6
N = N_ENTITIES * N_PERIODS

_TOL = TOLERANCES["fe_iv_gmm_cue_reference"]

WEIGHTS = ["classical", "robust", "cluster"]


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    """20個体×6時点の均衡パネル（内生変数`a`、操作変数`z1`〜`z3`、外生変数`x1`）。
    粗いクラスター列`half`（2群）を持つ。"""
    rng = np.random.default_rng(11)
    entity = np.repeat(np.arange(N_ENTITIES), N_PERIODS)
    time = np.tile(np.arange(N_PERIODS), N_ENTITIES)
    alpha = rng.normal(size=N_ENTITIES)[entity]
    z1, z2, z3, x1, u = (rng.normal(size=N) for _ in range(5))
    a = 0.8 * z1 + 0.4 * z2 + 0.3 * z3 + 0.5 * u + alpha + rng.normal(size=N)
    y = a + x1 + u + alpha
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "a": a,
            "z1": z1,
            "z2": z2,
            "z3": z3,
            "entity": entity,
            "time": time,
            "half": entity % 2,
            "third": entity % 3,
        }
    )


def _fit(
    data: pl.DataFrame,
    *,
    instruments: list[str] | None = None,
    raise_on_non_convergence: bool | None = None,
    **options: object,
):
    return FEIV(
        data,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1", "z2"] if instruments is None else instruments,
        effects=["entity"],
        options=FEIVOptions(
            estimator="gmm",
            gmm_type="cue",
            cluster="entity"
            if options.get("gmm_weight_type") == "cluster"
            else None,
            raise_on_non_convergence=raise_on_non_convergence,
            **options,
        ),
    ).fit()


# ── 成功パス・結果型 ──


@pytest.mark.parametrize("weight", WEIGHTS)
def test_cue_converges_and_echoes_the_options(df, weight) -> None:
    res = _fit(df, gmm_weight_type=weight)
    assert res.gmm_type == "cue"
    assert res.gmm_weight_type == weight
    assert res.converged
    assert res.n_iter >= 1
    assert res.overid_statistic is not None
    assert res.overid_df == 1


def test_cue_is_case_insensitive(df) -> None:
    upper = _fit(df, gmm_weight_type="robust")
    options = FEIVOptions(
        estimator="gmm", gmm_type="CUE", gmm_weight_type="Robust"
    )
    res = FEIV(
        df,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1", "z2"],
        effects=["entity"],
        options=options,
    ).fit()
    assert res.gmm_type == "cue"
    assert_dict_close(
        res.params, upper.params, "params", rtol=1e-12, atol=1e-12
    )


def test_cue_equals_2sls_when_just_identified(df) -> None:
    """丁度識別は最適化せず2SLSの解を返す（`n_iter == 2`、収束、Hansen Jなし）。"""
    cue = _fit(df, instruments=["z1"], gmm_weight_type="robust")
    two_sls = FEIV(
        df,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1"],
        effects=["entity"],
    ).fit()
    assert_dict_close(
        cue.params, two_sls.params, "params", rtol=1e-9, atol=1e-12
    )
    assert (cue.n_iter, cue.converged) == (2, True)
    assert cue.overid_statistic is None


def test_cue_uses_effective_defaults(df) -> None:
    """`gmm_max_iter`・`gmm_tol`が`None`でも実効既定値（100・1e-6）で収束する。"""
    res = _fit(df, gmm_weight_type="robust")
    assert res.converged
    assert res.n_iter <= 100


# ── 事後診断: c_stat() ──


@pytest.mark.parametrize("weight", WEIGHTS)
def test_cue_c_stat_is_non_negative_and_ties_to_the_fit(df, weight) -> None:
    """除外操作変数だけを検定するとき、`J_e`は`fit()`のHansen Jと同じ最小値。"""
    res = _fit(df, instruments=["z1", "z2", "z3"], gmm_weight_type=weight)
    c = res.c_stat(instruments=["z3"])
    assert c.statistic >= 0.0
    assert c.df == 1
    assert_close(
        c.j_with_tested,
        res.overid_statistic,
        f"{weight}/j_with_tested",
        rtol=_TOL["rtol"],
        atol=_TOL["atol"],
    )


# ── ValidationError（オプション） ──


@pytest.mark.parametrize("gmm_max_iter", [0, 2, 10_001])
def test_cue_gmm_max_iter_is_validated(df, gmm_max_iter) -> None:
    with raises_error(
        ErrorCode.GMM_MAX_ITER_OUT_OF_RANGE,
        value=gmm_max_iter,
        min=3,
        max=10_000,
    ):
        _fit(df, gmm_weight_type="robust", gmm_max_iter=gmm_max_iter)


@pytest.mark.parametrize("gmm_tol", [0.0, -1.0, float("nan"), float("inf")])
def test_cue_gmm_tol_is_validated(df, gmm_tol) -> None:
    with raises_error(
        ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
        option="gmm_tol",
        value=approx_param(gmm_tol),
    ):
        _fit(df, gmm_weight_type="robust", gmm_tol=gmm_tol)


@pytest.mark.parametrize("gmm_type", ["iterated", "cue"])
def test_iterated_and_cue_need_more_clusters_than_instruments(
    df, gmm_type
) -> None:
    """過剰識別（`l = 1 + 2 = 3`）でも、クラスター数が`l`より多くなければならない。

    `third`（3群）は`two_step`なら受理されるが、反復・CUEは`J = G`が係数に依らない。
    """
    options = FEIVOptions(
        estimator="gmm",
        gmm_type=gmm_type,
        gmm_weight_type="cluster",
        cluster="third",
    )
    with raises_error(
        ErrorCode.GMM_WEIGHT_CLUSTER_COUNT_TOO_SMALL,
        n_clusters=3,
        n_instruments=3,
        min_clusters=4,
    ):
        FEIV(
            df,
            y="y",
            x_exog=["x1"],
            x_endog=["a"],
            instruments=["z1", "z2"],
            effects=["entity"],
            options=options,
        ).fit()


# ── ComputationError ──


def test_cue_non_convergence_raises_or_is_returned(df) -> None:
    """収束しないときは既定で`ComputationError`、`raise_on_non_convergence=False`なら`converged=False`。"""
    tight = {"gmm_weight_type": "robust", "gmm_max_iter": 3, "gmm_tol": 1e-300}
    with raises_error(
        ErrorCode.NOT_CONVERGED,
        n_iter=tight["gmm_max_iter"],
        iter_option="gmm_max_iter",
    ):
        _fit(df, **tight)
    res = _fit(df, raise_on_non_convergence=False, **tight)
    assert not res.converged
    assert res.n_iter <= 3


def test_cue_cluster_weight_with_enough_clusters_is_accepted(df) -> None:
    """丁度識別（`l = 1 + 1 = 2`）は、クラスター数が`l`より多い（3）と受け付ける（境界の成功側）。"""
    options = FEIVOptions(
        estimator="gmm",
        gmm_type="cue",
        gmm_weight_type="cluster",
        cluster="third",
    )
    res = FEIV(
        df,
        y="y",
        x_exog=["x1"],
        x_endog=["a"],
        instruments=["z1"],
        effects=["entity"],
        options=options,
    ).fit()
    assert (res.n_iter, res.converged) == (2, True)
    assert res.n_clusters == 3


# ── cov_type="dk"との組み合わせ ──


def test_cue_with_driscoll_kraay_standard_errors(df) -> None:
    """`dk`は重みと独立なので、CUEの点推定と組み合わせられる（`dk_time`は必須）。"""
    res = _fit(df, gmm_weight_type="robust", cov_type="dk", dk_time="time")
    assert res.converged
    assert res.cov_type == "dk"
    with raises_error(ErrorCode.DK_TIME_REQUIRED):
        _fit(df, gmm_weight_type="robust", cov_type="dk")
