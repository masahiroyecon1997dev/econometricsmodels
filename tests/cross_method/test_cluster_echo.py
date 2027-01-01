"""クラスターの実使用値（`n_clusters`・`cluster_used`）が、クラスターを使う全手法の結果に出ること。

`cov_type="cluster"`のときだけ値を持ち（IV・FEIVのGMMは`gmm_weight_type="cluster"`でも）、
`n_clusters`は`cluster`列のユニーク数、`cluster_used`は指定した列名。自由度が`G-1`の手法では
`stat_df == n_clusters - 1`。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl
import pytest
from _dtype_helpers import make_frame
from econometricsmodels import (
    DID,
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    DIDOptions,
    FEIVOptions,
    FEOptions,
    IVOptions,
    OLSOptions,
    REOptions,
    WLSOptions,
)

# `make_frame`の`entity`は10グループ、`t`は6時点、`cluster`は10グループ（`t`・`cluster`は
# 1グループが複数の個体にまたがる）。
CLUSTER_COLUMNS = {"entity": 10, "t": 6, "cluster": 10}


def _ols(df: pl.DataFrame, **options: Any) -> Any:
    return OLS(df, "y", ["x1"], options=OLSOptions(**options)).fit()


def _wls(df: pl.DataFrame, **options: Any) -> Any:
    return WLS(df, "y", ["x1"], "w", options=WLSOptions(**options)).fit()


def _iv(df: pl.DataFrame, **options: Any) -> Any:
    return IV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z", "z2"],
        options=IVOptions(**options),
    ).fit()


def _fe(df: pl.DataFrame, **options: Any) -> Any:
    return FE(
        df, "y", ["x1"], effects=["entity"], options=FEOptions(**options)
    ).fit()


def _re(df: pl.DataFrame, **options: Any) -> Any:
    return RE(
        df, "y", ["x1"], effects=["entity"], options=REOptions(**options)
    ).fit()


def _fe_iv(df: pl.DataFrame, **options: Any) -> Any:
    return FEIV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z", "z2"],
        effects=["entity"],
        options=FEIVOptions(**options),
    ).fit()


FITS: dict[str, Callable[..., Any]] = {
    "ols": _ols,
    "wls": _wls,
    "iv": _iv,
    "fe": _fe,
    "re": _re,
    "fe_iv": _fe_iv,
}


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return make_frame()


# ── cov_type="cluster" ────────────────────────────────────────────


@pytest.mark.parametrize("column", sorted(CLUSTER_COLUMNS))
@pytest.mark.parametrize("name", FITS)
def test_cluster_cov_type_reports_the_count_and_the_column(
    frame: pl.DataFrame, name: str, column: str
) -> None:
    res = FITS[name](frame, cov_type="cluster", cluster=column)
    assert res.n_clusters == CLUSTER_COLUMNS[column]
    assert res.cluster_used == column
    # 係数のp値・信頼区間は自由度`G-1`のt分布（IV・FEIVの既定は2SLS）。
    assert res.stat_df == res.n_clusters - 1


@pytest.mark.parametrize("name", FITS)
def test_the_count_is_the_number_of_distinct_string_labels(
    frame: pl.DataFrame, name: str
) -> None:
    labelled = frame.with_columns(
        pl.format("firm_{}", pl.col("entity") % 4).alias("firm")
    )
    res = FITS[name](labelled, cov_type="cluster", cluster="firm")
    assert res.n_clusters == 4
    assert res.cluster_used == "firm"


@pytest.mark.parametrize("name", FITS)
def test_other_cov_types_report_no_cluster(
    frame: pl.DataFrame, name: str
) -> None:
    for cov_type in ("classical", "hc1"):
        res = FITS[name](frame, cov_type=cov_type)
        assert res.n_clusters is None, cov_type
        assert res.cluster_used is None, cov_type


# DIDは`cov_type`が`robust`と`cluster`だけで、検定分布は正規分布（`stat_df`は`None`）。
# `cluster`・`t`は個体内で変わるので、反復クロスセクションで確かめる。
def _did(df: pl.DataFrame, **options: Any) -> Any:
    return DID(
        df,
        "y",
        "d",
        "start",
        None,
        "t",
        options=DIDOptions(repeated_cross_section=True, **options),
    ).fit()


@pytest.mark.parametrize("column", sorted(CLUSTER_COLUMNS))
def test_did_cluster_cov_type_reports_the_count_and_the_column(
    frame: pl.DataFrame, column: str
) -> None:
    res = _did(frame, cov_type="cluster", cluster=column)
    assert res.n_clusters == CLUSTER_COLUMNS[column]
    assert res.cluster_used == column
    assert res.stat_df is None


def test_did_robust_cov_type_reports_no_cluster(frame: pl.DataFrame) -> None:
    res = _did(frame)
    assert res.n_clusters is None
    assert res.cluster_used is None


# ── GMM（cov_typeと重み）────────────────────────────────────────────


@pytest.mark.parametrize("fit", [_iv, _fe_iv], ids=["iv", "fe_iv"])
@pytest.mark.parametrize("gmm_type", ["two_step", "iterated", "cue"])
def test_gmm_cluster_weight_reports_the_cluster_without_cluster_cov_type(
    frame: pl.DataFrame, fit: Callable[..., Any], gmm_type: str
) -> None:
    res = fit(
        frame,
        estimator="gmm",
        gmm_type=gmm_type,
        gmm_weight_type="cluster",
        cluster="entity",
    )
    assert res.cov_type != "cluster"
    assert res.n_clusters == CLUSTER_COLUMNS["entity"]
    assert res.cluster_used == "entity"


@pytest.mark.parametrize("fit", [_iv, _fe_iv], ids=["iv", "fe_iv"])
@pytest.mark.parametrize(
    "options",
    [
        {"gmm_weight_type": "robust"},
        {"gmm_type": "one_step"},
    ],
    ids=["robust_weight", "one_step"],
)
def test_gmm_without_cluster_reports_no_cluster(
    frame: pl.DataFrame, fit: Callable[..., Any], options: dict[str, str]
) -> None:
    res = fit(frame, estimator="gmm", **options)
    assert res.n_clusters is None
    assert res.cluster_used is None


@pytest.mark.parametrize("fit", [_iv, _fe_iv], ids=["iv", "fe_iv"])
def test_gmm_cluster_cov_type_reports_the_cluster(
    frame: pl.DataFrame, fit: Callable[..., Any]
) -> None:
    res = fit(frame, estimator="gmm", cov_type="cluster", cluster="t")
    assert res.n_clusters == CLUSTER_COLUMNS["t"]
    assert res.cluster_used == "t"
    # GMMの係数の検定は正規分布（自由度なし）。
    assert res.stat_df is None


# ── first_stage ─────────────────────────────────────────────────


@pytest.mark.parametrize("fit", [_iv, _fe_iv], ids=["iv", "fe_iv"])
def test_first_stage_results_follow_the_cluster_setting(
    frame: pl.DataFrame, fit: Callable[..., Any]
) -> None:
    res = fit(frame, cov_type="cluster", cluster="entity")
    for stage in res.first_stage.values():
        assert stage.n_clusters == CLUSTER_COLUMNS["entity"]
        assert stage.cluster_used == "entity"
