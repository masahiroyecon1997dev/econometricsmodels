"""Windmeijer（2005）補正（`IVOptions(windmeijer=True)`）の構造・API・バリデーション。

数値の正しさ（`V_c`の代数）は`engine`の単体テスト（`gmm_windmeijer.rs`の有限差分のオラクル）と
外部リファレンスとの照合（`test_iv_windmeijer_crosscheck.py`）が担う。ここは、補正が分散だけを
変えること、丁度識別で補正が0になること、使えない組み合わせが`ValidationError`になることを確かめる。
"""

from __future__ import annotations

import pickle
from functools import partial
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_dict_differs,
)
from _errors import raises_error
from _hac_helpers import ROW_TIME
from _iv_helpers import our_fit
from _tolerances import TOLERANCES
from _windmeijer_oracle import windmeijer_covariance
from econometricsmodels import ErrorCode, IVOptions

from benchmark.common.dgp import hac_auto_lag

_TOL = TOLERANCES["iv_windmeijer"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_dict_close = partial(assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

_WINDMEIJER_CONDITION = (
    'estimator="gmm", gmm_type="two_step" and '
    'gmm_weight_type in ("robust", "cluster", "hac")'
)

# 補正が定義される（重み, 重みに対応する`cov_type`）と、その共用のオプション。
MATCHING = [
    ("robust", "hc0", {}),
    ("robust", "hc1", {}),
    ("cluster", "cluster", {"cluster": "cluster_group"}),
    ("hac", "hac", {"hac_time": ROW_TIME, "hac_bandwidth": 3}),
]
MATCHING_IDS = ["robust-hc0", "robust-hc1", "cluster", "hac"]


def _options(weight: str, cov_type: str, extra: dict, **kwargs) -> IVOptions:
    return IVOptions(
        estimator="gmm",
        gmm_type="two_step",
        gmm_weight_type=weight,
        cov_type=cov_type,
        **extra,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_changes_only_the_covariance(
    clustered_dataset, weight, cov_type, extra
):
    plain = our_fit(
        clustered_dataset, options=_options(weight, cov_type, extra)
    )
    corrected = our_fit(
        clustered_dataset,
        options=_options(weight, cov_type, extra, windmeijer=True),
    )

    assert plain.windmeijer is False
    assert corrected.windmeijer is True
    assert corrected.params == plain.params
    assert corrected.overid_statistic == plain.overid_statistic
    assert corrected.overid_p_value == plain.overid_p_value
    assert corrected.wu_hausman_statistic == plain.wu_hausman_statistic
    assert corrected.cov_type == plain.cov_type == cov_type
    assert corrected.n_iter == plain.n_iter == 2
    # 過剰識別（操作変数2つに内生変数1つ）では`V₂`の出どころが変わり、補正で標準誤差が変わる。
    assert_dict_differs(
        corrected.std_errors,
        plain.std_errors,
        f"{weight}/{cov_type}/std_errors",
        min_rel=_TOL["min_rel_windmeijer_effect"],
    )
    # 標準誤差・z統計量・全体Waldは補正済みの分散から作られる。
    for name, se in corrected.std_errors.items():
        _close(
            se**2,
            corrected.cov_params[name][name],
            f"{name}/variance",
        )
        _close(
            corrected.test_stats[name],
            corrected.params[name] / se,
            f"{name}/z",
        )


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_equals_the_uncorrected_covariance_when_just_identified(
    clustered_dataset, weight, cov_type, extra
):
    """丁度識別では`β̂₂`が`S`に依らず`D = 0`で、補正済みの分散は補正なしの一般形のサンドイッチと
    同じ値になる（`Ω̂`と`S`が同じ残差・同じ小標本補正の対応で一致する）。"""
    plain = our_fit(
        clustered_dataset,
        instruments=["z1"],
        options=_options(weight, cov_type, extra),
    )
    corrected = our_fit(
        clustered_dataset,
        instruments=["z1"],
        options=_options(weight, cov_type, extra, windmeijer=True),
    )
    label = f"{weight}/{cov_type}"
    assert_cov_params_close(
        corrected.cov_params,
        plain.cov_params,
        f"{label}/cov_params",
        rtol=_TOL["rtol"],
    )
    _dict_close(corrected.std_errors, plain.std_errors, f"{label}/std_errors")
    _close(
        corrected.wald_statistic,
        plain.wald_statistic,
        f"{label}/wald_statistic",
    )


def test_windmeijer_defaults_to_false(iv_dataset):
    assert IVOptions().windmeijer is False
    assert our_fit(iv_dataset).windmeijer is False
    gmm = our_fit(iv_dataset, options=IVOptions(estimator="gmm"))
    assert gmm.windmeijer is False


def test_windmeijer_false_is_accepted_where_it_is_not_used(iv_dataset):
    for options in (
        IVOptions(windmeijer=False),
        IVOptions(estimator="gmm", gmm_type="one_step", windmeijer=False),
    ):
        assert our_fit(iv_dataset, options=options).windmeijer is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"estimator": "gmm", "gmm_type": "one_step"},
        {
            "estimator": "gmm",
            "gmm_type": "iterated",
            "gmm_weight_type": "robust",
            "cov_type": "hc0",
        },
        # 古典的な重み（既定）は`S`がスカラー倍にしか依らず補正が0
        {"estimator": "gmm", "gmm_weight_type": "classical"},
        {"estimator": "gmm"},
    ],
    ids=["2sls", "one_step", "iterated", "classical-weight", "default-weight"],
)
def test_windmeijer_where_it_is_not_defined_is_unused(iv_dataset, kwargs):
    options = IVOptions(**kwargs, windmeijer=True)
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="windmeijer",
        condition=_WINDMEIJER_CONDITION,
    ):
        our_fit(iv_dataset, options=options)


@pytest.mark.parametrize(
    ("weight", "cov_type", "allowed", "extra"),
    [
        ("robust", "classical", ["hc0", "hc1"], {}),
        ("robust", "hc2", ["hc0", "hc1"], {}),
        ("robust", "hc3", ["hc0", "hc1"], {}),
        ("robust", "hac", ["hc0", "hc1"], {"hac_time": ROW_TIME}),
        (
            "robust",
            "cluster",
            ["hc0", "hc1"],
            {"cluster": "cluster_group"},
        ),
        ("cluster", "hc1", ["cluster"], {"cluster": "cluster_group"}),
        ("hac", "hc0", ["hac"], {"hac_time": ROW_TIME}),
    ],
)
def test_windmeijer_needs_cov_type_to_match_the_weight(
    clustered_dataset, weight, cov_type, allowed, extra
):
    options = _options(weight, cov_type, extra, windmeijer=True)
    with raises_error(
        ErrorCode.WINDMEIJER_COV_TYPE_MISMATCH,
        cov_type=cov_type,
        weight_type=weight,
        allowed=allowed,
    ):
        our_fit(clustered_dataset, options=options)


# ── 公開APIの配線: 独立のnumpyオラクルとの照合 ──


def _oracle_cases(n: int) -> list:
    """`(重み, cov_type, オプション, オラクルの引数)`。`hac_time`が行順と逆の列と、ラグ未指定
    （自動のラグ数）も含む。エンジンの単体テストと違い、`hac_time`・`hac_bandwidth`・小標本補正の
    受け渡しまで`IV(...).fit()`を通して確かめる。"""
    rows = np.arange(n)
    return [
        ("robust", "hc0", {}, {}),
        ("robust", "hc1", {}, {}),
        (
            "cluster",
            "cluster",
            {"cluster": "cluster_group"},
            {"groups": None},
        ),
        (
            "hac",
            "hac",
            {"hac_time": ROW_TIME, "hac_bandwidth": 3},
            {"order": rows, "lags": 3},
        ),
        (
            "hac",
            "hac",
            {"hac_time": ROW_TIME},
            {"order": rows, "lags": hac_auto_lag(n)},
        ),
        (
            "hac",
            "hac",
            {"hac_time": "reverse_time", "hac_bandwidth": 2},
            {"order": rows[::-1], "lags": 2},
        ),
        (
            "hac",
            "hac",
            {"hac_time": ROW_TIME, "hac_kernel": "parzen", "hac_bandwidth": 4},
            {"order": rows, "lags": 4, "kernel": "parzen"},
        ),
        (
            "hac",
            "hac",
            {"hac_time": ROW_TIME, "hac_kernel": "qs", "hac_bandwidth": 2.5},
            {"order": rows, "lags": 2.5, "kernel": "qs"},
        ),
    ]


ORACLE_IDS = [
    "robust-hc0",
    "robust-hc1",
    "cluster",
    "hac-lags3",
    "hac-auto-lags",
    "hac-reversed-time",
    "hac-parzen",
    "hac-qs",
]


@pytest.mark.parametrize(
    "case", _oracle_cases(500), ids=ORACLE_IDS
)  # n=500（iv_baseline.csv）
def test_windmeijer_covariance_matches_the_numpy_oracle(
    clustered_dataset, case
):
    """`hc0`・`hc1`・`cluster`・`hac`（ラグ指定・自動・時系列順が逆・Parzen・QS）の補正済みの分散を、
    `D`を数値微分で
    求めた独立の組み立て（`_windmeijer_oracle.py`）と比べる。外部リファレンス（`pgmm`）はクラスター重みしか
    持たないので、他の重みの数値はここが公開APIを通して守る。"""
    weight, cov_type, extra, oracle_kwargs = case
    df = clustered_dataset.with_columns(
        pl.Series("reverse_time", list(range(clustered_dataset.height))[::-1])
    )
    res = our_fit(
        df, options=_options(weight, cov_type, extra, windmeijer=True)
    )
    n = df.height
    one = np.ones(n)
    y = df["y"].to_numpy()
    x = np.column_stack([one, df["x1"].to_numpy(), df["endog1"].to_numpy()])
    z = np.column_stack(
        [one, df["x1"].to_numpy(), df["z1"].to_numpy(), df["z2"].to_numpy()]
    )
    if "groups" in oracle_kwargs:
        oracle_kwargs = {"groups": df["cluster_group"].to_numpy()}
    oracle = windmeijer_covariance(y, x, z, weight, cov_type, **oracle_kwargs)
    names = list(res.cov_params)
    expected = {
        row: {col: float(oracle[i, j]) for j, col in enumerate(names)}
        for i, row in enumerate(names)
    }
    assert_cov_params_close(
        res.cov_params,
        expected,
        f"{weight}/{cov_type}/{extra}",
        rtol=_TOL["rtol_oracle"],
    )


# ── 結果の構造・オプションの反映 ──


def test_confidence_interval_uses_the_corrected_standard_errors(
    clustered_dataset,
):
    """信頼区間は補正済みの標準誤差と正規分布の分位点から作られ、`confidence_level`に従う。"""
    for level in (0.9, 0.99):
        res = our_fit(
            clustered_dataset,
            options=_options(
                "robust",
                "hc1",
                {},
                windmeijer=True,
                confidence_level=level,
            ),
        )
        quantile = NormalDist().inv_cdf(0.5 + level / 2)
        for name, (lower, upper) in res.conf_int.items():
            half = quantile * res.std_errors[name]
            _close(lower, res.params[name] - half, f"{level}/{name}/lower")
            _close(upper, res.params[name] + half, f"{level}/{name}/upper")


def test_windmeijer_survives_pickle(clustered_dataset):
    extra = {"cluster": "cluster_group"}
    res = our_fit(
        clustered_dataset,
        options=_options("cluster", "cluster", extra, windmeijer=True),
    )
    restored = pickle.loads(pickle.dumps(res))
    assert restored.windmeijer is True
    assert_cov_params_close(
        restored.cov_params,
        res.cov_params,
        "pickle/cov_params",
        rtol=_TOL["rtol"],
    )


# ── 補正でも同じ検査が走る（列引数・数値の失敗） ──


def test_windmeijer_missing_cluster_column_raises(iv_dataset):
    options = _options(
        "cluster", "cluster", {"cluster": "missing"}, windmeijer=True
    )
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="missing",
        argument="cluster",
        data_argument="data",
    ):
        our_fit(iv_dataset, options=options)


def test_windmeijer_null_hac_time_raises(iv_dataset):
    values = list(range(iv_dataset.height))
    df = iv_dataset.with_columns(
        pl.Series("t_null", [None, *values[1:]], dtype=pl.Float64)
    )
    options = _options(
        "hac",
        "hac",
        {"hac_time": "t_null", "hac_bandwidth": 2},
        windmeijer=True,
    )
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="t_null",
        count=1,
        argument="hac_time",
        data_argument="data",
    ):
        our_fit(df, options=options)


def _with_collinear_instrument(df: pl.DataFrame, eps: float) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    return df.with_columns(
        (pl.col("z1") + eps * pl.Series(rng.normal(size=df.height))).alias(
            "z3"
        )
    )


def test_windmeijer_nearly_collinear_instruments_fit_like_the_uncorrected(
    clustered_dataset,
):
    """操作変数が近共線でも（`S`の悪条件の経路）、補正は点推定を変えず有限の標準誤差を返す。"""
    df = _with_collinear_instrument(clustered_dataset, 1e-6)
    kwargs = {"instruments": ["z1", "z2", "z3"]}
    plain = our_fit(df, options=_options("robust", "hc0", {}), **kwargs)
    corrected = our_fit(
        df, options=_options("robust", "hc0", {}, windmeijer=True), **kwargs
    )
    assert corrected.params == plain.params
    assert all(np.isfinite(list(corrected.std_errors.values())))


def test_windmeijer_exactly_collinear_instruments_raise_like_the_uncorrected(
    clustered_dataset,
):
    df = _with_collinear_instrument(clustered_dataset, 0.0)
    for windmeijer in (False, True):
        options = _options("robust", "hc0", {}, windmeijer=windmeijer)
        with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR):
            our_fit(df, instruments=["z1", "z2", "z3"], options=options)
