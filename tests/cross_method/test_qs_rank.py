"""QSカーネルのバンド幅が大きく、共分散の実効的なランクが足りない場合の扱い。

QSの重みの行列の実効的なランクは約`1.2 m / L`（`m`は観測数、Driscoll-Kraayでは時点数）で、これが
支えるべき次元`q`（検定する傾き係数やモーメント条件の数）以下だと、共分散がほぼ特異になり、
何の効果も無いデータでも巨大な検定統計量や小さすぎる標準誤差を返しうる。`q >= 1.2 m / L`を境界に、
クラスター数・時点数が足りない場合と同じ扱いをする:

- 構造方程式の全体F/Wald・REのハウスマン検定の補助回帰・GMMの重み行列: `fit()`が`ValidationError`
  （`HAC_QS_BANDWIDTH_TOO_LARGE`・`DK_QS_BANDWIDTH_TOO_LARGE`）
- 第一段階の全体F・2SLSの過剰識別検定・Wu-Hausman: その値だけ`None`
- 弱操作変数の診断・C統計量: 未定義の`ComputationError`

境界はエラーに載る上限`1.2 m / q`で、ちょうどの値から弾き、直下は通す。
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from _errors import raises_error
from econometricsmodels import (
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    ErrorCode,
    FEIVOptions,
    FEOptions,
    IVOptions,
    OLSOptions,
    REOptions,
    WLSOptions,
)

N = 40
X = ["x1", "x2", "x3", "x4"]
INSTRUMENTS = ["z1", "z2", "z3"]
N_ENTITIES = 12
PERIODS = 20
PANEL_X = ["x1", "x2", "x3"]


def _limit(m: int, q: int) -> float:
    """弾き始めるバンド幅`1.2 m / q`。"""
    return 6 * m / (5 * q)


def _below(value: float) -> float:
    """`value`の直下の浮動小数。"""
    return math.nextafter(value, 0.0)


def _single_data(n: int = N, n_regressors: int = len(X)) -> pl.DataFrame:
    """回帰変数・操作変数・内生変数を持つ単一方程式のデータ。"""
    rng = np.random.default_rng(0)
    columns = {f"x{j + 1}": rng.normal(size=n) for j in range(n_regressors)}
    z = {name: rng.normal(size=n) for name in INSTRUMENTS}
    error = rng.normal(size=n)
    endog = sum(z.values()) + 0.5 * error + rng.normal(size=n)
    return pl.DataFrame(
        {
            **columns,
            **z,
            "endog": endog,
            "y": endog + error,
            "w": rng.uniform(0.5, 2.0, size=n),
            "t": np.arange(n),
        }
    )


def _panel_data() -> pl.DataFrame:
    """バランスパネル（`N_ENTITIES`個体 × `PERIODS`時点）。"""
    rng = np.random.default_rng(1)
    n = N_ENTITIES * PERIODS
    columns = {name: rng.normal(size=n) for name in PANEL_X}
    z = {name: rng.normal(size=n) for name in INSTRUMENTS}
    error = rng.normal(size=n)
    endog = sum(z.values()) + 0.5 * error + rng.normal(size=n)
    return pl.DataFrame(
        {
            "id": np.repeat(np.arange(N_ENTITIES), PERIODS),
            "time": np.tile(np.arange(PERIODS), N_ENTITIES),
            **columns,
            **z,
            "endog": endog,
            "y": endog + error,
        }
    )


def _ols(bandwidth, *, x=X, kernel="qs", data=None, **options):
    return OLS(
        _single_data() if data is None else data,
        "y",
        x,
        options=OLSOptions(
            cov_type="hac",
            hac_kernel=kernel,
            hac_bandwidth=bandwidth,
            hac_time="t",
            **options,
        ),
    ).fit()


def _wls(bandwidth):
    return WLS(
        _single_data(),
        "y",
        X,
        "w",
        options=WLSOptions(
            cov_type="hac",
            hac_kernel="qs",
            hac_bandwidth=bandwidth,
            hac_time="t",
        ),
    ).fit()


def _iv(bandwidth, **options):
    """外生の`x1`と内生の`endog`（傾き2本、全操作変数は定数を含め5本）。"""
    return IV(
        _single_data(),
        "y",
        ["x1"],
        ["endog"],
        INSTRUMENTS,
        options=IVOptions(
            cov_type="hac",
            hac_kernel="qs",
            hac_bandwidth=bandwidth,
            hac_time="t",
            **options,
        ),
    ).fit()


def _fe(model, bandwidth):
    options = {FE: FEOptions, RE: REOptions}[model]
    return model(
        _panel_data(),
        "y",
        PANEL_X,
        ["id"],
        options=options(
            cov_type="dk",
            dk_kernel="qs",
            dk_bandwidth=bandwidth,
            dk_time="time",
        ),
    ).fit()


def _feiv(bandwidth, **options):
    return FEIV(
        _panel_data(),
        "y",
        ["x1"],
        ["endog"],
        INSTRUMENTS,
        ["id"],
        options=FEIVOptions(
            cov_type="dk",
            dk_kernel="qs",
            dk_bandwidth=bandwidth,
            dk_time="time",
            **options,
        ),
    ).fit()


# ── fit()がエラーになる境界（構造方程式の傾き） ──────────────────────

HAC_FITS = {
    "ols": (_ols, len(X)),
    "wls": (_wls, len(X)),
    "iv_2sls": (_iv, 2),
    "iv_liml": (lambda L: _iv(L, estimator="liml"), 2),
    "iv_kclass": (lambda L: _iv(L, estimator="kclass", kappa=1.0), 2),
    "iv_gmm_classical_weight": (lambda L: _iv(L, estimator="gmm"), 2),
}

DK_FITS = {
    "fe": (lambda L: _fe(FE, L), len(PANEL_X), "OVERALL_F_TEST"),
    "feiv_2sls": (_feiv, 2, "OVERALL_F_TEST"),
    "feiv_gmm": (
        lambda L: _feiv(L, estimator="gmm"),
        2,
        "OVERALL_WALD_TEST",
    ),
}


@pytest.mark.parametrize("name", HAC_FITS)
def test_fit_rejects_a_hac_bandwidth_from_the_rank_limit_on(name):
    fit, q = HAC_FITS[name]
    limit = _limit(N, q)

    with raises_error(
        ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE,
        value=limit,
        n_obs=N,
        n_coefficients=q,
        max_bandwidth=limit,
    ):
        fit(limit)

    assert fit(_below(limit)).hac_bandwidth_used == _below(limit)


@pytest.mark.parametrize("name", DK_FITS)
def test_fit_rejects_a_dk_bandwidth_from_the_rank_limit_on(name):
    fit, q, stage = DK_FITS[name]
    limit = _limit(PERIODS, q)

    with raises_error(
        ErrorCode.DK_QS_BANDWIDTH_TOO_LARGE,
        value=limit,
        n_periods=PERIODS,
        n_coefficients=q,
        max_bandwidth=limit,
        stage=stage,
    ):
        fit(limit)

    assert fit(_below(limit)).dk_bandwidth_used == _below(limit)


@pytest.mark.parametrize("kernel", ["bartlett", "parzen"])
def test_other_kernels_accept_the_bandwidth_that_qs_rejects(kernel):
    res = _ols(_limit(N, len(X)), kernel=kernel)

    assert res.f_statistic is not None


def test_the_default_bandwidth_is_rejected_with_many_regressors():
    """`n = 40`の既定は`L = 3`で、傾きが`1.2·40/3 = 16`本以上だと弾く。"""
    names = [f"x{j + 1}" for j in range(16)]
    data = _single_data(n_regressors=16)

    with raises_error(
        ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE,
        value=3.0,
        n_coefficients=16,
        max_bandwidth=3.0,
    ):
        _ols(None, x=names, data=data)

    assert _ols(None, x=names[:15], data=data).hac_bandwidth_used == 3.0


def test_the_slopes_without_an_intercept_count_every_column():
    """切片が無いと全列が傾きで、境界は列数で決まる。"""
    limit = _limit(N, len(X))

    with raises_error(
        ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE, n_coefficients=len(X)
    ):
        _ols(limit, include_intercept=False)


def test_the_largest_bandwidth_is_accepted_with_one_slope():
    assert _ols(N - 1, x=["x1"]).f_statistic is not None


def test_an_out_of_range_bandwidth_keeps_its_own_error():
    with raises_error(ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE, value=float(N)):
        _ols(N)


def test_the_rank_limit_is_reported_before_a_constant_outcome():
    data = _single_data().with_columns(pl.lit(1.0).alias("y"))

    with raises_error(ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE):
        _ols(N - 1, data=data)


def test_the_rank_limit_is_reported_before_a_singular_design():
    data = _single_data().with_columns(pl.col("x1").alias("x2"))

    with raises_error(ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE):
        _ols(N - 1, data=data)


def test_re_is_limited_by_the_hausman_auxiliary_regression():
    """補助回帰は傾き`2·3 = 6`本（本体は3本）なので、本体の上限より早く弾く。"""
    aux_limit = _limit(PERIODS, 2 * len(PANEL_X))
    main_limit = _limit(PERIODS, len(PANEL_X))

    for bandwidth in (aux_limit, _below(main_limit)):
        with raises_error(
            ErrorCode.DK_QS_BANDWIDTH_TOO_LARGE,
            value=bandwidth,
            n_coefficients=2 * len(PANEL_X),
            max_bandwidth=aux_limit,
            stage="HAUSMAN_REGRESSION",
        ):
            _fe(RE, bandwidth)

    with raises_error(
        ErrorCode.DK_QS_BANDWIDTH_TOO_LARGE,
        n_coefficients=len(PANEL_X),
        stage="OVERALL_F_TEST",
    ):
        _fe(RE, main_limit)

    assert _fe(RE, _below(aux_limit)).hausman_statistic is not None


# ── GMMの重み行列（モーメント条件の数） ──────────────────────────────


@pytest.mark.parametrize("gmm_type", ["two_step", "iterated"])
def test_gmm_hac_weight_is_limited_by_the_number_of_moments(gmm_type):
    """重み行列は`l = 5`次元なので、傾き2本の共分散より早く弾く。"""
    options = {
        "estimator": "gmm",
        "gmm_weight_type": "hac",
        "gmm_type": gmm_type,
    }
    limit = _limit(N, 5)

    with raises_error(
        ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE,
        value=limit,
        n_coefficients=5,
        max_bandwidth=limit,
    ):
        _iv(limit, **options)

    assert _iv(_below(limit), **options).hac_bandwidth_used is not None


# ── その値だけNoneになる診断 ────────────────────────────────────────


def test_first_stage_f_test_is_none_from_its_own_limit_on():
    """第一段階は傾き4本（`x1`と操作変数3本）。構造方程式は傾き2本で通る。"""
    limit = _limit(N, 4)

    at_limit = _iv(limit).first_stage()["endog"]
    below = _iv(_below(limit)).first_stage()["endog"]

    assert at_limit.f_statistic is None
    assert at_limit.f_p_value is None
    assert set(at_limit.std_errors) == {"const", "x1", *INSTRUMENTS}
    assert below.f_statistic is not None


def test_weighted_iv_first_stage_f_test_is_none_from_its_own_limit_on():
    """重みありの第一段階はWLSの結果で、同じ境界を持つ。"""
    limit = _limit(N, 4)

    assert _iv(limit, weight="w").first_stage()["endog"].f_statistic is None
    below = _iv(_below(limit), weight="w").first_stage()["endog"]
    assert below.f_statistic is not None


def test_overid_test_is_none_when_the_weight_matrix_is_not_supported():
    """過剰識別検定の重み行列は`l = 5`次元。"""
    limit = _limit(N, 5)

    at_limit = _iv(limit)
    below = _iv(_below(limit))

    assert at_limit.overid_statistic is None
    assert at_limit.overid_p_value is None
    assert at_limit.overid_test is None
    assert below.overid_statistic is not None


def test_wu_hausman_is_none_when_the_augmented_regression_is_not_supported():
    """拡張回帰は傾き3本（`x1`・`endog`・第一段階の残差）。"""
    limit = _limit(N, 3)

    assert _iv(limit).wu_hausman_statistic is None
    assert _iv(_below(limit)).wu_hausman_statistic is not None


def test_feiv_wu_hausman_is_none_from_the_augmented_regression_limit_on():
    """拡張回帰は傾き3本（`x1`・`endog`・第一段階の残差）。構造方程式は2本で通る。"""
    limit = _limit(PERIODS, 3)

    assert _feiv(limit).wu_hausman_statistic is None
    assert _feiv(_below(limit)).wu_hausman_statistic is not None


# ── 未定義になる診断 ────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["kleibergen_paap", "effective_f"])
@pytest.mark.parametrize(("fit", "m"), [(_iv, N), (_feiv, PERIODS)])
def test_weak_instrument_diagnostics_are_undefined_without_enough_rank(
    method, fit, m
):
    """スコアは除外操作変数の3次元。"""
    limit = _limit(m, 3)

    with raises_error(ErrorCode.WEAK_INSTRUMENT_STATISTIC_UNDEFINED):
        getattr(fit(limit), method)()

    getattr(fit(_below(limit)), method)()


def test_c_statistic_is_undefined_without_enough_rank():
    """`endog`を検定する`Z_full`は定数・`x1`・`endog`・操作変数3本の6列。"""
    limit = _limit(N, 6)

    with raises_error(ErrorCode.C_STATISTIC_UNDEFINED):
        _iv(limit).c_stat(variables=["endog"])

    assert _iv(_below(limit)).c_stat(variables=["endog"]).statistic >= 0.0
