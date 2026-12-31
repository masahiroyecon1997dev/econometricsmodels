"""FE・RE・FEIVの`dk_bandwidth`の型と値の扱い。

Bartlett・Parzenは整数値だけ（`2.0`は受ける）、QSは非整数も受ける。範囲は
どのカーネルも`[0, T-1]`。参照実装との数値照合は`test_panel_dk_kernel_*.py`。
"""

from __future__ import annotations

import math
import pickle

import polars as pl
import pytest
from _assertions import assert_dict_differs
from _constants import DATA_DIR
from _errors import raises_error
from _tolerances import TOLERANCES
from econometricsmodels import (
    FE,
    FEIV,
    RE,
    ErrorCode,
    FEIVOptions,
    FEOptions,
    REOptions,
)

T_PERIODS = 6
MODELS = ["fe", "re", "feiv", "feiv_gmm"]
WHOLE_NUMBER_KERNELS = [None, "bartlett", "parzen"]


def _fit(
    model: str,
    *,
    x_extra: str | None = None,
    single_slope: bool = False,
    **options,
):
    """`single_slope`は傾き係数が1本のモデル（FEは`x1`、FEIVは内生変数だけ）にする。"""
    options = {"cov_type": "dk", "dk_time": "time", **options}
    if model in ("feiv", "feiv_gmm"):
        if model == "feiv_gmm":
            options["estimator"] = "gmm"
        return FEIV(
            pl.read_csv(DATA_DIR / "fe_iv_baseline.csv"),
            y="y",
            x_exog=[] if single_slope else [x_extra or "x1"],
            x_endog=["endog1"],
            instruments=["z1", "z2"],
            effects=["entity"],
            options=FEIVOptions(**options),
        ).fit()
    estimator, options_class = {
        "fe": (FE, FEOptions),
        "re": (RE, REOptions),
    }[model]
    return estimator(
        pl.read_csv(DATA_DIR / "fe_baseline.csv"),
        y="y",
        x=["x1"] if single_slope else [x_extra or "x1", "x2"],
        effects=["entity"],
        options=options_class(**options),
    ).fit()


@pytest.mark.parametrize("options_class", [FEOptions, REOptions, FEIVOptions])
def test_option_is_stored_as_a_float(options_class):
    options = options_class(dk_bandwidth=2)
    assert type(options.dk_bandwidth) is float
    options.dk_bandwidth = 3
    assert type(options.dk_bandwidth) is float
    assert options.dk_bandwidth == 3.0


@pytest.mark.parametrize("kernel", [*WHOLE_NUMBER_KERNELS, "qs"])
@pytest.mark.parametrize("model", MODELS)
def test_whole_number_float_matches_int(model, kernel):
    # REのハウスマン検定の補助回帰は傾き4本で、時点数6ではQSは`1.2·6/4 = 1.8`未満だけ受ける。
    as_int = _fit(model, dk_kernel=kernel, dk_bandwidth=1)
    as_float = _fit(model, dk_kernel=kernel, dk_bandwidth=1.0)
    assert as_float.std_errors == as_int.std_errors
    assert type(as_int.dk_bandwidth_used) is float
    assert as_int.dk_bandwidth_used == as_float.dk_bandwidth_used == 1.0


@pytest.mark.parametrize("model", MODELS)
def test_default_bandwidth_used_is_a_float(model):
    res = _fit(model)
    assert type(res.dk_bandwidth_used) is float
    # `floor(4 * (6 / 100) ** (2 / 9))`
    assert res.dk_bandwidth_used == 2.0


@pytest.mark.parametrize("model", MODELS)
def test_qs_uses_a_fractional_bandwidth_as_is(model):
    """QSカーネルは小数のバンド幅を丸めずに使う。重みは全てのラグに掛かるので、全ての係数で
    前後（1・1.75）のバンド幅と違う標準誤差になることを求める。"""
    results = {
        bw: _fit(model, dk_kernel="qs", dk_bandwidth=bw)
        for bw in (1, 1.5, 1.75)
    }
    assert results[1.5].dk_bandwidth_used == 1.5
    for neighbour in (1, 1.75):
        assert_dict_differs(
            results[1.5].std_errors,
            results[neighbour].std_errors,
            f"dk_bandwidth=1.5 vs {neighbour}/std_errors",
            min_rel=TOLERANCES["panel_dk_bandwidth"]["min_rel_effect"],
        )


@pytest.mark.parametrize("value", [0.5, 2.5, 5.5, -1.5])
@pytest.mark.parametrize("kernel", WHOLE_NUMBER_KERNELS)
@pytest.mark.parametrize("model", MODELS)
def test_fraction_is_rejected_unless_qs(model, kernel, value):
    with raises_error(ErrorCode.DK_BANDWIDTH_NOT_INTEGER, value=value):
        _fit(model, dk_kernel=kernel, dk_bandwidth=value)


@pytest.mark.parametrize(
    "value",
    [-1.0, float(T_PERIODS), float("inf"), float("-inf"), float("nan")],
    ids=str,
)
@pytest.mark.parametrize("kernel", [*WHOLE_NUMBER_KERNELS, "qs"])
@pytest.mark.parametrize("model", MODELS)
def test_out_of_range_value_is_rejected(model, kernel, value):
    """有限でない値は、整数値だけを受けるカーネルでも範囲外として報告する。"""
    with raises_error(
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
        # 有限でない値の`params`は文字列になる。
        value=value if math.isfinite(value) else str(value),
        n_periods=T_PERIODS,
        max=T_PERIODS - 1,
    ):
        _fit(model, dk_kernel=kernel, dk_bandwidth=value)


@pytest.mark.parametrize("value", [-0.5, T_PERIODS - 0.5])
@pytest.mark.parametrize("model", ["fe", "feiv", "feiv_gmm"])
def test_qs_range_is_closed_at_t_minus_1(model, value):
    """`T - 1`をQSで受けるのは傾きが1本のときだけ（ランクの制限）。REはハウスマン検定の
    補助回帰の傾きが2本以上になるので含めない。"""
    res = _fit(
        model, dk_kernel="qs", dk_bandwidth=T_PERIODS - 1, single_slope=True
    )
    assert res.dk_bandwidth_used == T_PERIODS - 1
    with raises_error(
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
        value=value,
        n_periods=T_PERIODS,
        max=T_PERIODS - 1,
    ):
        _fit(model, dk_kernel="qs", dk_bandwidth=value, single_slope=True)


@pytest.mark.parametrize("value", [-0.5, T_PERIODS - 0.5])
def test_re_reports_the_qs_range_before_the_rank_limit(value):
    with raises_error(
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
        value=value,
        n_periods=T_PERIODS,
        max=T_PERIODS - 1,
    ):
        _fit("re", dk_kernel="qs", dk_bandwidth=value)


@pytest.mark.parametrize("model", MODELS)
def test_fraction_is_reported_before_the_data_are_read(model):
    with raises_error(ErrorCode.DK_BANDWIDTH_NOT_INTEGER, value=2.5):
        _fit(model, x_extra="does_not_exist", dk_bandwidth=2.5)


@pytest.mark.parametrize("model", MODELS)
def test_missing_dk_time_is_reported_before_the_fraction(model):
    with raises_error(ErrorCode.DK_TIME_REQUIRED):
        _fit(model, dk_time=None, dk_bandwidth=2.5)


@pytest.mark.parametrize("estimator", ["feiv", "feiv_gmm"])
def test_fraction_reaches_the_methods_that_refit(estimator):
    """FEIVの診断と第一段階は呼び出し時に推定し直すので、非整数のバンド幅が
    そこにも渡る。"""
    fits = {
        bw: _fit(estimator, dk_kernel="qs", dk_bandwidth=bw) for bw in (2, 2.5)
    }
    # `c_stat()`の重みはバンド幅に依らないので、非整数で推定した結果から呼べることだけを
    # 確かめる。DKの`c_stat()`は2SLSが非対応なので、GMMだけ。
    if estimator == "feiv_gmm":
        for res in fits.values():
            assert res.c_stat(variables=["endog1"]).statistic >= 0.0
    for method in ("kleibergen_paap", "effective_f"):
        a, b = (getattr(fits[bw], method)() for bw in (2, 2.5))
        assert a != b
    assert fits[2.5].first_stage()["endog1"].dk_bandwidth_used == 2.5


@pytest.mark.parametrize("estimator", ["feiv", "feiv_gmm"])
def test_restored_result_refits_with_the_fractional_bandwidth(estimator):
    """pickleから復元した結果の推定し直しも、同じ非整数のバンド幅を使う。"""
    result = _fit(estimator, dk_kernel="qs", dk_bandwidth=2.5)
    restored = pickle.loads(pickle.dumps(result))
    assert restored.dk_bandwidth_used == 2.5
    for method in ("kleibergen_paap", "effective_f"):
        assert getattr(restored, method)() == getattr(result, method)()
    stage, expected = (r.first_stage()["endog1"] for r in (restored, result))
    assert stage.dk_bandwidth_used == 2.5
    assert stage.std_errors == expected.std_errors
