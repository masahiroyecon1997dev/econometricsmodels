"""重み付き2SLS（`IVOptions.weight`）の挙動・検証のテスト。

リファレンス値との照合は`test_iv_weighted_crosscheck.py`。ここでは、重み付き2SLSの定義
（`sqrt(w)`倍したデータへの2SLS）から導かれる性質を、外部の値に頼らず確かめる。

- 重みが全て1なら重みなしと一致する。
- 重みの定数倍で結果が変わらない。
- `sqrt(w)`倍したデータ（定数項は`sqrt(w)`の列、`include_intercept=False`）の2SLSと、
  係数・標準誤差・診断（事後診断を含む）が一致する。
- `residuals`は元の尺度、`first_stage()`は同じ重みのWLSと一致する`WLSResults`。
- 入力の検証・GMMとの併用・C統計量の拒否。
"""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _errors import raises_error
from _helpers import ROW_TIME, with_row_time
from _tolerances import TOLERANCES
from econometricsmodels import (
    IV,
    OLS,
    WLS,
    ErrorCode,
    IVOptions,
    OLSOptions,
    OLSResults,
    WLSOptions,
    WLSResults,
)

X_EXOG = ["x1", "x2"]
X_ENDOG = ["q1"]
INSTRUMENTS = ["z1", "z2", "z3"]
COV_TYPES = ["classical", "hc0", "hc1"]
FIRST_STAGE_DIAGNOSTICS = TOLERANCES["iv_first_stage_diagnostics"]


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    rng = np.random.default_rng(7)
    n = 120
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    z = rng.normal(size=(n, 3))
    u = rng.normal(size=n) * (0.5 + np.abs(x1))
    q1 = (
        0.7 * z[:, 0]
        + 0.5 * z[:, 1]
        + 0.3 * z[:, 2]
        + 0.4 * u
        + rng.normal(size=n)
    )
    y = 1 + 0.5 * x1 - 0.3 * x2 + 0.8 * q1 + u
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "q1": q1,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "w": np.exp(rng.normal(size=n)),
            "ones": np.ones(n),
        }
    )


def _fit(data: pl.DataFrame, cov_type: str = "classical", **options):
    return IV(
        data,
        "y",
        X_EXOG,
        X_ENDOG,
        INSTRUMENTS,
        options=IVOptions(cov_type=cov_type, **options),
    ).fit()


def _scaled(data: pl.DataFrame, weight: str = "w") -> pl.DataFrame:
    """`sqrt(w)`倍したデータ。定数項は`sqrt(w)`の列`c_s`として足す。"""
    sw = data[weight].sqrt()
    columns = ["y", *X_EXOG, *X_ENDOG, *INSTRUMENTS]
    return data.with_columns(
        [(pl.col(c) * sw).alias(c + "_s") for c in columns] + [sw.alias("c_s")]
    )


def _fit_scaled(data: pl.DataFrame, cov_type: str = "classical", **options):
    s = _scaled(data)
    return IV(
        s,
        "y_s",
        ["c_s", *[c + "_s" for c in X_EXOG]],
        [c + "_s" for c in X_ENDOG],
        [c + "_s" for c in INSTRUMENTS],
        options=IVOptions(
            cov_type=cov_type, include_intercept=False, **options
        ),
    ).fit()


def _assert_close(a, b, rtol=1e-9, label=""):
    assert_close(a, b, label, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_unit_weights_equal_the_unweighted_fit(data, cov_type):
    plain = _fit(data, cov_type)
    unit = _fit(data, cov_type, weight="ones")
    for name, value in plain.params.items():
        _assert_close(unit.params[name], value, 1e-12, name)
        _assert_close(
            unit.std_errors[name], plain.std_errors[name], 1e-12, name
        )
    _assert_close(unit.r_squared, plain.r_squared, 1e-12)
    _assert_close(unit.wald_statistic, plain.wald_statistic, 1e-11)
    _assert_close(unit.overid_statistic, plain.overid_statistic, 1e-11)
    _assert_close(unit.wu_hausman_statistic, plain.wu_hausman_statistic, 1e-11)
    np.testing.assert_allclose(
        unit.residuals.to_numpy(),
        plain.residuals.to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    _assert_close(
        unit.cragg_donald().statistic, plain.cragg_donald().statistic, 1e-11
    )


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_a_constant_factor_of_the_weights_changes_nothing(data, cov_type):
    base = _fit(data, cov_type, weight="w")
    scaled = _fit(
        data.with_columns((pl.col("w") * 250.0).alias("w2")),
        cov_type,
        weight="w2",
    )
    for name, value in base.params.items():
        _assert_close(scaled.params[name], value, 1e-10, name)
        _assert_close(
            scaled.std_errors[name], base.std_errors[name], 1e-10, name
        )
    _assert_close(scaled.r_squared, base.r_squared, 1e-10)
    _assert_close(scaled.wald_statistic, base.wald_statistic, 1e-9)
    _assert_close(scaled.overid_statistic, base.overid_statistic, 1e-9)
    _assert_close(scaled.wu_hausman_statistic, base.wu_hausman_statistic, 1e-9)
    _assert_close(
        scaled.cragg_donald().statistic, base.cragg_donald().statistic, 1e-9
    )
    _assert_close(
        scaled.weak_instrument_f_statistics["q1"],
        base.weak_instrument_f_statistics["q1"],
        1e-9,
    )


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_weighted_fit_equals_the_fit_of_the_manually_scaled_data(
    data, cov_type
):
    weighted = _fit(data, cov_type, weight="w")
    manual = _fit_scaled(data, cov_type)
    for name, value in weighted.params.items():
        scaled_name = {"const": "c_s"}.get(name, name + "_s")
        _assert_close(manual.params[scaled_name], value, 1e-11, name)
        _assert_close(
            manual.std_errors[scaled_name],
            weighted.std_errors[name],
            1e-11,
            name,
        )
    _assert_close(manual.overid_statistic, weighted.overid_statistic, 1e-10)
    _assert_close(
        manual.wu_hausman_statistic, weighted.wu_hausman_statistic, 1e-10
    )
    _assert_close(
        manual.weak_instrument_f_statistics["q1_s"],
        weighted.weak_instrument_f_statistics["q1"],
        1e-10,
    )
    # 事後診断も、`fit()`と同じ重みの入力を作り直して計算する。
    _assert_close(
        manual.cragg_donald().statistic,
        weighted.cragg_donald().statistic,
        1e-10,
    )
    _assert_close(
        manual.kleibergen_paap().rk_lm_statistic,
        weighted.kleibergen_paap().rk_lm_statistic,
        1e-10,
    )
    _assert_close(
        manual.effective_f().statistic, weighted.effective_f().statistic, 1e-10
    )


@pytest.mark.parametrize("estimator", ["2sls", "liml"])
@pytest.mark.parametrize(("kernel", "bandwidth"), [("parzen", 3), ("qs", 2.5)])
def test_weighted_hac_kernel_fit_equals_the_fit_of_the_manually_scaled_data(
    data, estimator, kernel, bandwidth
):
    options = {
        "estimator": estimator,
        "hac_time": ROW_TIME,
        "hac_kernel": kernel,
        "hac_bandwidth": bandwidth,
    }
    timed = with_row_time(data)
    weighted = _fit(timed, "hac", weight="w", **options)
    manual = _fit_scaled(timed, "hac", **options)
    assert weighted.hac_kernel_used == manual.hac_kernel_used == kernel
    for name, value in weighted.params.items():
        scaled_name = {"const": "c_s"}.get(name, name + "_s")
        _assert_close(manual.params[scaled_name], value, 1e-11, name)
        _assert_close(
            manual.std_errors[scaled_name],
            weighted.std_errors[name],
            1e-10,
            name,
        )
    _assert_close(
        manual.wu_hausman_statistic, weighted.wu_hausman_statistic, 1e-10
    )
    _assert_close(
        manual.kleibergen_paap().rk_wald_f,
        weighted.kleibergen_paap().rk_wald_f,
        1e-10,
    )
    if estimator == "2sls":
        _assert_close(
            manual.overid_statistic, weighted.overid_statistic, 1e-10
        )


def test_residuals_are_on_the_original_scale_and_r_squared_is_weighted(data):
    result = _fit(data, weight="w")
    p = result.params
    fitted = (
        p["const"]
        + p["x1"] * data["x1"]
        + p["x2"] * data["x2"]
        + p["q1"] * data["q1"]
    )
    residuals = data["y"] - fitted
    np.testing.assert_allclose(
        result.residuals.to_numpy(),
        residuals.to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )
    w = data["w"].to_numpy()
    y = data["y"].to_numpy()
    sst = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    ssr = float(np.sum(w * residuals.to_numpy() ** 2))
    _assert_close(result.r_squared, 1 - ssr / sst, 1e-10)


def test_first_stage_is_the_wls_with_the_same_weight(data):
    result = _fit(data, "hc1", weight="w")
    first = result.first_stage()["q1"]
    assert isinstance(first, WLSResults)
    wls = WLS(
        data,
        "q1",
        [*X_EXOG, *INSTRUMENTS],
        "w",
        options=WLSOptions(cov_type="hc1"),
    ).fit()
    for name, value in wls.params.items():
        _assert_close(first.params[name], value, 1e-10, name)
        _assert_close(
            first.std_errors[name], wls.std_errors[name], 1e-10, name
        )
    for field in (
        "r_squared",
        "adj_r_squared",
        "log_likelihood",
        "aic",
        "bic",
    ):
        _assert_close(getattr(first, field), getattr(wls, field), 1e-10, field)
    np.testing.assert_allclose(
        first.residuals.to_numpy(),
        wls.residuals.to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


def test_first_stage_is_ols_without_a_weight(data):
    first = _fit(data).first_stage()["q1"]
    assert isinstance(first, OLSResults)


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_first_stage_of_a_weighted_fit_augments_the_training_data(
    data, cov_type
):
    """重みありの第一段階（`WLSResults`）の`augment()`は、`fit()`に渡したデータの全ての列を
    残し、同じ重みで`WLS`を直接当てはめた結果の`augment()`と一致する。"""
    first = _fit(data, cov_type, weight="w").first_stage()["q1"]
    augmented = first.augment()
    assert augmented.columns == [*data.columns, "residuals", "predicted"]
    assert augmented.select(data.columns).equals(data)
    assert augmented["residuals"].to_list() == first.residuals.to_list()

    direct = (
        WLS(
            data,
            "q1",
            [*X_EXOG, *INSTRUMENTS],
            "w",
            options=WLSOptions(cov_type=cov_type),
        )
        .fit()
        .augment()
    )
    assert direct.columns == augmented.columns
    for column in ("predicted", "residuals"):
        np.testing.assert_allclose(
            augmented[column].to_numpy(),
            direct[column].to_numpy(),
            rtol=1e-10,
            atol=1e-12,
            err_msg=column,
        )


@pytest.mark.parametrize("weight", [None, "w"])
@pytest.mark.parametrize(
    ("cov_type", "interval"),
    [
        ("classical", "confidence"),
        ("classical", "prediction"),
        ("hc1", "confidence"),
    ],
)
def test_first_stage_intervals_match_the_direct_regression(
    data, cov_type, interval, weight
):
    """第一段階の結果の`augment(interval=...)`は、同じ列（重みありは同じ重み）で直接当てはめた
    `OLS`/`WLS`の区間と一致する。重みありの第一段階は、結果の組み立てが直接の`WLS`と別の経路。"""
    first = _fit(data, cov_type, weight=weight).first_stage()["q1"]
    regressors = [*X_EXOG, *INSTRUMENTS]
    if weight is None:
        options = OLSOptions(cov_type=cov_type)
        direct = OLS(data, "q1", regressors, options=options).fit()
    else:
        options = WLSOptions(cov_type=cov_type)
        direct = WLS(data, "q1", regressors, weight, options=options).fit()
    ours = first.augment(interval=interval)
    expected = direct.augment(interval=interval)
    assert ours.columns == expected.columns
    for column in ("lower", "upper"):
        np.testing.assert_allclose(
            ours[column].to_numpy(),
            expected[column].to_numpy(),
            rtol=1e-10,
            atol=1e-12,
            err_msg=column,
        )


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_first_stage_diagnostics_match_the_direct_wls(data, cov_type):
    """重みありの第一段階（`WLSResults`）は元データと重みの列名を持つので、事後診断6種が、同じ重みで
    `WLS`を直接当てはめた結果の診断と一致する（診断は`cov_type`に依らない）。"""
    frame = data.with_columns(t=pl.int_range(pl.len()))
    first = _fit(frame, cov_type, weight="w").first_stage()["q1"]
    direct = WLS(frame, "q1", [*X_EXOG, *INSTRUMENTS], "w").fit()
    for label, call in (
        ("white", lambda r: r.white_test()),
        ("breusch_pagan", lambda r: r.breusch_pagan_test()),
        ("breusch_godfrey", lambda r: r.breusch_godfrey_test("t", 2)),
        ("jarque_bera", lambda r: r.jarque_bera_test()),
        ("reset", lambda r: r.reset_test()),
        ("durbin_watson", lambda r: r.durbin_watson_test("t")),
    ):
        ours, expected = call(first).to_dict(), call(direct).to_dict()
        assert ours.keys() == expected.keys(), label
        for key, value in expected.items():
            if isinstance(value, float):
                assert_close(
                    ours[key],
                    value,
                    f"{label}/{key}",
                    **FIRST_STAGE_DIAGNOSTICS,
                )
            else:
                assert ours[key] == value, f"{label}/{key}"


def test_weighted_result_and_its_first_stage_survive_pickle(data):
    result = _fit(data, "hc1", weight="w")
    restored = pickle.loads(pickle.dumps(result))
    assert restored.params == result.params
    first = restored.first_stage()["q1"]
    assert isinstance(first, WLSResults)
    assert first.r_squared == result.first_stage()["q1"].r_squared
    assert restored.cragg_donald().statistic == result.cragg_donald().statistic


def test_weight_may_be_one_of_the_regressors(data):
    result = IV(
        data,
        "y",
        [*X_EXOG, "w"],
        X_ENDOG,
        INSTRUMENTS,
        options=IVOptions(weight="w"),
    ).fit()
    assert "w" in result.params


def test_weight_equal_to_y_is_rejected(data):
    with raises_error(ErrorCode.ROLE_COLUMN_OVERLAP, column="y"):
        _fit(data, weight="y")


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_weight_is_rejected(data, bad):
    n = data.height
    frame = data.with_columns(
        pl.Series("w", [1.0] * (n - 1) + [bad]),
    )
    with raises_error(
        ErrorCode.WEIGHT_NOT_POSITIVE,
        column="w",
        argument="weight",
        data_argument="data",
        row=n - 1,
        value=bad,
    ):
        _fit(frame, weight="w")


def test_nan_weight_is_rejected(data):
    n = data.height
    frame = data.with_columns(pl.Series("w", [1.0] * (n - 1) + [float("nan")]))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="w"):
        _fit(frame, weight="w")


def test_unknown_weight_column_is_rejected(data):
    with raises_error(ErrorCode.COLUMN_NOT_FOUND, column="nope"):
        _fit(data, weight="nope")


@pytest.mark.parametrize("gmm_type", [None, "one_step", "iterated"])
def test_weight_with_gmm_is_rejected(data, gmm_type):
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="weight",
        condition='estimator in ("2sls", "liml", "kclass")',
    ):
        _fit(data, estimator="gmm", gmm_type=gmm_type, weight="w")


def test_c_stat_is_rejected_for_a_weighted_fit(data):
    result = _fit(data, weight="w")
    with raises_error(ErrorCode.C_STATISTIC_WEIGHT_NOT_SUPPORTED):
        result.c_stat(variables=["q1"])


@pytest.mark.parametrize("factor", [1e-8, 1e8])
def test_extreme_constant_factors_of_the_weights_change_nothing(data, factor):
    base = _fit(data, "hc1", weight="w")
    scaled = _fit(
        data.with_columns((pl.col("w") * factor).alias("w2")),
        "hc1",
        weight="w2",
    )
    for name, value in base.params.items():
        _assert_close(scaled.params[name], value, 1e-8, name)
        _assert_close(
            scaled.std_errors[name], base.std_errors[name], 1e-8, name
        )
    _assert_close(scaled.r_squared, base.r_squared, 1e-8)
    _assert_close(scaled.wald_statistic, base.wald_statistic, 1e-7)
    _assert_close(scaled.overid_statistic, base.overid_statistic, 1e-7)
    _assert_close(
        scaled.cragg_donald().statistic, base.cragg_donald().statistic, 1e-7
    )


def test_a_wide_spread_of_weights_matches_the_manually_scaled_fit(data):
    # 最大と最小の重みの比が約1e9。スケール後のデータの条件が悪くても、手で`sqrt(w)`倍した
    # データの2SLSと同じ行列を解くので、同じ値になる。
    spread = data.with_columns(
        pl.Series("w", np.exp(np.linspace(-10.0, 10.0, data.height))),
    )
    weighted = _fit(spread, weight="w")
    manual = _fit_scaled(spread)
    for name, value in weighted.params.items():
        scaled_name = {"const": "c_s"}.get(name, name + "_s")
        _assert_close(manual.params[scaled_name], value, 1e-8, name)
        _assert_close(
            manual.std_errors[scaled_name],
            weighted.std_errors[name],
            1e-8,
            name,
        )


def test_infinite_weight_is_rejected(data):
    n = data.height
    frame = data.with_columns(pl.Series("w", [1.0] * (n - 1) + [float("inf")]))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="w"):
        _fit(frame, weight="w")


def test_null_weight_is_rejected(data):
    n = data.height
    frame = data.with_columns(pl.Series("w", [1.0] * (n - 1) + [None]))
    with raises_error(ErrorCode.COLUMN_CONTAINS_NULL, column="w"):
        _fit(frame, weight="w")


def test_non_numeric_weight_is_rejected(data):
    frame = data.with_columns(pl.Series("w", ["a", "b"] * (data.height // 2)))
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="w"):
        _fit(frame, weight="w")


def test_first_stage_overall_f_equals_the_wls_f(data):
    first = _fit(data, "hc1", weight="w").first_stage()["q1"]
    wls = WLS(
        data,
        "q1",
        [*X_EXOG, *INSTRUMENTS],
        "w",
        options=WLSOptions(cov_type="hc1"),
    ).fit()
    assert first.f_statistic is not None
    _assert_close(first.f_statistic, wls.f_statistic, 1e-10, "f_statistic")
    _assert_close(first.f_p_value, wls.f_p_value, 1e-10, "f_p_value")
    assert (first.f_df_num, first.f_df_denom) == (wls.f_df_num, wls.f_df_denom)
    assert first.df_resid == wls.df_resid


def test_weighted_first_stage_predicts_without_a_weight_column(data):
    first = _fit(data, weight="w").first_stage()["q1"]
    new_data = data.select([*X_EXOG, *INSTRUMENTS]).head(5)
    predicted = first.predict(new_data=new_data)
    p = first.params
    expected = p["const"] + sum(
        p[c] * new_data[c] for c in [*X_EXOG, *INSTRUMENTS]
    )
    np.testing.assert_allclose(
        predicted.to_numpy(), expected.to_numpy(), rtol=1e-12, atol=1e-12
    )


def test_smallest_weighted_sample_and_one_observation_fewer(data):
    # x_exogなし・切片あり・内生変数1個・操作変数1個なら、構造方程式は3係数ではなく2係数
    # （`const`・`q1`）、第一段階は2係数で、n=3が最小（残差の自由度が1）。
    tiny = data.select(["y", "q1", "z1", "w"]).head(3)

    def fit(frame: pl.DataFrame):
        return IV(
            frame, "y", [], ["q1"], ["z1"], options=IVOptions(weight="w")
        ).fit()

    assert fit(tiny).df_resid == 1
    with raises_error(ErrorCode.INSUFFICIENT_OBSERVATIONS):
        fit(tiny.head(2))
