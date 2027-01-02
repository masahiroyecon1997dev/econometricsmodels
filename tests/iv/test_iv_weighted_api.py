"""重み付き2SLS（`IVOptions.weight`）の挙動のテスト。

リファレンス値との照合は`test_iv_weighted_crosscheck.py`。ここでは、重み付き2SLSの定義
（`sqrt(w)`倍したデータへの2SLS）から導かれる性質を、外部の値に頼らず確かめる。

- 重みが全て1なら重みなしと一致する。
- 重みの定数倍で結果が変わらない。
- `sqrt(w)`倍したデータ（定数項は`sqrt(w)`の列、`include_intercept=False`）の2SLSと、
  係数・標準誤差・診断（事後診断を含む）が一致する。
- `residuals`は元の尺度、`first_stage`は同じ重みのWLSと一致する`WLSResults`。

入力の検証・GMMとの併用・C統計量の拒否は`test_iv_weighted_validation.py`。
"""

from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close, indexed
from _hac_helpers import ROW_TIME, with_row_time
from _iv_weighted_helpers import (
    INSTRUMENTS,
    X_ENDOG,
    X_EXOG,
    fit_weighted_iv,
    weighted_iv_data,
)
from _tolerances import TOLERANCES
from econometricsmodels import (
    IV,
    OLS,
    WLS,
    IVOptions,
    OLSOptions,
    OLSResults,
    WLSOptions,
    WLSResults,
)

COV_TYPES = ["classical", "hc0", "hc1"]
FIRST_STAGE_DIAGNOSTICS = TOLERANCES["iv_first_stage_diagnostics"]
_TOL = TOLERANCES["iv_weighted_api"]
# 本実装内の不変条件。p値は裾で小さくなるので、絶対誤差の下限を付けない。
close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
close_dict = partial(assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
close_p = partial(assert_close, rtol=_TOL["rtol"], atol=0.0)
# 推定した係数から手で組み直した値との比較。
close_hand = partial(assert_close, rtol=_TOL["rtol_hand"], atol=_TOL["atol"])
close_hand_dict = partial(
    assert_dict_close, rtol=_TOL["rtol_hand"], atol=_TOL["atol"]
)


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    return weighted_iv_data()


# ── 重みの定義から導かれる一致 ────────────────────────────────────────


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_unit_weights_equal_the_unweighted_fit(data, cov_type):
    plain = fit_weighted_iv(data, cov_type)
    unit = fit_weighted_iv(data, cov_type, weight="ones")
    for name, value in plain.params.items():
        close(unit.params[name], value, name)
        close(unit.std_errors[name], plain.std_errors[name], name)
    close(unit.r_squared, plain.r_squared, "r_squared")
    close(unit.wald_statistic, plain.wald_statistic, "wald_statistic")
    close(unit.overid_statistic, plain.overid_statistic, "overid_statistic")
    close(
        unit.wu_hausman_statistic,
        plain.wu_hausman_statistic,
        "wu_hausman_statistic",
    )
    close_dict(indexed(unit.residuals), indexed(plain.residuals), "residuals")
    close(
        unit.cragg_donald().statistic,
        plain.cragg_donald().statistic,
        "cragg_donald().statistic",
    )


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_a_constant_factor_of_the_weights_changes_nothing(data, cov_type):
    base = fit_weighted_iv(data, cov_type, weight="w")
    scaled = fit_weighted_iv(
        data.with_columns((pl.col("w") * 250.0).alias("w2")),
        cov_type,
        weight="w2",
    )
    for name, value in base.params.items():
        close(scaled.params[name], value, name)
        close(scaled.std_errors[name], base.std_errors[name], name)
    close(scaled.r_squared, base.r_squared, "r_squared")
    close(scaled.wald_statistic, base.wald_statistic, "wald_statistic")
    close(scaled.overid_statistic, base.overid_statistic, "overid_statistic")
    close(
        scaled.wu_hausman_statistic,
        base.wu_hausman_statistic,
        "wu_hausman_statistic",
    )
    close(
        scaled.cragg_donald().statistic,
        base.cragg_donald().statistic,
        "cragg_donald().statistic",
    )
    close(
        scaled.weak_instrument_f_statistics["q1"],
        base.weak_instrument_f_statistics["q1"],
        "weak_instrument_f_statistics['q1']",
    )


@pytest.mark.parametrize("factor", [1e-8, 1e8])
def test_extreme_constant_factors_of_the_weights_change_nothing(data, factor):
    base = fit_weighted_iv(data, "hc1", weight="w")
    scaled = fit_weighted_iv(
        data.with_columns((pl.col("w") * factor).alias("w2")),
        "hc1",
        weight="w2",
    )
    for name, value in base.params.items():
        close(scaled.params[name], value, name)
        close(scaled.std_errors[name], base.std_errors[name], name)
    close(scaled.r_squared, base.r_squared, "r_squared")
    close(scaled.wald_statistic, base.wald_statistic, "wald_statistic")
    close(scaled.overid_statistic, base.overid_statistic, "overid_statistic")
    close(
        scaled.cragg_donald().statistic,
        base.cragg_donald().statistic,
        "cragg_donald().statistic",
    )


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


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_weighted_fit_equals_the_fit_of_the_manually_scaled_data(
    data, cov_type
):
    weighted = fit_weighted_iv(data, cov_type, weight="w")
    manual = _fit_scaled(data, cov_type)
    for name, value in weighted.params.items():
        scaled_name = {"const": "c_s"}.get(name, name + "_s")
        close(manual.params[scaled_name], value, name)
        close(manual.std_errors[scaled_name], weighted.std_errors[name], name)
    close(
        manual.overid_statistic, weighted.overid_statistic, "overid_statistic"
    )
    close(
        manual.wu_hausman_statistic,
        weighted.wu_hausman_statistic,
        "wu_hausman_statistic",
    )
    close(
        manual.weak_instrument_f_statistics["q1_s"],
        weighted.weak_instrument_f_statistics["q1"],
        "weak_instrument_f_statistics['q1_s']",
    )
    # 事後診断も、`fit()`と同じ重みの入力を作り直して計算する。
    close(
        manual.cragg_donald().statistic,
        weighted.cragg_donald().statistic,
        "cragg_donald().statistic",
    )
    close(
        manual.kleibergen_paap().rk_lm_statistic,
        weighted.kleibergen_paap().rk_lm_statistic,
        "kleibergen_paap().rk_lm_statistic",
    )
    close(
        manual.effective_f().statistic,
        weighted.effective_f().statistic,
        "effective_f().statistic",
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
    weighted = fit_weighted_iv(timed, "hac", weight="w", **options)
    manual = _fit_scaled(timed, "hac", **options)
    assert weighted.hac_kernel_used == manual.hac_kernel_used == kernel
    for name, value in weighted.params.items():
        scaled_name = {"const": "c_s"}.get(name, name + "_s")
        close(manual.params[scaled_name], value, name)
        close(manual.std_errors[scaled_name], weighted.std_errors[name], name)
    close(
        manual.wu_hausman_statistic,
        weighted.wu_hausman_statistic,
        "wu_hausman_statistic",
    )
    close(
        manual.kleibergen_paap().rk_wald_f,
        weighted.kleibergen_paap().rk_wald_f,
        "kleibergen_paap().rk_wald_f",
    )
    if estimator == "2sls":
        close(
            manual.overid_statistic,
            weighted.overid_statistic,
            "overid_statistic",
        )


def test_a_wide_spread_of_weights_matches_the_manually_scaled_fit(data):
    # 最大と最小の重みの比が約1e9。スケール後のデータの条件が悪くても、手で`sqrt(w)`倍した
    # データの2SLSと同じ行列を解くので、同じ値になる。
    spread = data.with_columns(
        pl.Series("w", np.exp(np.linspace(-10.0, 10.0, data.height))),
    )
    weighted = fit_weighted_iv(spread, weight="w")
    manual = _fit_scaled(spread)
    for name, value in weighted.params.items():
        scaled_name = {"const": "c_s"}.get(name, name + "_s")
        close(manual.params[scaled_name], value, name)
        close(manual.std_errors[scaled_name], weighted.std_errors[name], name)


def test_residuals_are_on_the_original_scale_and_r_squared_is_weighted(data):
    result = fit_weighted_iv(data, weight="w")
    p = result.params
    fitted = (
        p["const"]
        + p["x1"] * data["x1"]
        + p["x2"] * data["x2"]
        + p["q1"] * data["q1"]
    )
    residuals = data["y"] - fitted
    close_hand_dict(indexed(result.residuals), indexed(residuals), "residuals")
    w = data["w"].to_numpy()
    y = data["y"].to_numpy()
    sst = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    ssr = float(np.sum(w * residuals.to_numpy() ** 2))
    close_hand(result.r_squared, 1 - ssr / sst, "r_squared")


# ── 第一段階 ──────────────────────────────────────────────────────────


def test_first_stage_is_the_wls_with_the_same_weight(data):
    result = fit_weighted_iv(data, "hc1", weight="w")
    first = result.first_stage["q1"]
    assert isinstance(first, WLSResults)
    wls = WLS(
        data,
        "q1",
        [*X_EXOG, *INSTRUMENTS],
        "w",
        options=WLSOptions(cov_type="hc1"),
    ).fit()
    for name, value in wls.params.items():
        close(first.params[name], value, name)
        close(first.std_errors[name], wls.std_errors[name], name)
    for field in (
        "r_squared",
        "adj_r_squared",
        "log_likelihood",
        "aic",
        "bic",
    ):
        close(getattr(first, field), getattr(wls, field), field)
    close_dict(indexed(first.residuals), indexed(wls.residuals), "residuals")


def test_first_stage_is_ols_without_a_weight(data):
    first = fit_weighted_iv(data).first_stage["q1"]
    assert isinstance(first, OLSResults)


def test_first_stage_overall_f_equals_the_wls_f(data):
    first = fit_weighted_iv(data, "hc1", weight="w").first_stage["q1"]
    wls = WLS(
        data,
        "q1",
        [*X_EXOG, *INSTRUMENTS],
        "w",
        options=WLSOptions(cov_type="hc1"),
    ).fit()
    assert first.f_statistic is not None
    close(first.f_statistic, wls.f_statistic, "f_statistic")
    close_p(first.f_p_value, wls.f_p_value, "f_p_value")
    assert (first.f_df_num, first.f_df_denom) == (wls.f_df_num, wls.f_df_denom)
    assert first.df_resid == wls.df_resid


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_first_stage_of_a_weighted_fit_augments_the_training_data(
    data, cov_type
):
    """重みありの第一段階（`WLSResults`）の`augment()`は、`fit()`に渡したデータの全ての列を
    残し、同じ重みで`WLS`を直接当てはめた結果の`augment()`と一致する。"""
    first = fit_weighted_iv(data, cov_type, weight="w").first_stage["q1"]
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
        close_dict(indexed(augmented[column]), indexed(direct[column]), column)


def test_weighted_first_stage_predicts_without_a_weight_column(data):
    first = fit_weighted_iv(data, weight="w").first_stage["q1"]
    new_data = data.select([*X_EXOG, *INSTRUMENTS]).head(5)
    predicted = first.predict(new_data=new_data)
    p = first.params
    expected = p["const"] + sum(
        p[c] * new_data[c] for c in [*X_EXOG, *INSTRUMENTS]
    )
    close_hand_dict(indexed(predicted), indexed(expected), "predicted")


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
    first = fit_weighted_iv(data, cov_type, weight=weight).first_stage["q1"]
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
        close_dict(indexed(ours[column]), indexed(expected[column]), column)


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_first_stage_diagnostics_match_the_direct_wls(data, cov_type):
    """重みありの第一段階（`WLSResults`）は元データと重みの列名を持つので、事後診断6種が、同じ重みで
    `WLS`を直接当てはめた結果の診断と一致する（診断は`cov_type`に依らない）。"""
    frame = data.with_columns(t=pl.int_range(pl.len()))
    first = fit_weighted_iv(frame, cov_type, weight="w").first_stage["q1"]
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


# ── pickle ──────────────────────────────────────────────────────


def test_weighted_result_and_its_first_stage_survive_pickle(data):
    result = fit_weighted_iv(data, "hc1", weight="w")
    restored = pickle.loads(pickle.dumps(result))
    assert restored.params == result.params
    first = restored.first_stage["q1"]
    assert isinstance(first, WLSResults)
    assert first.r_squared == result.first_stage["q1"].r_squared
    assert restored.cragg_donald().statistic == result.cragg_donald().statistic
