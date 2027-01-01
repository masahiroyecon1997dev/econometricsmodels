"""LIML・Fuller・k-class（`estimator="liml"`・`"kclass"`）の構造・不変条件・診断・エラー。

参照実装との数値照合は`test_iv_k_class_reference.py`（linearmodels）・
`test_iv_k_class_crosscheck.py`（R `ivreg2r`）。
"""

from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_dict_differs,
)
from _constants import DATA_DIR
from _errors import raises_error
from _hac_helpers import ROW_TIME, hac_time_for
from _helpers import with_cluster_groups
from _iv_helpers import our_fit
from _tolerances import TOLERANCES
from econometricsmodels import OLS, IVOptions, OLSOptions
from econometricsmodels.error_codes import ErrorCode

from benchmark.iv.constants import IV_COV_TYPES

_TOL = TOLERANCES["iv_k_class"]
_assert_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_assert_dict_close = partial(
    assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"]
)

_LIML = {"estimator": "liml"}
_FULLER = {"estimator": "liml", "fuller_alpha": 1.0}
_KCLASS = {"estimator": "kclass", "kappa": 0.5}


def _options(base: dict, cov_type: str = "classical", **kwargs) -> IVOptions:
    cluster = {"cluster": "cluster_group"} if cov_type == "cluster" else {}
    return IVOptions(
        **base,
        cov_type=cov_type,
        **cluster,
        **hac_time_for(cov_type),
        **kwargs,
    )


@pytest.fixture(scope="module")
def data(iv_dataset) -> pl.DataFrame:
    return with_cluster_groups(iv_dataset, 10)


def _assert_same_fit(res, ref, label: str) -> None:
    _assert_dict_close(res.params, ref.params, f"{label}/params")
    _assert_dict_close(res.std_errors, ref.std_errors, f"{label}/std_errors")
    assert_cov_params_close(
        res.cov_params, ref.cov_params, label, rtol=_TOL["rtol"]
    )
    _assert_dict_close(res.p_values, ref.p_values, f"{label}/p_values")
    _assert_close(
        res.wald_statistic, ref.wald_statistic, f"{label}/wald_statistic"
    )
    assert res.stat_dist == ref.stat_dist, label
    assert res.stat_df == ref.stat_df, label


# ── 成功パス・結果型 ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("base", "overid_test"),
    [(_LIML, "sargan"), (_FULLER, "sargan"), (_KCLASS, None)],
    ids=["liml", "fuller", "kclass"],
)
def test_result_metadata(data, base, overid_test):
    res = our_fit(data, options=IVOptions(**base))

    assert res.estimator == base["estimator"]
    assert res.converged
    assert res.n_iter == 1
    assert res.stat_dist == "t"
    assert res.stat_df == res.df_resid
    assert res.wald_dist == "f"
    assert res.gmm_type is None
    assert res.gmm_weight_type is None
    assert res.windmeijer is False
    assert res.overid_test == overid_test


@pytest.mark.parametrize("cov_type", ["hc0", "cluster", "hac"])
def test_robust_overidentification_test_is_hansen_j(data, cov_type):
    res = our_fit(data, options=_options(_LIML, cov_type))

    assert res.overid_test == "hansen_j"


def test_kappa_of_each_estimator(data):
    liml = our_fit(data, options=IVOptions(**_LIML))
    fuller = our_fit(data, options=IVOptions(**_FULLER))
    # `l`は`const`・`x1`・`z1`・`z2`の4列。
    n_minus_l = data.height - 4

    assert liml.kappa > 1.0
    _assert_close(fuller.kappa, liml.kappa - 1.0 / n_minus_l, "fuller/kappa")
    assert our_fit(data, options=IVOptions(**_KCLASS)).kappa == 0.5
    assert our_fit(data).kappa is None
    assert our_fit(data, options=IVOptions(estimator="gmm")).kappa is None


# ── 2SLS・OLS・GMMとの不変条件 ────────────────────────────────────────


@pytest.mark.parametrize("cov_type", IV_COV_TYPES)
def test_kclass_with_the_liml_kappa_equals_liml(data, cov_type):
    liml = our_fit(data, options=_options(_LIML, cov_type))
    base = {"estimator": "kclass", "kappa": liml.kappa}

    res = our_fit(data, options=_options(base, cov_type))

    _assert_same_fit(res, liml, cov_type)


@pytest.mark.parametrize("cov_type", IV_COV_TYPES)
def test_kappa_one_equals_2sls(data, cov_type):
    base = {"estimator": "kclass", "kappa": 1.0}
    res = our_fit(data, options=_options(base, cov_type))
    two_sls = our_fit(data, options=_options({}, cov_type))

    _assert_same_fit(res, two_sls, cov_type)


@pytest.mark.parametrize("cov_type", IV_COV_TYPES)
@pytest.mark.parametrize("dataset", ["just_identified", "df1"])
def test_just_identified_liml_equals_2sls(dataset, cov_type):
    """丁度識別はκ = 1で2SLSになる。`df1`（n=3）は参照実装がLIMLを計算できないので、
    この照合が値の確認を兼ねる。"""
    if dataset == "df1":
        if cov_type == "cluster":
            frame = with_cluster_groups(
                pl.read_csv(DATA_DIR / "iv_baseline_df1.csv"), 2
            )
        else:
            frame = pl.read_csv(DATA_DIR / "iv_baseline_df1.csv")
        columns = {"x_exog": [], "instruments": ["z1"]}
    else:
        frame = with_cluster_groups(
            pl.read_csv(DATA_DIR / "iv_baseline.csv"), 10
        )
        columns = {"instruments": ["z1"]}

    liml = our_fit(frame, **columns, options=_options(_LIML, cov_type))
    two_sls = our_fit(frame, **columns, options=_options({}, cov_type))

    assert liml.kappa == 1.0
    assert liml.overid_statistic is None
    _assert_same_fit(liml, two_sls, f"{dataset}/{cov_type}")


def test_kappa_zero_equals_ols_except_the_robust_standard_errors(data):
    base = {"estimator": "kclass", "kappa": 0.0}

    def ols(cov_type):
        return OLS(
            data,
            y="y",
            x=["x1", "endog1"],
            options=OLSOptions(cov_type=cov_type),
        ).fit()

    classical = our_fit(data, options=_options(base))
    _assert_dict_close(classical.params, ols("classical").params, "params")
    _assert_dict_close(
        classical.std_errors, ols("classical").std_errors, "std_errors"
    )
    # robust系はスコアに第一段階の当てはめ値を使うので、OLSとは一致しない。
    assert_dict_differs(
        our_fit(data, options=_options(base, "hc1")).std_errors,
        ols("hc1").std_errors,
        "hc1/std_errors",
        keys=["endog1"],
        min_rel=_TOL["min_rel_robust_vs_ols"],
    )


def test_liml_coefficients_equal_cue_with_the_classical_weight(data):
    liml = our_fit(data, options=IVOptions(**_LIML))
    cue = our_fit(data, options=IVOptions(estimator="gmm", gmm_type="cue"))

    _assert_dict_close(cue.params, liml.params, "cue/params")


# ── HC2・HC3（参照実装が無い） ────────────────────────────────────────


@pytest.mark.parametrize("weighted", [False, True], ids=["", "weighted"])
@pytest.mark.parametrize("cov_type", ["hc2", "hc3"])
@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
def test_hc2_and_hc3_match_an_independent_numpy_computation(
    data, base, cov_type, weighted
):
    """レバレッジは第二段階の射影行列`X̂(X̂'X̂)⁻¹X̂'`の対角、breadはk-classの`H⁻¹`。
    重みは全ての列（定数項を含む）に`√w`を掛けた同じ計算。"""
    n = data.height
    weights = 1.0 + (np.arange(n) % 4) if weighted else np.ones(n)
    kwargs = {"weight": "w"} if weighted else {}
    res = our_fit(
        data.with_columns(pl.Series("w", weights)),
        options=_options(base, cov_type, **kwargs),
    )
    root = np.sqrt(weights)[:, None]
    ones = np.ones(n)
    x = root * np.column_stack([ones, data["x1"], data["endog1"]])
    z = root * np.column_stack([ones, data["x1"], data["z1"], data["z2"]])
    y = root[:, 0] * data["y"].to_numpy()
    x_hat = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    first_stage_residuals = x - x_hat
    h = x_hat.T @ x_hat - (res.kappa - 1.0) * (
        first_stage_residuals.T @ first_stage_residuals
    )
    beta = np.linalg.solve(h, (x - res.kappa * first_stage_residuals).T @ y)
    e = y - x @ beta
    leverage = np.einsum(
        "ij,ij->i", x_hat @ np.linalg.inv(x_hat.T @ x_hat), x_hat
    )
    power = 1.0 if cov_type == "hc2" else 2.0
    scores = x_hat * (e / (1.0 - leverage) ** (power / 2.0))[:, None]
    cov = np.linalg.solve(h, np.linalg.solve(h, scores.T @ scores).T)

    names = ["const", "x1", "endog1"]
    _assert_dict_close(
        res.params, dict(zip(names, beta, strict=True)), f"{cov_type}/params"
    )
    _assert_dict_close(
        res.std_errors,
        dict(zip(names, np.sqrt(np.diag(cov)), strict=True)),
        f"{cov_type}/std_errors",
    )
    assert_cov_params_close(
        res.cov_params,
        {
            row: dict(zip(names, map(float, values), strict=True))
            for row, values in zip(names, cov, strict=True)
        },
        cov_type,
        rtol=_TOL["rtol"],
    )


# ── 重み ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
def test_weights_do_not_depend_on_their_scale(data, base):
    weights = 1.0 + (np.arange(data.height) % 4)
    frame = data.with_columns(
        pl.Series("w", weights), pl.Series("w10", 10.0 * weights)
    )

    res = our_fit(frame, options=_options(base, "hc1", weight="w"))
    scaled = our_fit(frame, options=_options(base, "hc1", weight="w10"))

    _assert_same_fit(scaled, res, "weight_scale")
    _assert_close(scaled.kappa, res.kappa, "weight_scale/kappa")


# ── 第一段階と事後診断 ────────────────────────────────────────────────


@pytest.fixture(
    scope="module", params=[_LIML, _KCLASS], ids=["liml", "kclass"]
)
def diagnostic_pair(request, data):
    return (
        our_fit(data, options=_options(request.param, "hc1")),
        our_fit(data, options=_options({}, "hc1")),
    )


def test_diagnostics_that_do_not_depend_on_the_estimator(diagnostic_pair):
    res, two_sls = diagnostic_pair

    assert res.wu_hausman_statistic == two_sls.wu_hausman_statistic
    assert res.wu_hausman_p_value == two_sls.wu_hausman_p_value
    assert (
        res.weak_instrument_f_statistics
        == two_sls.weak_instrument_f_statistics
    )
    assert res.first_stage["endog1"].params == (
        two_sls.first_stage["endog1"].params
    )
    assert res.kleibergen_paap() == two_sls.kleibergen_paap()
    assert res.c_stat(variables=["endog1"]) == two_sls.c_stat(
        variables=["endog1"]
    )


def test_stock_yogo_critical_values_are_not_reported(diagnostic_pair):
    """臨界値の表は2SLS用なので、統計量だけを返す。"""
    res, two_sls = diagnostic_pair
    cd = res.cragg_donald()

    assert cd.statistic == two_sls.cragg_donald().statistic
    assert cd.tsls_bias_critical_values is None
    assert cd.tsls_size_critical_values is None
    assert two_sls.cragg_donald().tsls_size_critical_values is not None


def test_effective_f_critical_values_are_not_reported(diagnostic_pair):
    res, two_sls = diagnostic_pair
    effective = res.effective_f()

    assert effective.statistic == two_sls.effective_f().statistic
    assert effective.simplified_critical_values is None
    assert effective.critical_values is None
    assert effective.bias_bound is None
    assert two_sls.effective_f().simplified_critical_values is not None


# ── pickle ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
def test_pickled_result_keeps_kappa_and_drops_critical_values(data, base):
    res = our_fit(data, options=IVOptions(**base))

    restored = pickle.loads(pickle.dumps(res))

    assert restored.kappa == res.kappa
    assert restored.estimator == res.estimator
    assert restored.params == res.params
    assert restored.cragg_donald() == res.cragg_donald()
    assert restored.cragg_donald().tsls_size_critical_values is None
    assert restored.effective_f() == res.effective_f()
    assert restored.effective_f().simplified_critical_values is None


# ── ValidationError（オプション） ─────────────────────────────────────


def test_kclass_requires_kappa(data):
    with raises_error(ErrorCode.KAPPA_REQUIRED):
        our_fit(data, options=IVOptions(estimator="kclass"))


@pytest.mark.parametrize("kappa", [-0.5, float("inf"), float("nan")])
def test_kappa_out_of_range_is_rejected(data, kappa):
    with raises_error(ErrorCode.KAPPA_OUT_OF_RANGE):
        our_fit(data, options=IVOptions(estimator="kclass", kappa=kappa))


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("inf"), float("nan")])
def test_fuller_alpha_that_is_not_positive_and_finite_is_rejected(data, alpha):
    with raises_error(ErrorCode.FULLER_ALPHA_NOT_POSITIVE_FINITE):
        our_fit(data, options=IVOptions(estimator="liml", fuller_alpha=alpha))


@pytest.mark.parametrize(
    ("options", "option"),
    [
        ({"estimator": "liml", "kappa": 1.0}, "kappa"),
        ({"estimator": "2sls", "kappa": 1.0}, "kappa"),
        ({"estimator": "gmm", "kappa": 1.0}, "kappa"),
        ({**_KCLASS, "fuller_alpha": 1.0}, "fuller_alpha"),
        ({"estimator": "2sls", "fuller_alpha": 1.0}, "fuller_alpha"),
        ({"estimator": "gmm", "fuller_alpha": 1.0}, "fuller_alpha"),
        ({**_LIML, "gmm_type": "two_step"}, "gmm_type"),
        ({**_LIML, "gmm_weight_type": "robust"}, "gmm_weight_type"),
        ({**_KCLASS, "gmm_max_iter": 10}, "gmm_max_iter"),
        ({**_LIML, "windmeijer": True}, "windmeijer"),
    ],
)
def test_options_the_estimator_does_not_use_are_rejected(
    data, options, option
):
    with raises_error(ErrorCode.OPTION_UNUSED, option=option):
        our_fit(data, options=IVOptions(**options))


@pytest.mark.parametrize("name", ["kappa", "fuller_alpha"])
@pytest.mark.parametrize("value", ["1", True])
def test_non_numeric_values_raise_type_error(name, value):
    with pytest.raises(TypeError, match=f"^{name} must be"):
        IVOptions(**{name: value})


# ── ComputationError ──────────────────────────────────────────────────


def test_kappa_that_makes_the_matrix_indefinite_is_rejected(data):
    with raises_error(ErrorCode.KAPPA_TOO_LARGE_FOR_DATA, kappa=1e6):
        our_fit(data, options=IVOptions(estimator="kclass", kappa=1e6))


def test_fuller_alpha_that_makes_kappa_negative_is_rejected(data):
    with raises_error(
        ErrorCode.FULLER_ALPHA_TOO_LARGE_FOR_DATA, value=1e6
    ) as info:
        our_fit(data, options=IVOptions(estimator="liml", fuller_alpha=1e6))
    upper = info.value.params["upper"]

    # 上限ちょうどは受け付け、kappaは0（丸め誤差の範囲）になる。
    options = IVOptions(estimator="liml", fuller_alpha=upper)
    assert 0.0 <= our_fit(data, options=options).kappa < 1e-12
    with raises_error(ErrorCode.FULLER_ALPHA_TOO_LARGE_FOR_DATA):
        options = IVOptions(estimator="liml", fuller_alpha=upper * 1.001)
        our_fit(data, options=options)


@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
def test_exact_structural_equation_is_a_perfect_fit(data, base):
    frame = data.with_columns(
        (1.0 + pl.col("x1") + 2.0 * pl.col("endog1")).alias("y")
    ).with_columns(pl.int_range(pl.len()).alias(ROW_TIME))

    with raises_error(ErrorCode.PERFECT_FIT):
        our_fit(frame, options=IVOptions(**base))


# 2SLSも同じ理由で失敗する、特異・ほぼ特異な入力。


@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
@pytest.mark.parametrize(
    ("columns", "stage"),
    [
        ({"instruments": ["z1", "z_copy"]}, "FIRST_STAGE"),
        ({"x_exog": ["x1", "x_copy"]}, "FIRST_STAGE"),
    ],
    ids=["instruments", "x_exog"],
)
def test_collinear_columns_are_rejected(data, base, columns, stage):
    frame = data.with_columns(
        (2.0 * pl.col("z1")).alias("z_copy"),
        (2.0 * pl.col("x1")).alias("x_copy"),
    )

    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR, stage=stage):
        our_fit(frame, **columns, options=IVOptions(**base))


@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
def test_endogenous_variable_that_the_instruments_predict_exactly_is_rejected(
    data, base
):
    frame = data.with_columns((pl.col("z1") + pl.col("x1")).alias("exact"))

    with raises_error(ErrorCode.PERFECT_FIT, stage="FIRST_STAGE"):
        our_fit(frame, x_endog=["exact"], options=IVOptions(**base))


def _nearly_exact_outcome(data: pl.DataFrame, scale: float) -> pl.DataFrame:
    return data.with_columns(
        (
            1.0
            + pl.col("x1")
            + 2.0 * pl.col("endog1")
            + scale * pl.col("z2") * pl.col("z2")
        ).alias("y")
    )


def test_outcome_exact_up_to_rounding_is_a_perfect_fit(data):
    """残差が丸め誤差の範囲なら、2SLSと同じ`PERFECT_FIT`。"""
    frame = _nearly_exact_outcome(data, 1e-9)

    for base in (_LIML, {"estimator": "2sls"}):
        with raises_error(ErrorCode.PERFECT_FIT):
            our_fit(frame, options=IVOptions(**base))


def test_outcome_nearly_exact_in_the_regressors_has_no_liml_kappa(data):
    """`M_X1 [y, x_endog]`の列を揃えた条件数が上限を超える。2SLSは推定できる。"""
    frame = _nearly_exact_outcome(data, 5e-8)

    our_fit(frame)
    with raises_error(ErrorCode.MATRIX_NEAR_SINGULAR, matrix="K_CLASS_MOMENT"):
        our_fit(frame, options=IVOptions(**_LIML))


# ── 厳密な一次関係のあるデータ ────────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["classical", "hc1", "cluster"])
def test_liml_with_a_linear_identity_through_an_instrument(cov_type):
    """`endog1 + z1`を内生変数にすると`M_Z [y, x_endog]`が特異になるが、LIMLの最小値は定義でき、
    古典的な重みのCUEと係数が一致する（linearmodelsは計算できない）。"""
    frame = with_cluster_groups(
        pl.read_csv(DATA_DIR / "iv_baseline_multi_endog.csv"), 10
    ).with_columns((pl.col("endog1") + pl.col("z1")).alias("identity"))
    columns = {
        "x_endog": ["endog1", "identity"],
        "instruments": ["z1", "z2", "z3"],
    }

    liml = our_fit(frame, **columns, options=_options(_LIML, cov_type))
    cue = our_fit(
        frame, **columns, options=IVOptions(estimator="gmm", gmm_type="cue")
    )

    assert liml.kappa >= 1.0
    _assert_dict_close(cue.params, liml.params, "identity/params")
    assert all(se > 0.0 for se in liml.std_errors.values())


def test_overidentification_is_none_with_fewer_clusters_than_instruments(
    data,
):
    """`S`が必ず特異になる（2SLSと同じ）。"""
    frame = with_cluster_groups(data.drop("cluster_group"), 3)
    res = our_fit(frame, options=_options(_LIML, "cluster"))

    assert res.overid_statistic is None
    assert res.overid_test is None
    assert res.params


@pytest.mark.parametrize("cov_type", ["hc2", "hc3"])
@pytest.mark.parametrize("base", [_LIML, _KCLASS], ids=["liml", "kclass"])
def test_observation_with_leverage_one_is_rejected(data, base, cov_type):
    """1行だけが1のダミーは、その行にあてはまる。"""
    frame = data.with_columns(
        (pl.int_range(pl.len()) == 0).cast(pl.Float64).alias("dummy")
    )

    with raises_error(ErrorCode.UNIT_LEVERAGE_OBSERVATION):
        our_fit(
            frame,
            x_exog=["x1", "dummy"],
            options=_options(base, cov_type),
        )


# ── 列の単位 ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "base", [_LIML, _FULLER, _KCLASS], ids=["liml", "fuller", "kclass"]
)
def test_results_do_not_depend_on_the_units_of_the_columns(data, base):
    scaled_frame = data.with_columns(
        pl.col("y") * 1e6,
        pl.col("x1") * 1e-4,
        pl.col("endog1") * 1e5,
        pl.col("z1") * 1e-3,
    )

    res = our_fit(data, options=_options(base, "hc1"))
    scaled = our_fit(scaled_frame, options=_options(base, "hc1"))

    _assert_close(scaled.kappa, res.kappa, "units/kappa")
    _assert_dict_close(scaled.test_stats, res.test_stats, "units/test_stats")
    _assert_close(
        scaled.params["endog1"], res.params["endog1"] * 10.0, "units/endog1"
    )


def test_outcome_with_a_large_mean_is_not_a_perfect_fit(data):
    """平均が標準偏差に比べて大きい`y`は、2SLSと同じく推定できる。"""
    shifted = data.with_columns(pl.col("y") + 1e8)

    res = our_fit(shifted, options=IVOptions(**_LIML))
    base = our_fit(data, options=IVOptions(**_LIML))

    assert_close(
        res.params["endog1"],
        base.params["endog1"],
        "shifted/endog1",
        rtol=_TOL["rtol_shifted"],
        atol=0.0,
    )
