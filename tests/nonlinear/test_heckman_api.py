"""Heckman の成功パス（API構造・オプションの反映・`predict()`等のメソッド）。

参照実装との数値照合は含まない。
"""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_argument_case_insensitive,
    assert_close,
    assert_dict_differs,
    assert_option_case_insensitive,
)
from _heckman_data import heckman_dataset
from _helpers import CASE_SPELLINGS
from _nonlinear_helpers import heckman_bound_dataset, heckman_retry_dataset
from _tolerances import TOLERANCES
from econometricsmodels import Heckman, HeckmanOptions, HeckmanResults
from scipy.stats import norm

from benchmark.common import load_frozen_dataset
from benchmark.nonlinear.datasets import heckman_columns

TARGETS = ["expected_latent", "expected_selected", "prob_selected"]
RTOL = TOLERANCES["heckman_api"]["rtol_identity"]
RTOL_CLOSED_FORM = TOLERANCES["heckman_api"]["rtol_predict_closed_form"]
MIN_REL_CLUSTER = TOLERANCES["heckman_api"]["min_rel_cluster"]
RTOL_MEAN_SHIFT = TOLERANCES["heckman_api"]["rtol_mean_shift"]


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    return heckman_dataset()


def _fit(data: pl.DataFrame, **options) -> HeckmanResults:
    return Heckman(
        data,
        y="y",
        x=["x1", "x2"],
        selected="s",
        x_select=["x1", "z1"],
        options=HeckmanOptions(**options),
    ).fit()


@pytest.fixture(scope="module")
def result(data: pl.DataFrame) -> HeckmanResults:
    return _fit(data)


def _expected_predictions(
    result: HeckmanResults, data: pl.DataFrame
) -> dict[str, np.ndarray]:
    """公開している係数から、定義式で組んだ3つの`target`の予測値。"""
    beta = result.params["outcome"]
    gamma = result.params["selection"]
    auxiliary = result.params["auxiliary"]
    mills = (
        auxiliary["rho"] * auxiliary["sigma"]
        if result.estimator == "mle"
        else auxiliary["inverse_mills_ratio"]
    )
    x_beta = sum(
        beta[name] * (1.0 if name == "const" else data[name].to_numpy())
        for name in beta
    )
    z_gamma = sum(
        gamma[name] * (1.0 if name == "const" else data[name].to_numpy())
        for name in gamma
    )
    ratio = norm.pdf(z_gamma) / norm.cdf(z_gamma)
    return {
        "expected_latent": x_beta,
        "expected_selected": x_beta + mills * ratio,
        "prob_selected": norm.cdf(z_gamma),
    }


# ── 成功パス・結果型 ──────────────────────────────────────────────────


def test_fit_succeeds_and_returns_heckman_results(result):
    assert isinstance(result, HeckmanResults)


def test_default_options_use_two_step_and_classical(data):
    default = Heckman(data, "y", ["x1", "x2"], "s", ["x1", "z1"]).fit()
    assert default.estimator == "two_step"
    assert default.cov_type == "classical"
    assert default.solver == "newton"
    assert default.param_names["outcome"][0] == "const"
    assert default.param_names["selection"][0] == "const"


def test_zero_one_selection_indicator_equals_boolean(data, result):
    as_int = data.with_columns(pl.col("s").cast(pl.Int32))
    assert _fit(as_int).params == result.params


def test_x_may_be_null_on_unselected_rows(data, result):
    """アウトカム式だけの`x2`は、選択されない行でnullでよく、推定値は変わらない。"""
    sparse = data.with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    assert _fit(sparse).params == result.params


# ── API構造 ───────────────────────────────────────────────────────────


def test_model_statistics(data, result):
    assert result.n_obs == data.height
    assert result.n_selected == data["s"].sum()
    assert result.df_model == 2
    assert result.wald_df == 2
    assert result.wald_dist == "chi2"
    assert (result.stat_dist, result.stat_df) == ("normal", None)
    assert result.converged is True
    assert result.n_iter >= 1


def test_two_step_has_no_likelihood(result):
    assert (result.log_likelihood, result.aic, result.bic) == (None,) * 3
    assert result.df_resid is None


def test_rho_times_sigma_is_the_mills_coefficient(result):
    assert result.rho_truncated is False
    assert_close(
        result.rho * result.sigma,
        result.params["auxiliary"]["inverse_mills_ratio"],
        "rho * sigma",
        rtol=RTOL,
        atol=0.0,
    )


def test_selection_bias_test_is_the_test_of_the_mills_coefficient(result):
    name = "inverse_mills_ratio"
    assert (
        result.selection_bias_statistic == result.test_stats["auxiliary"][name]
    )
    assert result.selection_bias_p_value == result.p_values["auxiliary"][name]


def test_rho_outside_the_unit_interval_is_truncated():
    """2段目の逆ミルズ比の係数が`σ̂`より大きくなる小さなデータ。"""
    df = pl.DataFrame(
        {
            "y": [
                None,
                2.1,
                2.9,
                None,
                3.0,
                None,
                4.2,
                3.8,
                None,
                5.1,
                None,
                6.3,
            ],
            "x1": [0.5 * i for i in range(1, 13)],
            "z1": [
                0.2,
                1.4,
                1.1,
                0.9,
                1.6,
                0.3,
                1.2,
                0.4,
                0.8,
                1.8,
                0.1,
                1.0,
            ],
        }
    ).with_columns(s=pl.col("y").is_not_null())
    res = Heckman(df, "y", ["x1"], "s", ["x1", "z1"]).fit()
    assert res.rho_truncated is True
    assert res.rho == -1.0
    assert res.sigma == abs(res.params["auxiliary"]["inverse_mills_ratio"])


def test_an_empty_column_name_survives_pickling(data):
    renamed = data.rename({"x2": ""})
    res = Heckman(renamed, "y", ["x1", ""], "s", ["x1", "z1"]).fit()
    restored = pickle.loads(pickle.dumps(res))
    assert restored.predict().equals(res.predict())


# ── オプションの反映 ──────────────────────────────────────────────────


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("cov_type", ["classical", "hc0", "hc1", "cluster"])
def test_cov_type_is_case_insensitive(data, cov_type, spelling):
    grouped = data.with_columns(g=pl.int_range(pl.len()) % 15)
    kwargs = {"cluster": "g"} if cov_type == "cluster" else {}
    assert_option_case_insensitive(
        lambda label: _fit(grouped, cov_type=label, **kwargs),
        "cov_type",
        cov_type,
        spelling,
    )


def test_cov_type_changes_only_the_standard_errors(data, result):
    hc0, hc1 = (_fit(data, cov_type=c) for c in ["hc0", "hc1"])
    assert hc0.params == result.params
    assert hc0.std_errors != result.std_errors
    # `hc1`は全行数と全パラメータ数（7個）の補正を、行列全体に掛ける。
    factor = data.height / (data.height - 7)
    keys = [
        (equation, name)
        for equation, names in hc1.param_names.items()
        for name in names
    ]
    for a, i in keys:
        for b, j in keys:
            assert_close(
                hc1.cov_params[a][i][b][j],
                hc0.cov_params[a][i][b][j] * factor,
                f"cov_params/{a}/{i}/{b}/{j}",
                rtol=RTOL,
                atol=0.0,
            )


def test_cluster_column_is_used(data):
    """クラスター列を変えると標準誤差が変わり、`hc1`とも違う。"""
    grouped = data.with_columns(
        g=pl.int_range(pl.len()) % 15, h=pl.int_range(pl.len()) % 9
    )
    by_g, by_h = (
        _fit(grouped, cov_type="cluster", cluster=c) for c in ["g", "h"]
    )
    hc1 = _fit(grouped, cov_type="hc1")
    assert by_g.params == hc1.params
    for other in (by_h, hc1):
        assert_dict_differs(
            by_g.std_errors["outcome"],
            other.std_errors["outcome"],
            "std_errors",
            min_rel=MIN_REL_CLUSTER,
        )


def test_confidence_level_changes_interval_width(data, result):
    narrow = _fit(data, confidence_level=0.8)
    lower, upper = result.conf_int["outcome"]["x1"]
    narrow_lower, narrow_upper = narrow.conf_int["outcome"]["x1"]
    assert narrow_upper - narrow_lower < upper - lower


def test_include_intercept_false_applies_to_both_equations(data):
    bare = _fit(data, include_intercept=False)
    assert bare.param_names["outcome"] == ["x1", "x2"]
    assert bare.param_names["selection"] == ["x1", "z1"]


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("estimator", ["two_step", "mle"])
def test_estimator_is_case_insensitive(data, estimator, spelling):
    assert_option_case_insensitive(
        lambda label: _fit(data, estimator=label),
        "estimator",
        estimator,
        spelling,
    )


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("solver", ["newton", "bfgs", "lbfgs"])
def test_solver_is_case_insensitive(data, solver, spelling):
    assert_option_case_insensitive(
        lambda label: _fit(data, solver=label), "solver", solver, spelling
    )


def test_an_unconverged_first_stage_can_be_accepted(data):
    res = _fit(data, max_iter=1, raise_on_non_convergence=False)
    assert res.converged is False
    assert res.n_iter == 1


def test_options_can_be_reassigned():
    options = HeckmanOptions()
    options.cov_type = "cluster"
    options.cluster = "g"
    options.include_intercept = False
    options.confidence_level = 0.9
    options.solver = "bfgs"
    options.max_iter = 50
    options.tol = 1e-7
    options.raise_on_non_convergence = False
    options.estimator = "TWO_STEP"
    assert repr(options) == (
        'HeckmanOptions(estimator="TWO_STEP", cov_type="cluster", '
        "include_intercept=False, confidence_level=0.9, "
        'cluster="g", solver="bfgs", max_iter=50, tol=1e-7, '
        "raise_on_non_convergence=False)"
    )


# ── predict() ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("include_intercept", [True, False])
@pytest.mark.parametrize("target", TARGETS)
def test_predictions_follow_the_definition(data, target, include_intercept):
    result = _fit(data, include_intercept=include_intercept)
    expected = _expected_predictions(result, data)[target]
    for predicted in (
        result.predict(target=target),
        result.predict(new_data=data, target=target),
    ):
        assert predicted.name == f"predicted_{target}"
        np.testing.assert_allclose(
            predicted.to_numpy(), expected, rtol=RTOL_CLOSED_FORM, atol=0.0
        )


def test_default_target_is_expected_latent(result):
    assert result.predict().equals(result.predict(target="expected_latent"))


def test_training_predictions_are_null_only_where_a_used_column_is_null(data):
    sparse = data.with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    res = _fit(sparse)
    n_unselected = data.height - res.n_selected
    for target in TARGETS:
        expected = 0 if target == "prob_selected" else n_unselected
        assert res.predict(target=target).null_count() == expected, target


def test_new_data_needs_only_the_columns_the_target_uses(data, result):
    latent = result.predict(new_data=data.drop("z1", "y", "s"))
    assert latent.len() == data.height
    selected = result.predict(
        new_data=data.drop("x2", "y", "s"), target="prob_selected"
    )
    assert selected.len() == data.height


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("target", TARGETS)
def test_predict_target_is_case_insensitive(result, target, spelling):
    assert_argument_case_insensitive(
        lambda label: result.predict(target=label).to_frame(),
        target,
        spelling,
    )


# ── augment() ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("target", TARGETS)
def test_augment_appends_the_prediction_column(data, result, target):
    augmented = result.augment(target=target)
    assert augmented.columns == [*data.columns, f"predicted_{target}"]
    assert augmented[f"predicted_{target}"].equals(
        result.predict(target=target)
    )
    head = data.head(5)
    appended = result.augment(new_data=head, target=target)
    assert appended.drop(f"predicted_{target}").equals(head)
    assert appended[f"predicted_{target}"].equals(
        result.predict(new_data=head, target=target)
    )


@pytest.mark.parametrize("target", TARGETS)
def test_augment_keeps_null_predictions_on_their_rows(data, target):
    """`x`が欠損した行の予測値の列は、`predict()`と同じくnull。"""
    sparse = data.with_columns(x2=pl.when(pl.col("s")).then(pl.col("x2")))
    res = _fit(sparse)
    augmented = res.augment(target=target)
    assert augmented.drop(f"predicted_{target}").equals(sparse)
    assert augmented[f"predicted_{target}"].equals(res.predict(target=target))


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("target", TARGETS)
def test_augment_target_is_case_insensitive(result, target, spelling):
    assert_argument_case_insensitive(
        lambda label: result.augment(target=label), target, spelling
    )


# ── pred_table() ──────────────────────────────────────────────────────


@pytest.mark.parametrize("threshold", [0.5, 0.8])
def test_pred_table_classifies_every_row(data, result, threshold):
    predicted = result.predict(target="prob_selected").to_numpy() > threshold
    actual = data["s"].to_numpy()
    assert result.pred_table(threshold=threshold) == [
        {
            "actual": a,
            "predicted_0": int(np.sum((actual == a) & ~predicted)),
            "predicted_1": int(np.sum((actual == a) & predicted)),
        }
        for a in (0, 1)
    ]


# ── marginal_effects() ────────────────────────────────────────────────


@pytest.mark.parametrize("at", ["overall", "mean", "median"])
def test_marginal_effect_rows_follow_the_target(result, at):
    names = {
        "expected_latent": ["x1", "x2"],
        "expected_selected": ["x1", "x2", "z1"],
        "prob_selected": ["x1", "z1"],
    }
    for target, expected in names.items():
        rows = result.marginal_effects(at=at, target=target)
        assert [row["param_name"] for row in rows] == expected, target
        cov = result.marginal_effects_cov(at=at, target=target)
        assert list(cov) == expected, target
        for row in rows:
            name = row["param_name"]
            assert_close(
                np.sqrt(cov[name][name]),
                row["std_error"],
                f"std_error/{target}/{name}",
                rtol=RTOL,
                atol=0.0,
            )


def test_latent_marginal_effects_are_the_outcome_coefficients(result):
    for row in result.marginal_effects():
        name = row["param_name"]
        assert row["effect"] == result.params["outcome"][name]
        assert row["std_error"] == result.std_errors["outcome"][name]


def test_marginal_effects_confidence_level_changes_interval_width(result):
    wide = result.marginal_effects(target="prob_selected")
    narrow = result.marginal_effects(
        target="prob_selected", confidence_level=0.8
    )
    for w, n in zip(wide, narrow, strict=True):
        assert n["conf_upper"] - n["conf_lower"] < (
            w["conf_upper"] - w["conf_lower"]
        )


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("at", ["overall", "mean", "median"])
def test_marginal_effects_at_is_case_insensitive(result, at, spelling):
    assert_argument_case_insensitive(
        lambda label: result.marginal_effects(at=label), at, spelling
    )


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("target", TARGETS)
def test_marginal_effects_target_is_case_insensitive(result, target, spelling):
    assert_argument_case_insensitive(
        lambda label: result.marginal_effects(target=label), target, spelling
    )


# ── 最尤推定（estimator="mle"） ──────────────────────────────────────


@pytest.fixture(scope="module")
def mle(data: pl.DataFrame) -> HeckmanResults:
    return _fit(data, estimator="mle")


def test_mle_auxiliary_parameters_are_rho_and_sigma(data, mle):
    assert mle.estimator == "mle"
    assert mle.param_names["auxiliary"] == ["rho", "sigma"]
    assert mle.params["auxiliary"] == {"rho": mle.rho, "sigma": mle.sigma}
    assert mle.rho_truncated is False
    assert mle.converged is True
    assert list(mle.cov_params["auxiliary"]["rho"]["auxiliary"]) == [
        "rho",
        "sigma",
    ]


def test_mle_likelihood_statistics(data, mle):
    k = sum(len(names) for names in mle.param_names.values())
    log_likelihood = mle.log_likelihood
    assert mle.df_resid == data.height - k
    assert_close(
        mle.aic, -2 * log_likelihood + 2 * k, "aic", rtol=RTOL, atol=0.0
    )
    assert_close(
        mle.bic,
        -2 * log_likelihood + np.log(data.height) * k,
        "bic",
        rtol=RTOL,
        atol=0.0,
    )


def test_mle_selection_bias_test_is_on_atanh_rho(mle):
    """`atanh ρ`のWald検定は、係数表の`rho`の行（`ρ / SE(ρ)`）とは別の量。"""
    rho = mle.rho
    std_error = mle.std_errors["auxiliary"]["rho"]
    assert_close(
        mle.selection_bias_statistic,
        np.arctanh(rho) / (std_error / (1 - rho**2)),
        "selection_bias_statistic",
        rtol=RTOL_CLOSED_FORM,
        atol=0.0,
    )
    assert_close(
        mle.selection_bias_p_value,
        2 * norm.sf(abs(mle.selection_bias_statistic)),
        "selection_bias_p_value",
        rtol=RTOL_CLOSED_FORM,
        atol=0.0,
    )


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize(
    "cov_type", ["classical", "opg", "hc0", "hc1", "cluster"]
)
def test_mle_cov_type_is_case_insensitive(data, cov_type, spelling):
    grouped = data.with_columns(g=pl.int_range(pl.len()) % 15)
    kwargs = {"cluster": "g"} if cov_type == "cluster" else {}
    assert_option_case_insensitive(
        lambda label: _fit(grouped, estimator="mle", cov_type=label, **kwargs),
        "cov_type",
        cov_type,
        spelling,
    )


@pytest.mark.parametrize("solver", ["bfgs", "lbfgs"])
def test_mle_solvers_converge(data, solver):
    res = _fit(data, estimator="mle", solver=solver)
    assert (res.solver, res.converged) == (solver, True)


@pytest.mark.parametrize("include_intercept", [True, False])
@pytest.mark.parametrize("target", TARGETS)
def test_mle_predictions_follow_the_definition(
    data, target, include_intercept
):
    if not include_intercept:
        # アウトカム式の真の切片（1）を除く。残したまま切片なしで推定すると、
        # 定式化の誤りで境界解になる。
        data = data.with_columns(y=pl.col("y") - 1)
    result = _fit(data, estimator="mle", include_intercept=include_intercept)
    expected = _expected_predictions(result, data)[target]
    for predicted in (
        result.predict(target=target),
        result.predict(new_data=data, target=target),
    ):
        np.testing.assert_allclose(
            predicted.to_numpy(), expected, rtol=RTOL_CLOSED_FORM, atol=0.0
        )


@pytest.mark.parametrize("target", TARGETS)
def test_mle_augment_appends_the_prediction_column(data, mle, target):
    augmented = mle.augment(target=target)
    assert augmented.columns == [*data.columns, f"predicted_{target}"]
    assert augmented[f"predicted_{target}"].equals(mle.predict(target=target))
    head = data.head(5)
    appended = mle.augment(new_data=head, target=target)
    assert appended.drop(f"predicted_{target}").equals(head)
    assert appended[f"predicted_{target}"].equals(
        mle.predict(new_data=head, target=target)
    )


def test_an_unconverged_mle_can_be_accepted(data):
    res = _fit(
        data, estimator="mle", max_iter=1, raise_on_non_convergence=False
    )
    assert res.converged is False
    assert res.n_iter == 1


def test_a_bound_correlation_can_be_accepted():
    res = Heckman(
        heckman_bound_dataset(),
        "y",
        ["x1"],
        "s",
        ["x1", "z1"],
        options=HeckmanOptions(
            estimator="mle", raise_on_non_convergence=False
        ),
    ).fit()
    assert res.converged is False
    # 打ち切りの判定は`|atanh ρ| > 8`。
    assert np.arctanh(res.rho) > 8


def test_newton_finds_the_maximum_that_the_raw_step_misses():
    """生のNewtonステップで着かない標本でも、`newton`は`bfgs`と同じ内点の極大を返す。"""
    fits = [
        Heckman(
            heckman_retry_dataset(),
            "y",
            ["x1"],
            "s",
            ["x1", "z1"],
            options=HeckmanOptions(estimator="mle", solver=solver),
        ).fit()
        for solver in ["newton", "bfgs"]
    ]
    newton, bfgs = fits
    assert newton.converged is True
    assert_close(
        newton.log_likelihood,
        bfgs.log_likelihood,
        "log_likelihood",
        rtol=RTOL_CLOSED_FORM,
        atol=0.0,
    )


def test_a_likelihood_with_two_maxima_returns_the_one_near_the_two_step():
    """`truncated_positive`は`rho = 1`の側により高い尤度があり、two-stepの初期値から達する
    内点の極大を返す。"""
    data, _ = load_frozen_dataset("heckman", "truncated_positive")
    x, x_select = heckman_columns("truncated_positive")
    res = Heckman(
        data, "y", x, "s", x_select, options=HeckmanOptions(estimator="mle")
    ).fit()
    assert res.converged is True
    assert 0.98 < res.rho < 0.99
    # 内点の極大の対数尤度は約-74.80（`rho = 1`の側は約-73.05）。
    assert -74.81 < res.log_likelihood < -74.80


# ── 説明変数の平行移動 ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("estimator", "cov_type"),
    [("two_step", c) for c in ["classical", "hc0", "hc1", "cluster"]]
    + [("mle", c) for c in ["classical", "opg", "hc0", "hc1", "cluster"]],
)
def test_a_large_mean_of_a_selection_regressor_keeps_the_slopes(
    data, estimator, cov_type
):
    """選択式だけの説明変数の平均が標準偏差の約`1e9`倍でも、切片以外の係数・標準誤差・
    分散共分散行列と、`rho`・`sigma`・検定統計量は、平行移動する前と同じになる。"""
    # `2^-20`の倍数にすると、`2^30`を足しても丸めが入らない。
    grid = 2.0**20
    base = data.with_columns(
        (pl.col("z1") * grid).round() / grid,
        g=pl.int_range(pl.len()) % 15,
    )
    moved = base.with_columns(pl.col("z1") + 2.0**30)
    options = {"estimator": estimator, "cov_type": cov_type}
    if cov_type == "cluster":
        options["cluster"] = "g"
    expected, actual = _fit(base, **options), _fit(moved, **options)
    for quantity in ("params", "std_errors"):
        for equation, names in expected.param_names.items():
            for name in names:
                if name == "const":
                    continue
                assert_close(
                    getattr(actual, quantity)[equation][name],
                    getattr(expected, quantity)[equation][name],
                    f"{quantity}/{equation}/{name}",
                    rtol=RTOL_MEAN_SHIFT,
                    atol=0.0,
                )
    keys = [
        (equation, name)
        for equation, names in expected.param_names.items()
        for name in names
        if name != "const"
    ]
    for a, i in keys:
        for b, j in keys:
            # 0に近い要素があるので、対角の大きさを尺度にする。
            scale = expected.std_errors[a][i] * expected.std_errors[b][j]
            assert_close(
                actual.cov_params[a][i][b][j],
                expected.cov_params[a][i][b][j],
                f"cov_params/{a}/{i}/{b}/{j}",
                rtol=0.0,
                atol=RTOL_MEAN_SHIFT * scale,
            )
    for quantity in (
        "rho",
        "sigma",
        "wald_statistic",
        "selection_bias_statistic",
    ):
        assert_close(
            getattr(actual, quantity),
            getattr(expected, quantity),
            quantity,
            rtol=RTOL_MEAN_SHIFT,
            atol=0.0,
        )
