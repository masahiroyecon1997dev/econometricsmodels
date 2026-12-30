"""`marginal_effects_cov()`（限界効果の分散共分散行列）のテスト。

形（名前→名前→値、`marginal_effects()`の行の順）、対称性、対角成分の平方根が
`marginal_effects()`の`std_error`と一致すること、`at`・`target`・`cov_type`の全体での整合、
大文字小文字、不正な値の拒否、`confidence_level`への非依存、pickleの往復を確かめる。
数値は、`fit()`の`params`・`cov_params`と、リンク関数から組み直した限界効果の数値微分
（ヤコビアンの独立計算）とも照合する。照合は`marginal_effects()`の`effect`との一致を先に
確かめてから行うので、式の取り違えは先に落ちる。順序モデルと多項ロジットは末尾の節で、
（変数, カテゴリ）のキー・カテゴリ和が0・階数を確かめる。
"""

from __future__ import annotations

import math
import pickle

import _error_expectations as msgs
import numpy as np
import pytest
import statsmodels.api as sm
from _assertions import (
    assert_argument_case_insensitive,
    assert_close,
    assert_dict_close,
)
from _errors import raises_error
from _helpers import CASE_SPELLINGS
from _tolerances import TOLERANCES
from econometricsmodels import (
    ErrorCode,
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
from scipy.stats import logistic, norm

_TOL = TOLERANCES["marginal_effects_cov"]
X = ["x1", "x2"]
AT_VALUES = ("overall", "mean", "median")
TOBIT_TARGETS = (
    "expected_latent",
    "expected_observed",
    "prob_uncensored",
    "expected_uncensored",
)
TOBIT_LOWER = 0.5
COV_TYPES = ("classical", "opg", "hc0", "hc1", "cluster")


def _logit(df, **options):
    return Logit(df, y="y_bin", x=X, options=LogitOptions(**options)).fit()


def _probit(df, **options):
    return Probit(df, y="y_bin", x=X, options=ProbitOptions(**options)).fit()


def _tobit(df, **options):
    options = {"lower": TOBIT_LOWER, **options}
    return Tobit(df, y="y_cens", x=X, options=TobitOptions(**options)).fit()


def _ordered_logit(df, **options):
    return OrderedLogit(
        df, y="y_ord", x=X, options=OrderedLogitOptions(**options)
    ).fit()


def _ordered_probit(df, **options):
    return OrderedProbit(
        df, y="y_ord", x=X, options=OrderedProbitOptions(**options)
    ).fit()


def _multinomial_logit(df, **options):
    return MultinomialLogit(
        df, y="y_ord", x=X, options=MultinomialLogitOptions(**options)
    ).fit()


HECKMAN_X_SELECT = ["x1", "z1"]
HECKMAN_TARGETS = ("expected_latent", "expected_selected", "prob_selected")


def _heckman(df, **options):
    return Heckman(
        df,
        y="ys",
        x=X,
        selected="s",
        x_select=HECKMAN_X_SELECT,
        options=HeckmanOptions(**options),
    ).fit()


BINARY_FITS = {"logit": _logit, "probit": _probit}
NON_ORDERED_FITS = {**BINARY_FITS, "tobit": _tobit}
ORDERED_FITS = {
    "ordered-logit": _ordered_logit,
    "ordered-probit": _ordered_probit,
}
# 行が（変数, カテゴリ）の手法。
CATEGORY_FITS = {**ORDERED_FITS, "multinomial-logit": _multinomial_logit}
ALL_FITS = {**NON_ORDERED_FITS, **CATEGORY_FITS, "heckman": _heckman}


def _fit_options(cov_type, **extra):
    return {
        "cov_type": cov_type,
        **({"cluster": "entity"} if cov_type == "cluster" else {}),
        **extra,
    }


# ── 形と整合（Logit・Probit・Tobit） ─────────────────────────────────

CASES = {
    f"{name}-{cov_type}-{at}": (fit, _fit_options(cov_type), {"at": at})
    for name, fit in BINARY_FITS.items()
    for cov_type in COV_TYPES
    for at in AT_VALUES
} | {
    f"tobit-{cov_type}-{at}-{target}": (
        _tobit,
        _fit_options(cov_type),
        {"at": at, "target": target},
    )
    for cov_type in COV_TYPES
    for at in AT_VALUES
    for target in TOBIT_TARGETS
}
# 切片なし（`k_constant = 0`）。出力は`x`の全列で、切片ありと行数の数え方が変わる。
CASES |= {
    f"{name}-no-intercept-{at}": (
        fit,
        {"include_intercept": False},
        {"at": at},
    )
    for name, fit in NON_ORDERED_FITS.items()
    for at in AT_VALUES
}


@pytest.fixture(scope="module", params=list(CASES))
def case(request, panel_df):
    fit, options, kwargs = CASES[request.param]
    res = fit(panel_df, **options)
    return res, kwargs


def test_marginal_effects_cov_is_keyed_by_effect_names_on_both_axes(case):
    res, kwargs = case
    names = [row["param_name"] for row in res.marginal_effects(**kwargs)]
    cov = res.marginal_effects_cov(**kwargs)
    assert names == X
    assert list(cov) == names
    for row in cov.values():
        assert list(row) == names


def test_marginal_effects_cov_is_symmetric(case):
    res, kwargs = case
    cov = res.marginal_effects_cov(**kwargs)
    for a in X:
        for b in X:
            scale = math.sqrt(cov[a][a] * cov[b][b])
            assert_close(
                cov[a][b],
                cov[b][a],
                f"marginal_effects_cov/{a}/{b}",
                rtol=0.0,
                atol=_TOL["rtol_symmetry"] * scale,
            )


def test_marginal_effects_cov_diagonal_is_squared_std_error(case):
    res, kwargs = case
    rows = res.marginal_effects(**kwargs)
    cov = res.marginal_effects_cov(**kwargs)
    assert_dict_close(
        {name: math.sqrt(cov[name][name]) for name in X},
        {row["param_name"]: row["std_error"] for row in rows},
        "sqrt(diag(marginal_effects_cov))",
        rtol=_TOL["rtol_identity"],
        atol=0.0,
    )


# ── 数値微分によるデルタ法との照合 ────────────────────────────────────


def _numeric_delta_cov(res, df, *, at, w_of_eta, with_sigma, intercept=True):
    """`g_j(θ) = β_j · w(θ)`を数値微分（中心差分）して`J Σ Jᵀ`を組む。

    `w`は線形予測子（とTobitの`σ`）の関数で、`at="overall"`は観測の平均、`"mean"`・`"median"`は
    代表点（`x`の各列の平均・中央値、切片列は1）での値。リンク関数だけから組み直し、エンジンの
    ヤコビアンの式（`w`の勾配`s`を使う形）は使わない。`(効果, 共分散)`を返す。
    """
    design = np.column_stack(
        [np.ones(df.height)] * intercept + [df[name].to_numpy() for name in X]
    )
    names = res.param_names
    theta = np.array([res.params[name] for name in names])
    cov_theta = np.array(
        [[res.cov_params[a][b] for b in names] for a in names]
    )
    n_beta = design.shape[1]

    def effects(t):
        beta = t[:n_beta]
        sigma = t[n_beta] if with_sigma else None
        if at == "overall":
            w = float(np.mean(w_of_eta(design @ beta, sigma)))
        else:
            reducer = np.mean if at == "mean" else np.median
            point = reducer(design, axis=0)
            w = float(w_of_eta(np.array([point @ beta]), sigma)[0])
        return beta[int(intercept) :] * w

    step = 1e-6
    jac = np.empty((len(X), len(theta)))
    for m in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[m] += step
        down[m] -= step
        jac[:, m] = (effects(up) - effects(down)) / (2.0 * step)
    return effects(theta), jac @ cov_theta @ jac.T


def _assert_matches_numeric(res, expected_effects, expected_cov, **kwargs):
    rows = res.marginal_effects(**kwargs)
    assert_dict_close(
        dict(zip(X, expected_effects, strict=True)),
        {row["param_name"]: row["effect"] for row in rows},
        "effect",
        rtol=_TOL["rtol_numerical_delta_method"],
        atol=0.0,
    )
    cov = res.marginal_effects_cov(**kwargs)
    for i, a in enumerate(X):
        for j, b in enumerate(X):
            assert_close(
                cov[a][b],
                float(expected_cov[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_numerical_delta_method"],
                atol=0.0,
            )


@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("cov_type", COV_TYPES)
@pytest.mark.parametrize(
    ("fit", "pdf"),
    [(_logit, logistic.pdf), (_probit, norm.pdf)],
    ids=["logit", "probit"],
)
def test_binary_marginal_effects_cov_matches_numerical_delta_method(
    fit, pdf, cov_type, intercept, at, panel_df
):
    res = fit(panel_df, **_fit_options(cov_type, include_intercept=intercept))
    effects, cov = _numeric_delta_cov(
        res,
        panel_df,
        at=at,
        w_of_eta=lambda eta, sigma: pdf(eta),
        with_sigma=False,
        intercept=intercept,
    )
    _assert_matches_numeric(res, effects, cov, at=at)


def _tobit_w(target):
    """左打ち切り（下限`TOBIT_LOWER`）のTobitで、`dy/dx_j = w · β_j`の`w`。

    `z = (η - a) / σ`、`λ = φ(z) / Φ(z)`として、`expected_latent`は1、`expected_observed`は
    `Φ(z)`、`prob_uncensored`は`φ(z) / σ`、`expected_uncensored`は`1 - λ(z + λ)`。
    """

    def w(eta, sigma):
        z = (eta - TOBIT_LOWER) / sigma
        lam = norm.pdf(z) / norm.cdf(z)
        return {
            "expected_latent": np.ones_like(eta),
            "expected_observed": norm.cdf(z),
            "prob_uncensored": norm.pdf(z) / sigma,
            "expected_uncensored": 1.0 - lam * (z + lam),
        }[target]

    return w


@pytest.mark.parametrize("target", TOBIT_TARGETS)
@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_tobit_marginal_effects_cov_matches_numerical_delta_method(
    cov_type, intercept, at, target, panel_df
):
    res = _tobit(
        panel_df, **_fit_options(cov_type, include_intercept=intercept)
    )
    effects, cov = _numeric_delta_cov(
        res,
        panel_df,
        at=at,
        w_of_eta=_tobit_w(target),
        with_sigma=True,
        intercept=intercept,
    )
    _assert_matches_numeric(res, effects, cov, at=at, target=target)


def _heckman_numeric_cov(res, df, *, at, target, intercept):
    """Heckmanの限界効果を係数の式として組み、数値微分で`J Σ Jᵀ`を作る。係数はtwo-stepが
    `(β, γ, β_λ)`、最尤推定が`(β, γ, ρ, σ)`で、後者は`β_λ = ρσ`。

    逆ミルズ比`λ = φ(η)/Φ(η)`と`δ = λ(λ+η)`をscipyの分布から組み直し、エンジンのヤコビアンは
    使わない。`(行の変数名, 効果, 共分散)`を返す。
    """
    x_names = res.param_names["outcome"]
    z_names = res.param_names["selection"]
    flat = [
        (equation, name)
        for equation, names in res.param_names.items()
        for name in names
    ]
    theta = np.array([res.params[e][n] for e, n in flat])
    cov_theta = np.array(
        [[res.cov_params[a][i][b][j] for b, j in flat] for a, i in flat]
    )
    design = np.column_stack(
        [np.ones(df.height)] * intercept
        + [df[name].to_numpy() for name in HECKMAN_X_SELECT]
    )
    if at != "overall":
        reducer = np.mean if at == "mean" else np.median
        design = reducer(design, axis=0, keepdims=True)
    x_variables = [n for n in x_names if n != "const"]
    z_variables = [n for n in z_names if n != "const"]
    variables = {
        "expected_latent": x_variables,
        "prob_selected": z_variables,
        "expected_selected": x_variables
        + [n for n in z_variables if n not in x_variables],
    }[target]

    n_auxiliary = len(res.param_names["auxiliary"])

    def effects(t):
        beta = dict(zip(x_names, t[: len(x_names)], strict=True))
        gamma = t[len(x_names) : len(t) - n_auxiliary]
        mills = np.prod(t[len(t) - n_auxiliary :])
        eta = design @ gamma
        gamma = dict(zip(z_names, gamma, strict=True))
        if target == "prob_selected":
            w = np.mean(norm.pdf(eta))
            return np.array([w * gamma[v] for v in variables])
        if target == "expected_latent":
            return np.array([beta[v] for v in variables])
        ratio = norm.pdf(eta) / norm.cdf(eta)
        w = np.mean(ratio * (ratio + eta))
        return np.array(
            [
                beta.get(v, 0.0) - mills * w * gamma.get(v, 0.0)
                for v in variables
            ]
        )

    # 打ち消し合って0に近くなる共分散の要素があり、刻み`1e-6`では中心差分の丸め誤差が
    # 相対`1.5e-6`になる。`1e-5`なら全ケースで`4e-8`以内（打ち切り誤差は約`2e-9`）。
    step = 1e-5
    jac = np.empty((len(variables), len(theta)))
    for m in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[m] += step
        down[m] -= step
        jac[:, m] = (effects(up) - effects(down)) / (2.0 * step)
    return variables, effects(theta), jac @ cov_theta @ jac.T


@pytest.mark.parametrize("target", HECKMAN_TARGETS)
@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("cov_type", ("classical", "hc1"))
@pytest.mark.parametrize("estimator", ("two_step", "mle"))
def test_heckman_marginal_effects_cov_matches_numerical_delta_method(
    estimator, cov_type, intercept, at, target, panel_df
):
    res = _heckman(
        panel_df,
        estimator=estimator,
        cov_type=cov_type,
        include_intercept=intercept,
    )
    variables, effects, expected = _heckman_numeric_cov(
        res, panel_df, at=at, target=target, intercept=intercept
    )
    rows = res.marginal_effects(at=at, target=target)
    assert_dict_close(
        dict(zip(variables, effects, strict=True)),
        {row["param_name"]: row["effect"] for row in rows},
        "effect",
        rtol=_TOL["rtol_numerical_delta_method"],
        atol=0.0,
    )
    cov = res.marginal_effects_cov(at=at, target=target)
    assert list(cov) == variables
    for i, a in enumerate(variables):
        for j, b in enumerate(variables):
            assert_close(
                cov[a][b],
                float(expected[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_numerical_delta_method"],
                atol=0.0,
            )


# ── ライブ statsmodels との照合（Logit・Probit） ──────────────────────


@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("cov_type", ("classical", "hc0", "cluster"))
@pytest.mark.parametrize(
    ("fit", "sm_model"),
    [(_logit, sm.Logit), (_probit, sm.Probit)],
    ids=["logit", "probit"],
)
def test_marginal_effects_cov_matches_statsmodels(
    fit, sm_model, cov_type, at, panel_df
):
    """statsmodelsの`get_margeff().margeff_cov`と一致する。

    statsmodelsにOPGは無く、`hc1`はHC0を返すので（`docs/guide/verification-details.md`）比べない。
    """
    design = np.column_stack(
        [np.ones(panel_df.height)] + [panel_df[name].to_numpy() for name in X]
    )
    sm_options = {
        "classical": {},
        "hc0": {"cov_type": "HC0"},
        "cluster": {
            "cov_type": "cluster",
            "cov_kwds": {"groups": panel_df["entity"].to_numpy()},
        },
    }[cov_type]
    reference = sm_model(panel_df["y_bin"].to_numpy(), design).fit(
        disp=0, **sm_options
    )
    expected = reference.get_margeff(at=at, method="dydx").margeff_cov
    ours = fit(panel_df, **_fit_options(cov_type)).marginal_effects_cov(at=at)
    for i, a in enumerate(X):
        for j, b in enumerate(X):
            assert_close(
                ours[a][b],
                float(expected[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_statsmodels"],
                atol=0.0,
            )


# ── 独立性・引数・pickle ─────────────────────────────────────────────


@pytest.mark.parametrize("fit", ALL_FITS.values(), ids=list(ALL_FITS))
def test_marginal_effects_cov_does_not_depend_on_fit_confidence_level(
    fit, panel_df
):
    base = fit(panel_df)
    other = fit(panel_df, confidence_level=0.8)
    assert base.marginal_effects_cov() == other.marginal_effects_cov()


@pytest.mark.parametrize("target", TOBIT_TARGETS)
def test_tobit_marginal_effects_cov_does_not_depend_on_fit_confidence_level(
    target, panel_df
):
    base = _tobit(panel_df)
    other = _tobit(panel_df, confidence_level=0.8)
    assert base.marginal_effects_cov(
        target=target
    ) == other.marginal_effects_cov(target=target)


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("fit", ALL_FITS.values(), ids=list(ALL_FITS))
def test_marginal_effects_cov_at_is_case_insensitive(
    fit, at, spelling, panel_df
):
    res = fit(panel_df)
    assert_argument_case_insensitive(
        lambda label: res.marginal_effects_cov(at=label), at, spelling
    )


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("target", TOBIT_TARGETS)
def test_marginal_effects_cov_target_is_case_insensitive(
    target, spelling, panel_df
):
    res = _tobit(panel_df)
    assert_argument_case_insensitive(
        lambda label: res.marginal_effects_cov(target=label), target, spelling
    )


@pytest.mark.parametrize("fit", ALL_FITS.values(), ids=list(ALL_FITS))
def test_marginal_effects_cov_unknown_at_raises(fit, panel_df):
    res = fit(panel_df)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="at",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_AT,
    ):
        res.marginal_effects_cov(at="bogus")


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("target", HECKMAN_TARGETS)
def test_heckman_marginal_effects_cov_target_is_case_insensitive(
    target, spelling, panel_df
):
    res = _heckman(panel_df)
    assert_argument_case_insensitive(
        lambda label: res.marginal_effects_cov(target=label), target, spelling
    )


@pytest.mark.parametrize("target", HECKMAN_TARGETS)
def test_heckman_marginal_effects_cov_survives_a_pickle_round_trip(
    target, panel_df
):
    res = _heckman(panel_df)
    restored = pickle.loads(pickle.dumps(res))
    assert restored.marginal_effects_cov(
        target=target
    ) == res.marginal_effects_cov(target=target)


def test_marginal_effects_cov_unknown_target_raises(panel_df):
    res = _tobit(panel_df)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="target",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_TARGET,
    ):
        res.marginal_effects_cov(target="bogus")


@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("fit", ALL_FITS.values(), ids=list(ALL_FITS))
def test_marginal_effects_cov_survives_a_pickle_round_trip(fit, at, panel_df):
    res = fit(panel_df)
    restored = pickle.loads(pickle.dumps(res))
    assert restored.marginal_effects_cov(at=at) == res.marginal_effects_cov(
        at=at
    )


@pytest.mark.parametrize("target", TOBIT_TARGETS)
def test_tobit_marginal_effects_cov_survives_a_pickle_round_trip(
    target, panel_df
):
    res = _tobit(panel_df)
    restored = pickle.loads(pickle.dumps(res))
    assert restored.marginal_effects_cov(
        target=target
    ) == res.marginal_effects_cov(target=target)


# ── 順序モデル・多項ロジット: (変数, カテゴリ)のキー・特異性 ────────


@pytest.fixture(
    scope="module",
    params=[
        (method, cov_type, at)
        for method in CATEGORY_FITS
        for cov_type in COV_TYPES
        for at in AT_VALUES
    ],
    ids=lambda p: "-".join(p),
)
def category_case(request, panel_df):
    method, cov_type, at = request.param
    res = CATEGORY_FITS[method](panel_df, **_fit_options(cov_type))
    return method, res, at


def _category_keys(res, at):
    return [
        f"{row['param_name']}[{row['category']}]"
        for row in res.marginal_effects(at=at)
    ]


def test_category_marginal_effects_cov_is_keyed_by_name_and_category(
    category_case,
):
    _, res, at = category_case
    keys = _category_keys(res, at)
    cov = res.marginal_effects_cov(at=at)
    assert len(keys) == len(X) * len(res.categories)
    assert list(cov) == keys
    for row in cov.values():
        assert list(row) == keys


def test_category_marginal_effects_cov_diagonal_is_squared_std_error(
    category_case,
):
    _, res, at = category_case
    cov = res.marginal_effects_cov(at=at)
    keys = _category_keys(res, at)
    std_errors = [row["std_error"] for row in res.marginal_effects(at=at)]
    assert_dict_close(
        {key: math.sqrt(cov[key][key]) for key in keys},
        dict(zip(keys, std_errors, strict=True)),
        "sqrt(diag(marginal_effects_cov))",
        rtol=_TOL["rtol_identity"],
        atol=0.0,
    )


def test_category_marginal_effects_cov_is_symmetric(category_case):
    _, res, at = category_case
    cov = res.marginal_effects_cov(at=at)
    for a in cov:
        for b in cov:
            scale = math.sqrt(cov[a][a] * cov[b][b])
            assert_close(
                cov[a][b],
                cov[b][a],
                f"marginal_effects_cov/{a}/{b}",
                rtol=0.0,
                atol=_TOL["rtol_symmetry"] * scale,
            )


def test_category_marginal_effects_cov_rows_sum_to_zero_over_categories(
    category_case,
):
    """各変数の効果はカテゴリで足すと0なので、カテゴリで足した共分散も0になる。"""
    _, res, at = category_case
    cov = res.marginal_effects_cov(at=at)
    codes = res.categories
    for name in X:
        for other in cov:
            total = sum(cov[f"{name}[{c}]"][other] for c in codes)
            scale = math.sqrt(
                sum(cov[f"{name}[{c}]"][f"{name}[{c}]"] for c in codes)
                * cov[other][other]
            )
            assert_close(
                total,
                0.0,
                f"sum over categories of {name}[.] / {other}",
                rtol=0.0,
                atol=_TOL["rtol_category_sum"] * scale,
            )


def test_category_marginal_effects_cov_has_the_expected_rank(category_case):
    """半正定値で、階数は順序モデルが`k+K-2`、多項ロジットが`k(K-1)`ちょうど（一般の設計では下限も
    満たす）。
    """
    method, res, at = category_case
    cov = res.marginal_effects_cov(at=at)
    keys = list(cov)
    matrix = np.array([[cov[a][b] for b in keys] for a in keys])
    k, n_categories = len(X), len(res.categories)
    expected_rank = (
        k * (n_categories - 1)
        if method == "multinomial-logit"
        else k + n_categories - 2
    )
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
    assert eigenvalues.min() >= -_TOL["rtol_psd"] * eigenvalues.max()
    rank = int(np.sum(eigenvalues > _TOL["rtol_rank"] * eigenvalues.max()))
    assert rank == expected_rank


def _ordered_numeric_cov(res, df, *, at, pdf):
    """（変数, カテゴリ）の効果`β_l · w_j`を数値微分して`J Σ Jᵀ`を組む（順序モデル）。

    `w_j = mean(f(τ_{j-1} - η) - f(τ_j - η))`（`f`は密度、端は`f(±∞) = 0`）。`at`が`"mean"`・
    `"median"`のときは代表点での値。`(効果, 共分散)`を返す。
    """
    x = np.column_stack([df[name].to_numpy() for name in X])
    k, n_categories = len(X), len(res.categories)
    names = res.param_names
    theta = np.array([res.params[name] for name in names])
    cov_theta = np.array(
        [[res.cov_params[a][b] for b in names] for a in names]
    )
    if at == "overall":
        rows = x
    else:
        reducer = np.mean if at == "mean" else np.median
        rows = reducer(x, axis=0).reshape(1, k)

    def effects(t):
        beta, tau = t[:k], t[k:]
        eta = rows @ beta
        edges = np.concatenate([[-np.inf], tau, [np.inf]])
        weights = [
            np.mean(pdf(edges[j] - eta) - pdf(edges[j + 1] - eta))
            for j in range(n_categories)
        ]
        return np.array([b * w for b in beta for w in weights])

    step = 1e-6
    jac = np.empty((k * n_categories, len(theta)))
    for m in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[m] += step
        down[m] -= step
        jac[:, m] = (effects(up) - effects(down)) / (2.0 * step)
    return effects(theta), jac @ cov_theta @ jac.T


@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("cov_type", COV_TYPES)
@pytest.mark.parametrize(
    ("fit", "pdf"),
    [(_ordered_logit, logistic.pdf), (_ordered_probit, norm.pdf)],
    ids=["ordered-logit", "ordered-probit"],
)
def test_ordered_marginal_effects_cov_matches_numerical_delta_method(
    fit, pdf, cov_type, at, panel_df
):
    res = fit(panel_df, **_fit_options(cov_type))
    effects, expected = _ordered_numeric_cov(res, panel_df, at=at, pdf=pdf)
    reported = [row["effect"] for row in res.marginal_effects(at=at)]
    assert_dict_close(
        dict(enumerate(effects)),
        dict(enumerate(reported)),
        "effect",
        rtol=_TOL["rtol_numerical_delta_method"],
        atol=_TOL["atol_numerical_delta_method"],
    )
    cov = res.marginal_effects_cov(at=at)
    keys = list(cov)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            assert_close(
                cov[a][b],
                float(expected[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_numerical_delta_method"],
                atol=_TOL["atol_numerical_delta_method"],
            )


# ── 多項ロジット: 数値微分・ライブ statsmodels との照合 ───────────────


def _multinomial_numeric_cov(res, df, *, at, intercept):
    """（変数, カテゴリ）の効果`P_j (β_jl - Σ_h P_h β_hl)`を数値微分して`J Σ Jᵀ`を組む。

    `at="overall"`は観測の平均、`"mean"`・`"median"`は代表点（`x`の各列の平均・中央値、切片列は1）
    での値。確率はsoftmaxを直接計算する。`(効果, 共分散)`を返す。
    """
    design = np.column_stack(
        [np.ones(df.height)] * intercept + [df[name].to_numpy() for name in X]
    )
    if at != "overall":
        reducer = np.mean if at == "mean" else np.median
        design = reducer(design, axis=0).reshape(1, -1)
    equations = [str(c) for c in res.categories if c != res.base_category]
    names = res.param_names
    theta = np.array([res.params[c][n] for c in equations for n in names])
    cov_theta = np.array(
        [
            [res.cov_params[a][n][b][m] for b in equations for m in names]
            for a in equations
            for n in names
        ]
    )
    base = res.categories.index(res.base_category)

    def effects(t):
        beta = np.insert(t.reshape(len(equations), -1), base, 0.0, axis=0)
        p = np.exp(design @ beta.T)
        p /= p.sum(axis=1, keepdims=True)
        slopes = beta[:, int(intercept) :]
        return np.array(
            [
                np.mean(p[:, j] * (slopes[j, col] - p @ slopes[:, col]))
                for col in range(len(X))
                for j in range(len(res.categories))
            ]
        )

    step = 1e-6
    jac = np.empty((len(X) * len(res.categories), len(theta)))
    for m in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[m] += step
        down[m] -= step
        jac[:, m] = (effects(up) - effects(down)) / (2.0 * step)
    return effects(theta), jac @ cov_theta @ jac.T


@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize(
    "options",
    [
        *(_fit_options(cov_type) for cov_type in COV_TYPES),
        {"include_intercept": False},
        {"base_category": 3},
    ],
    ids=[*COV_TYPES, "no_intercept", "base_category"],
)
def test_multinomial_marginal_effects_cov_matches_numerical_delta_method(
    options, at, panel_df
):
    res = _multinomial_logit(panel_df, **options)
    effects, expected = _multinomial_numeric_cov(
        res,
        panel_df,
        at=at,
        intercept=options.get("include_intercept", True),
    )
    reported = [row["effect"] for row in res.marginal_effects(at=at)]
    assert_dict_close(
        dict(enumerate(effects)),
        dict(enumerate(reported)),
        "effect",
        rtol=_TOL["rtol_numerical_delta_method"],
        atol=_TOL["atol_numerical_delta_method"],
    )
    cov = res.marginal_effects_cov(at=at)
    keys = list(cov)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            assert_close(
                cov[a][b],
                float(expected[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_numerical_delta_method"],
                atol=_TOL["atol_numerical_delta_method"],
            )


@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("cov_type", ("classical", "hc0", "cluster"))
def test_multinomial_marginal_effects_match_statsmodels(
    cov_type, at, panel_df
):
    """statsmodels `MNLogit`の`get_margeff()`と、効果・標準誤差・共分散が一致する。

    statsmodelsの`margeff`は（変数, カテゴリ）の行列、`margeff_cov`はカテゴリが外側の並び。
    """
    design = np.column_stack(
        [np.ones(panel_df.height)] + [panel_df[name].to_numpy() for name in X]
    )
    sm_options = {
        "classical": {},
        "hc0": {"cov_type": "HC0"},
        "cluster": {
            "cov_type": "cluster",
            "cov_kwds": {"groups": panel_df["entity"].to_numpy()},
        },
    }[cov_type]
    reference = (
        sm.MNLogit(panel_df["y_ord"].to_numpy(), design)
        .fit(disp=0, method="newton", tol=1e-12, **sm_options)
        .get_margeff(at=at, method="dydx")
    )
    res = _multinomial_logit(panel_df, **_fit_options(cov_type), tol=1e-10)
    rows = res.marginal_effects(at=at)
    n_columns, n_categories = len(X), len(res.categories)
    for key, expected in (
        ("effect", reference.margeff),
        ("std_error", reference.margeff_se),
    ):
        assert_dict_close(
            {(r["param_name"], r["category"]): r[key] for r in rows},
            {
                (name, code): float(expected[i, j])
                for i, name in enumerate(X)
                for j, code in enumerate(res.categories)
            },
            key,
            rtol=_TOL["rtol_statsmodels"],
            atol=0.0,
        )
    order = [
        j * n_columns + i
        for i in range(n_columns)
        for j in range(n_categories)
    ]
    expected_cov = np.asarray(reference.margeff_cov)[np.ix_(order, order)]
    cov = res.marginal_effects_cov(at=at)
    keys = list(cov)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            assert_close(
                cov[a][b],
                float(expected_cov[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_statsmodels"],
                atol=0.0,
            )
