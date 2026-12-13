"""`marginal_effects_cov()`（限界効果の分散共分散行列）のテスト。

Logit・Probit・Tobitについて、形（名前→名前→値、`marginal_effects()`の`param_name`の順）、
対称性、対角成分の平方根が`marginal_effects()`の`std_error`と一致すること、`at`・`target`・
`cov_type`の全体での整合、大文字小文字の扱い、不正な値の拒否を確かめる。数値は、`fit()`の
`params`・`cov_params`と、リンク関数から組み直した限界効果の数値微分（ヤコビアンの独立計算）
とも照合する。
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _assertions import (
    assert_argument_case_insensitive,
    assert_close,
    assert_dict_close,
)
from _helpers import CASE_SPELLINGS
from _tolerances import TOLERANCES
from econometricsmodels import (
    Logit,
    LogitOptions,
    Probit,
    ProbitOptions,
    Tobit,
    TobitOptions,
    ValidationError,
)
from scipy.stats import norm

_TOL = TOLERANCES["marginal_effects_cov"]
X = ["x1", "x2"]
AT_VALUES = ("overall", "mean", "median")
TOBIT_TARGETS = (
    "expected_latent",
    "expected_observed",
    "prob_uncensored",
    "expected_uncensored",
)
COV_TYPES = ("classical", "opg", "hc0", "hc1", "cluster")


def _logit(df, **options):
    return Logit(df, y="y_bin", x=X, options=LogitOptions(**options)).fit()


def _probit(df, **options):
    return Probit(df, y="y_bin", x=X, options=ProbitOptions(**options)).fit()


def _tobit(df, **options):
    options = {"lower": 0.5, **options}
    return Tobit(df, y="y_cens", x=X, options=TobitOptions(**options)).fit()


def _fit_options(cov_type):
    return {
        "cov_type": cov_type,
        **({"cluster": "entity"} if cov_type == "cluster" else {}),
    }


CASES = {
    f"{name}-{cov_type}-{at}": (fit, _fit_options(cov_type), {"at": at})
    for name, fit in (("logit", _logit), ("probit", _probit))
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


@pytest.fixture(scope="module", params=list(CASES))
def case(request, panel_df):
    fit, options, kwargs = CASES[request.param]
    res = fit(panel_df, **options)
    return res, kwargs


# ── 形と整合 ─────────────────────────────────────────────────────────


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


# ── 数値微分によるデルタ法との照合（Logit・Probit、AME） ──────────────


def _ame_gradient_cov(res, df, link_pdf):
    """AME`g_j(θ) = θ_j · mean(f(x'θ))`を数値微分してデルタ法の共分散を組む。

    `f`は確率の1階微分（Logit: `p(1-p)`、Probit: `φ`）。リンク関数だけから組み直し、
    エンジンのヤコビアンの式（`w`の勾配`s`を使う形）は使わない。
    """
    x = np.column_stack(
        [np.ones(df.height)] + [df[name].to_numpy() for name in X]
    )
    names = res.param_names
    theta = np.array([res.params[name] for name in names])
    cov = np.array([[res.cov_params[a][b] for b in names] for a in names])

    def effects(t):
        return t[1:] * link_pdf(x @ t).mean()

    step = 1e-6
    jac = np.empty((len(X), len(theta)))
    for m in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[m] += step
        down[m] -= step
        jac[:, m] = (effects(up) - effects(down)) / (2.0 * step)
    return jac @ cov @ jac.T


def _logistic_pdf(z):
    p = 1.0 / (1.0 + np.exp(-z))
    return p * (1.0 - p)


@pytest.mark.parametrize(
    ("fit", "link_pdf"),
    [(_logit, _logistic_pdf), (_probit, norm.pdf)],
    ids=["logit", "probit"],
)
@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_marginal_effects_cov_matches_numerical_delta_method(
    fit, link_pdf, cov_type, panel_df
):
    res = fit(panel_df, **_fit_options(cov_type))
    expected = _ame_gradient_cov(res, panel_df, link_pdf)
    cov = res.marginal_effects_cov()
    for i, a in enumerate(X):
        for j, b in enumerate(X):
            assert_close(
                cov[a][b],
                float(expected[i, j]),
                f"marginal_effects_cov/{a}/{b}",
                rtol=_TOL["rtol_numerical_delta_method"],
                atol=0.0,
            )


# ── 独立性と引数 ────────────────────────────────────────────────────


def test_marginal_effects_cov_does_not_depend_on_fit_confidence_level(
    panel_df,
):
    base = _logit(panel_df)
    other = _logit(panel_df, confidence_level=0.8)
    assert base.marginal_effects_cov() == other.marginal_effects_cov()


@pytest.mark.parametrize("spelling", list(CASE_SPELLINGS))
@pytest.mark.parametrize("at", AT_VALUES)
@pytest.mark.parametrize("fit", [_logit, _probit, _tobit])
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


@pytest.mark.parametrize("fit", [_logit, _probit, _tobit])
def test_marginal_effects_cov_unknown_at_raises(fit, panel_df):
    with pytest.raises(ValidationError):
        fit(panel_df).marginal_effects_cov(at="bogus")


def test_marginal_effects_cov_unknown_target_raises(panel_df):
    with pytest.raises(ValidationError):
        _tobit(panel_df).marginal_effects_cov(target="bogus")
