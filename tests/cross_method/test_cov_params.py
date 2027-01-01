"""全手法共通の`cov_params`（係数の分散共分散行列）のテスト。

形（名前→名前→値、`param_names`の順）、対称性、対角成分の平方根が`std_errors`と一致すること
を、手法と`cov_type`の組み合わせごとに確かめる。組み合わせは、各手法が受け付ける`cov_type`の
全体（`COV_TYPES_BY_METHOD`。パッケージの受け付ける値と食い違うと失敗する）。数値そのものの照合は
各手法のreference/crosscheckテストが担う。
"""

from __future__ import annotations

import math

import pytest
from _assertions import assert_close, assert_dict_close
from _errors import raises_error
from _tolerances import TOLERANCES
from econometricsmodels import (
    DID,
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    DIDOptions,
    ErrorCode,
    FEIVOptions,
    FEOptions,
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    REOptions,
    Tobit,
    TobitOptions,
    WLSOptions,
)

_TOL = TOLERANCES["cov_params"]
X = ["x1", "x2"]
IV_ARGS = {
    "y": "y",
    "x_exog": ["x1"],
    "x_endog": ["endog"],
    "instruments": ["z1", "z2"],
}


def _ols(df, **options):
    return OLS(df, y="y", x=X, options=OLSOptions(**options)).fit()


def _wls(df, **options):
    return WLS(df, y="y", x=X, weight="w", options=WLSOptions(**options)).fit()


def _logit(df, **options):
    return Logit(df, y="y_bin", x=X, options=LogitOptions(**options)).fit()


def _probit(df, **options):
    return Probit(df, y="y_bin", x=X, options=ProbitOptions(**options)).fit()


def _tobit(df, **options):
    options = {"lower": 0.5, **options}
    return Tobit(df, y="y_cens", x=X, options=TobitOptions(**options)).fit()


def _ordered_logit(df, **options):
    return OrderedLogit(
        df, y="y_ord", x=X, options=OrderedLogitOptions(**options)
    ).fit()


def _ordered_probit(df, **options):
    return OrderedProbit(
        df, y="y_ord", x=X, options=OrderedProbitOptions(**options)
    ).fit()


def _iv(df, **options):
    return IV(df, options=IVOptions(**options), **IV_ARGS).fit()


def _fe(df, *, two_way=False, **options):
    effects = ["entity", "time"] if two_way else ["entity"]
    return FE(
        df, y="y", x=X, effects=effects, options=FEOptions(**options)
    ).fit()


def _fe_iv(df, *, two_way=False, **options):
    effects = ["entity", "time"] if two_way else ["entity"]
    return FEIV(
        df,
        effects=effects,
        options=FEIVOptions(**options),
        **IV_ARGS,
    ).fit()


def _fe_iv_gmm(df, *, two_way=False, **options):
    effects = ["entity", "time"] if two_way else ["entity"]
    return FEIV(
        df,
        effects=effects,
        options=FEIVOptions(estimator="gmm", **options),
        **IV_ARGS,
    ).fit()


def _re(df, *, two_way=False, **options):
    effects = ["entity", "time"] if two_way else ["entity"]
    return RE(
        df, y="y", x=X, effects=effects, options=REOptions(**options)
    ).fit()


def _did(df, **options):
    return DID(
        df,
        y="y",
        treated="d",
        treatment_time="start",
        entity="entity",
        time="time",
        options=DIDOptions(**options),
    ).fit()


# 手法（と、結果の形が変わるオプション）ごとの、受け付ける`cov_type`の全体。
# `test_cov_types_cover_every_value_the_option_accepts`が、パッケージが受け付ける値と
# 食い違うと失敗する（`cov_type`を足したら、ここにも足す）。
COV_TYPES_BY_METHOD = {
    "ols": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "ols-no-intercept": (
        "classical",
        "hc0",
        "hc1",
        "hc2",
        "hc3",
        "hac",
        "cluster",
    ),
    "wls": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "logit": ("classical", "opg", "hc0", "hc1", "cluster"),
    "probit": ("classical", "opg", "hc0", "hc1", "cluster"),
    "tobit": ("classical", "opg", "hc0", "hc1", "cluster"),
    "ordered-logit": ("classical", "opg", "hc0", "hc1", "cluster"),
    "ordered-probit": ("classical", "opg", "hc0", "hc1", "cluster"),
    "2sls": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "gmm": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "liml": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "fuller": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "kclass": ("classical", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"),
    "fe": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "fe-two-way": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "fe-iv": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "fe-iv-two-way": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "fe-gmm": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "fe-gmm-two-way": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "re": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "re-two-way": ("classical", "hc1", "hc2", "hc3", "cluster", "dk"),
    "did": ("robust", "cluster"),
}

# 手法ごとの、`cov_type`以外の固定のオプション。
METHOD_OPTIONS = {
    "ols": (_ols, {}),
    "ols-no-intercept": (_ols, {"include_intercept": False}),
    "wls": (_wls, {}),
    "logit": (_logit, {}),
    "probit": (_probit, {}),
    "tobit": (_tobit, {}),
    "ordered-logit": (_ordered_logit, {}),
    "ordered-probit": (_ordered_probit, {}),
    "2sls": (_iv, {}),
    "gmm": (_iv, {"estimator": "gmm"}),
    "liml": (_iv, {"estimator": "liml"}),
    "fuller": (_iv, {"estimator": "liml", "fuller_alpha": 1.0}),
    "kclass": (_iv, {"estimator": "kclass", "kappa": 0.5}),
    "fe": (_fe, {}),
    "fe-two-way": (_fe, {"two_way": True}),
    "fe-iv": (_fe_iv, {}),
    "fe-iv-two-way": (_fe_iv, {"two_way": True}),
    "fe-gmm": (_fe_iv_gmm, {}),
    "fe-gmm-two-way": (_fe_iv_gmm, {"two_way": True}),
    "re": (_re, {}),
    "re-two-way": (_re, {"two_way": True}),
    "did": (_did, {}),
}

# `cov_type`が列を要求するときに足すオプション（HACは重複のない順序列、DKは時点列）。
COV_TYPE_OPTIONS = {
    "hac": {"hac_time": "row"},
    "cluster": {"cluster": "entity"},
    "dk": {"dk_time": "time"},
}

CASES = {
    f"{method}-{cov_type}": (
        METHOD_OPTIONS[method][0],
        {
            **METHOD_OPTIONS[method][1],
            "cov_type": cov_type,
            **COV_TYPE_OPTIONS.get(cov_type, {}),
        },
    )
    for method, cov_types in COV_TYPES_BY_METHOD.items()
    for cov_type in cov_types
}


@pytest.fixture(scope="module", params=list(CASES))
def res(request, panel_df):
    fit, options = CASES[request.param]
    # HACは重複のない順序列を要る
    return fit(panel_df.with_row_index("row"), **options)


@pytest.mark.parametrize("method", list(COV_TYPES_BY_METHOD))
def test_cov_types_cover_every_value_the_option_accepts(method, panel_df):
    """表の`cov_type`が、パッケージが受け付ける値の全体と一致する。

    未知の値を渡したときのエラーが、受け付ける値の一覧を`allowed`に持つ。
    """
    fit, options = METHOD_OPTIONS[method]
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value="not-a-cov-type",
    ) as caught:
        fit(
            panel_df.with_row_index("row"),
            **{**options, "cov_type": "not-a-cov-type"},
        )
    assert sorted(caught.value.params["allowed"]) == sorted(
        COV_TYPES_BY_METHOD[method]
    ), f"{method}: update COV_TYPES_BY_METHOD"


def test_cov_params_is_keyed_by_param_names_on_both_axes(res):
    assert list(res.cov_params) == res.param_names
    for row in res.cov_params.values():
        assert list(row) == res.param_names


def test_cov_params_is_symmetric(res):
    """非対角成分の丸め誤差は`sqrt(V_aa·V_bb)`の大きさなので、その尺度で比べる
    （成分自身の大きさで割ると、相関の小さい組で対称でも失敗する）。"""
    cov = res.cov_params
    for a in res.param_names:
        for b in res.param_names:
            scale = math.sqrt(cov[a][a] * cov[b][b])
            assert_close(
                cov[a][b],
                cov[b][a],
                f"cov_params/{a}/{b}",
                rtol=0.0,
                atol=_TOL["rtol_symmetry"] * scale,
            )


def test_cov_params_diagonal_is_squared_std_errors(res):
    assert_dict_close(
        {name: math.sqrt(res.cov_params[name][name]) for name in res.params},
        res.std_errors,
        "sqrt(diag(cov_params))",
        rtol=_TOL["rtol_identity"],
        atol=0.0,
    )


def test_cov_params_gives_standard_error_of_a_linear_combination(panel_df):
    """`b1 + b2`の標準誤差を`cov_params`から組み立てられる（利用者の主な用途）。

    `y = a + (b1 + b2) x1 + b2 (x2 - x1)`と書き直した回帰では、`x1`の係数が`b1 + b2`なので、
    その標準誤差が`cov_params`から組み立てた値と一致する。
    """
    res = _ols(panel_df)
    cov = res.cov_params
    var = cov["x1"]["x1"] + cov["x2"]["x2"] + 2.0 * cov["x1"]["x2"]
    reparametrized = OLS(
        panel_df.with_columns(diff=panel_df["x2"] - panel_df["x1"]),
        y="y",
        x=["x1", "diff"],
    ).fit()
    assert_close(
        reparametrized.params["x1"],
        res.params["x1"] + res.params["x2"],
        "b1 + b2",
        rtol=_TOL["rtol_reparametrization"],
        atol=0.0,
    )
    assert_close(
        math.sqrt(var),
        reparametrized.std_errors["x1"],
        "se(b1 + b2)",
        rtol=_TOL["rtol_reparametrization"],
        atol=0.0,
    )


def test_tobit_cov_params_includes_sigma(panel_df):
    res = _tobit(panel_df)
    assert res.param_names[-1] == "sigma"
    assert list(res.cov_params["sigma"]) == res.param_names


# ── 多項ロジット（`cov_params`はカテゴリと係数名の4段） ────────────────

MULTINOMIAL_COV_TYPES = ("classical", "hc0", "hc1", "opg", "cluster")


def _multinomial_logit(df, **options):
    return MultinomialLogit(
        df, y="y_ord", x=X, options=MultinomialLogitOptions(**options)
    ).fit()


def test_multinomial_cov_types_cover_every_value_the_option_accepts(panel_df):
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value="not-a-cov-type",
    ) as caught:
        _multinomial_logit(panel_df, cov_type="not-a-cov-type")
    assert sorted(caught.value.params["allowed"]) == sorted(
        MULTINOMIAL_COV_TYPES
    )


@pytest.mark.parametrize("cov_type", MULTINOMIAL_COV_TYPES)
def test_multinomial_cov_params_is_symmetric_and_matches_std_errors(
    panel_df, cov_type
):
    options = {"cov_type": cov_type, **COV_TYPE_OPTIONS.get(cov_type, {})}
    res = _multinomial_logit(panel_df, **options)
    keys = [(code, name) for code in res.params for name in res.param_names]

    for a, i in keys:
        assert_close(
            math.sqrt(res.cov_params[a][i][a][i]),
            res.std_errors[a][i],
            f"se/{a}/{i}",
            rtol=_TOL["rtol_identity"],
            atol=0.0,
        )
        for b, j in keys:
            scale = res.std_errors[a][i] * res.std_errors[b][j]
            assert_close(
                res.cov_params[a][i][b][j],
                res.cov_params[b][j][a][i],
                f"symmetry/{a}/{i}/{b}/{j}",
                rtol=0.0,
                atol=_TOL["rtol_symmetry"] * scale,
            )


# ── Heckman（`cov_params`は方程式と係数名の4段） ────────────────────────

HECKMAN_COV_TYPES = {
    "two_step": ("classical", "hc0", "hc1", "cluster"),
    "mle": ("classical", "opg", "hc0", "hc1", "cluster"),
}
HECKMAN_CASES = [
    (estimator, cov_type)
    for estimator, cov_types in HECKMAN_COV_TYPES.items()
    for cov_type in cov_types
]


def _heckman(df, **options):
    return Heckman(
        df,
        y="ys",
        x=X,
        selected="s",
        x_select=["x1", "z2"],
        options=HeckmanOptions(**options),
    ).fit()


@pytest.mark.parametrize("estimator", list(HECKMAN_COV_TYPES))
def test_heckman_cov_types_cover_every_value_the_option_accepts(
    panel_df, estimator
):
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value="not-a-cov-type",
    ) as caught:
        _heckman(panel_df, estimator=estimator, cov_type="not-a-cov-type")
    assert sorted(caught.value.params["allowed"]) == sorted(
        HECKMAN_COV_TYPES[estimator]
    )


@pytest.mark.parametrize(("estimator", "cov_type"), HECKMAN_CASES)
def test_heckman_cov_params_is_symmetric_and_matches_std_errors(
    panel_df, estimator, cov_type
):
    options = {"cov_type": cov_type, **COV_TYPE_OPTIONS.get(cov_type, {})}
    res = _heckman(panel_df, estimator=estimator, **options)
    keys = [
        (equation, name)
        for equation, names in res.param_names.items()
        for name in names
    ]
    assert list(res.cov_params) == list(res.param_names)

    for a, i in keys:
        assert_close(
            math.sqrt(res.cov_params[a][i][a][i]),
            res.std_errors[a][i],
            f"se/{a}/{i}",
            rtol=_TOL["rtol_identity"],
            atol=0.0,
        )
        for b, j in keys:
            scale = res.std_errors[a][i] * res.std_errors[b][j]
            assert_close(
                res.cov_params[a][i][b][j],
                res.cov_params[b][j][a][i],
                f"symmetry/{a}/{i}/{b}/{j}",
                rtol=0.0,
                atol=_TOL["rtol_symmetry"] * scale,
            )
