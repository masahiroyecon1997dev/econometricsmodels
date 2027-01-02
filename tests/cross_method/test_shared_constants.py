"""フィクスチャ生成とテストが共有する定数のうち、`cov_type`等の受け付ける値の一覧のテスト。

生成スクリプトとテストは同じ定数でパラメータ化するため、要素を誤って消すとフィクスチャと
テストが一緒に減り、どのテストも失敗しない。`test_shared_constants*.py`は、各定数を、定数とは
別の正（パッケージが受け付ける値、データセットのシナリオの一覧）と突き合わせる。

- このファイル: `cov_type`・`solver`・`at`等は、未知の値を渡したときのエラーが持つ`allowed`と
  一致する。テストはフィクスチャ生成スクリプト（`generate_*`）をimportしない（共有する定義は
  `benchmark/`の定数・ケース定義のモジュールに置く）。公開ドキュメントに書いた許容誤差が、
  テストの値と一致する。
- `test_shared_constants_scenarios.py`: シナリオの一覧と、そのケース。データセットの全シナリオ
  から、エラーパス確認用を除いたものと一致する。パネルは、分類ごとに除くシナリオが違う。
- `test_shared_constants_lists_<系統>.py`: 突き合わせる相手がない一覧（意図して一部だけにした
  一覧、実データのケース、定数から導出していて相手と一緒に減る一覧）。期待値をファイルに直接書く。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _constants import MARGEFF_AT
from _dtype_helpers import make_frame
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

from benchmark.causal import did_cases
from benchmark.common import hac_kernel_keys
from benchmark.iv import (
    constants as iv_constants,
)
from benchmark.iv.constants import IV_COV_TYPES
from benchmark.iv.k_class_cases import K_CLASS_ESTIMATORS
from benchmark.linear import constants as linear_constants
from benchmark.nonlinear import constants as nonlinear_constants
from benchmark.nonlinear.constants import MLE_COV_TYPES, MLE_SOLVERS
from benchmark.panel import (
    dk_kernel_cases,
    fe_iv_gmm_cases,
    re_variance_method_cases,
)
from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)

X = ["x1", "x2"]
UNKNOWN = "not-a-value"
TESTS_DIR = Path(__file__).resolve().parents[1]


def _ols(df, **options):
    return OLS(df, y="y", x=X, options=OLSOptions(**options)).fit()


def _wls(df, **options):
    return WLS(df, y="y", x=X, weight="w", options=WLSOptions(**options)).fit()


def _iv(df, **options):
    return IV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z", "z2"],
        options=IVOptions(**options),
    ).fit()


def _fe_dk(df, **options):
    return FE(
        df,
        y="y",
        x=X,
        effects=["entity"],
        options=FEOptions(cov_type="dk", dk_time="t", **options),
    ).fit()


def _logit(df, **options):
    return Logit(df, y="y01", x=X, options=LogitOptions(**options)).fit()


def _probit(df, **options):
    return Probit(df, y="y01", x=X, options=ProbitOptions(**options)).fit()


def _tobit(df, **options):
    return Tobit(df, y="yc", x=X, options=TobitOptions(**options)).fit()


def _multinomial_logit(df, **options):
    return MultinomialLogit(
        df, y="yo", x=X, options=MultinomialLogitOptions(**options)
    ).fit()


def _ordered_logit(df, **options):
    return OrderedLogit(
        df, y="yo", x=X, options=OrderedLogitOptions(**options)
    ).fit()


def _ordered_probit(df, **options):
    return OrderedProbit(
        df, y="yo", x=X, options=OrderedProbitOptions(**options)
    ).fit()


def _fe(df, **options):
    return FE(
        df, y="y", x=X, effects=["entity"], options=FEOptions(**options)
    ).fit()


def _re(df, **options):
    return RE(
        df, y="y", x=X, effects=["entity"], options=REOptions(**options)
    ).fit()


def _feiv(df, **options):
    return FEIV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z", "z2"],
        effects=["entity"],
        options=FEIVOptions(**options),
    ).fit()


def _did(df, **options):
    return DID(
        df, "y", "d", "start", "entity", "t", options=DIDOptions(**options)
    ).fit()


PANEL_FITS = {
    "fe": _fe,
    "re": _re,
    "fe-iv": _feiv,
    "fe-gmm": lambda df, **options: _feiv(df, estimator="gmm", **options),
}


def _heckman(df, **options):
    return Heckman(
        df, "ys", X, "s", ["x1", "z"], options=HeckmanOptions(**options)
    ).fit()


MLE_FITS = {
    "logit": _logit,
    "probit": _probit,
    "tobit": _tobit,
    "multinomial-logit": _multinomial_logit,
    "ordered-logit": _ordered_logit,
    "ordered-probit": _ordered_probit,
}


def _allowed(option: str, call) -> list[str]:
    """`option`に未知の値を渡す`call`のエラーが持つ、受け付ける値の一覧。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE, option=option, value=UNKNOWN
    ) as caught:
        call()
    return sorted(caught.value.params["allowed"])


# ── 受け付ける値の一覧 ────────────────────────────────────────────────


@pytest.mark.parametrize("fit", [_ols, _wls], ids=["ols", "wls"])
def test_linear_cov_types_are_every_accepted_value_except_cluster(fit):
    df = make_frame()
    allowed = _allowed("cov_type", lambda: fit(df, cov_type=UNKNOWN))
    assert sorted([*linear_constants.COV_TYPES, "cluster"]) == allowed


def test_iv_cov_types_are_every_accepted_value():
    df = make_frame()
    assert sorted(IV_COV_TYPES) == _allowed(
        "cov_type", lambda: _iv(df, cov_type=UNKNOWN)
    )


@pytest.mark.parametrize("method", list(MLE_FITS))
def test_mle_cov_types_are_every_accepted_value(method):
    df = make_frame()
    fit = MLE_FITS[method]
    assert sorted(MLE_COV_TYPES) == _allowed(
        "cov_type", lambda: fit(df, cov_type=UNKNOWN)
    )


def test_iv_linearmodels_and_ivreg_only_cov_types_split_the_non_cluster_ones():
    # `linearmodels`が持つ`cov_type`と、Rの`ivreg`だけが持つ`cov_type`で、
    # `cluster`以外の全体になる（どちらかが減ると、受け付ける値が照合されなくなる）。
    split = [
        *iv_constants.LINEARMODELS_COV_TYPES,
        *iv_constants.IVREG_ONLY_COV_TYPES,
    ]
    assert sorted(split) == sorted(c for c in IV_COV_TYPES if c != "cluster")


def test_mle_statsmodels_cov_types_are_the_non_cluster_ones_it_implements():
    # statsmodelsのdiscrete modelには`hc1`が無い。順序モデルはさらに`opg`も無い。
    non_cluster = [c for c in MLE_COV_TYPES if c != "cluster"]
    assert nonlinear_constants.STATSMODELS_COV_TYPES == [
        c for c in non_cluster if c != "hc1"
    ]
    assert nonlinear_constants.ORDERED_STATSMODELS_COV_TYPES == [
        c for c in non_cluster if c not in ("opg", "hc1")
    ]
    # `MNLogit`も`hc1`を持たず、`opg`はRが主リファレンス。
    assert nonlinear_constants.MULTINOMIAL_STATSMODELS_COV_TYPES == [
        c for c in non_cluster if c not in ("opg", "hc1")
    ]


@pytest.mark.parametrize(
    ("estimator", "cov_types"),
    [
        ("two_step", nonlinear_constants.HECKMAN_COV_TYPES),
        ("mle", MLE_COV_TYPES),
    ],
)
def test_heckman_cov_types_are_every_accepted_value(estimator, cov_types):
    df = make_frame()
    allowed = _allowed(
        "cov_type", lambda: _heckman(df, estimator=estimator, cov_type=UNKNOWN)
    )
    assert sorted(cov_types) == allowed


# `solver`と`at`の値は、Heckman（1段目のProbitと限界効果）も同じ一覧を受け付ける。
SOLVER_FITS = {**MLE_FITS, "heckman": _heckman}


@pytest.mark.parametrize("method", list(SOLVER_FITS))
def test_mle_solvers_are_every_accepted_value(method):
    df = make_frame()
    fit = SOLVER_FITS[method]
    assert sorted(MLE_SOLVERS) == _allowed(
        "solver", lambda: fit(df, solver=UNKNOWN)
    )


@pytest.mark.parametrize("method", list(SOLVER_FITS))
def test_marginal_effects_at_values_are_every_accepted_value(method):
    res = SOLVER_FITS[method](make_frame())
    assert sorted(MARGEFF_AT) == _allowed(
        "at", lambda: res.marginal_effects(at=UNKNOWN)
    )


def test_dk_kernel_cases_cover_every_accepted_kernel_except_bartlett():
    # Bartlettは各手法のfixest・plmの照合が持つ。
    df = make_frame()
    allowed = _allowed("dk_kernel", lambda: _fe_dk(df, dk_kernel=UNKNOWN))
    assert sorted(["bartlett", *dk_kernel_cases.KERNELS]) == allowed


def test_hac_kernel_cases_cover_every_accepted_kernel_except_bartlett():
    # Bartlettは各手法のstatsmodels・linearmodels・Rの照合が持つ。
    df = make_frame()
    allowed = _allowed(
        "hac_kernel",
        lambda: _ols(df, cov_type="hac", hac_time="t", hac_kernel=UNKNOWN),
    )
    assert sorted(["bartlett", *hac_kernel_keys.KERNELS]) == allowed


@pytest.mark.parametrize("method", list(PANEL_FITS))
def test_panel_cov_types_are_every_accepted_value(method):
    df = make_frame()
    fit = PANEL_FITS[method]
    assert sorted(PANEL_COV_TYPES) == _allowed(
        "cov_type", lambda: fit(df, cov_type=UNKNOWN)
    )


def test_re_variance_methods_are_every_accepted_value():
    df = make_frame()
    allowed = _allowed(
        "variance_method", lambda: _re(df, variance_method=UNKNOWN)
    )
    assert sorted(re_variance_method_cases.ALL_METHODS) == allowed


def test_iv_k_class_estimators_cover_every_k_class_estimator():
    df = make_frame()
    allowed = _allowed("estimator", lambda: _iv(df, estimator=UNKNOWN))
    k_class = {s["estimator"] for s in K_CLASS_ESTIMATORS.values()}
    # `2sls`・`gmm`は別のフィクスチャが持つ。
    assert sorted({*k_class, "2sls", "gmm"}) == allowed


def test_iv_gmm_weight_types_are_every_accepted_value():
    df = make_frame()
    allowed = _allowed(
        "gmm_weight_type",
        lambda: _iv(df, estimator="gmm", gmm_weight_type=UNKNOWN),
    )
    assert sorted(["classical", *iv_constants.OTHER_WEIGHT_TYPES]) == allowed


@pytest.mark.parametrize(
    ("option", "field"),
    [("gmm_type", "gmm_type"), ("gmm_weight_type", "weight")],
)
def test_fe_gmm_specs_use_every_accepted_value(option, field):
    df = make_frame()
    allowed = _allowed(
        option, lambda: _feiv(df, estimator="gmm", **{option: UNKNOWN})
    )
    used = {
        getattr(spec, field)
        for spec in [*fe_iv_gmm_cases.ALL_SPECS, *fe_iv_gmm_cases.CUE_SPECS]
    }
    # `one_step`は重み行列を使わない（`weight=None`）。
    assert sorted(used - {None}) == allowed


@pytest.mark.parametrize(
    ("option", "values"),
    [
        ("cov_type", did_cases.COV_TYPES),
        ("control_group", did_cases.CONTROL_GROUPS),
        ("relative_time", did_cases.RELATIVE_TIMES),
    ],
)
def test_did_cases_use_every_accepted_value(option, values):
    df = make_frame()
    allowed = _allowed(option, lambda: _did(df, **{option: UNKNOWN}))
    assert sorted(values) == allowed


# ── テストのimport ────────────────────────────────────────────────────


def _imported_modules(path: Path) -> list[str]:
    modules = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules += [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            modules += [a.name for a in node.names]
    return modules


def test_tests_do_not_import_fixture_generator_scripts():
    offenders = sorted(
        f"{path.relative_to(TESTS_DIR)}: {module}"
        for path in TESTS_DIR.rglob("*.py")
        for module in _imported_modules(path)
        if module.startswith("benchmark.") and ".fixtures.generate_" in module
    )
    assert offenders == []


# ── 公開ドキュメントに書いた許容誤差 ──────────────────────────────────


def _documented(value: float) -> str:
    """`1e-05`を、ドキュメントの書き方（`1e-5`）にする。"""
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"`{mantissa}e-{abs(int(exponent))}`"


@pytest.mark.parametrize(
    ("key", "name", "needle"),
    [
        ("wls_diagnostics_reference", "rtol", "WLS post-estimation tests"),
        (
            "wls_diagnostics_reference",
            "rtol_ill_conditioned",
            "WLS post-estimation tests",
        ),
        (
            "wls_diagnostics_crosscheck",
            "atol_dw_exact",
            "WLS post-estimation tests",
        ),
        ("wls_diagnostics_api", "rtol", "WLS post-estimation tests"),
    ],
)
def test_verification_guide_states_the_wls_diagnostic_tolerances(
    key, name, needle
):
    """`docs/guide/verification.md`のWLS診断の行に、テストが使う許容誤差が書かれている。"""
    value = TOLERANCES[key][name]
    rows = [
        line
        for line in (TESTS_DIR.parent / "docs/guide/verification.md")
        .read_text()
        .splitlines()
        if line.startswith(f"| {needle}")
    ]
    assert rows, needle
    assert any(_documented(value) in row for row in rows), (key, name, value)
