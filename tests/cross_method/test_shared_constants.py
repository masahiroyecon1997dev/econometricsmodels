"""フィクスチャ生成とテストが共有する定数のテスト。

生成スクリプトとテストは同じ定数でパラメータ化するため、要素を誤って消すとフィクスチャと
テストが一緒に減り、どのテストも失敗しない。ここでは各定数を、定数とは別の正（パッケージが
受け付ける値、データセットのシナリオの一覧）と突き合わせる。

- `cov_type`・`solver`・`at`: 未知の値を渡したときのエラーが持つ`allowed`と一致する。
- シナリオ: データセットの全シナリオから、エラーパス確認用を除いたものと一致する。
  パネルは、分類ごとに除くシナリオが違う。
- 突き合わせる相手がない一覧（意図して一部だけにした一覧、実データのケース、突き合わせから
  除くシナリオ、定数から導出していて相手と一緒に減る一覧）は、期待値をこのファイルに
  直接書く。フィクスチャJSONは同じ定数から生成するので、相手にならない
  （定数を減らして再生成すると、JSONからも消える）。一覧を変えるときは両方を直す。
- Driscoll-Kraayのカーネルの照合ケース: カーネルはパッケージが受け付ける値、手法・
  データ・バンド幅は`docs/guide/verification-details.md`に載せた範囲（ここに書き写した
  一覧）と一致する。
- テストはフィクスチャ生成スクリプト（`generate_*`）をimportしない（共有する定義は
  `benchmark/`の定数・ケース定義のモジュールに置く）。
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest
from _constants import DATA_DIR, MARGEFF_AT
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

from benchmark.causal import datasets as did_datasets
from benchmark.causal import did_cases
from benchmark.common import hac_kernel_keys
from benchmark.iv import (
    constants as iv_constants,
)
from benchmark.iv import (
    datasets as iv_datasets,
)
from benchmark.iv import hac_kernel_cases as iv_hac_kernel_cases
from benchmark.iv.constants import IV_COV_TYPES, PGMM_MODELS
from benchmark.iv.datasets import WINDMEIJER_PANEL_SCENARIOS
from benchmark.iv.k_class_cases import K_CLASS_CASES, K_CLASS_ESTIMATORS
from benchmark.iv.references import mop_oracle_cases
from benchmark.linear import constants as linear_constants
from benchmark.linear import datasets as linear_datasets
from benchmark.linear import hac_kernel_cases as linear_hac_kernel_cases
from benchmark.nonlinear import constants as nonlinear_constants
from benchmark.nonlinear import datasets as nonlinear_datasets
from benchmark.nonlinear import heckman_cases
from benchmark.nonlinear.constants import MLE_COV_TYPES, MLE_SOLVERS
from benchmark.nonlinear.fixtures import (
    _ordered_fixtures,
    _tobit_fixtures,
)
from benchmark.panel import (
    datasets as panel_datasets,
)
from benchmark.panel import (
    dk_kernel_cases,
    fe_cases,
    fe_iv_cases,
    fe_iv_datasets,
    fe_iv_gmm_cases,
    fe_iv_real,
    fe_multi_way_cases,
    re_cases,
    re_gls_cases,
    re_null_model_cases,
    re_residuals_cases,
    re_statsmodels_cluster_cases,
    re_time_invariant_cases,
    re_two_way_cases,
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


# ── 突き合わせる相手がない一覧 ────────────────────────────────────────

SIX = ["classical", "hc1", "hc2", "hc3", "cluster", "dk"]
FIVE = ["classical", "hc1", "hc2", "hc3", "cluster"]
TWO = ["classical", "hc1"]


def _cov_case(case):
    return (case.key, case.cov_type, case.cluster, case.dk_bandwidth)


def _variance_cases(cases):
    return {case.name: (case.csv, case.x, case.methods) for case in cases}


PINNED_LISTS = {
    # DIDの参照値のシナリオ・実データと、全ての組み合わせを調べるシナリオ。
    "did.SCENARIOS": (
        list(did_cases.SCENARIOS),
        [
            "baseline",
            "small_n",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "heavy_tails",
            "large_level",
            "single_unit_cohort",
            "many_cohorts",
            "two_by_two",
            "common_timing",
            "unequal_spacing",
            "coinciding_relative_time",
            "no_never_treated",
            "cluster_imbalanced",
            "two_clusters",
            "unbalanced",
            "unbalanced_small",
            "rcs_baseline",
            "rcs_common_timing",
        ]
        + [
            f"dr_{name}"
            for name in (
                "baseline",
                "small_n",
                "high_variance",
                "heteroskedastic",
                "autocorrelated",
                "heavy_tails",
                "large_level",
                "single_unit_cohort",
                "many_cohorts",
                "two_by_two",
                "common_timing",
                "unequal_spacing",
                "coinciding_relative_time",
                "no_never_treated",
                "cluster_imbalanced",
                "two_clusters",
                "unbalanced",
                "unbalanced_small",
                "rcs_baseline",
                "rcs_common_timing",
            )
        ]
        + ["dr_collinear", "dr_scales", "dr_outliers", "dr_many_covariates"]
        + ["dr_trimming", "dr_trimming_rcs"],
    ),
    "did.REAL_DATASETS": (
        list(did_datasets.REAL_DATASETS),
        [
            "kielmc",
            "injury_ky",
            "ezunem",
            "jtrain_hrsemp",
            "jtrain_lscrap",
            "dr_kielmc",
            "dr_injury_ky",
            "dr_jtrain_lscrap",
            "dr_jtrain_hrsemp",
        ],
    ),
    "did.REAL_COVARIATES": (
        list(did_datasets.REAL_COVARIATES),
        [
            "dr_kielmc",
            "dr_injury_ky",
            "dr_jtrain_lscrap",
            "dr_jtrain_hrsemp",
        ],
    ),
    "did.DR_SHAPE_KINDS": (
        [design.kind for design in did_datasets.DR_SHAPE_DESIGNS.values()],
        ["collinear", "scales", "outliers", "many", "trimming", "trimming"],
    ),
    "did.PER_CELL_REFERENCE": (
        list(did_cases.PER_CELL_REFERENCE),
        ["dr_small_n"],
    ),
    "did.FULL_GRID_SCENARIOS": (
        list(did_cases.FULL_GRID_SCENARIOS),
        [
            "baseline",
            "unequal_spacing",
            "coinciding_relative_time",
            "unbalanced",
            "rcs_baseline",
        ],
    ),
    "did.ANTICIPATIONS": (list(did_cases.ANTICIPATIONS), [0, 1]),
    "did.LONG_ANTICIPATION": (
        [
            list(did_cases.LONG_ANTICIPATION_SCENARIOS),
            did_cases.LONG_ANTICIPATION,
        ],
        [["baseline", "unbalanced", "rcs_baseline"], 2],
    ),
    "did.NOT_YET_TREATED_ONLY": (
        list(did_cases.NOT_YET_TREATED_ONLY),
        ["no_never_treated"],
    ),
    "did.NO_ANTICIPATION": (
        list(did_cases.NO_ANTICIPATION),
        [
            "two_by_two",
            "kielmc",
            "injury_ky",
            "jtrain_hrsemp",
            "jtrain_lscrap",
            "dr_kielmc",
            "dr_injury_ky",
            "dr_jtrain_lscrap",
            "dr_jtrain_hrsemp",
        ],
    ),
    "did.REAL_VALUES_RELATIVE_TIME": (
        list(did_cases.REAL_VALUES_RELATIVE_TIME),
        ["kielmc"],
    ),
    "did.CONFIDENCE_LEVEL": (
        [did_cases.CONFIDENCE_LEVEL_SCENARIO, did_cases.CONFIDENCE_LEVEL],
        ["baseline", 0.9],
    ),
    "did.CROSSCHECK_SCENARIOS": (
        list(did_cases.CROSSCHECK_SCENARIOS),
        [
            "two_by_two",
            "common_timing",
            "rcs_common_timing",
            "kielmc",
            "injury_ky",
        ],
    ),
    "did.DR_CROSSCHECK_SCENARIOS": (
        list(did_cases.DR_CROSSCHECK_SCENARIOS),
        [
            "dr_baseline",
            "dr_small_n",
            "dr_high_variance",
            "dr_heteroskedastic",
            "dr_autocorrelated",
            "dr_heavy_tails",
            "dr_large_level",
            "dr_single_unit_cohort",
            "dr_many_cohorts",
            "dr_two_by_two",
            "dr_common_timing",
            "dr_unequal_spacing",
            "dr_coinciding_relative_time",
            "dr_no_never_treated",
            "dr_cluster_imbalanced",
            "dr_two_clusters",
            "dr_rcs_baseline",
            "dr_rcs_common_timing",
            "dr_collinear",
            "dr_scales",
            "dr_outliers",
            "dr_many_covariates",
            "dr_kielmc",
            "dr_injury_ky",
            "dr_jtrain_lscrap",
        ],
    ),
    # LIML・Fuller・k-classの照合（linearmodels・ivreg2r）の推定量の設定と、ケースの数。
    "iv.K_CLASS_ESTIMATORS": (
        list(K_CLASS_ESTIMATORS),
        ["liml", "fuller1", "fuller4", "kclass"],
    ),
    "iv.K_CLASS_CASES": (
        list(K_CLASS_CASES),
        [
            "baseline",
            "just_identified",
            "weak_instruments",
            "small_n",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "invalid_instrument",
            "many_regressors",
            "outlier_regressor",
            "multi_endog_baseline",
            "multi_endog_just_identified",
            "multi_endog_weak_instruments",
            "multi_endog_heteroskedastic",
            "multi_endog_autocorrelated",
            "multi_endog_small_n",
            "three_endog",
            "card",
            "df1",
            "no_intercept_baseline",
            "no_intercept_just_identified",
            "no_intercept_x_exog_empty",
            "no_intercept_multi_endog",
            "cluster",
            "cluster_imbalanced",
            "cluster_g2",
            "cluster_multi_endog",
            "cluster_high_condition_number",
            "cluster_moderate_multicollinearity",
            "cluster_card",
            "cluster_no_intercept",
            "weighted",
            "weighted_cluster",
            "confidence_level",
            "confidence_level_cluster",
        ],
    ),
    # Windmeijer補正の外部照合（plm::pgmm）。意図して2つのパネルと2つの段階だけを比べる。
    "iv.WINDMEIJER_PANEL_SCENARIOS": (
        list(WINDMEIJER_PANEL_SCENARIOS),
        ["baseline", "short"],
    ),
    "iv.PGMM_MODELS": (
        PGMM_MODELS,
        {"one_step": "onestep", "two_step": "twosteps"},
    ),
    "fe.REFERENCE_COV_TYPES": (fe_cases.REFERENCE_COV_TYPES, TWO),
    "fe.WAGEPAN_REFERENCE_COV_TYPES": (
        fe_cases.WAGEPAN_REFERENCE_COV_TYPES,
        TWO,
    ),
    "fe.CROSSCHECK_COV_TYPES": (fe_cases.CROSSCHECK_COV_TYPES, SIX),
    "fe.WAGEPAN_CROSSCHECK_COV_TYPES": (
        fe_cases.WAGEPAN_CROSSCHECK_COV_TYPES,
        SIX,
    ),
    "fe.SCENARIO_COV_TYPES": (
        fe_cases.SCENARIO_COV_TYPES,
        {"many_regressors": FIVE},
    ),
    "fe.PLM_COV_TYPES": (fe_cases.PLM_COV_TYPES, ["cluster", "dk"]),
    "fe.WAGEPAN_PLM_COV_TYPES": (
        fe_cases.WAGEPAN_PLM_COV_TYPES,
        ["cluster", "dk"],
    ),
    "fe.ROBUST_BOUNDARY_COV_TYPES": (
        fe_cases.ROBUST_BOUNDARY_COV_TYPES,
        ["hc1", "hc2", "hc3"],
    ),
    "re.REFERENCE_COV_TYPES": (re_cases.REFERENCE_COV_TYPES, TWO),
    "re.WAGEPAN_REFERENCE_COV_TYPES": (
        re_cases.WAGEPAN_REFERENCE_COV_TYPES,
        TWO,
    ),
    "re.CROSSCHECK_COV_TYPES": (re_cases.CROSSCHECK_COV_TYPES, SIX),
    "re.WAGEPAN_CROSSCHECK_COV_TYPES": (
        re_cases.WAGEPAN_CROSSCHECK_COV_TYPES,
        SIX,
    ),
    "re.HAUSMAN_COV_TYPES": (re_cases.HAUSMAN_COV_TYPES, SIX),
    "re.SCENARIO_COV_TYPES": (
        re_cases.SCENARIO_COV_TYPES,
        {"many_regressors": ["classical", "hc1", "hc2", "hc3"]},
    ),
    "re.WAGEPAN_DATASETS": (
        re_cases.WAGEPAN_DATASETS,
        ["wagepan", "wagepan_unbalanced", "wagepan_time_invariant"],
    ),
    "re_null_model.COV_TYPES": (re_null_model_cases.COV_TYPES, SIX),
    "re_null_model.CASES": (
        [c.name for c in re_null_model_cases.CASES],
        [
            "balanced",
            "small_unbalanced",
            "high_variance_unbalanced",
            "zero_entity_variance",
            "zero_entity_variance_unbalanced",
            "wagepan",
        ],
    ),
    "re_two_way.COV_TYPES": (re_two_way_cases.COV_TYPES, SIX),
    "re_two_way.VARIANCE_METHODS": (
        re_two_way_cases.VARIANCE_METHODS,
        ["swamy_arora", "wallace_hussain", "amemiya"],
    ),
    "re_two_way.UNBALANCED_CASES": (
        list(re_two_way_cases.UNBALANCED_CASES),
        [
            "baseline",
            "low_missing",
            "high_missing",
            "disconnected",
            "nearly_disconnected",
            "skewed_counts",
            "small_panel",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "cross_sectionally_correlated",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "outlier_regressor",
            "one_dimensional_all",
            "one_dimensional_entity_only",
            "one_dimensional_time_only",
            "absolute_year",
            "absolute_year_centred",
            "one_dimensional_only",
            "mundlak",
            "repeated_rows",
        ],
    ),
    "re_two_way.WAGEPAN_UNBALANCED_CASES": (
        list(re_two_way_cases.WAGEPAN_UNBALANCED_CASES),
        ["wagepan_unbalanced", "wagepan_unbalanced_time_varying"],
    ),
    "re_time_invariant.COV_TYPES": (re_time_invariant_cases.COV_TYPES, SIX),
    "re_time_invariant.WAGEPAN_COV_TYPES": (
        re_time_invariant_cases.WAGEPAN_COV_TYPES,
        FIVE,
    ),
    "re_variance_method.ALL_COV_TYPES": (
        re_variance_method_cases.ALL_COV_TYPES,
        SIX,
    ),
    "re_variance_method.PARTIAL_COV_TYPES": (
        re_variance_method_cases.PARTIAL_COV_TYPES,
        ["classical", "cluster"],
    ),
    "re_residuals.SCENARIOS": (
        list(re_residuals_cases.SCENARIOS),
        ["one_way_balanced", "one_way_unbalanced", "two_way_balanced"],
    ),
    "re_residuals.LINEARMODELS_SCENARIOS": (
        re_residuals_cases.LINEARMODELS_SCENARIOS,
        ["one_way_balanced", "one_way_unbalanced"],
    ),
    "re_gls.COV_TYPES": (re_gls_cases.COV_TYPES, ["classical", "cluster"]),
    "re_statsmodels_cluster.EXCLUDED_SCENARIOS": (
        re_statsmodels_cluster_cases.EXCLUDED_SCENARIOS,
        ["many_regressors"],
    ),
    "fe_iv.TWO_WAY_SCENARIOS": (
        fe_iv_cases.TWO_WAY_SCENARIOS,
        [
            "baseline",
            "unbalanced",
            "multi_endog",
            "long_panel",
            "unbalanced_disconnected",
            "df1_boundary_two_way",
        ],
    ),
    "fe_iv.IVDIAG_TWO_WAY_EXCLUDED": (
        list(fe_iv_cases._IVDIAG_TWO_WAY_EXCLUDED),
        ["unbalanced_disconnected"],
    ),
    "fe_gmm.FULL_STRUCTURES": (
        list(fe_iv_gmm_cases._FULL_STRUCTURES),
        [
            ("baseline",),
            ("just_identified",),
            ("unbalanced",),
            ("two_way", "baseline"),
            ("two_way", "unbalanced"),
            ("two_way", "unbalanced_disconnected"),
            ("two_way", "df1_boundary_two_way"),
            ("three_way",),
        ],
    ),
    "fe_gmm.SWEEP_STRUCTURES": (
        list(fe_iv_gmm_cases._SWEEP_STRUCTURES),
        [
            ("baseline",),
            ("multi_endog",),
            ("unbalanced",),
            ("two_way", "baseline"),
            ("two_way", "unbalanced"),
            ("two_way", "unbalanced_disconnected"),
            ("two_way", "df1_boundary_two_way"),
            ("three_way",),
        ],
    ),
    "fe_gmm.ITERATED_CLUSTER_EXCLUDED": (
        list(fe_iv_gmm_cases._ITERATED_CLUSTER_EXCLUDED),
        [("two_way", "df1_boundary_two_way")],
    ),
    "fe_gmm.CROSSCHECK_STRUCTURES": (
        list(fe_iv_gmm_cases._CROSSCHECK_STRUCTURES),
        [
            ("baseline",),
            ("long_panel",),
            ("unbalanced",),
            ("two_way", "baseline"),
            ("two_way", "unbalanced"),
            ("two_way", "unbalanced_disconnected"),
            ("two_way", "df1_boundary_two_way"),
            ("three_way",),
        ],
    ),
    "fe_gmm.BASIC_COVS": (
        fe_iv_gmm_cases.BASIC_COVS,
        ("classical", "hc1", "cluster"),
    ),
    # 同じ重みの値を複数の推定方式が持つので、値の突き合わせでは方式の欠けに気づけない。
    "fe_gmm.ALL_SPECS": (
        [spec.key for spec in fe_iv_gmm_cases.ALL_SPECS],
        [
            "one_step",
            "two_step_classical",
            "two_step_robust",
            "two_step_cluster",
            "iterated3",
            "iterated3_robust",
        ],
    ),
    "fe_gmm.CUE_SPECS": (
        [spec.key for spec in fe_iv_gmm_cases.CUE_SPECS],
        ["cue_classical", "cue_robust", "cue_cluster"],
    ),
    "fe_gmm.CUE_STRUCTURES": (
        list(fe_iv_gmm_cases._CUE_STRUCTURES),
        [
            ("baseline",),
            ("multi_endog",),
            ("unbalanced",),
            ("long_panel",),
            ("two_way", "baseline"),
            ("two_way", "unbalanced"),
            ("two_way", "unbalanced_disconnected"),
            ("three_way",),
            ("small_n",),
            ("weak_instruments",),
            ("outlier_regressor",),
            ("high_condition_number",),
            ("many_regressors",),
            ("scale_variance_mild",),
            ("heteroskedastic",),
            ("autocorrelated",),
        ],
    ),
    "fe_gmm.CUE_BOUNDARY_SPECS": (
        [
            (structure, [spec.key for spec in specs])
            for structure, specs in fe_iv_gmm_cases._CUE_BOUNDARY_SPECS
        ],
        [
            (("df1_boundary",), ["cue_robust", "cue_cluster"]),
            (("df1_boundary_two_way",), ["cue_classical", "cue_robust"]),
            (("two_way", "df1_boundary_two_way"), ["cue_robust"]),
        ],
    ),
    "fe_gmm.CUE_UNEVEN_STRUCTURES": (
        list(fe_iv_gmm_cases._CUE_UNEVEN_STRUCTURES),
        [("baseline",), ("two_way", "baseline"), ("three_way",)],
    ),
    # Windmeijer補正の外部照合（plm::pgmm）の構造と、`cov_type`に対応する重み。
    "fe_gmm.WINDMEIJER_STRUCTURES": (
        list(fe_iv_gmm_cases._WINDMEIJER_STRUCTURES),
        [
            ("baseline",),
            ("multi_endog",),
            ("unbalanced",),
            ("two_way", "baseline"),
            ("two_way", "unbalanced"),
            ("two_way", "unbalanced_disconnected"),
            ("two_way", "df1_boundary_two_way"),
            ("three_way",),
            ("just_identified",),
            ("long_panel",),
            ("outlier_regressor",),
            ("small_n",),
            ("short_panel",),
            ("high_condition_number",),
            ("heteroskedastic",),
            ("autocorrelated",),
            ("weak_instruments",),
            ("invalid_instrument",),
            ("exogenous_endog",),
            ("high_variance",),
            ("moderate_multicollinearity",),
            ("scale_variance_mild",),
            ("many_regressors",),
            ("df1_boundary",),
            ("unbalanced_disconnected",),
            ("x_exog_empty",),
        ],
    ),
    "fe_gmm.WINDMEIJER_SPEC_BY_COV": (
        {
            cov: spec.weight
            for cov, spec in fe_iv_gmm_cases._WINDMEIJER_SPEC_BY_COV.items()
        },
        {"hc1": "robust", "cluster": "cluster"},
    ),
    "fe_gmm.OTHER_SPECS": (
        [spec.key for spec in fe_iv_gmm_cases.OTHER_SPECS],
        [
            "one_step",
            "two_step_classical",
            "two_step_robust",
            "iterated3",
            "iterated3_robust",
        ],
    ),
    "iv_gmm.CARD_OTHER_WEIGHT_TYPES": (
        iv_constants.CARD_OTHER_WEIGHT_TYPES,
        ["robust", "hac"],
    ),
    "iv_gmm.OVERID_REJECTION_WEIGHT_TYPES": (
        iv_constants.OVERID_REJECTION_WEIGHT_TYPES,
        ["robust", "hac"],
    ),
    "iv_gmm.MULTI_ENDOG_OTHER_WEIGHT_TYPES": (
        iv_constants.MULTI_ENDOG_OTHER_WEIGHT_TYPES,
        {
            "baseline": ["robust", "cluster", "hac"],
            "just_identified": [],
            "weak_instruments": ["robust"],
            "heteroskedastic": ["robust"],
            "autocorrelated": ["hac"],
            "small_n": [],
        },
    ),
    "iv_gmm.CROSS_WEIGHT_COV_COMBINATIONS": (
        iv_constants.CROSS_WEIGHT_COV_COMBINATIONS,
        [("cluster", "hac"), ("hac", "cluster")],
    ),
    "iv_gmm.C_STAT_WEIGHTS": (
        iv_constants.C_STAT_WEIGHTS,
        ["classical", "robust", "hac"],
    ),
    "iv_cue.CUE_BASELINE_COV_TYPES": (
        iv_constants.CUE_BASELINE_COV_TYPES,
        {
            "classical": ["classical", "hc1"],
            "robust": ["hc0", "hc1"],
            "cluster": ["hc1", "cluster"],
            "hac": ["hc1", "hac"],
        },
    ),
    "iv_cue.CUE_SCENARIOS": (
        iv_constants.CUE_SCENARIOS,
        {
            "heteroskedastic": {"robust": ["hc0", "hc1"]},
            "autocorrelated": {"hac": ["hac"]},
            "small_n": {"robust": ["hc1"]},
            "weak_instruments": {"robust": ["hc1"]},
            "just_identified": {"robust": ["hc1"]},
            "high_condition_number": {
                "classical": ["classical"],
                "robust": ["hc1"],
            },
            "many_regressors": {"classical": ["classical"], "robust": ["hc1"]},
            "outlier_regressor": {
                "classical": ["classical"],
                "robust": ["hc1"],
            },
        },
    ),
    "iv_cue.CUE_CLUSTER_IMBALANCED": (
        iv_constants.CUE_CLUSTER_IMBALANCED,
        {"cluster": ["cluster"]},
    ),
    "iv_cue.CUE_MULTI_ENDOG_SCENARIOS": (
        iv_constants.CUE_MULTI_ENDOG_SCENARIOS,
        {"baseline": {"robust": ["hc1"]}},
    ),
    "iv_cue.CUE_CARD_WEIGHT_COV_TYPES": (
        iv_constants.CUE_CARD_WEIGHT_COV_TYPES,
        {"classical": ["classical"], "robust": ["hc1"]},
    ),
    "iv_cue.CUE_MOMENTFIT_EXCLUDED_WEIGHTS": (
        iv_constants.CUE_MOMENTFIT_EXCLUDED_WEIGHTS,
        ["classical"],
    ),
    "iv.STOCK_YOGO_MAX_N_ENDOG": (iv_constants.STOCK_YOGO_MAX_N_ENDOG, 3),
    "iv.STOCK_YOGO_MAX_EXCLUDED": (iv_constants.STOCK_YOGO_MAX_EXCLUDED, 30),
    "ols.WOOLDRIDGE_HAC_CASES": (
        list(linear_constants.WOOLDRIDGE_HAC_CASES),
        ["prminwge"],
    ),
    "ols.WOOLDRIDGE_CASES": (
        linear_constants.WOOLDRIDGE_CASES,
        {
            "wage1": ("lwage", ["educ", "exper", "tenure"]),
            "gpa2": ("colgpa", ["sat", "hsperc", "tothrs"]),
            "mroz": (
                "inlf",
                [
                    "nwifeinc",
                    "educ",
                    "exper",
                    "expersq",
                    "age",
                    "kidslt6",
                    "kidsge6",
                ],
            ),
        },
    ),
    "ols.WHITE_WOOLDRIDGE_CASES": (
        linear_constants.WHITE_WOOLDRIDGE_CASES,
        {
            "wage1": ("wage1", "lwage ~ educ + exper + tenure"),
            "gpa2": ("gpa2", "colgpa ~ sat + hsperc + tothrs"),
            "wage1_dummies": (
                "wage1",
                "lwage ~ educ + exper + tenure + female + married",
            ),
            "wage1_polynomial": (
                "wage1",
                "lwage ~ educ + exper + expersq + tenure + tenursq",
            ),
            "wage1_region": (
                "wage1",
                "lwage ~ educ + exper + northcen + south + west",
            ),
            "mroz": (
                "mroz",
                (
                    "inlf ~ nwifeinc + educ + exper + expersq + age + kidslt6 "
                    "+ kidsge6"
                ),
            ),
            "401ksubs_polynomial": (
                "401ksubs",
                "nettfa ~ inc + incsq + age + agesq + male + e401k",
            ),
        },
    ),
    "ols.BP_WOOLDRIDGE_CASES": (
        linear_constants.BP_WOOLDRIDGE_CASES,
        {
            "hprice1": {
                "dataset": "hprice1",
                "formula": "price ~ lotsize + sqrft + bdrms",
            },
            "hprice1_log": {
                "dataset": "hprice1",
                "formula": "lprice ~ llotsize + lsqrft + bdrms",
            },
            "wage1": {
                "dataset": "wage1",
                "formula": "lwage ~ educ + exper + tenure",
            },
            "wage1_outside_model": {
                "dataset": "wage1",
                "formula": "lwage ~ educ + exper",
                "variables": ["tenure", "female"],
            },
            "mroz": {
                "dataset": "mroz",
                "formula": "inlf ~ nwifeinc + educ + exper + expersq + age "
                "+ kidslt6 + kidsge6",
            },
        },
    ),
    "re_two_way.SYNTHETIC_CASES": (
        re_two_way_cases.SYNTHETIC_CASES,
        {
            "baseline": ("baseline", ["x1", "x2"]),
            "small_panel": ("small_panel", ["x1", "x2"]),
            "high_variance": ("high_variance", ["x1", "x2"]),
            "heteroskedastic": ("heteroskedastic", ["x1", "x2"]),
            "autocorrelated": ("autocorrelated", ["x1", "x2"]),
            "cross_sectionally_correlated": (
                "cross_sectionally_correlated",
                ["x1", "x2"],
            ),
            "moderate_multicollinearity": (
                "moderate_multicollinearity",
                ["x1", "x2"],
            ),
            "scale_variance_mild": ("scale_variance_mild", ["x1", "x2"]),
            "outlier_regressor": ("outlier_regressor", ["x1", "x2"]),
            "one_dimensional_all": (
                "one_dimensional_regressors",
                ["x1", "x2", "xi", "xt"],
            ),
            "one_dimensional_entity_only": (
                "one_dimensional_regressors",
                ["x1", "xi"],
            ),
            "one_dimensional_time_only": (
                "one_dimensional_regressors",
                ["x1", "xt"],
            ),
            "one_dimensional_first": (
                "one_dimensional_regressors",
                ["xi", "xt", "x1", "x2"],
            ),
            "absolute_year": ("absolute_year_regressor", ["x1", "x2", "year"]),
            "absolute_year_centred": (
                "absolute_year_regressor",
                ["x1", "x2", "year_c"],
            ),
            "high_condition_number": ("high_condition_number", ["x1", "x2"]),
        },
    ),
    "re_two_way.SMALL_PANEL_CASES": (
        re_two_way_cases.SMALL_PANEL_CASES,
        {
            "small_hand_all": ["x1", "xi", "xt"],
            "small_hand_x1": ["x1"],
            "small_hand_x1_x2": ["x1", "x2"],
        },
    ),
    "re_gls.SCENARIOS": (
        re_gls_cases.SCENARIOS,
        {
            "unbalanced": ("fe_unbalanced", ["x1", "x2"]),
            "time_invariant_unbalanced": (
                "fe_time_invariant_unbalanced",
                ["x1", "x2", "x_invariant"],
            ),
            "time_invariant_multi_unbalanced": (
                "fe_time_invariant_multi_unbalanced",
                ["x1", "x2", "x3", "z1", "z2"],
            ),
            "baseline": ("fe_baseline", ["x1", "x2"]),
        },
    ),
    "ols.WHITE_SYNTHETIC_SCENARIOS": (
        linear_constants.WHITE_SYNTHETIC_SCENARIOS,
        [
            "baseline",
            "baseline_k1",
            "small_n",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "many_regressors",
            "outlier_regressor",
        ],
    ),
    "ols.BP_SYNTHETIC_CASES": (
        linear_constants.BP_SYNTHETIC_CASES,
        {
            "baseline": {"scenario": "baseline"},
            "baseline_k1": {"scenario": "baseline_k1"},
            "small_n": {"scenario": "small_n"},
            "high_variance": {"scenario": "high_variance"},
            "heteroskedastic": {"scenario": "heteroskedastic"},
            "autocorrelated": {"scenario": "autocorrelated"},
            "moderate_multicollinearity": {
                "scenario": "moderate_multicollinearity"
            },
            "high_condition_number": {"scenario": "high_condition_number"},
            "scale_variance_mild": {"scenario": "scale_variance_mild"},
            "many_regressors": {"scenario": "many_regressors"},
            "outlier_regressor": {"scenario": "outlier_regressor"},
            "baseline_df1": {"scenario": "baseline_df1"},
            "heteroskedastic_abs_x1": {
                "scenario": "heteroskedastic",
                "extra_columns": True,
                "variables": ["abs_x1"],
            },
            "heteroskedastic_no_intercept": {
                "scenario": "heteroskedastic",
                "include_intercept": False,
            },
            "baseline_subset": {"scenario": "baseline", "variables": ["x1"]},
            "baseline_outside_model": {
                "scenario": "baseline",
                "x": ["x1"],
                "variables": ["x2", "x3"],
            },
            "baseline_no_intercept": {
                "scenario": "baseline",
                "include_intercept": False,
            },
            "baseline_no_intercept_outside_model": {
                "scenario": "baseline",
                "x": ["x1"],
                "variables": ["x2", "x3"],
                "include_intercept": False,
            },
            "baseline_constant_and_duplicate": {
                "scenario": "baseline",
                "extra_columns": True,
                "variables": ["one", "x1", "x2", "x1_copy"],
                "reference_variables": ["x1", "x2"],
            },
            "baseline_near_dependent": {
                "scenario": "baseline",
                "extra_columns": True,
                "variables": ["x1", "x2", "x1_near"],
                "reference_variables": ["x1", "x2"],
            },
        },
    ),
    "ols.BG_NLAGS": (
        linear_constants.BG_NLAGS,
        [1, 4],
    ),
    "ols.BG_NLAGS_BOUNDARY": (
        linear_constants.BG_NLAGS_BOUNDARY,
        {"small_n": 15},
    ),
    "ols.BG_NO_INTERCEPT_SCENARIOS": (
        linear_constants.BG_NO_INTERCEPT_SCENARIOS,
        ["baseline", "autocorrelated"],
    ),
    "ols.BG_WOOLDRIDGE_CASES": (
        linear_constants.BG_WOOLDRIDGE_CASES,
        {"phillips": ("phillips", "inf ~ unem", "year")},
    ),
    # WLSの事後診断（重み付き残差での検定）。合成データは、OLSのWhite検定のシナリオに、説明変数に
    # 依存し範囲の広い重みと極端な重みのシナリオを足したもの。
    "wls.WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS": (
        linear_constants.WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS,
        [
            "baseline",
            "baseline_k1",
            "small_n",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "many_regressors",
            "outlier_regressor",
            "baseline_wide_regressor_weight",
            "baseline_extreme_weight",
        ],
    ),
    "wls.WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS": (
        linear_constants.WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS,
        ["baseline", "baseline_wide_regressor_weight"],
    ),
    "wls.WLS_DIAGNOSTIC_NLAGS": (
        linear_constants.WLS_DIAGNOSTIC_NLAGS,
        [1, 4],
    ),
    "wls.WLS_DIAGNOSTIC_WOOLDRIDGE_CASES": (
        linear_constants.WLS_DIAGNOSTIC_WOOLDRIDGE_CASES,
        {
            "401ksubs": ("401ksubs", "nettfa ~ inc + age + male + e401k"),
            "401ksubs_polynomial": (
                "401ksubs",
                "nettfa ~ inc + incsq + age + agesq + male + e401k",
            ),
        },
    ),
    "wls.WLS_DIAGNOSTIC_DW_EXACT_MAX_N": (
        linear_constants.WLS_DIAGNOSTIC_DW_EXACT_MAX_N,
        1000,
    ),
    "wls.WLS_DIAGNOSTIC_EXTRA_COLUMN": (
        linear_constants.WLS_DIAGNOSTIC_EXTRA_COLUMN,
        "z_extra",
    ),
    "wls.WLS_DIAGNOSTIC_EXTRA_COLUMN_2": (
        linear_constants.WLS_DIAGNOSTIC_EXTRA_COLUMN_2,
        "z_extra2",
    ),
    "wls.WLS_DIAGNOSTIC_BP_SYNTHETIC_SET_NAMES": (
        linear_constants.WLS_DIAGNOSTIC_BP_SYNTHETIC_SET_NAMES,
        ["outside", "mixed", "two_outside", "reordered_all"],
    ),
    "wls.WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS": (
        linear_constants.WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS,
        {"outside": ["marr"], "mixed": ["inc", "marr"]},
    ),
    "wls.WLS_DIAGNOSTIC_RESET_EXTRA_POWERS": (
        linear_constants.WLS_DIAGNOSTIC_RESET_EXTRA_POWERS,
        [(2,), (2, 4), (2, 3, 4)],
    ),
    "ols.HAC_LAGS_EXPLICIT": (
        linear_constants.HAC_LAGS_EXPLICIT,
        [0, 1],
    ),
    "ols.CLUSTER_ILL_CONDITIONED_SCENARIOS": (
        linear_constants.CLUSTER_ILL_CONDITIONED_SCENARIOS,
        ["high_condition_number", "moderate_multicollinearity"],
    ),
    "iv.CLUSTER_ILL_CONDITIONED_SCENARIOS": (
        iv_constants.CLUSTER_ILL_CONDITIONED_SCENARIOS,
        ["high_condition_number", "moderate_multicollinearity"],
    ),
    "iv.NO_INTERCEPT_SCENARIOS": (
        iv_datasets.NO_INTERCEPT_SCENARIOS,
        {
            "baseline": {
                "dataset": "baseline",
                "x_exog": ["x1"],
                "x_endog": ["endog1"],
                "instruments": ["z1", "z2"],
            },
            "just_identified": {
                "dataset": "just_identified",
                "x_exog": ["x1"],
                "x_endog": ["endog1"],
                "instruments": ["z1"],
            },
            "x_exog_empty": {
                "dataset": "baseline",
                "x_exog": [],
                "x_endog": ["endog1"],
                "instruments": ["z1", "z2"],
            },
            "multi_endog": {
                "dataset": "baseline_multi_endog",
                "x_exog": ["x1"],
                "x_endog": ["endog1", "endog2"],
                "instruments": ["z1", "z2", "z3"],
            },
        },
    ),
    "iv.MULTI_ENDOG_SCENARIOS": (
        iv_datasets.MULTI_ENDOG_SCENARIOS,
        [
            "baseline",
            "just_identified",
            "weak_instruments",
            "heteroskedastic",
            "autocorrelated",
            "small_n",
        ],
    ),
    "iv.C_STAT_SINGLE_ENDOG_TESTS": (
        iv_constants.C_STAT_SINGLE_ENDOG_TESTS,
        {"endogeneity": (["endog1"], []), "orthogonality": ([], ["z2"])},
    ),
    "iv.C_STAT_MULTI_ENDOG_TESTS": (
        iv_constants.C_STAT_MULTI_ENDOG_TESTS,
        {
            "endog1": (["endog1"], []),
            "endog_both": (["endog1", "endog2"], []),
            "orthogonality": ([], ["z3"]),
            "endog1_and_orthogonality": (["endog1"], ["z3"]),
        },
    ),
    "iv.C_STAT_CARD_TESTS": (
        iv_constants.C_STAT_CARD_TESTS,
        {"endogeneity": (["educ"], []), "orthogonality": ([], ["nearc4"])},
    ),
    "iv_gmm.GMM_ITERATIONS_SCENARIOS": (
        iv_constants.GMM_ITERATIONS_SCENARIOS,
        [1, 3],
    ),
    "iv.IVREG_ONLY_COV_TYPES": (
        iv_constants.IVREG_ONLY_COV_TYPES,
        ["hc2", "hc3"],
    ),
    "iv.LINEARMODELS_COV_TYPES": (
        iv_constants.LINEARMODELS_COV_TYPES,
        ["classical", "hc0", "hc1", "hac"],
    ),
    "iv_mop_oracle.DATASETS": (
        list(mop_oracle_cases.DATASETS),
        ["D1", "D2_K4", "D2_K3"],
    ),
    "mle.STATSMODELS_COV_TYPES": (
        nonlinear_constants.STATSMODELS_COV_TYPES,
        ["classical", "opg", "hc0"],
    ),
    "ordered.ORDERED_STATSMODELS_COV_TYPES": (
        nonlinear_constants.ORDERED_STATSMODELS_COV_TYPES,
        ["classical", "hc0"],
    ),
    "multinomial.MULTINOMIAL_STATSMODELS_COV_TYPES": (
        nonlinear_constants.MULTINOMIAL_STATSMODELS_COV_TYPES,
        ["classical", "hc0"],
    ),
    "fe.DK_EXPLICIT_BANDWIDTHS": (
        fe_cases.DK_EXPLICIT_BANDWIDTHS,
        {
            "baseline": [0, 1, 3],
            "autocorrelated": [0, 1, 3],
            "unbalanced": [0, 1, 3],
            "cross_sectionally_correlated": [0, 1, 3, 12],
        },
    ),
    "re.DK_EXPLICIT_BANDWIDTHS": (
        re_cases.DK_EXPLICIT_BANDWIDTHS,
        {
            "baseline": [0, 2, 3],
            "autocorrelated": [0, 2, 3],
            "unbalanced": [0, 2, 3],
            "cross_sectionally_correlated": [0, 2, 3, 12],
        },
    ),
    "fe.MAX_BANDWIDTH_SCENARIOS": (
        fe_cases.MAX_BANDWIDTH_SCENARIOS,
        ["baseline", "unbalanced", "small_panel"],
    ),
    "fe.TWO_WAY_CLUSTER_CASES": (
        {
            key: (case.csv_name, case.cluster, case.fixture_key)
            for key, case in fe_cases.TWO_WAY_CLUSTER_CASES.items()
        },
        {
            "time": ("fe_baseline.csv", "time", "two_way_cluster_time"),
            "nonnested": (
                "fe_baseline.csv",
                "cluster_group",
                "two_way_cluster_nonnested",
            ),
            "g3_boundary": (
                "fe_baseline.csv",
                "cluster_group",
                "two_way_cluster_g3_boundary",
            ),
            "imbalanced": (
                "fe_baseline_cluster_imbalanced.csv",
                "cluster_group",
                "two_way_cluster_imbalanced",
            ),
        },
    ),
    "fe_multi_way.MULTI_WAY_SCENARIOS": (
        fe_multi_way_cases.MULTI_WAY_SCENARIOS,
        [
            "balanced",
            "unbalanced",
            "nested",
            "sparse",
            "disconnected",
            "repeated",
            "four_way",
            "small",
            "heteroskedastic",
        ],
    ),
    "fe_multi_way.COV_CASES": (
        [_cov_case(case) for case in fe_multi_way_cases.COV_CASES],
        [
            ("classical", "classical", None, None),
            ("hc1", "hc1", None, None),
            ("hc2", "hc2", None, None),
            ("hc3", "hc3", None, None),
            ("cluster", "cluster", "entity", None),
            ("cluster_c", "cluster", "c", None),
            ("cluster_time", "cluster", "time", None),
            ("cluster_region", "cluster", "region", None),
            ("dk", "dk", None, None),
            ("dk_bw1", "dk", None, 1),
        ],
    ),
    "re_variance_method.ONE_WAY_CASES": (
        _variance_cases(re_variance_method_cases.ONE_WAY_CASES),
        {
            "ow_baseline": (
                "fe_baseline",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_time_invariant_balanced": (
                "fe_zero_variance_regressor",
                ("x1", "x2", "x_invariant"),
                ("wallace_hussain",),
            ),
            "ow_time_only": (
                "fe_one_dimensional_regressors",
                ("x1", "xt"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_all_time_invariant": (
                "fe_zero_variance_regressor",
                ("x_invariant",),
                ("wallace_hussain",),
            ),
            "ow_unbalanced": (
                "fe_unbalanced",
                ("x1", "x2"),
                ("swamy_arora", "wallace_hussain", "amemiya"),
            ),
            "ow_time_invariant_unbalanced": (
                "fe_time_invariant_unbalanced",
                ("x1", "x2", "x_invariant"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_multi_unbalanced": (
                "fe_time_invariant_multi_unbalanced",
                ("x1", "x2", "x3"),
                ("swamy_arora", "wallace_hussain", "amemiya"),
            ),
            "ow_multi_unbalanced_time_invariant": (
                "fe_time_invariant_multi_unbalanced",
                ("x1", "x2", "x3", "z1", "z2"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_nearly_balanced": (
                "fe_time_only_nearly_balanced",
                ("x1", "x2", "trend"),
                ("swamy_arora", "wallace_hussain", "amemiya"),
            ),
            "ow_absolute_year": (
                "fe_absolute_year_regressor",
                ("x1", "x2", "year"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_small_panel": (
                "fe_small_panel",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_heteroskedastic": (
                "fe_heteroskedastic",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_wagepan": (
                "wagepan",
                ("married", "union", "expersq"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_wagepan_time_invariant": (
                "wagepan",
                ("married", "union", "expersq", "educ", "black", "hisp"),
                ("wallace_hussain",),
            ),
            "ow_no_entity_effect": (
                "re_no_entity_effect",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_no_entity_effect_unbalanced": (
                "re_no_entity_effect_unbalanced",
                ("x1", "x2"),
                ("swamy_arora", "wallace_hussain", "amemiya"),
            ),
            "ow_mundlak": (
                "fe_baseline",
                ("x1", "x2", "x1_bar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_mundlak_reordered": (
                "fe_baseline",
                ("x1_bar", "x1", "x2"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_mundlak_all_means": (
                "fe_baseline",
                ("x1", "x2", "x1_bar", "x2_bar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_mundlak_unbalanced": (
                "fe_unbalanced",
                ("x1", "x2", "x1_bar"),
                ("wallace_hussain",),
            ),
            "ow_mundlak_time_invariant": (
                "fe_time_invariant_multi_unbalanced",
                ("x1", "x2", "z1", "x1_bar"),
                ("wallace_hussain",),
            ),
            "ow_mundlak_near_kept": (
                "fe_baseline",
                ("x1", "x2", "x1_near"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_mundlak_near_dropped": (
                "fe_baseline",
                ("x1", "x2", "x1_near"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_mundlak_wagepan": (
                "wagepan",
                ("married", "union", "expersq", "married_bar", "union_bar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "ow_equal_counts_shifted_time": (
                "re_equal_counts_shifted_time",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "ow_equal_counts_shifted_time_swamy_arora": (
                "re_equal_counts_shifted_time",
                ("x1", "x2"),
                ("swamy_arora",),
            ),
        },
    ),
    "re_variance_method.TWO_WAY_CASES": (
        _variance_cases(re_variance_method_cases.TWO_WAY_CASES),
        {
            "tw_small_x1": (
                "re_two_way_small",
                ("x1",),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_small_one_dimensional": (
                "re_two_way_small",
                ("x1", "xi", "xt"),
                ("wallace_hussain",),
            ),
            "tw_baseline": (
                "fe_baseline",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_one_dimensional_both": (
                "fe_one_dimensional_regressors",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_all_one_dimensional": (
                "re_two_way_small",
                ("xi", "xt"),
                ("wallace_hussain",),
            ),
            "tw_one_dimensional": (
                "fe_one_dimensional_regressors",
                ("x1", "x2", "xi", "xt"),
                ("wallace_hussain",),
            ),
            "tw_absolute_year": (
                "fe_absolute_year_regressor",
                ("x1", "x2", "year"),
                ("wallace_hussain",),
            ),
            "tw_heteroskedastic": (
                "fe_heteroskedastic",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_autocorrelated": (
                "fe_autocorrelated",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_cross_sectionally_correlated": (
                "fe_cross_sectionally_correlated",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_wagepan": (
                "wagepan",
                ("married", "union", "expersq"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_mundlak_entity": (
                "fe_baseline",
                ("x1", "x2", "x1_bar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "tw_mundlak_time": (
                "fe_baseline",
                ("x1", "x2", "x1_tbar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "tw_mundlak_both": (
                "fe_baseline",
                ("x1", "x2", "x1_bar", "x1_tbar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "tw_mundlak_wagepan": (
                "wagepan",
                ("married", "union", "expersq", "married_bar"),
                ("swamy_arora", "wallace_hussain"),
            ),
            "tw_no_entity_effect": (
                "re_no_entity_effect",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_no_time_effect": (
                "re_no_time_effect",
                ("x1", "x2"),
                ("wallace_hussain", "amemiya"),
            ),
            "tw_wagepan_educ_trend": (
                "wagepan",
                ("married", "union", "expersq", "educ", "yr"),
                ("wallace_hussain",),
            ),
        },
    ),
    "re_variance_method.AMEMIYA_REJECTED_CASES": (
        {
            case.name: (
                case.csv,
                case.x,
                case.methods,
                case.two_way,
                case.rejected_columns,
            )
            for case in re_variance_method_cases.AMEMIYA_REJECTED_CASES
        },
        {
            "amemiya_time_invariant_balanced": (
                "fe_zero_variance_regressor",
                ("x1", "x2", "x_invariant"),
                ("amemiya",),
                False,
                "x_invariant",
            ),
            "amemiya_time_invariant_unbalanced": (
                "fe_time_invariant_unbalanced",
                ("x1", "x2", "x_invariant"),
                ("amemiya",),
                False,
                "x_invariant",
            ),
            "amemiya_two_time_invariant_unbalanced": (
                "fe_time_invariant_multi_unbalanced",
                ("x1", "x2", "x3", "z1", "z2"),
                ("amemiya",),
                False,
                "z1, z2",
            ),
            "amemiya_all_time_invariant": (
                "fe_zero_variance_regressor",
                ("x_invariant",),
                ("amemiya",),
                False,
                "x_invariant",
            ),
            "amemiya_wagepan_time_invariant": (
                "wagepan",
                ("married", "union", "expersq", "educ", "black", "hisp"),
                ("amemiya",),
                False,
                "educ, black, hisp",
            ),
            "amemiya_mundlak": (
                "fe_baseline",
                ("x1", "x2", "x1_bar"),
                ("amemiya",),
                False,
                "x1_bar",
            ),
            "amemiya_mundlak_two_way": (
                "fe_baseline",
                ("x1", "x2", "x1_bar", "x1_tbar"),
                ("amemiya",),
                True,
                "x1_bar, x1_tbar",
            ),
            "amemiya_one_dimensional_two_way": (
                "fe_one_dimensional_regressors",
                ("x1", "x2", "xi", "xt"),
                ("amemiya",),
                True,
                "xi, xt",
            ),
        },
    ),
}


@pytest.mark.parametrize("name", list(PINNED_LISTS))
def test_list_without_an_independent_source_is_unchanged(name):
    actual, expected = PINNED_LISTS[name]
    assert actual == expected


_ALL_CLUSTERS = [
    "cluster",
    "cluster_region",
    "cluster_region_uneven",
    "cluster_sector",
    "cluster_time",
]
_ALL_DK = ["dk", "dk_bw1", "dk_bw3", "dk_bw_max"]

# 組み立て関数 -> (ケース数, `CovCase.key`の一覧)。ケースは固定効果の次元・シナリオ・
# `cov`の組み合わせで作るので、どれかが欠けると件数が変わる。ケースを足したときも直す。
FE_IV_CASES = {
    fe_iv_cases.fixest_cases: (
        200,
        ["classical", *_ALL_CLUSTERS, *_ALL_DK, "hc1"],
    ),
    fe_iv_cases.dummy_cases: (
        135,
        ["classical", "cluster_time", "hc1", "hc2", "hc3"],
    ),
    fe_iv_cases.first_stage_hc_cases: (54, ["hc2", "hc3"]),
    fe_iv_cases.overid_df2_cases: (
        4,
        ["classical", "cluster", "cluster_region", "hc1"],
    ),
    fe_iv_cases.cluster_overid_cases: (82, _ALL_CLUSTERS),
    fe_iv_cases.plm_cases: (102, ["classical", "cluster", *_ALL_DK, "hc1"]),
    fe_iv_cases.ivdiag_cases: (109, ["classical", *_ALL_CLUSTERS, "hc1"]),
    fe_iv_cases.ivreg2r_dk_cases: (56, _ALL_DK),
    fe_iv_gmm_cases.primary_cases: (
        338,
        ["classical", *_ALL_CLUSTERS, *_ALL_DK, "hc1", "hc2", "hc3"],
    ),
    fe_iv_gmm_cases.crosscheck_cases: (141, ["classical", "cluster", "hc1"]),
    fe_iv_gmm_cases.cue_cases: (
        174,
        ["classical", "cluster", "cluster_region_uneven", "hc1"],
    ),
    fe_iv_gmm_cases.cue_crosscheck_cases: (
        117,
        ["classical", "cluster", "cluster_region_uneven", "hc1"],
    ),
    fe_iv_gmm_cases.cue_c_stat_cases: (159, ["classical"]),
    fe_iv_gmm_cases.reduction_cases: (
        428,
        ["classical", *_ALL_CLUSTERS, *_ALL_DK, "hc1"],
    ),
    fe_iv_gmm_cases.reduction_hc_cases: (8, ["hc2", "hc3"]),
    fe_iv_gmm_cases.c_stat_cases: (76, ["classical"]),
    fe_iv_gmm_cases.ivreg2r_hansen_j_cases: (24, ["classical"]),
    fe_iv_gmm_cases.ivreg2r_c_stat_cases: (53, ["classical"]),
}


@pytest.mark.parametrize(
    "builder", list(FE_IV_CASES), ids=lambda value: value.__name__
)
def test_fe_iv_cases_are_unchanged(builder):
    count, cov_keys = FE_IV_CASES[builder]
    cases = builder()
    # GMM・C統計量のケースは、`base`にFE-2SLSのケースを持つ。
    covs = {getattr(case, "base", case).cov for case in cases}
    assert sorted({cov.key for cov in covs}) == cov_keys
    # キーは`cov_type`（`cluster_region`・`dk_bw1`のように、後ろに指定が付く）。
    assert [c.key for c in covs if c.key.split("_")[0] != c.cov_type] == []
    assert len(cases) == count


# 連結成分が複数の不均衡パネルと、2-wayの自由度の境界の`cov_type`のケース。件数が同じでも
# 別の`cov_type`に入れ替わらないように、1-wayと2-wayの両方で固定する。
_NEW_FE_IV_SCENARIO_COVS = {
    "unbalanced_disconnected": [
        "classical",
        "cluster",
        "cluster_region",
        "cluster_time",
        "dk",
        "dk_bw1",
        "hc1",
    ],
    # 3個体なので、region（5個体ずつ）のクラスターは作れず、既定のバンド幅が1のとき`dk_bw1`は足さない。
    "df1_boundary_two_way": [
        "classical",
        "cluster",
        "cluster_time",
        "dk",
        "hc1",
    ],
}


@pytest.mark.parametrize("n_effects", [1, 2])
@pytest.mark.parametrize("scenario", list(_NEW_FE_IV_SCENARIO_COVS))
def test_new_fe_iv_scenarios_keep_their_cov_types(scenario, n_effects):
    keys = {
        case.cov.key
        for case in fe_iv_cases.fixest_cases()
        if case.scenario == scenario and case.n_effects == n_effects
    }
    assert sorted(keys) == _NEW_FE_IV_SCENARIO_COVS[scenario]


def test_dk_kernel_cases_cover_the_documented_models_and_bandwidths():
    panel = [
        "baseline",
        "unbalanced",
        "cross_sectionally_correlated",
        "wagepan",
    ]
    datasets = {
        model: list(names)
        for model, names in dk_kernel_cases.MODEL_DATASETS.items()
    }
    assert datasets == {
        "fe_one_way": panel,
        "fe_two_way": panel,
        "re": panel,
        "fe_iv": ["baseline", "unbalanced", "long_panel"],
        "hausman": panel,
    }
    assert dk_kernel_cases.PRIMARY_MODELS == (
        "fe_one_way",
        "fe_two_way",
        "re",
        "fe_iv",
    )
    assert dk_kernel_cases.CROSSCHECK_MODELS == (
        "fe_one_way",
        "re",
        "fe_iv",
        "hausman",
    )
    # 時点数10・次元2のときの`dk_bandwidth`（既定・1・3・上限と、QSだけの非整数）。QSの上限は
    # ランクの制限`1.2·10/2 = 6`の95%。
    options = {
        kernel: [
            hac_kernel_keys.bandwidth_option(kernel, key, 10, 2)
            for key in dk_kernel_cases.bandwidth_keys(kernel)
        ]
        for kernel in dk_kernel_cases.KERNELS
    }
    assert options == {
        "parzen": [None, 1, 3, 9],
        "qs": [None, 1, 3, 5.7, 0.5, 2.5],
    }
    # 本実装が受け付けないケースは作らない（時点数6のREは、補助回帰の傾き4本で`L < 1.8`）。
    assert [
        case.bandwidth_key
        for case in dk_kernel_cases.cases(("re",))
        if (case.dataset, case.kernel) == ("baseline", "qs")
    ] == ["bw1", "bw_max", "bw0.5"]


def test_hac_kernel_cases_cover_the_documented_datasets_and_bandwidths():
    assert linear_hac_kernel_cases.MODEL_DATASETS == {
        "ols": ("baseline", "autocorrelated", "prminwge"),
        "wls": ("baseline", "autocorrelated"),
    }
    assert iv_hac_kernel_cases.DATASETS == ("baseline", "autocorrelated")
    assert iv_hac_kernel_cases.FULL_MODELS == ("2sls", "gmm")
    assert iv_hac_kernel_cases.REPRESENTATIVE_MODELS == (
        "liml",
        "fuller",
        "kclass",
        "gmm_one_step",
        "gmm_iterated",
        "cue",
        "gmm_weight_only",
        "gmm_cov_only",
    )
    assert iv_hac_kernel_cases.REPRESENTATIVE_BANDWIDTH_KEYS == {
        "parzen": ("default", "bw3"),
        "qs": ("default", "bw2.5"),
    }
    # 観測数10・次元4のときの`hac_bandwidth`（既定・1・3・上限と、QSだけの非整数）。QSの上限は
    # ランクの制限`1.2·10/4 = 3`の95%。
    options = {
        kernel: [
            hac_kernel_keys.bandwidth_option(kernel, key, 10, 4)
            for key in hac_kernel_keys.bandwidth_keys(kernel)
        ]
        for kernel in hac_kernel_keys.KERNELS
    }
    assert options == {
        "parzen": [None, 1, 3, 9],
        "qs": [None, 1, 3, 2.85, 0.5, 2.5],
    }
    assert len(linear_hac_kernel_cases.cases()) == 50
    assert len(iv_hac_kernel_cases.cases()) == 104
    assert len(iv_hac_kernel_cases.ivreg2r_cases()) == 60
    assert len(iv_hac_kernel_cases.momentfit_cases()) == 60
    assert len(iv_hac_kernel_cases.c_stat_cases()) == 8
    # 本実装のバンド幅から`ivreg2r`の値への対応（Parzenは+1、QSは同じ値）。
    assert [
        hac_kernel_keys.ivreg2r_bandwidth(k, 3)
        for k in hac_kernel_keys.KERNELS
    ] == [4, 3]


def test_fe_iv_real_data_cases_are_unchanged():
    # 実データ（`wooldridge`パッケージ。CSVに固定しない）のケース。フィクスチャは同じ定数から作るので、
    # 件数と中身をここで固定する。DK・時点でのクラスターは、時点数が傾き係数の数以下で作らない。
    assert fe_iv_real.REAL_DATASETS == ("crime4", "jtrain")
    assert fe_iv_real.real_columns("crime4") == {
        "x_exog": [
            "lprbconv",
            "lprbpris",
            "lavgsen",
            "ldensity",
            "d83",
            "d84",
            "d85",
            "d86",
            "d87",
        ],
        "x_endog": ["lprbarr"],
        "instruments": ["ltaxpc", "lmix"],
    }
    assert fe_iv_real.real_columns("jtrain") == {
        "x_exog": ["d88", "d89"],
        "x_endog": ["hrsemp"],
        "instruments": ["grant", "grant_1"],
    }
    # 行数と個体数・時点数（`jtrain`は欠損行と単一観測の1社を除いた後）。
    assert fe_iv_real.real_frame("crime4").shape == (630, 15)
    assert fe_iv_real.real_dimensions("crime4") == (90, 7)
    assert fe_iv_real.real_frame("jtrain").shape == (139, 8)
    assert fe_iv_real.real_dimensions("jtrain") == (47, 3)
    covs = {
        "fixest": ["classical", "cluster", "hc1"],
        "dummy": ["classical", "hc1", "hc2", "hc3"],
        "plm": ["classical", "cluster", "hc1"],
        "ivdiag": ["classical", "cluster", "hc1"],
    }
    counts = {"fixest": 6, "dummy": 8, "plm": 6, "ivdiag": 6}
    for reference, keys in covs.items():
        cases = fe_iv_cases.real_cases(reference)
        assert sorted({c.cov.key for c in cases}) == keys, reference
        assert len(cases) == counts[reference], reference
    gmm = {
        fe_iv_gmm_cases.real_primary_cases: 12,
        fe_iv_gmm_cases.real_reduction_cases: 12,
        fe_iv_gmm_cases.real_c_stat_cases: 12,
        fe_iv_gmm_cases.real_ivreg2r_hansen_j_cases: 4,
        fe_iv_gmm_cases.real_ivreg2r_c_stat_cases: 8,
    }
    for builder, count in gmm.items():
        assert len(builder()) == count, builder.__name__


def test_dk_kernel_ivreg2r_cases_cover_the_three_kernels_without_the_bw_max():
    # R ivreg2rのクロスチェック: 3つのカーネル（Bartlettを含む）。`ivreg2r`は`bw <= T - 1`を
    # 要求するので、Bartlett・Parzenの`bw_max`は無い。QSは`bw_max`と非整数のバンド幅を持つ。
    assert dk_kernel_cases.IVREG2R_KERNELS == ("bartlett", "parzen", "qs")
    keys: dict[str, list[str]] = {}
    for case in dk_kernel_cases.ivreg2r_cases():
        keys.setdefault(case.kernel, [])
        if case.bandwidth_key not in keys[case.kernel]:
            keys[case.kernel].append(case.bandwidth_key)
    assert keys == {
        "bartlett": ["default", "bw1", "bw3"],
        "parzen": ["default", "bw1", "bw3"],
        "qs": ["default", "bw1", "bw3", "bw_max", "bw0.5", "bw2.5"],
    }
    assert len(dk_kernel_cases.ivreg2r_cases()) == 36
    # 本実装のバンド幅から`ivreg2r`の値への対応（Bartlett・Parzenは+1、QSは同じ値）。
    assert [
        dk_kernel_cases.ivreg2r_bandwidth(k, 3)
        for k in dk_kernel_cases.IVREG2R_KERNELS
    ] == [4, 4, 3]


# ── シナリオの一覧 ────────────────────────────────────────────────────


def _without(scenarios: list[str], excluded: list[str]) -> list[str]:
    return [s for s in scenarios if s not in excluded]


def test_linear_numeric_scenarios_cover_every_dataset_scenario():
    # `baseline_df1`はデータセットのシナリオではなく、`freeze.py`がbaselineを
    # 観測数だけ変えて固定するCSV。
    expected = [
        *_without(
            linear_datasets.SCENARIOS, linear_datasets.ERROR_PATH_SCENARIOS
        ),
        "baseline_df1",
    ]
    assert sorted(linear_constants.NUMERIC_SCENARIOS) == sorted(expected)


def test_predict_interval_crosscheck_inputs_are_consistent():
    # クロスチェック（R）の新規データの重みは、新規データの行数と同じだけ要り、0より大きい
    # （WLSの予測区間は`sigma^2 / w0`）。水準は`fit()`の既定と、非既定の1つ。
    n_new = len(linear_constants.PREDICT_NEW_DATA["x1"])
    assert len(linear_constants.PREDICT_NEW_WEIGHT) == n_new
    assert min(linear_constants.PREDICT_NEW_WEIGHT) > 0
    assert len(set(linear_constants.PREDICT_NEW_WEIGHT)) > 1
    assert linear_constants.PREDICT_INTERVAL_LEVEL_DEFAULT == 0.95
    assert linear_constants.PREDICT_INTERVAL_LEVEL_NON_DEFAULT == 0.9


def test_wls_regressor_weight_dataset_is_frozen_outside_numeric_scenarios():
    # 説明変数に依存し範囲の広い重みのデータは、WLSのフィクスチャだけで使う専用データ。
    # `NUMERIC_SCENARIOS`に入れると、重みを使わない手法のフィクスチャにも波及する。
    name = linear_constants.WLS_REGRESSOR_WEIGHT_DATASET
    assert name == "baseline_wide_regressor_weight"
    assert name not in linear_constants.NUMERIC_SCENARIOS
    assert (DATA_DIR / f"synthetic_{name}.csv").exists()


def test_wls_diagnostic_synthetic_cases_add_the_no_intercept_variants():
    # フィクスチャのキーとテストのパラメータ化が同じ並びを使う（切片なしは`<シナリオ>_no_intercept`）。
    cases = linear_constants.wls_diagnostic_synthetic_cases()
    assert cases == [
        *linear_constants.WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS,
        "baseline_no_intercept",
        "baseline_wide_regressor_weight_no_intercept",
    ]


def test_wls_extreme_weight_dataset_is_frozen_outside_numeric_scenarios():
    # 極端な重みのデータは、WLSの事後診断のフィクスチャだけで使う専用データ。
    # `NUMERIC_SCENARIOS`に入れると、重みを使わない手法のフィクスチャにも波及する。
    name = linear_constants.WLS_EXTREME_WEIGHT_DATASET
    assert name == "baseline_extreme_weight"
    assert name not in linear_constants.NUMERIC_SCENARIOS
    assert (DATA_DIR / f"synthetic_{name}.csv").exists()


def test_binary_choice_numeric_scenarios_cover_every_dataset_scenario():
    expected = _without(
        nonlinear_datasets.SCENARIOS,
        nonlinear_datasets.BINARY_ERROR_PATH_SCENARIOS,
    )
    assert sorted(nonlinear_datasets.BINARY_NUMERIC_SCENARIOS) == sorted(
        expected
    )


def test_ordered_numeric_scenarios_cover_every_dataset_scenario():
    expected = _without(
        nonlinear_datasets.ORDERED_SCENARIOS,
        [
            *nonlinear_datasets.ORDERED_ERROR_PATH_SCENARIOS,
            *nonlinear_datasets.ORDERED_BOUNDARY_SCENARIOS,
        ],
    )
    assert sorted(_ordered_fixtures.NUMERIC_SCENARIOS) == sorted(expected)


def test_multinomial_numeric_scenarios_cover_every_dataset_scenario():
    expected = _without(
        nonlinear_datasets.MULTINOMIAL_SCENARIOS,
        nonlinear_datasets.MULTINOMIAL_ERROR_PATH_SCENARIOS,
    )
    assert sorted(nonlinear_datasets.MULTINOMIAL_NUMERIC_SCENARIOS) == sorted(
        expected
    )


def test_multinomial_boundary_clusters_are_one_more_than_the_slopes():
    # クラスター数の条件は`G > q`（傾きの数`q = (J-1)·k`）。境界のケースは`q + 1`。
    baseline = pl.read_csv(DATA_DIR / "multinomial_logit_baseline.csv")
    n_slopes = (baseline["y"].n_unique() - 1) * (baseline.width - 1)
    assert nonlinear_constants.MULTINOMIAL_BOUNDARY_CLUSTERS == n_slopes + 1


def test_ordered_boundary_scenarios_are_the_dataset_boundary_scenarios():
    # 全`cov_type`を回す`NUMERIC_SCENARIOS`とは別に、`BOUNDARY_COV_TYPES`だけで比べる。
    assert _ordered_fixtures.BOUNDARY_SCENARIOS == ["boundary_df0"]
    assert set(nonlinear_datasets.ORDERED_BOUNDARY_SCENARIOS) <= set(
        nonlinear_datasets.ORDERED_SCENARIOS
    )


def test_tobit_boundary_scenarios_are_the_dataset_boundary_scenarios():
    assert _tobit_fixtures.TOBIT_BOUNDARY_SCENARIOS == ("boundary_df0",)
    assert set(_tobit_fixtures.TOBIT_BOUNDARY_SCENARIOS) <= set(
        nonlinear_datasets.TOBIT_SCENARIOS
    )
    assert not set(_tobit_fixtures.NUMERIC_SCENARIOS) & set(
        _tobit_fixtures.TOBIT_BOUNDARY_SCENARIOS
    )


def test_heckman_cases_cover_every_scenario_and_option():
    """Heckmanの参照値の照合は`heckman_cases`の一覧でパラメータ化するので、要素が消えると
    テストも黙って減る。"""
    cases = heckman_cases.CROSSCHECK_CASES
    scenarios = set(nonlinear_datasets.HECKMAN_SCENARIOS)
    assert scenarios == {c.dataset for c in cases} - {"mroz"}
    assert set(heckman_cases.TRUNCATED_SCENARIOS) <= scenarios
    assert nonlinear_datasets.HECKMAN_SCENARIOS == [
        "baseline",
        "negative_rho",
        "rho_zero",
        "zero_intercepts",
        "small_n",
        "high_variance",
        "heteroskedastic",
        "moderate_multicollinearity",
        "high_condition_number",
        "scale_variance_mild",
        "weak_exclusion",
        "outlier_regressor",
        "many_regressors",
        "light_selection",
        "heavy_selection",
        "separate_regressors",
        "shared_regressors",
        "truncated_positive",
        "truncated_negative",
        "boundary_df1",
    ]
    groups = {c.group for c in cases} - scenarios
    assert groups == {"no_intercept", "confidence_level", "mroz"}
    cluster_keys = [
        "cluster",
        "cluster_imbalanced",
        "cluster_g3",
        "cluster_unselected",
    ]
    assert list(heckman_cases.CLUSTER_GROUPS) == cluster_keys
    cov_types = sorted(nonlinear_constants.HECKMAN_COV_TYPES)
    for group in ("no_intercept", "confidence_level", "mroz"):
        assert (
            sorted(c.cov_type for c in cases if c.group == group) == cov_types
        )

    def positions(selected) -> set[tuple[str, str]]:
        return {(c.group, c.key) for c in selected}

    baseline_clusters = {("baseline", key) for key in cluster_keys}
    assert positions(heckman_cases.REFERENCE_CASES) == {
        (s, "classical") for s in scenarios
    } | {("no_intercept", "classical"), ("mroz", "classical")}
    assert positions(heckman_cases.MOMENTFIT_CASES) == (
        {(s, "hc0") for s in scenarios}
        | baseline_clusters
        | {
            (g, k)
            for g in ("no_intercept", "mroz")
            for k in ("hc0", "cluster")
        }
    )


def test_boundary_cov_types_exclude_the_ones_that_need_the_sample_size():
    # hc1・clusterは小標本補正、opgはスコアの外積和（階数が`n`以下）が観測数に依る。
    from benchmark.nonlinear.constants import BOUNDARY_COV_TYPES

    assert BOUNDARY_COV_TYPES == ["classical", "hc0"]


def test_fe_scenarios_cover_every_dataset_scenario():
    expected = _without(
        panel_datasets.SCENARIOS,
        [
            *panel_datasets.ONE_DIMENSIONAL_SCENARIOS,
            *panel_datasets.NO_REFERENCE_SCENARIOS,
        ],
    )
    assert sorted(fe_cases.FE_SCENARIOS) == sorted(expected)


def test_re_scenarios_cover_every_dataset_scenario():
    # FE専用の不均衡パネル（REの2-wayは不均衡を拒否する）と、二元配置・時間不変の
    # 専用フィクスチャ（`re_time_invariant_cases.py`）だけが持つシナリオを除く。
    expected = _without(
        panel_datasets.SCENARIOS,
        [
            *panel_datasets.NO_REFERENCE_SCENARIOS,
            *fe_cases.UNBALANCED_FE_ONLY_SCENARIOS,
            "one_dimensional_regressors",
            "absolute_year_regressor",
            "time_only_nearly_balanced",
        ],
    )
    assert sorted(re_cases.SCENARIOS) == sorted(expected)


def test_re_time_invariant_scenarios_cover_every_one_dimensional_scenario():
    # `small_hand_time_only`は手作りの小パネルで、データセットのシナリオではない。
    expected = [
        *panel_datasets.ONE_DIMENSIONAL_SCENARIOS,
        "small_hand_time_only",
    ]
    assert sorted(re_time_invariant_cases.SCENARIOS) == sorted(expected)


# 突き合わせから除くシナリオと、定数から導出していて元と一緒に減るシナリオの一覧。
PINNED_SCENARIOS = {
    "linear.ERROR_PATH_SCENARIOS": (
        linear_datasets.ERROR_PATH_SCENARIOS,
        ["perfect_multicollinearity", "scale_variance"],
    ),
    "binary.ERROR_PATH_SCENARIOS": (
        nonlinear_datasets.BINARY_ERROR_PATH_SCENARIOS,
        [
            "perfect_multicollinearity",
            "complete_separation",
            "quasi_complete_separation",
        ],
    ),
    "multinomial.ERROR_PATH_SCENARIOS": (
        nonlinear_datasets.MULTINOMIAL_ERROR_PATH_SCENARIOS,
        [
            "perfect_multicollinearity",
            "complete_separation",
            "quasi_complete_separation",
        ],
    ),
    "ordered.ERROR_PATH_SCENARIOS": (
        nonlinear_datasets.ORDERED_ERROR_PATH_SCENARIOS,
        [
            "perfect_multicollinearity",
            "complete_separation",
            "quasi_complete_separation",
        ],
    ),
    "tobit.NUMERIC_SCENARIOS": (
        _tobit_fixtures.NUMERIC_SCENARIOS,
        [
            "light_censoring",
            "moderate_censoring",
            "heavy_censoring",
            "right_censoring",
            "interval_censoring",
            "interval_wide_spread",
            "high_variance",
            "heteroskedastic",
            "small_n",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "many_regressors",
            "outlier_regressor",
        ],
    ),
    "iv.NUMERIC_SCENARIOS": (
        iv_datasets.NUMERIC_SCENARIOS,
        [
            "baseline",
            "just_identified",
            "weak_instruments",
            "small_n",
            "high_variance",
            "heteroskedastic",
            "autocorrelated",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "invalid_instrument",
            "many_regressors",
            "outlier_regressor",
        ],
    ),
    "fe.UNBALANCED_FE_ONLY_SCENARIOS": (
        fe_cases.UNBALANCED_FE_ONLY_SCENARIOS,
        ["unbalanced_sparse", "unbalanced_disconnected"],
    ),
    "panel.NO_REFERENCE_SCENARIOS": (
        panel_datasets.NO_REFERENCE_SCENARIOS,
        ["singleton_entity", "singleton_time", "unbalanced_two_way"],
    ),
    "fe_iv.SCENARIOS": (
        fe_iv_datasets.SCENARIOS,
        [
            "baseline",
            "just_identified",
            "multi_endog",
            "weak_instruments",
            "invalid_instrument",
            "exogenous_endog",
            "heteroskedastic",
            "autocorrelated",
            "short_panel",
            "long_panel",
            "unbalanced",
            "three_way",
            "small_n",
            "df1_boundary",
            "unbalanced_disconnected",
            "df1_boundary_two_way",
            "high_variance",
            "moderate_multicollinearity",
            "high_condition_number",
            "scale_variance_mild",
            "many_regressors",
            "outlier_regressor",
        ],
    ),
}


@pytest.mark.parametrize("name", list(PINNED_SCENARIOS))
def test_scenario_list_without_an_independent_source_is_unchanged(name):
    actual, expected = PINNED_SCENARIOS[name]
    assert list(actual) == expected


@pytest.mark.parametrize(
    "builder",
    [fe_iv_cases.fixest_cases, fe_iv_gmm_cases.primary_cases],
    ids=lambda value: value.__name__,
)
def test_fe_iv_primary_cases_cover_every_dataset_scenario(builder):
    cases = [getattr(case, "base", case) for case in builder()]
    assert {case.scenario for case in cases} == set(fe_iv_datasets.SCENARIOS)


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


def test_heckman_mle_cases_cover_every_scenario_and_option():
    cases = heckman_cases.MLE_CROSSCHECK_CASES
    assert heckman_cases.MLE_EXCLUDED_SCENARIOS == [
        "truncated_positive",
        "truncated_negative",
        "boundary_df1",
    ]
    scenarios = set(nonlinear_datasets.HECKMAN_SCENARIOS) - set(
        heckman_cases.MLE_EXCLUDED_SCENARIOS
    )
    assert scenarios == {c.dataset for c in cases} - {"mroz"}
    assert {c.estimator for c in cases} == {"mle"}
    groups = {c.group for c in cases} - scenarios
    assert groups == {"no_intercept", "confidence_level", "mroz"}
    for group in ("no_intercept", "confidence_level", "mroz"):
        assert sorted(c.cov_type for c in cases if c.group == group) == sorted(
            MLE_COV_TYPES
        )
    non_cluster = [c for c in MLE_COV_TYPES if c != "cluster"]
    assert {(c.group, c.key) for c in cases if c.group in scenarios} == {
        (s, k) for s in scenarios for k in non_cluster
    } | {("baseline", key) for key in heckman_cases.CLUSTER_GROUPS}
    assert [(c.group, c.key) for c in heckman_cases.MLE_REFERENCE_CASES] == [
        (c.group, c.key) for c in cases if c.group != "confidence_level"
    ]
