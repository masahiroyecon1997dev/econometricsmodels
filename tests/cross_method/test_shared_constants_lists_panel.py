"""突き合わせる相手がない一覧のテスト: パネル（FE・RE・FEIV）（全体の方針は`test_shared_constants.py`）。

意図して一部だけにした一覧、実データのケース、定数から導出していて相手と一緒に減る一覧は、
期待値をこのファイルに直接書く。フィクスチャJSONは同じ定数から生成するので、相手にならない
（定数を減らして再生成すると、JSONからも消える）。一覧を変えるときは両方を直す。
Driscoll-Kraayのカーネルの照合ケースは、カーネル・手法・データ・バンド幅を
`docs/guide/verification-details.md`に載せた範囲（ここに書き写した一覧）と突き合わせる。
"""

from __future__ import annotations

import pytest

from benchmark.common import hac_kernel_keys
from benchmark.panel import (
    dk_kernel_cases,
    fe_cases,
    fe_iv_cases,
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

# ── 突き合わせる相手がない一覧 ────────────────────────────────────────


SIX = ["classical", "hc1", "hc2", "hc3", "cluster", "dk"]
FIVE = ["classical", "hc1", "hc2", "hc3", "cluster"]
TWO = ["classical", "hc1"]


def _cov_case(case):
    return (case.key, case.cov_type, case.cluster, case.dk_bandwidth)


def _variance_cases(cases):
    return {case.name: (case.csv, case.x, case.methods) for case in cases}


PINNED_LISTS = {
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
