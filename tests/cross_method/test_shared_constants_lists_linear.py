"""突き合わせる相手がない一覧のテスト: OLS・WLS（全体の方針は`test_shared_constants.py`）。

意図して一部だけにした一覧、実データのケース、定数から導出していて相手と一緒に減る一覧は、
期待値をこのファイルに直接書く。フィクスチャJSONは同じ定数から生成するので、相手にならない
（定数を減らして再生成すると、JSONからも消える）。一覧を変えるときは両方を直す。
HACカーネルの照合ケースは、OLS・WLSの分も`test_shared_constants_lists_iv.py`でまとめて固定する。
"""

from __future__ import annotations

import pytest

from benchmark.linear import constants as linear_constants

# ── 突き合わせる相手がない一覧 ────────────────────────────────────────


PINNED_LISTS = {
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
}


@pytest.mark.parametrize("name", list(PINNED_LISTS))
def test_list_without_an_independent_source_is_unchanged(name):
    actual, expected = PINNED_LISTS[name]
    assert actual == expected


def test_predict_interval_crosscheck_inputs_are_consistent():
    # クロスチェック（R）の新規データの重みは、新規データの行数と同じだけ要り、0より大きい
    # （WLSの予測区間は`sigma^2 / w0`）。水準は`fit()`の既定と、非既定の1つ。
    n_new = len(linear_constants.PREDICT_NEW_DATA["x1"])
    assert len(linear_constants.PREDICT_NEW_WEIGHT) == n_new
    assert min(linear_constants.PREDICT_NEW_WEIGHT) > 0
    assert len(set(linear_constants.PREDICT_NEW_WEIGHT)) > 1
    assert linear_constants.PREDICT_INTERVAL_LEVEL_DEFAULT == 0.95
    assert linear_constants.PREDICT_INTERVAL_LEVEL_NON_DEFAULT == 0.9
