"""突き合わせる相手がない一覧のテスト: IV（全体の方針は`test_shared_constants.py`）。

意図して一部だけにした一覧、実データのケース、定数から導出していて相手と一緒に減る一覧は、
期待値をこのファイルに直接書く。フィクスチャJSONは同じ定数から生成するので、相手にならない
（定数を減らして再生成すると、JSONからも消える）。一覧を変えるときは両方を直す。
HACカーネルの照合ケースは、OLS・WLSの分もこのファイルでまとめて固定する。
"""

from __future__ import annotations

import pytest

from benchmark.common import hac_kernel_keys
from benchmark.iv import (
    constants as iv_constants,
)
from benchmark.iv import (
    datasets as iv_datasets,
)
from benchmark.iv import hac_kernel_cases as iv_hac_kernel_cases
from benchmark.iv.constants import PGMM_MODELS
from benchmark.iv.datasets import WINDMEIJER_PANEL_SCENARIOS
from benchmark.iv.k_class_cases import K_CLASS_CASES, K_CLASS_ESTIMATORS
from benchmark.iv.references import mop_oracle_cases
from benchmark.linear import hac_kernel_cases as linear_hac_kernel_cases

# ── 突き合わせる相手がない一覧 ────────────────────────────────────────


PINNED_LISTS = {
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
}


@pytest.mark.parametrize("name", list(PINNED_LISTS))
def test_list_without_an_independent_source_is_unchanged(name):
    actual, expected = PINNED_LISTS[name]
    assert actual == expected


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
