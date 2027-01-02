"""フィクスチャ生成とテストが共有するシナリオの一覧と、そのケースのテスト
（全体の方針は`test_shared_constants.py`）。

データセットの全シナリオから、エラーパス確認用を除いたものと一致する。突き合わせから除く
シナリオと、定数から導出していて元と一緒に減るシナリオは、期待値をこのファイルに直接書く。
"""

from __future__ import annotations

import polars as pl
import pytest
from _constants import DATA_DIR

from benchmark.iv import (
    datasets as iv_datasets,
)
from benchmark.linear import constants as linear_constants
from benchmark.linear import datasets as linear_datasets
from benchmark.nonlinear import constants as nonlinear_constants
from benchmark.nonlinear import datasets as nonlinear_datasets
from benchmark.nonlinear import heckman_cases
from benchmark.nonlinear.constants import MLE_COV_TYPES
from benchmark.nonlinear.fixtures import (
    _ordered_fixtures,
    _tobit_fixtures,
)
from benchmark.panel import (
    datasets as panel_datasets,
)
from benchmark.panel import (
    fe_cases,
    fe_iv_cases,
    fe_iv_datasets,
    fe_iv_gmm_cases,
    re_cases,
    re_time_invariant_cases,
)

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
