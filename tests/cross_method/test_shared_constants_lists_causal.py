"""突き合わせる相手がない一覧のテスト: DID（全体の方針は`test_shared_constants.py`）。

意図して一部だけにした一覧、実データのケース、定数から導出していて相手と一緒に減る一覧は、
期待値をこのファイルに直接書く。フィクスチャJSONは同じ定数から生成するので、相手にならない
（定数を減らして再生成すると、JSONからも消える）。一覧を変えるときは両方を直す。
"""

from __future__ import annotations

import pytest

from benchmark.causal import datasets as did_datasets
from benchmark.causal import did_cases

# ── 突き合わせる相手がない一覧 ────────────────────────────────────────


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
}


@pytest.mark.parametrize("name", list(PINNED_LISTS))
def test_list_without_an_independent_source_is_unchanged(name):
    actual, expected = PINNED_LISTS[name]
    assert actual == expected
