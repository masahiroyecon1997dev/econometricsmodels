"""DIDの独立実装とのクロスチェック。

共変量なしはR `fixest`のTWFEイベントスタディ、共変量ありはPythonの`differences`（パネル）と
`diff-diff`（反復クロスセクション）と照合する。

`tests/fixtures/benchmarks/did_crosscheck.json`（`benchmark/causal/fixtures/
generate_did_crosscheck_fixtures.py`で生成）を読み込む。対象は処置時点が1つのデータ
（`did_cases.CROSSCHECK_SCENARIOS`）で、このとき基準期を除くイベントスタディの回帰の係数は
ATT(g,t)と一致し、小標本の補正をかけない分散は影響関数による分散と一致する。

`fixest`の値は、本実装の表のうち基準期の行を除いた`group_time_effects`・`event_study`と、
全体ATT・`event_study_cov`・事前トレンド検定に対応する（件数の列と、群ごと・暦時間の集約は
持たない）。

役割分担:
    - 主リファレンス（R `did`）との数値照合: `test_did_reference.py`
    - 独立実装（R `fixest`・`differences`・`diff-diff`）とのクロスチェック: このファイル

`differences`・`diff-diff`の値はATT(g,t)だけ（`diff-diff`は標準誤差も）を持つ。
"""

from __future__ import annotations

import json
from functools import partial

import pytest
from _assertions import assert_inference_close
from _constants import BENCHMARKS_DIR
from _did_helpers import (
    assert_event_study_cov_close,
    assert_p_values_close,
    assert_rows_close,
    check_pre_trend_test,
    fit_case,
)
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.causal.datasets import REAL_DATASETS
from benchmark.causal.did_cases import (
    CROSSCHECK_SCENARIOS,
    DR_CROSSCHECK_SCENARIOS,
    cases,
    dr_crosscheck_cases,
)

FIXTURE_PATH = BENCHMARKS_DIR / "did_crosscheck.json"

RTOL = TOLERANCES["did_crosscheck"]["rtol"]
ATOL = TOLERANCES["did_crosscheck"]["atol"]

DR_FIXTURE_PATH = BENCHMARKS_DIR / "did_dr_crosscheck.json"

_DR_TOL = TOLERANCES["did_crosscheck_covariates"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


@pytest.fixture(scope="module")
def dr_fixtures() -> dict:
    return json.loads(DR_FIXTURE_PATH.read_text(encoding="utf-8"))


_assert_p_values = partial(assert_p_values_close, rtol=RTOL)
_assert_rows = partial(assert_rows_close, rtol=RTOL, atol=ATOL)


def _without_base_period(rows: list[dict]) -> list[dict]:
    """基準期の行（推定値はあるが推論の値が無い行）を除く。"""
    return [row for row in rows if row["std_error"] is not None]


def _check_result(res, ref: dict, label: str) -> None:
    assert_inference_close(
        res,
        ref,
        label,
        rtol=RTOL,
        atol=ATOL,
        p_value_check=_assert_p_values,
    )
    for table in ("group_time_effects", "event_study"):
        _assert_rows(
            _without_base_period(getattr(res, table)),
            ref[table],
            f"{label}/{table}",
        )
    assert_event_study_cov_close(res, ref, label, rtol=RTOL)
    check_pre_trend_test(res, ref["pre_trend_test"], label, rtol=RTOL)


def _params(names) -> list:
    return [
        pytest.param(name, case, id=f"{name}-{case['key']}-{case['cov_type']}")
        for name in names
        for case in cases(name)
    ]


def _check_case(fixtures: dict, section: str, name: str, case: dict) -> None:
    ref = fixtures[section][name][case["key"]][case["cov_type"]]
    label = f"{name}/{case['key']}/{case['cov_type']}"
    _check_result(fit_case(name, case), ref, label)


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize(
    ("scenario", "case"),
    _params([n for n in CROSSCHECK_SCENARIOS if n not in REAL_DATASETS]),
)
def test_matches_fixest(fixtures, scenario, case):
    _check_case(fixtures, "synthetic", scenario, case)


def _check_dr_case(
    dr_fixtures: dict, section: str, name: str, case: dict
) -> None:
    ref = dr_fixtures[section][name][case["key"]][case["cov_type"]]
    label = f"{name}/{case['key']}/{case['cov_type']}"
    res = fit_case(name, case)
    # 独立実装の表は、基準期と推定値の無い(g,t)を持たない。
    rows = _without_base_period(res.group_time_effects)
    expected = ref["group_time_effects"]
    assert [(row["cohort"], row["time"]) for row in rows] == [
        (row["cohort"], row["time"]) for row in expected
    ], label
    assert_rows_close(
        rows,
        expected,
        f"{label}/group_time_effects",
        rtol=_DR_TOL["rtol"],
        atol=_DR_TOL["atol"],
    )


def _dr_params(names) -> list:
    return [
        pytest.param(name, case, id=f"{name}-{case['key']}-{case['cov_type']}")
        for name in names
        for case in dr_crosscheck_cases(name)
    ]


@pytest.mark.parametrize(
    ("scenario", "case"),
    _dr_params([n for n in DR_CROSSCHECK_SCENARIOS if n not in REAL_DATASETS]),
)
def test_covariates_match_independent_packages(dr_fixtures, scenario, case):
    _check_dr_case(dr_fixtures, "synthetic", scenario, case)


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize(
    ("name", "case"),
    _params([n for n in CROSSCHECK_SCENARIOS if n in REAL_DATASETS]),
)
def test_wooldridge_matches_fixest(fixtures, name, case):
    _check_case(fixtures, "wooldridge", name, case)


@pytest.mark.parametrize(
    ("name", "case"),
    _dr_params([n for n in DR_CROSSCHECK_SCENARIOS if n in REAL_DATASETS]),
)
def test_wooldridge_covariates_match_independent_packages(
    dr_fixtures, name, case
):
    _check_dr_case(dr_fixtures, "wooldridge", name, case)
