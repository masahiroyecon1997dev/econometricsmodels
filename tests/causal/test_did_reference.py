"""DIDの主リファレンス（R `did`）との数値照合テスト。

`tests/fixtures/benchmarks/did.json`（`benchmark/causal/fixtures/generate_did_fixtures.py`で
生成）を読み込み、`benchmark/causal/did_cases.py`の全ケースで、全体ATT・4つの表
（`group_time_effects`・`event_study`・`cohort_effects`・`calendar_effects`）・
`event_study_cov`・事前トレンド検定・件数を比べる。不均衡パネルの集約と、相対時点が重なる
ケースの集約は、`run_did.R`が定義式から計算した値（`docs/guide/verification-details.md`）。

役割分担:
    - 構造・API・定義式との照合: `test_did_api.py`
    - `ValidationError`/`ComputationError` パス: `test_did_validation.py`
    - 主リファレンス（R `did`）との数値照合: このファイル
    - 独立実装（R `fixest`）とのクロスチェック: `test_did_crosscheck.py`

Note:
    合成データは`tests/fixtures/benchmarks/data/did_*.csv`（`benchmark/causal/freeze.py`）、
    実データ（Wooldridge）は都度読み込む。どちらも`benchmark/causal/datasets.py`の
    `load_dataset`を通し、フィクスチャ生成側と同じ整形を使う。
"""

from __future__ import annotations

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
    CONFIDENCE_LEVEL_KEY,
    SCENARIOS,
    cases,
)

FIXTURE_PATH = BENCHMARKS_DIR / "did.json"

RTOL = TOLERANCES["did_reference"]["rtol"]
ATOL = TOLERANCES["did_reference"]["atol"]

_TABLES = (
    "group_time_effects",
    "event_study",
    "cohort_effects",
    "calendar_effects",
)


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


_assert_p_values = partial(assert_p_values_close, rtol=RTOL)
_assert_rows = partial(assert_rows_close, rtol=RTOL, atol=ATOL)


def _check_result(res, ref: dict, case: dict, label: str) -> None:
    assert_inference_close(
        res,
        ref,
        label,
        rtol=RTOL,
        atol=ATOL,
        p_value_check=_assert_p_values,
    )
    for table in _TABLES:
        rows = getattr(res, table)
        # 列の過不足も確かめる（比較は参照値の列を回るため）。
        assert [list(row) for row in rows] == [list(r) for r in ref[table]], (
            f"{label}/{table}: columns"
        )
        _assert_rows(rows, ref[table], f"{label}/{table}")
    assert_event_study_cov_close(res, ref, label, rtol=RTOL)
    check_pre_trend_test(res, ref["pre_trend_test"], label, rtol=RTOL)
    assert (res.n_obs, res.n_entities, res.n_clusters) == (
        ref["n_obs"],
        ref.get("n_entities"),
        ref.get("n_clusters"),
    ), f"{label}/counts"
    assert (
        res.control_group,
        res.anticipation,
        res.relative_time,
        res.cov_type,
        res.confidence_level,
    ) == (
        case["control_group"],
        case["anticipation"],
        case["relative_time"],
        case["cov_type"],
        case["confidence_level"],
    ), f"{label}/options"


def _params(names, *, confidence_level: bool) -> list:
    """`names`のケースを、既定の信頼区間の水準か、それ以外かで選ぶ。"""
    return [
        pytest.param(name, case, id=f"{name}-{case['key']}-{case['cov_type']}")
        for name in names
        for case in cases(name)
        if (case["key"] == CONFIDENCE_LEVEL_KEY) == confidence_level
    ]


def _check_case(fixtures: dict, section: str, name: str, case: dict) -> None:
    ref = fixtures[section][name][case["key"]][case["cov_type"]]
    label = f"{name}/{case['key']}/{case['cov_type']}"
    _check_result(fit_case(name, case), ref, case, label)


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize(
    ("scenario", "case"), _params(SCENARIOS, confidence_level=False)
)
def test_matches_did(fixtures, scenario, case):
    _check_case(fixtures, "synthetic", scenario, case)


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize(
    ("scenario", "case"), _params(SCENARIOS, confidence_level=True)
)
def test_confidence_level_matches_did(fixtures, scenario, case):
    _check_case(fixtures, "synthetic", scenario, case)


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize(
    ("name", "case"), _params(REAL_DATASETS, confidence_level=False)
)
def test_wooldridge_matches_did(fixtures, name, case):
    _check_case(fixtures, "wooldridge", name, case)
