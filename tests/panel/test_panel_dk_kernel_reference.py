"""FE・RE・FEIVの`cov_type="dk"`のカーネル（`dk_kernel`の`"parzen"`・`"qs"`）の、
主リファレンス（linearmodels）との数値照合。

参照値は`tests/fixtures/benchmarks/panel_dk_kernel.json`
（`benchmark/panel/fixtures/generate_panel_dk_kernel_fixtures.py`で生成）。linearmodelsの
共分散は本実装の小標本補正に換算しており、独立に検証するのはカーネルの重み・使うラグ・
時点ごとの集計（換算と、FE-IVの組み立ての詳細は
`benchmark/panel/references/linearmodels_dk_kernel_ref.py`）。

役割分担:
    - 主リファレンス（linearmodels、FE 1-way・2-way・RE・FEIV）: このファイル
    - 独立実装（R: plm＋sandwich）: `test_panel_dk_kernel_crosscheck.py`
    - Bartlett（既定のカーネル）: 各手法のfixest・plmの照合
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _panel_dk_kernel import PRIMARY, check_case

from benchmark.panel.dk_kernel_cases import (
    PRIMARY_MODELS,
    WAGEPAN,
    Case,
    cases,
)

FIXTURE_PATH = BENCHMARKS_DIR / "panel_dk_kernel.json"

CASES = cases(PRIMARY_MODELS)


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c.dataset != WAGEPAN],
    ids=lambda c: c.label,
)
def test_matches_linearmodels(reference: dict, case: Case) -> None:
    check_case(reference, case, PRIMARY)


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge wagepan） ───────


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c.dataset == WAGEPAN],
    ids=lambda c: c.label,
)
def test_wagepan_matches_linearmodels(reference: dict, case: Case) -> None:
    check_case(reference, case, PRIMARY)
