"""OLS・WLSの`cov_type="hac"`のカーネル（`hac_kernel`の`"parzen"`・`"qs"`）の、
独立実装（R: sandwich）とのクロスチェック。

参照値は`tests/fixtures/benchmarks/hac_kernel_crosscheck.json`
（`benchmark/linear/fixtures/generate_hac_kernel_crosscheck_fixtures.py`で生成）。

役割分担:
    - 主リファレンス（linearmodels）: `test_linear_hac_kernel_reference.py`
    - 独立実装（R: sandwich）: このファイル
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_kernel import check_linear_case

from benchmark.linear.hac_kernel_cases import PRMINWGE, Case, cases

FIXTURE_PATH = BENCHMARKS_DIR / "hac_kernel_crosscheck.json"


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize(
    "case",
    [c for c in cases() if c.dataset != PRMINWGE],
    ids=lambda c: c.label,
)
def test_matches_r(crosscheck: dict, case: Case) -> None:
    check_linear_case(crosscheck, case)


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge prminwge） ──────


@pytest.mark.parametrize(
    "case",
    [c for c in cases() if c.dataset == PRMINWGE],
    ids=lambda c: c.label,
)
def test_wooldridge_matches_r(crosscheck: dict, case: Case) -> None:
    check_linear_case(crosscheck, case)
