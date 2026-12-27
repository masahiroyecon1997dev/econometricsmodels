"""OLS・WLSの`cov_type="hac"`のカーネル（`hac_kernel`の`"parzen"`・`"qs"`）の、
主リファレンス（linearmodels）との数値照合。

参照値は`tests/fixtures/benchmarks/hac_kernel.json`
（`benchmark/linear/fixtures/generate_hac_kernel_fixtures.py`で生成）。

役割分担:
    - 主リファレンス（linearmodels）: このファイル
    - 独立実装（R: sandwich）: `test_linear_hac_kernel_crosscheck.py`
    - Bartlett（既定のカーネル）: `test_ols_*.py`・`test_wls_*.py`のHACの照合
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_kernel import check_linear_case

from benchmark.linear.hac_kernel_cases import PRMINWGE, Case, cases

FIXTURE_PATH = BENCHMARKS_DIR / "hac_kernel.json"


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize(
    "case",
    [c for c in cases() if c.dataset != PRMINWGE],
    ids=lambda c: c.label,
)
def test_matches_linearmodels(reference: dict, case: Case) -> None:
    check_linear_case(reference, case)


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge prminwge） ──────


@pytest.mark.parametrize(
    "case",
    [c for c in cases() if c.dataset == PRMINWGE],
    ids=lambda c: c.label,
)
def test_wooldridge_matches_linearmodels(reference: dict, case: Case) -> None:
    check_linear_case(reference, case)
