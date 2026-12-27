"""IVのHAC（`hac_kernel`の`"parzen"`・`"qs"`）の、独立実装（R: ivreg2r）との
クロスチェック。

参照値は`tests/fixtures/benchmarks/iv_hac_kernel_crosscheck.json`
（`benchmark/iv/fixtures/generate_iv_hac_kernel_crosscheck_fixtures.py`で生成）。

役割分担:
    - 主リファレンス（linearmodels）: `test_iv_hac_kernel_reference.py`
    - 独立実装（R: ivreg2r）: このファイル
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_kernel import check_iv_case

from benchmark.iv.hac_kernel_cases import Case, ivreg2r_cases

FIXTURE_PATH = BENCHMARKS_DIR / "iv_hac_kernel_crosscheck.json"


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize("case", ivreg2r_cases(), ids=lambda c: c.label)
def test_matches_r(crosscheck: dict, case: Case) -> None:
    check_iv_case(crosscheck, case)
