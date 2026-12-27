"""IVのHAC（`hac_kernel`の`"parzen"`・`"qs"`）の、主リファレンス（linearmodels）との
数値照合。2SLSの`cov_type="hac"`と、重み・共分散ともHACの2段階GMM。

参照値は`tests/fixtures/benchmarks/iv_hac_kernel.json`
（`benchmark/iv/fixtures/generate_iv_hac_kernel_fixtures.py`で生成）。

役割分担:
    - 主リファレンス（linearmodels）: このファイル
    - 独立実装（R: ivreg2r）: `test_iv_hac_kernel_crosscheck.py`
    - 弱操作変数の診断（KP・有効F）: `test_iv_weak_diagnostics.py`・`test_mop_oracle.py`
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_kernel import check_iv_case

from benchmark.iv.hac_kernel_cases import Case, cases

FIXTURE_PATH = BENCHMARKS_DIR / "iv_hac_kernel.json"


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize("case", cases(), ids=lambda c: c.label)
def test_matches_linearmodels(reference: dict, case: Case) -> None:
    check_iv_case(reference, case)
