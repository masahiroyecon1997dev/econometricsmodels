"""FE・RE・FEIVの`cov_type="dk"`のカーネル（`dk_kernel`の`"parzen"`・`"qs"`）の、
独立実装（R: plm＋sandwich）とのクロスチェック。

参照値は`tests/fixtures/benchmarks/panel_dk_kernel_crosscheck.json`
（`benchmark/panel/fixtures/generate_panel_dk_kernel_crosscheck_fixtures.py`で生成）。
`plm::vcovSCC`のラグの重みに`sandwich::kweights`を渡す。小標本補正と自由度は
Bartlettのplmクロスチェックと同じ規約で、独立に検証するのはカーネルの重み・使うラグ・
時点ごとの集計。FE 2-wayはplmにSCC共分散行列が無いので対象外で、REのハウスマン検定は
このファイルだけが検証する。FEIVのWald統計量は主リファレンス側だけが持つ。

役割分担:
    - 主リファレンス（linearmodels）: `test_panel_dk_kernel_reference.py`
    - 独立実装（R: plm＋sandwich、FE 1-way・RE・FEIV・ハウスマン検定）: このファイル
"""

from __future__ import annotations

import pytest
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _panel_dk_kernel import CROSSCHECK, check_case

from benchmark.panel.dk_kernel_cases import (
    CROSSCHECK_MODELS,
    WAGEPAN,
    Case,
    cases,
)

FIXTURE_PATH = BENCHMARKS_DIR / "panel_dk_kernel_crosscheck.json"

CASES = cases(CROSSCHECK_MODELS)


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# ── 凍結フィクスチャとの数値照合（合成データ） ─────────────────────────


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c.dataset != WAGEPAN],
    ids=lambda c: c.label,
)
def test_matches_plm(crosscheck: dict, case: Case) -> None:
    check_case(crosscheck, case, CROSSCHECK)


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge wagepan） ───────


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c.dataset == WAGEPAN],
    ids=lambda c: c.label,
)
def test_wagepan_matches_plm(crosscheck: dict, case: Case) -> None:
    check_case(crosscheck, case, CROSSCHECK)
