"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の独立クロスチェック: within変換後のデータへのR `momentfit`。

`tests/fixtures/benchmarks/fe_iv_gmm_cue_crosscheck.json`と`fe_iv_gmm_cue_cov_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_gmm_cue_crosscheck_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_gmm_cases.py`の`cue_crosscheck_cases()`の全ケースで比べる。主リファレンス
（linearmodels `IVGMMCUE`）とは別の実装の部品で、係数・共分散行列の本体・Hansen Jを作る。
`momentfit`の最適化は本実装と同じ最小値に完全には収束しないので、許容誤差は主リファレンスより
緩い（`tests/support/_tolerances_panel.py`の`fe_iv_gmm_cue_crosscheck`）。

## ケース

robust・cluster重み × classical・hc1・個体クラスター。1-way・不均衡・時点が多い・多内生変数・2-way・
不均衡な2-way・3-wayの合成データと、実データ`crime4`。古典的な重み（`momentfit`の`iid`の分散は残差を
中心化するので目的関数が別）と実データ`jtrain`（2つの実装の解が離れる）は比べない。
"""

from __future__ import annotations

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_inference_close,
)
from _constants import BENCHMARKS_DIR
from _fe_iv_gmm_helpers import fit_case, leaf
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_gmm_cases import cue_crosscheck_cases

_TOL = TOLERANCES["fe_iv_gmm_cue_crosscheck"]
ATOL = _TOL["atol"]

CASES = cue_crosscheck_cases()


def _rtol(case) -> float:
    return _TOL["rtol_real"] if case.base.is_real else _TOL["rtol"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(
        BENCHMARKS_DIR / "fe_iv_gmm_cue_crosscheck.json"
    )


# ── 凍結フィクスチャとの数値照合（合成データ・実データ） ──────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_matches_momentfit_cue(fixtures, case) -> None:
    res = fit_case(case)
    ref = leaf(fixtures, case)
    label = case.label
    rtol = _rtol(case)

    assert res.converged, label
    assert list(res.params) == list(ref["params"]), label
    assert_inference_close(
        res,
        ref,
        label,
        rtol=rtol,
        atol=ATOL,
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=rtol
    )
    assert res.wald_df_num == ref["wald_df_num"], label
    assert_close(
        res.wald_statistic,
        ref["wald_statistic"],
        f"{label}/wald",
        rtol=rtol,
        atol=ATOL,
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_hansen_j_matches_momentfit_cue(fixtures, case) -> None:
    """Hansen J。丁度識別は`None`。"""
    res = fit_case(case)
    ref = leaf(fixtures, case)
    label = case.label

    if ref["overid_statistic"] is None:
        assert res.overid_statistic is None, label
        assert res.overid_df is None, label
        return
    assert res.overid_df == ref["overid_df"], label
    assert_close(
        res.overid_statistic,
        ref["overid_statistic"],
        f"{label}/hansen_j",
        rtol=_TOL["rtol_j"],
        atol=ATOL,
    )
    assert_close(
        res.overid_p_value,
        ref["overid_p_value"],
        f"{label}/hansen_j_p",
        rtol=_TOL["rtol_j"],
        atol=ATOL,
    )
