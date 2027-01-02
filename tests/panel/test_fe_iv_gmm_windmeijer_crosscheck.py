"""FE-GMMのWindmeijer（2005）補正（`windmeijer=True`）の独立クロスチェック: R `plm::pgmm`。

`tests/fixtures/benchmarks/fe_iv_gmm_windmeijer_crosscheck.json`と
`fe_iv_gmm_windmeijer_cov_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_gmm_windmeijer_crosscheck_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_gmm_cases.py`の`windmeijer_cases()`の全ケースで比べる。固定効果を除いた列を
階差に持つ擬似パネルに`pgmm`の2段階の階差GMMを当てたもので、係数・Windmeijer補正済みの分散・Hansen Jを
`pgmm`が独立に作る（小標本補正のスカラーは手書き。`benchmark/panel/references/within_pgmm_r.py`）。

## ケース

`robust`重み × `hc1`と、`cluster`重み × `cluster`（個体・時点・region・sector）。1-way・不均衡・
多内生変数・2-way（非連結を含む）・3-way・丸識別・時点が多い/少ない・個体が少ない・外れ値・悪条件の
合成データと、実データ`crime4`・`jtrain`。
"""

from __future__ import annotations

from functools import partial

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_inference_close,
)
from _constants import BENCHMARKS_DIR
from _fe_iv_gmm_helpers import fit_case
from _fe_iv_helpers import leaf
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_gmm_cases import windmeijer_cases

_TOL = TOLERANCES["fe_iv_gmm_windmeijer_crosscheck"]
RTOL = _TOL["rtol"]
ATOL = _TOL["atol"]
# p値は裾の小さい値になりうるので、絶対誤差の下限を置かない（`testing-layout.md`）。
_P_TOL = {"rtol": _TOL["rtol_p_value"], "atol": _TOL["atol_p_value"]}
_p_close = partial(assert_close, **_P_TOL)
_p_dict_close = partial(assert_dict_close, **_P_TOL)

CASES = windmeijer_cases()


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(
        BENCHMARKS_DIR / "fe_iv_gmm_windmeijer_crosscheck.json"
    )


# ── 凍結フィクスチャとの数値照合（合成データ・実データ） ──────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_matches_pgmm(fixtures, case) -> None:
    res = fit_case(case, windmeijer=True)
    ref = leaf(fixtures, case)
    label = case.label

    assert res.windmeijer is True, label
    assert list(res.params) == list(ref["params"]), label
    assert_inference_close(
        res, ref, label, rtol=RTOL, atol=ATOL, p_value_check=_p_dict_close
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    assert res.wald_df_num == ref["wald_df_num"], label
    assert_close(
        res.wald_statistic,
        ref["wald_statistic"],
        f"{label}/wald",
        rtol=RTOL,
        atol=ATOL,
    )
    _p_close(res.wald_p_value, ref["wald_p_value"], f"{label}/wald_p")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_hansen_j_matches_pgmm(fixtures, case) -> None:
    """Hansen J（補正の有無によらない）。丸識別は`None`。"""
    res = fit_case(case, windmeijer=True)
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
        rtol=RTOL,
        atol=ATOL,
    )
    _p_close(res.overid_p_value, ref["overid_p_value"], f"{label}/hansen_j_p")
