"""FE-GMMの連続更新GMM（`gmm_type="cue"`）の主リファレンス: within変換後のデータへの
`linearmodels.iv.IVGMMCUE`（`center=False`）。

`tests/fixtures/benchmarks/fe_iv_gmm_cue.json`と`fe_iv_gmm_cue_cov.json`
（`benchmark/panel/fixtures/generate_fe_iv_gmm_cue_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_gmm_cases.py`の`cue_cases()`の全ケースで比べる。固定効果を除く計算は本実装の
閉形式・交互射影とは別（群の平均・ダミー変数行列への`lstsq`）。`center=False`は、本実装が重み`S`を
モーメントを中心化せずに作るのに揃える。

## ケース

1-way（均衡・多内生変数・不均衡・時点が多い）・2-way（均衡・不均衡）・3-way の合成データと、実データ
（`crime4`・`jtrain`）× 重み（classical・robust・cluster。実データは classical・cluster）×
classical・hc1・個体クラスター。

## 比べる量

係数・標準誤差・z・p値・信頼区間・係数の分散共分散行列・Wald（χ²）・Hansen J（`classical`・`robust`重みは
`(n − n_absorbed)/n`倍した尺度）。古典的な重みは、閉形式の`IVLIML`（CUEと一致する）の係数とも
比べる。目的関数が平坦で参照も本実装も数値最適化なので、許容誤差は閉形式の`1e-8`ではない
（`tests/support/_tolerances_panel.py`の`fe_iv_gmm_cue_reference`）。
"""

from __future__ import annotations

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_inference_close,
)
from _constants import BENCHMARKS_DIR
from _fe_iv_gmm_helpers import fit_case, leaf
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_gmm_cases import cue_cases

_TOL = TOLERANCES["fe_iv_gmm_cue_reference"]
ATOL = _TOL["atol"]

CASES = cue_cases()


def _rtol(case) -> float:
    return _TOL["rtol_real"] if case.base.is_real else _TOL["rtol"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(BENCHMARKS_DIR / "fe_iv_gmm_cue.json")


# ── 凍結フィクスチャとの数値照合（合成データ・実データ） ──────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_matches_linearmodels_cue(fixtures, case) -> None:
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
def test_hansen_j_matches_linearmodels_cue(fixtures, case) -> None:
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


R_SQUARED = ("r_squared_within", "r_squared_between", "r_squared_overall")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_r_squared_matches_the_structural_residual_based_reference(
    fixtures, case
) -> None:
    """R²は構造残差ベース（FE-2SLSと同じ定義）。3-wayは参照を置かない。"""
    res = fit_case(case)
    ref = leaf(fixtures, case)
    if case.base.n_effects > 2:
        assert all(field not in ref for field in R_SQUARED)
        return
    for field in R_SQUARED:
        assert_close(
            getattr(res, field),
            ref[field],
            f"{case.label}/{field}",
            rtol=_rtol(case),
            atol=ATOL,
        )


# 古典的な重みのCUEはLIMLに一致する（閉形式の`IVLIML`との照合）。
_CLASSICAL_CASES = [c for c in CASES if c.spec.weight == "classical"]


def test_the_classical_cases_cover_synthetic_and_real_data() -> None:
    assert any(c.base.is_real for c in _CLASSICAL_CASES)
    assert any(not c.base.is_real for c in _CLASSICAL_CASES)


@pytest.mark.parametrize("case", _CLASSICAL_CASES, ids=lambda case: case.label)
def test_classical_weight_matches_liml(fixtures, case) -> None:
    res = fit_case(case)
    ref = leaf(fixtures, case)
    assert_dict_close(
        res.params,
        ref["liml_params"],
        f"{case.label}/liml_params",
        rtol=_TOL["rtol_liml"],
        atol=ATOL,
    )
