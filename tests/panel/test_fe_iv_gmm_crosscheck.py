"""FE-GMM（`FEIV`）の独立クロスチェック: within変換後のデータへのR `momentfit`。

`tests/fixtures/benchmarks/fe_iv_gmm_crosscheck.json`と`fe_iv_gmm_cov_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_gmm_crosscheck_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_gmm_cases.py`の`crosscheck_cases()`の全ケースで比べる。主リファレンス
（linearmodels `IVGMM`）とは別の実装の部品で、係数・重み行列・共分散行列の本体・Hansen Jを作る。

## ケース

1-way（`baseline`）・不均衡・2-way・不均衡な2-way・3-way × 推定方式と重み（one_step・two_step の
classical・robust・cluster・iterated 3回）× classical・hc1・個体クラスター。

## 比べる量

係数・標準誤差・z・p値・信頼区間・係数の分散共分散行列・Wald（χ²）・Hansen J（`classical`・`robust`重みと
`one_step`は`(n − n_absorbed)/n`倍した尺度）。標準誤差の小標本補正のスカラーは手書き
（`benchmark/panel/references/within_gmm_r.py`のモジュールdoc）で、momentfitが独立に検証するのは
係数・重み行列・共分散行列の本体とHansen J。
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
from _fe_iv_gmm_helpers import fit_case, leaf
from _fe_iv_helpers import fit_case as fit_two_sls_case
from _fe_iv_helpers import real_leaf_paths
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_gmm_cases import (
    crosscheck_cases,
    real_primary_cases,
)

_TOL = TOLERANCES["fe_iv_gmm_crosscheck"]
RTOL, ATOL = _TOL["rtol"], _TOL["atol"]

_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_p_close = partial(
    assert_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)
_p_dict_close = partial(
    assert_dict_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)

# 合成データと実データ（`real_primary_cases()`。`wooldridge`の下の葉を`leaf()`が引き分ける）。
CASES = [*crosscheck_cases(), *real_primary_cases()]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(BENCHMARKS_DIR / "fe_iv_gmm_crosscheck.json")


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_matches_momentfit(fixtures, case) -> None:
    res = fit_case(case)
    ref = leaf(fixtures, case)
    label = case.label

    assert list(res.params) == list(ref["params"]), label
    assert_inference_close(
        res,
        ref,
        label,
        rtol=RTOL,
        atol=ATOL,
        p_value_check=_p_dict_close,
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    assert res.wald_df_num == ref["wald_df_num"], label
    _close(res.wald_statistic, ref["wald_statistic"], f"{label}/wald")
    _p_close(res.wald_p_value, ref["wald_p_value"], f"{label}/wald_p")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_hansen_j_matches_momentfit(fixtures, case) -> None:
    """Hansen J。丁度識別は`None`（momentfitのスクリプトも出さない）。"""
    res = fit_case(case)
    ref = leaf(fixtures, case)
    label = case.label

    if ref["overid_statistic"] is None:
        assert res.overid_statistic is None, label
        assert res.overid_df is None, label
        return
    assert res.overid_df == ref["overid_df"], label
    _close(res.overid_statistic, ref["overid_statistic"], f"{label}/hansen_j")
    _p_close(res.overid_p_value, ref["overid_p_value"], f"{label}/hansen_j_p")


# `cov_type`に追従するFE-2SLSの過剰識別検定が一致するはずの、GMMのクロスチェックのケース
# （2段階の`robust`重みは`cov_type="hc1"`、個体クラスターの重みは個体クラスター）。
_TWO_SLS_OVERID_CASES = [
    case
    for case in CASES
    if (case.spec.key, case.base.cov.key)
    in (("two_step_robust", "hc1"), ("two_step_cluster", "cluster"))
]


def test_the_two_sls_overid_cases_cover_both_weights() -> None:
    weights = {case.spec.weight for case in _TWO_SLS_OVERID_CASES}
    assert weights == {"robust", "cluster"}
    # 合成データ16件（`robust`・`cluster`の重み。`long_panel`、連結成分が複数の不均衡な2-way、2-wayの自由度の境界を含む）と、実データ2件（`crime4`・`jtrain`の
    # `cluster`の重み。実データは`robust`重みを持たない）。
    assert len(_TWO_SLS_OVERID_CASES) == 18


@pytest.mark.parametrize(
    "case", _TWO_SLS_OVERID_CASES, ids=lambda case: case.label
)
def test_two_sls_overid_matches_momentfit(fixtures, case) -> None:
    """FE-2SLSの`overid_*`（`hc1`・`cluster`）は、対応する重みの2段階GMMのHansen J
    （R momentfit）と同じ。"""
    res = fit_two_sls_case(case.base)
    ref = leaf(fixtures, case)
    label = case.label

    if ref["overid_statistic"] is None:
        assert res.overid_statistic is None, label
        assert res.overid_df is None, label
        return
    assert res.overid_df == ref["overid_df"], label
    _close(res.overid_statistic, ref["overid_statistic"], f"{label}/overid")
    _p_close(res.overid_p_value, ref["overid_p_value"], f"{label}/overid_p")


def test_the_fixture_holds_exactly_the_real_data_leaves(fixtures) -> None:
    """実データの葉が、ケースと過不足なく一致すること（ケースが減っても古い葉が黙って残らない）。"""
    assert real_leaf_paths(fixtures) == {
        c.path for c in CASES if c.base.is_real
    }
