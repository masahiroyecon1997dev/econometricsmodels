"""FE-2SLS（`FEIV`）の、固定効果のダミー変数を明示した2SLSとのクロスチェック。

`tests/fixtures/benchmarks/fe_iv_dummy_crosscheck.json`と`fe_iv_dummy_cov_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_dummy_crosscheck_fixtures.py`で生成）を読み、
`benchmark/panel/fe_iv_cases.py`の`dummy_cases()`の全ケースで比べる。ダミー変数を外生変数に入れた
2SLS（`linearmodels.iv.IV2SLS`）はwithin変換（交互射影）を使わないため、本実装のwithin変換・
自由度の数え方（`n_absorbed`）・診断とは独立な参照になる（Frisch-Waugh-Lovell）。

## 比べる量

- 係数・標準誤差・係数の分散共分散行列・`df_resid`・`n_absorbed`（`df_model − 係数の数`）:
  classical・hc1（全構造）、1-wayの個体FE × 時点クラスター、HC2・HC3
- 過剰識別検定・Wu-Hausman・Cragg-Donald・Kleibergen-Paap（rk LMとrk Wald F）・部分F・R²:
  classical・hc1・時点クラスター
- 有効F: classical・hc1・hc2・hc3・時点クラスター。linearmodelsではなくMOPの論文の式だけから書いた
  独立実装（`benchmark/iv/references/mop_oracle.py`）で、内生変数が1個のシナリオ

## クラスターの過剰識別検定

`tests/fixtures/benchmarks/fe_iv_overid_crosscheck.json`
（`generate_fe_iv_overid_crosscheck_fixtures.py`で生成。numpyで書いたダミー変数2SLSのscore検定）と、
`cluster_overid_cases()`の全ケースで比べる。

## 参照が1つだけの量（`docs/guide/verification-details.md`）

- HC2・HC3の標準誤差・共分散: linearmodelsに無く、ダミー変数を入れた2SLSへのR `ivreg` +
  `sandwich::vcovHC`が参照（numpyの手計算との一致は生成時に確かめる）
- HC2・HC3のKleibergen-Paap（rk LMとrk Wald F）: `benchmark/iv/references/kp_oracle.py`の手計算が唯一の
  参照で、独立な参照ではない（`test_fe_iv_kp_oracle.py`が、パッケージのある`hc1`・クラスターと、fixestの
  第一段階のWald Fとの一致を確かめる）。
- DKのKleibergen-Paap: `test_fe_iv_dk_diagnostics_crosscheck.py`（R ivreg2r）。
- 有効Fのhc2・hc3は上のMOP実装が参照。rk Wald Fのhc2・hc3（内生変数が1個）は、fixestの第一段階のWald Fも
  参照（`test_fe_iv_first_stage_hc_crosscheck.py`）。linearmodelsが計算するのはclassical・robust・
  clusteredのKleibergen-Paapだけ
- hc1のKleibergen-Paap rk LM: linearmodelsの`robust`のLMはHC0基準で、本実装に`hc0`は無い（rk Wald Fは
  hc1と一致するので比べる）

定義の対応（過剰識別検定・Wu-Hausmanの尺度、クラスターの`K`）は
`benchmark/panel/references/dummy_2sls_ref.py`のモジュールdoc。
"""

from __future__ import annotations

import json
from functools import partial

import pytest
from _assertions import assert_close, assert_cov_params_close
from _constants import BENCHMARKS_DIR
from _fe_iv_helpers import fit_case, leaf, real_leaf_paths
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_cases import (
    cluster_overid_cases,
    dummy_cases,
    overid_df2_cases,
    real_cases,
)

_TOL = TOLERANCES["fe_iv_dummy_crosscheck"]
RTOL, ATOL = _TOL["rtol"], _TOL["atol"]

_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_p_close = partial(
    assert_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)

# 合成データと実データ（`real_cases("dummy")`。classical・HC1・HC2・HC3）。実データの葉は`wooldridge`の下で、
# `leaf()`が引き分ける。
CASES = [
    *dummy_cases(),
    *(c for c in overid_df2_cases() if c.cov.cov_type != "cluster"),
    *real_cases("dummy"),
]
# linearmodelsに無く、R `ivreg` + `sandwich`が参照のcov_type。
NUMPY_ONLY_COV_TYPES = ("hc2", "hc3")


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(
        BENCHMARKS_DIR / "fe_iv_dummy_crosscheck.json"
    )


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_estimates_match_the_dummy_variable_2sls(fixtures, case) -> None:
    res = fit_case(case)
    ref = leaf(fixtures, case)
    label = case.label

    assert list(res.params) == list(ref["params"]), label
    for name, expected in ref["params"].items():
        _close(res.params[name], expected, f"{label}/params/{name}")
        _close(
            res.std_errors[name],
            ref["std_errors"][name],
            f"{label}/std_errors/{name}",
        )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    assert res.df_resid == ref["df_resid"], label
    assert res.df_model - len(res.params) == ref["n_absorbed"], label


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if case.cov.cov_type not in NUMPY_ONLY_COV_TYPES],
    ids=lambda case: case.label,
)
def test_diagnostics_match_the_dummy_variable_2sls(fixtures, case) -> None:
    res = fit_case(case)
    ref = leaf(fixtures, case)
    label = case.label

    # 過剰識別検定（classicalはSargan、hc1は`wooldridge_overid`を`(n − n_absorbed)/n`倍した値、
    # 時点クラスターはnumpyのscore検定）。
    if ref["overid_statistic"] is None:
        assert res.overid_statistic is None, label
        assert res.overid_df is None, label
    else:
        assert res.overid_df == ref["overid_df"], label
        _close(
            res.overid_statistic, ref["overid_statistic"], f"{label}/overid"
        )
        _p_close(
            res.overid_p_value, ref["overid_p_value"], f"{label}/overid_p"
        )

    # Wu-Hausman（`wooldridge_regression`のWald統計量 ÷ 内生変数の数）。
    _close(
        res.wu_hausman_statistic,
        ref["wu_hausman_statistic"],
        f"{label}/wu_hausman",
    )

    # Cragg-Donaldは`cov_type`によらず等分散。
    _close(
        res.cragg_donald().statistic,
        ref["cragg_donald_f"],
        f"{label}/cragg_donald",
    )

    # Kleibergen-Paap。hc1のrk LMは、linearmodelsがHC0基準のため比べない。
    kp = res.kleibergen_paap()
    _close(kp.rk_wald_f, ref["rk_wald_f"], f"{label}/rk_wald_f")
    if case.cov.cov_type == "hc1":
        assert "rk_lm_statistic" not in ref
    else:
        _close(kp.rk_lm_statistic, ref["rk_lm_statistic"], f"{label}/rk_lm")
        _p_close(kp.rk_lm_p_value, ref["rk_lm_p_value"], f"{label}/rk_lm_p")

    # 部分Fは`cov_type`によらず等分散なので、classicalの葉にだけ置いてある。
    if case.cov.cov_type == "classical":
        assert list(res.weak_instrument_f_statistics) == list(
            ref["weak_instrument_f"]
        ), label
        for name, expected in ref["weak_instrument_f"].items():
            _close(
                res.weak_instrument_f_statistics[name],
                expected,
                f"{label}/weak_instrument_f/{name}",
            )
    else:
        assert "weak_instrument_f" not in ref

    # R²（構造残差ベース。3-wayはPanelOLSが扱えないので置いていない）。
    if case.n_effects > 2:
        assert "r_squared_within" not in ref
    else:
        for field in (
            "r_squared_within",
            "r_squared_between",
            "r_squared_overall",
        ):
            _close(getattr(res, field), ref[field], f"{label}/{field}")


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if len(case.x_endog) == 1],
    ids=lambda case: case.label,
)
def test_effective_f_matches_the_mop_oracle(fixtures, case) -> None:
    """有効Fは、論文の式だけから書いた独立実装（内生変数が1個のシナリオ）と一致する。
    hc2・hc3のこの値が、HC2・HC3の有効Fの唯一の外部の参照になる。"""
    ref = leaf(fixtures, case)
    _close(
        fit_case(case).effective_f().statistic,
        ref["effective_f"],
        f"{case.label}/effective_f",
    )


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if len(case.x_endog) > 1],
    ids=lambda case: case.label,
)
def test_effective_f_is_not_in_the_fixture_for_several_endogenous_variables(
    fixtures, case
) -> None:
    """MOPの独立実装は内生変数が1個のときだけ。複数のシナリオには参照値を置いていない。"""
    assert "effective_f" not in leaf(fixtures, case)


@pytest.fixture(scope="module")
def cluster_overid_fixtures() -> dict:
    return json.loads(
        (BENCHMARKS_DIR / "fe_iv_overid_crosscheck.json").read_text()
    )


@pytest.mark.parametrize(
    "case", cluster_overid_cases(), ids=lambda case: case.label
)
def test_cluster_overid_matches_the_dummy_variable_score_test(
    cluster_overid_fixtures, case
) -> None:
    res = fit_case(case)
    ref = leaf(cluster_overid_fixtures, case)
    label = case.label

    assert res.overid_df == ref["overid_df"], label
    _close(res.overid_statistic, ref["overid_statistic"], f"{label}/overid")
    _p_close(res.overid_p_value, ref["overid_p_value"], f"{label}/overid_p")


# ── HC2・HC3のKleibergen-Paap（手計算。独立な参照ではない） ──────────


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if case.cov.cov_type in NUMPY_ONLY_COV_TYPES],
    ids=lambda case: case.label,
)
def test_hc2_hc3_kleibergen_paap_matches_the_hand_computation(
    fixtures, case
) -> None:
    """rk LMとrk Wald Fを、`kp_oracle`の手計算（ダミー変数入り）と比べる。複数の内生変数のシナリオも含む。
    オラクル自体の妥当性は`test_fe_iv_kp_oracle.py`。"""
    kp = fit_case(case).kleibergen_paap()
    ref = leaf(fixtures, case)
    label = case.label

    _close(kp.rk_wald_f, ref["rk_wald_f"], f"{label}/rk_wald_f")
    _close(kp.rk_lm_statistic, ref["rk_lm_statistic"], f"{label}/rk_lm")
    assert kp.rk_lm_df == ref["rk_lm_df"], label
    _p_close(kp.rk_lm_p_value, ref["rk_lm_p_value"], f"{label}/rk_lm_p")


def test_the_fixture_holds_exactly_the_real_data_leaves(fixtures) -> None:
    """実データの葉が、ケースと過不足なく一致すること（ケースが減っても古い葉が黙って残らない）。"""
    assert real_leaf_paths(fixtures) == {c.path for c in CASES if c.is_real}
