"""Kleibergen-Paapの手計算（`benchmark/iv/references/kp_oracle.py`）の自己検証。

HC2・HC3のrk LMとrk Wald Fは、複数の内生変数ではどのパッケージも計算しない。参照値は
`kp_oracle`の手計算（ダミー変数を外生変数に入れる）で、本実装と同じ定義を書き起こしたものなので
**独立な参照ではない**。ここでは、手計算が信頼できる範囲を、パッケージがある量との一致で確かめる。

- linearmodels（`test_fe_iv_dummy_crosscheck.py`のフィクスチャ）: `hc1`のrk Wald F、
  クラスター（時点）のrk Wald Fとrk LM。内生変数が複数のシナリオを含む全ケース。
  `hc1`のrk LMは、linearmodelsの`robust`（HC0基準）を、その場で実行して比べる
  （手計算の`hc1`のrk LMに`n/(n - l)`を掛けるとHC0基準になる）。観測ごとの重みの経路を、rk LMでも
  確かめるため。
- `classical`は比べない（内生変数が複数のとき、linearmodelsの`classical`はCragg-Donaldの統計量で、
  手計算のスコアの形とは式が違い1〜2%ずれる。`kp_oracle.py`のモジュールdoc）。
- HC2・HC3は`hc1`と、観測ごとの重みだけが違う（重みの経路は上のrk LMとrk Wald Fで確かめる）。

実測の最大（相対）: linearmodelsに対してrk Wald F 4e-13（hc1 8e-14、クラスター 4e-13）、rk LM
3e-14（クラスター 2e-15、hc1のHC0基準 3e-14）、fixestの第一段階に対してrk Wald F 2e-13。許容誤差は
それぞれの比較で使う`fe_iv_dummy_crosscheck`・`fe_iv_first_stage_hc_crosscheck`の値（基本の1e-8）。
- fixestの第一段階のWald F（`test_fe_iv_first_stage_hc_crosscheck.py`のフィクスチャ）: 内生変数が
  1個のHC2・HC3。レバレッジの定義（ダミーを含む`[外生変数, 除外操作変数]`のハット行列の対角）の確認。
"""

from __future__ import annotations

import json
from functools import partial

import pandas as pd
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _fe_iv_helpers import leaf
from _tolerances import TOLERANCES
from linearmodels.iv import IV2SLS

from benchmark.iv.references.kp_oracle import KleibergenPaap, kleibergen_paap
from benchmark.panel.fe_iv_cases import (
    Case,
    dummy_cases,
    first_stage_hc_cases,
)
from benchmark.panel.references.dummy_2sls_ref import (
    dummy_matrix,
    n_dropped_dummies,
)

_LM = TOLERANCES["fe_iv_dummy_crosscheck"]
_FIXEST = TOLERANCES["fe_iv_first_stage_hc_crosscheck"]
_lm_close = partial(assert_close, rtol=_LM["rtol"], atol=_LM["atol"])
_fixest_close = partial(
    assert_close, rtol=_FIXEST["rtol"], atol=_FIXEST["atol"]
)

PACKAGE_CASES = [
    case for case in dummy_cases() if case.cov.cov_type in ("hc1", "cluster")
]


def _oracle(case: Case, cov: str) -> KleibergenPaap:
    df = pd.read_csv(case.csv_path)
    exog = pd.concat(
        [df[list(case.x_exog)], dummy_matrix(df, case.effects)], axis=1
    )
    return kleibergen_paap(
        df[list(case.x_endog)].to_numpy(dtype=float),
        exog.to_numpy(dtype=float),
        df[list(case.instruments)].to_numpy(dtype=float),
        cov,
        groups=df[case.cov.cluster].to_numpy()
        if case.cov.cov_type == "cluster"
        else None,
    )


def _first_stage_df_scale(case: Case) -> float:
    """ダミー変数2SLSの参照値は、連結成分が複数のとき落としたダミーの列数だけ、本実装・fixestの数え方
    （第一段階の残差自由度が少ない）に直してある。`_oracle`は落とした後の列で計算するので、同じ直しを掛ける。"""
    df = pd.read_csv(case.csv_path)
    extra = n_dropped_dummies(df, case.effects)
    d_first = (
        len(df)
        - len(case.x_exog)
        - dummy_matrix(df, case.effects).shape[1]
        - len(case.instruments)
    )
    return (d_first - extra) / d_first


@pytest.fixture(scope="module")
def dummy_fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_dummy_crosscheck.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def first_stage_fixtures() -> dict:
    path = BENCHMARKS_DIR / "fe_iv_first_stage_hc_crosscheck.json"
    return json.loads(path.read_text())


# ── linearmodelsとの照合（hc1・クラスター） ──────────────────────────


@pytest.mark.parametrize("case", PACKAGE_CASES, ids=lambda case: case.label)
def test_oracle_matches_linearmodels(dummy_fixtures, case) -> None:
    ref = leaf(dummy_fixtures, case)
    kp = _oracle(case, case.cov.cov_type)
    label = case.label

    _lm_close(
        kp.rk_wald_f * _first_stage_df_scale(case),
        ref["rk_wald_f"],
        f"{label}/rk_wald_f",
    )
    if case.cov.cov_type == "cluster":
        # linearmodelsのhc1のrk LMはHC0基準なので、クラスターだけで比べる。
        _lm_close(kp.rk_lm_statistic, ref["rk_lm_statistic"], f"{label}/rk_lm")


@pytest.mark.parametrize(
    "case",
    [case for case in PACKAGE_CASES if case.cov.cov_type == "hc1"],
    ids=lambda case: case.label,
)
def test_hc1_rk_lm_matches_linearmodels_robust(case) -> None:
    """oracleの`hc1`のrk LMに`n/(n - l)`を掛けると、linearmodelsの`robust`（HC0基準）のrk LMになる。"""
    df = pd.read_csv(case.csv_path)
    exog = pd.concat(
        [df[list(case.x_exog)], dummy_matrix(df, case.effects)], axis=1
    )
    instruments = df[list(case.instruments)]
    reference = (
        IV2SLS(df["y"], exog, df[list(case.x_endog)], instruments)
        .fit(cov_type="robust")
        .first_stage.kleibergen_paap.stat
    )
    n = len(df)
    l_cols = exog.shape[1] + instruments.shape[1]
    _lm_close(
        _oracle(case, "hc1").rk_lm_statistic * n / (n - l_cols),
        reference,
        f"{case.label}/rk_lm_hc0",
    )


@pytest.mark.parametrize("cov_type", ["hc1", "cluster"])
def test_several_endogenous_variables_are_among_the_package_cases(
    cov_type,
) -> None:
    """検証が、内生変数が複数のシナリオを`hc1`とクラスターの両方で含む。"""
    assert any(
        len(case.x_endog) > 1
        for case in PACKAGE_CASES
        if case.cov.cov_type == cov_type
    )


# ── fixestの第一段階のWald Fとの照合（内生変数が1個のHC2・HC3） ────────


@pytest.mark.parametrize(
    "case", first_stage_hc_cases(), ids=lambda case: case.label
)
def test_oracle_matches_the_fixest_first_stage_wald_f(
    first_stage_fixtures, case
) -> None:
    ref = leaf(first_stage_fixtures, case)
    kp = _oracle(case, case.cov.cov_type)
    _fixest_close(kp.rk_wald_f, ref["rk_wald_f"], f"{case.label}/rk_wald_f")
