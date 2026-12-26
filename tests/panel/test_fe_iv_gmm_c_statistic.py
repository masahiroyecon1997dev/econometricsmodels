"""FE-GMM（`FEIVResults.c_stat()`）の参照との数値照合。

`tests/fixtures/benchmarks/fe_iv_gmm_c_statistic.json`（within変換後のデータへのnumpyのオラクル）と
`fe_iv_gmm_c_statistic_crosscheck.json`（同じデータへのR `momentfit`の部品。Rにこの検定を返す
パッケージは無いので、momentfitのモーメント共分散・GMM推定・Hansen Jを使い、Hayashiの手順を
スクリプトが組み立てる）を読み、`benchmark/panel/fe_iv_gmm_cases.py`の`c_stat_cases()`の全ケースで比べる。
オラクルは、IV本体の`c_stat()`の参照（linearmodelsの`c_stat`と照合済み）と同じ実装。

## ケース

1-way・多内生変数・不均衡・2-way・不均衡な2-way・3-way × 重み（classical・robust・cluster）×
検定（内生変数だけ・除外操作変数だけ・両方）。

## 比べる量

統計量・p値・自由度・`J_e`（検定するモーメント条件を使う推定のHansen J）・`J_c`（使わない推定の
Hansen J）。`classical`・`robust`重みは`S`を`n/(n − n_absorbed)`倍した尺度（参照の値に`(n − n_absorbed)/n`を
掛けたもの）。
"""

from __future__ import annotations

import json
from functools import partial

import polars as pl
import pytest
from _assertions import assert_close
from _constants import BENCHMARKS_DIR
from _fe_iv_gmm_helpers import fit_c_stat_case, leaf
from _fe_iv_helpers import real_leaf_paths
from _tolerances import TOLERANCES
from econometricsmodels import FEIV, FEIVOptions

from benchmark.panel.fe_iv_gmm_cases import c_stat_cases, real_c_stat_cases

_TOL = TOLERANCES["fe_iv_gmm_c_statistic"]
RTOL, ATOL = _TOL["rtol"], _TOL["atol"]

_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_p_close = partial(
    assert_close, rtol=_TOL["rtol_p_value"], atol=_TOL["atol_p_value"]
)

# 合成データと実データ（`real_c_stat_cases()`。`wooldridge`の下の葉を`leaf()`が引き分ける）。
CASES = [*c_stat_cases(), *real_c_stat_cases()]
REFERENCES = {
    "numpy_oracle": "fe_iv_gmm_c_statistic.json",
    "momentfit": "fe_iv_gmm_c_statistic_crosscheck.json",
}


@pytest.fixture(scope="module")
def fixtures() -> dict[str, dict]:
    return {
        name: json.loads((BENCHMARKS_DIR / file).read_text())
        for name, file in REFERENCES.items()
    }


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("reference", REFERENCES)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_c_stat_matches_the_reference(fixtures, case, reference) -> None:
    res = fit_c_stat_case(case)
    ref = leaf(fixtures[reference], case)
    label = f"{case.label}/{reference}"

    assert res.df == ref["df"], label
    assert res.distribution == "chi2"
    assert res.df_denom is None
    assert res.variables == list(case.variables), label
    assert res.instruments == list(case.instruments), label
    _close(res.statistic, ref["statistic"], f"{label}/statistic")
    _p_close(res.p_value, ref["p_value"], f"{label}/p_value")
    _close(res.j_with_tested, ref["j_with_tested"], f"{label}/j_with_tested")
    _close(
        res.j_without_tested,
        ref["j_without_tested"],
        f"{label}/j_without_tested",
    )


@pytest.mark.parametrize("reference", REFERENCES)
def test_the_fixture_holds_exactly_the_real_data_leaves(
    fixtures, reference
) -> None:
    """実データの葉が、ケースと過不足なく一致すること（ケースが減っても古い葉が黙って残らない）。"""
    assert real_leaf_paths(fixtures[reference]) == {
        c.path for c in CASES if c.base.is_real
    }


@pytest.mark.parametrize("weight", ["robust", "cluster"])
@pytest.mark.parametrize("cov_type", ["hc1", "hc3", "cluster"])
def test_c_stat_does_not_depend_on_the_fits_cov_type(
    weight: str, cov_type: str
) -> None:
    """GMMの`c_stat()`の重みは`gmm_weight_type`で決まり、`fit()`の`cov_type`には依らない。

    `c_stat()`は`cov_type`の列（`cluster`）を読み直さない。`cov_type`を変えても統計量・自由度・`J`が
    `cov_type`の既定（classical）のfitと一致すること。
    """
    case = next(
        c for c in c_stat_cases() if c.weight == weight and not c.base.is_real
    )
    base = case.base

    def run(cov: str):
        options = FEIVOptions(
            estimator="gmm",
            gmm_type="two_step",
            gmm_weight_type=weight,
            cov_type=cov,
            cluster=(base.effects[0] if "cluster" in (cov, weight) else None),
        )
        return (
            FEIV(
                pl.read_csv(base.csv_path),
                y="y",
                x_exog=list(base.x_exog),
                x_endog=list(base.x_endog),
                instruments=list(base.instruments),
                effects=list(base.effects),
                options=options,
            )
            .fit()
            .c_stat(
                variables=list(case.variables) or None,
                instruments=list(case.instruments) or None,
            )
        )

    expected, actual = run("classical"), run(cov_type)
    assert actual.statistic == expected.statistic
    assert actual.df == expected.df
    assert actual.j_with_tested == expected.j_with_tested
    assert actual.j_without_tested == expected.j_without_tested
