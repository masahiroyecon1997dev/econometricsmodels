"""OrderedLogit の主リファレンス（statsmodels `OrderedModel`、`method="newton"`）との数値照合。

`tests/fixtures/benchmarks/ordered_logit.json`（`benchmark/nonlinear/fixtures/
generate_ordered_logit_fixtures.py`で生成）と、係数の分散共分散行列の
`ordered_logit_cov.json`を読み、係数・閾値・SE・z・p 値・信頼区間・共分散・適合度・
的中表・カテゴリ別確率を比べる。statsmodels の閾値（`τ_1`と`log`増分）は生成時に
直接の`τ`の尺度へデルタ法で変換してある。

許容誤差（`tests/support/_tolerances_nonlinear.py`の`ordered_logit_reference`）は3区分:
点推定・適合度・確率は厳密に、SE 系は statsmodels の Hessian・スコアが数値微分であることの
誤差を見込んだ値（`large_means`は平均の大きい列で数値 Hessian が悪条件になるので別の値）。
`cov_type`は`ORDERED_STATSMODELS_COV_TYPES`と`cluster`（`hc1`・`opg`は statsmodels に
対応が無く、R が主リファレンス。`test_ordered_logit_crosscheck.py`）。

`bfgs`/`lbfgs`は、同じシナリオの statsmodels（`newton`）の葉と比べる（statsmodels の
`bfgs`は`log`増分で最適化し停止が早いので照合先にしない）。
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
)
from _fixture_cov import load_fixtures_with_cov
from _ordered_logit_checks import (
    Tolerances,
    check_in_sample_predict,
    check_result,
    fit,
    fit_baseline_cluster,
    fit_beauty,
    fit_happiness,
    fit_scenario,
)
from _tolerances import TOLERANCES
from statsmodels.miscmodels.ordinal_model import OrderedModel

from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    ORDERED_STATSMODELS_COV_TYPES,
)
from benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures import (
    NUMERIC_SCENARIOS,
    load_scenario,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "benchmarks"
    / "ordered_logit.json"
)

_TOL = TOLERANCES["ordered_logit_reference"]
TOL = Tolerances(
    rtol_params=_TOL["rtol_params"],
    rtol_se=_TOL["rtol_se"],
    rtol_inference=_TOL["rtol_inference"],
    atol=_TOL["atol"],
)
# 実データ: 0 に近い係数で statsmodels の数値勾配の誤差が点推定に出る。
TOL_REAL_DATA = Tolerances(
    rtol_params=_TOL["rtol_params_real_data"],
    rtol_se=_TOL["rtol_se"],
    rtol_inference=_TOL["rtol_inference"],
    atol=_TOL["atol"],
)
# `large_means`は statsmodels の数値 Hessian が悪条件になる（点推定は他と同じ）。
TOL_LARGE_MEANS = Tolerances(
    rtol_params=_TOL["rtol_params"],
    rtol_se=_TOL["rtol_se_large_means"],
    rtol_inference=_TOL["rtol_se_large_means"],
    atol=_TOL["atol"],
)


def _tol(scenario: str) -> Tolerances:
    return TOL_LARGE_MEANS if scenario == "large_means" else TOL


def _solver_tol(scenario: str) -> Tolerances:
    """bfgs/lbfgs を newton の参照値と比べるとき（停止点の差が点推定に乗る）。"""
    base = _tol(scenario)
    return Tolerances(
        rtol_params=_TOL["rtol_solver"],
        rtol_se=base.rtol_se,
        rtol_inference=base.rtol_inference,
        atol=base.atol,
    )


# bfgs/lbfgs を newton の参照値と比べる組み合わせ（シナリオ, cov_type）。悪条件・分離に
# 近い・カテゴリ数が多い・平均が大きい（中心化の逆変換）シナリオと、クラスター・実データ。
SOLVER_CASES = [
    ("baseline", "classical"),
    ("baseline", "hc0"),
    ("near_separation", "classical"),
    ("high_condition_number", "classical"),
    ("k_max", "classical"),
    ("sparse_category", "classical"),
    ("large_means", "classical"),
    ("scale_variance", "classical"),
    ("many_regressors", "classical"),
]
SOLVER_CLUSTER_CASES = ["cluster", "cluster_imbalanced"]
SOLVERS = ["bfgs", "lbfgs"]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


def _check_hc1_against_scaled_hc0(
    res, ref_hc0: dict, label: str, tol: Tolerances
) -> None:
    """本実装の hc1 を、statsmodels の hc0 に小標本補正`n/(n-k)`（`k`は傾きと閾値の総数）を
    掛けた値と比べる。statsmodels の`OrderedModel`は`HC1`を補正の無い`HC0`として返すので、
    hc1 の主リファレンスは R で、これはその2つ目の照合。補正はスカラー倍なので、係数は
    hc0 と同じ、SE は`sqrt(n/(n-k))`倍、共分散は`n/(n-k)`倍、z は`sqrt(n/(n-k))`で割った値。
    p 値と信頼区間は R が照合する。"""
    n = ref_hc0["n_obs"]
    factor = n / (n - len(ref_hc0["params"]))
    scaled = {
        "std_errors": {
            k: v * factor**0.5 for k, v in ref_hc0["std_errors"].items()
        },
        "test_stats": {
            k: v / factor**0.5 for k, v in ref_hc0["test_stats"].items()
        },
        "cov_params": {
            r: {c: v * factor for c, v in row.items()}
            for r, row in ref_hc0["cov_params"].items()
        },
    }
    assert_dict_close(
        res.params,
        ref_hc0["params"],
        f"{label}/params",
        rtol=tol.rtol_params,
        atol=tol.atol,
    )
    assert_dict_close(
        res.std_errors,
        scaled["std_errors"],
        f"{label}/std_errors",
        rtol=tol.rtol_se,
        atol=tol.atol,
    )
    assert_cov_params_close(
        res.cov_params, scaled["cov_params"], label, rtol=tol.rtol_se
    )
    assert_dict_close(
        res.test_stats,
        scaled["test_stats"],
        f"{label}/test_stats",
        rtol=tol.rtol_inference,
        atol=tol.atol,
    )


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", ORDERED_STATSMODELS_COV_TYPES)
@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_matches_statsmodels(fixtures, scenario, cov_type):
    """`NUMERIC_SCENARIOS`×`cov_type`（`scale_variance`の参照値は尺度を戻したデータで
    推定して変換したもの。生成スクリプトの docstring 参照）。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    check_result(
        fit_scenario(scenario, cov_type),
        ref,
        f"{scenario}/{cov_type}",
        _tol(scenario),
    )


def test_predict_matches_statsmodels(fixtures):
    """学習データのカテゴリ別確率（全行）。"""
    ref = fixtures["synthetic"]["baseline"]["classical"]
    check_in_sample_predict(
        fit_scenario("baseline", "classical"), ref, "baseline/predict", TOL
    )


def test_cluster_matches_statsmodels(fixtures):
    ref = fixtures["synthetic"]["baseline"]["cluster"]
    check_result(fit_baseline_cluster("cluster"), ref, "cluster", TOL)


def test_cluster_imbalanced_matches_statsmodels(fixtures):
    ref = fixtures["synthetic"]["baseline"]["cluster_imbalanced"]
    check_result(
        fit_baseline_cluster("cluster_imbalanced"),
        ref,
        "cluster_imbalanced",
        TOL,
    )


def test_cluster_g4_matches_statsmodels(fixtures):
    """クラスター数の境界`G = q + 1 = 4`（`q`は傾きの数で、閾値は数えない）。"""
    ref = fixtures["synthetic"]["baseline"]["cluster_g4"]
    check_result(fit_baseline_cluster("cluster_g4"), ref, "cluster_g4", TOL)


@pytest.mark.parametrize("offset", [-1, -3, 7])
def test_shifted_codes_matches_statsmodels(fixtures, offset):
    """`y`のコードをずらしても baseline の参照値と同じ推定値になり、閾値の名前・
    `pred_table()`のコードだけがずれる（参照値のキーを読み替えて比べる）。"""
    df, x = load_scenario("baseline")
    shifted = df.with_columns((pl.col("y") + offset).alias("y"))
    ref = fixtures["synthetic"]["baseline"]["classical"]

    def rename(name: str) -> str:
        if "|" not in name:
            return name
        lo, hi = name.split("|")
        return f"{int(lo) + offset}|{int(hi) + offset}"

    renamed = {key: ref[key] for key in ref if key != "predict"}
    for key in ("params", "std_errors", "test_stats", "p_values", "conf_int"):
        renamed[key] = {rename(k): v for k, v in ref[key].items()}
    renamed["cov_params"] = {
        rename(r): {rename(c): v for c, v in row.items()}
        for r, row in ref["cov_params"].items()
    }
    renamed["pred_table"] = [
        {
            "actual": row["actual"] + offset,
            **{
                f"predicted_{code + offset}": row[f"predicted_{code}"]
                for code in (r["actual"] for r in ref["pred_table"])
            },
        }
        for row in ref["pred_table"]
    ]
    check_result(
        fit(shifted, x, "classical"), renamed, f"shifted_codes/{offset}", TOL
    )


@pytest.mark.parametrize("scenario", NUMERIC_SCENARIOS)
def test_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    fixtures, scenario
):
    ref = fixtures["synthetic"][scenario]["hc0"]
    _check_hc1_against_scaled_hc0(
        fit_scenario(scenario, "hc1"),
        ref,
        f"{scenario}/hc1_from_hc0",
        _tol(scenario),
    )


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize("cov_type", ORDERED_STATSMODELS_COV_TYPES)
def test_confidence_level_matches_statsmodels(fixtures, cov_type):
    ref = fixtures["synthetic"]["baseline"]["confidence_level"][cov_type]
    res = fit_scenario(
        "baseline", cov_type, confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    check_result(res, ref, f"confidence_level/{cov_type}", TOL)


def test_confidence_level_cluster_matches_statsmodels(fixtures):
    ref = fixtures["synthetic"]["baseline"]["confidence_level"]["cluster"]
    res = fit_baseline_cluster(
        "cluster", confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    check_result(res, ref, "confidence_level/cluster", TOL)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(("scenario", "cov_type"), SOLVER_CASES)
def test_solver_matches_statsmodels_newton(
    fixtures, scenario, cov_type, solver
):
    """bfgs/lbfgs が newton と同じ最尤解・標準誤差に収束する（参照は statsmodels の
    newton の葉）。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    res = fit_scenario(scenario, cov_type, solver=solver)
    check_result(
        res,
        ref,
        f"solver/{solver}/{scenario}/{cov_type}",
        _solver_tol(scenario),
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", SOLVER_CLUSTER_CASES)
def test_solver_cluster_matches_statsmodels_newton(fixtures, case, solver):
    ref = fixtures["synthetic"]["baseline"][case]
    res = fit_baseline_cluster(case, solver=solver)
    check_result(res, ref, f"solver/{solver}/{case}", _solver_tol(case))


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_happiness_cluster_matches_statsmodels_newton(fixtures, solver):
    ref = fixtures["wooldridge"]["happiness"]["cluster"]
    res = fit_happiness("cluster", solver=solver)
    check_result(
        res,
        ref,
        f"solver/{solver}/happiness/cluster",
        _solver_tol("happiness"),
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize(
    "cov_type", [*ORDERED_STATSMODELS_COV_TYPES, "cluster"]
)
def test_happiness_matches_statsmodels(fixtures, cov_type):
    """GSS の`happiness`（K=3、n=16991。`cluster`は地域`region`で G=9）。"""
    ref = fixtures["wooldridge"]["happiness"][cov_type]
    check_result(
        fit_happiness(cov_type), ref, f"happiness/{cov_type}", TOL_REAL_DATA
    )


@pytest.mark.parametrize("cov_type", ORDERED_STATSMODELS_COV_TYPES)
def test_beauty_matches_statsmodels(fixtures, cov_type):
    """`beauty`（`y = looks`、K=5、両端のカテゴリが13・19観測）。"""
    ref = fixtures["wooldridge"]["beauty"][cov_type]
    check_result(
        fit_beauty(cov_type), ref, f"beauty/{cov_type}", TOL_REAL_DATA
    )


def test_happiness_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    fixtures,
):
    ref = fixtures["wooldridge"]["happiness"]["hc0"]
    _check_hc1_against_scaled_hc0(
        fit_happiness("hc1"), ref, "happiness/hc1_from_hc0", TOL_REAL_DATA
    )


def test_beauty_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    fixtures,
):
    ref = fixtures["wooldridge"]["beauty"]["hc0"]
    _check_hc1_against_scaled_hc0(
        fit_beauty("hc1"), ref, "beauty/hc1_from_hc0", TOL_REAL_DATA
    )


# ── ライブ statsmodels との照合 ───────────────────────────────────────


def test_predict_new_data_matches_statsmodels():
    """`predict(new_data=...)`を statsmodels の`predict(exog=...)`と比べる
    （学習データに無い行。列の並びを入れ替えて名前で対応づけることも確かめる）。"""
    df, x = load_scenario("baseline")
    res = fit(df, x, "classical")
    new_data = pl.DataFrame(
        {
            "x3": [0.3, -1.2, 2.0],
            "x1": [-0.5, 0.0, 1.5],
            "x2": [1.0, 0.2, -2.0],
        }
    )
    pdf = df.to_pandas()
    model = OrderedModel(pdf["y"], pdf[x], distr="logit")
    with warnings.catch_warnings():
        # 収束判定をフィクスチャと同じ tol=1e-14 まで締めると maxiter に達して警告が
        # 出るが、推定値は安定している（`_ordered_logit_checks.check_result`の注記）。
        warnings.simplefilter("ignore")
        fitted = model.fit(method="newton", disp=False, tol=1e-14, maxiter=200)
    expected = np.asarray(
        fitted.predict(
            exog=pd.DataFrame(new_data.select(x).to_dict(as_series=False))
        )
    )
    ours = res.predict(new_data=new_data)
    for j, code in enumerate(res.categories):
        for i in range(new_data.height):
            assert_close(
                ours[str(code)][i],
                float(expected[i, j]),
                f"predict_new_data/{code}/{i}",
                rtol=TOL.rtol_params,
                atol=0.0,
            )
