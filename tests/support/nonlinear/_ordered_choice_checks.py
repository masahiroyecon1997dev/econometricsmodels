"""順序モデル（OrderedLogit・OrderedProbit）のテストの本体。

`tests/nonlinear/test_ordered_{logit,probit}_*.py`は、手法（`OrderedChoiceModel`）を渡して
ここの`check_*`を呼ぶだけの薄いラッパーにする（Logit/Probit の`_binary_choice_checks.py`と
同じ形）。両手法の違いはリンク（潜在誤差の分布）と許容誤差だけで、検査の中身は同じ。
Logit/Probit と同じ形の検査（列の指定・欠損・dtype・オプションの値・クラスター）は、
各テストファイルが`_choice_validation_checks.py`の関数を`ordered_dataset`に当てて再利用する。

参照値は`benchmark/nonlinear/fixtures/_ordered_fixtures.py`が作る凍結フィクスチャ
（`ordered_<link>{,_cov,_crosscheck,_cov_crosscheck}.json`）。比べる量の分け方（許容誤差の3区分）:

- `rtol_params`: 係数・閾値（`params`・`cutpoints`）、対数尤度・帰無対数尤度・LR とその
  p 値・擬似R²・AIC・BIC、カテゴリ別確率。
- `rtol_se`: 標準誤差と係数の分散共分散行列。
- `rtol_inference`: z 統計量・p 値・信頼区間の端点（点推定と SE の両方の誤差を受ける）。

`pred_table()`は整数で完全に一致させる。許容誤差は`tests/support/common/_tolerances_nonlinear.py`の
`ordered_<link>_reference`・`ordered_<link>_crosscheck`・`ordered_<link>_api`。

限界効果（`marginal_effects()`）は statsmodels に無いので、R の葉（`_crosscheck`）の`margeff`
（marginaleffects、主リファレンス）と`margeff_erer`（erer::ocME の平均点、クロスチェック）とだけ比べる。
区分は効果（`rtol_margeff_effect`）、SE と z（`rtol_margeff_se`）、p 値と信頼区間の端点
（`rtol_margeff_inference`。端点は 0 の近くで相対誤差が膨らむので`|差| ≤ rtol·max(|参照値|, SE)`）。
marginaleffects の数値微分が不安定な葉（`MARGEFF_UNSTABLE`）は SE 以下を`*_unstable`の値で比べる。
"""

from __future__ import annotations

import math
import sys
import warnings
from dataclasses import dataclass
from itertools import pairwise

import _error_expectations as msgs
import numpy as np
import pandas as pd
import polars as pl
from _assertions import (
    assert_argument_case_insensitive,
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_option_case_insensitive,
    assert_same_estimates,
    assert_same_keys,
)
from _constants import BENCHMARKS_DIR, MARGEFF_AT
from _errors import raises_error, raises_one_of_errors
from _fixture_cov import load_fixtures_with_cov
from _helpers import respell, with_cluster_groups
from _nonlinear_helpers import PRED_TABLE_MIN_MARGIN, PREDICT_HEAD_ROWS
from _tolerances import TOLERANCES
from econometricsmodels import ComputationError, ErrorCode
from scipy.optimize import linprog
from statsmodels.miscmodels.ordinal_model import OrderedModel

from benchmark.common import BEAUTY_X, HAPPINESS_CLUSTER, HAPPINESS_X
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.common.load_wooldridge import load_happiness_ordered
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    NON_NEWTON_SOLVERS,
)
from benchmark.nonlinear.datasets import ORDERED_K_MAX
from benchmark.nonlinear.fixtures._ordered_fixtures import (
    baseline_cluster_groups,
    dataset_prefix,
    load_beauty,
    load_scenario,
)

# 適合度の統計量（結果の属性名＝フィクスチャのキー）。
FIT_FIELDS = (
    "log_likelihood",
    "log_likelihood_null",
    "lr_statistic",
    "lr_p_value",
    "pseudo_r_squared",
    "aic",
    "bic",
)

# クラスター列の名前（テストでデータに足す列）。
CLUSTER_COLUMN = "cluster_group"

# `ordered_dataset`（`y`は1〜4）を推定するときの説明変数と、閾値の名前・カテゴリのキー。
X = ["x1", "x2"]
CUTPOINT_NAMES = ["1|2", "2|3", "3|4"]
CODES = ["1", "2", "3", "4"]

SOLVERS = NON_NEWTON_SOLVERS

# bfgs/lbfgs を statsmodels の newton の葉と比べる組み合わせ（シナリオ, cov_type）。悪条件・
# 分離に近い・カテゴリ数が多い・平均が大きい（中心化の逆変換）シナリオと、クラスター・実データ。
REFERENCE_SOLVER_CASES = [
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
REFERENCE_SOLVER_CLUSTER_CASES = ["cluster", "cluster_imbalanced"]

# bfgs/lbfgs を R の葉と比べる組み合わせ（シナリオ, cov_type）。statsmodels に無い opg・hc1 は
# R だけが参照なので、solver との組み合わせもここで比べる（classical・hc0・cluster は
# 主リファレンスの照合が statsmodels の newton の葉と比べる）。
CROSSCHECK_SOLVER_CASES = [
    (scenario, cov_type)
    for scenario in ("baseline", "near_separation", "k_max")
    for cov_type in ("opg", "hc1")
]

_SEPARATION_OR_NON_CONVERGENCE = {
    ErrorCode.SEPARATION_DETECTED: {},
    ErrorCode.NOT_CONVERGED: {"iter_option": "max_iter"},
}


@dataclass(frozen=True)
class Tolerances:
    """照合の許容誤差（モジュール docstring の3区分と、絶対誤差の下限）。"""

    rtol_params: float
    rtol_se: float
    rtol_inference: float
    atol: float
    # R のカテゴリ別確率との比較の絶対誤差の下限（OrderedProbit だけ正。
    # `_tolerances_nonlinear.py`の`ordered_probit_crosscheck`）。
    atol_r_probability: float = 0.0


@dataclass(frozen=True)
class OrderedChoiceModel:
    """テストする順序モデル（推定量のクラス・リンク）と、推定の補助。"""

    link: str
    estimator_cls: type
    options_cls: type
    results_cls: type

    @property
    def prefix(self) -> str:
        """凍結CSV・フィクスチャ・許容誤差のキーの接頭辞（`ordered_logit`等）。"""
        return dataset_prefix(self.link)

    def tolerances(self, kind: str) -> dict:
        """`TOLERANCES["ordered_<link>_<kind>"]`。"""
        return TOLERANCES[f"{self.prefix}_{kind}"]

    def load_fixtures(self, suffix: str = "") -> dict:
        """`ordered_<link><suffix>.json`と共分散行列のフィクスチャを合流させて読む。"""
        return load_fixtures_with_cov(
            BENCHMARKS_DIR / f"{self.prefix}{suffix}.json"
        )

    def load_scenario(self, scenario: str) -> tuple[pl.DataFrame, list[str]]:
        return load_scenario(self.link, scenario)

    def fit(
        self,
        df: pl.DataFrame,
        x: list[str],
        cov_type: str = "classical",
        **options,
    ):
        """`estimator_cls(df, y="y", x=x)`を指定のオプションで推定する。"""
        opts = self.options_cls(cov_type=cov_type, **options)
        return self.estimator_cls(df, y="y", x=x, options=opts).fit()

    def fit_scenario(self, scenario: str, cov_type: str, **options):
        """凍結CSVのシナリオを推定する。"""
        df, x = self.load_scenario(scenario)
        return self.fit(df, x, cov_type, **options)

    def fit_baseline_cluster(self, case: str, **options):
        """baseline に`case`（`cluster`・`cluster_imbalanced`・`cluster_g4`）のクラスターを
        足して推定する。"""
        df, x = self.load_scenario("baseline")
        groups = baseline_cluster_groups(df.height)[case]
        grouped = df.with_columns(pl.Series(CLUSTER_COLUMN, groups))
        return self.fit(
            grouped, x, "cluster", cluster=CLUSTER_COLUMN, **options
        )

    def fit_happiness(self, cov_type: str, **options):
        """Wooldridge `happiness`（`cluster`は`region`）を推定する。"""
        df = load_happiness_ordered()
        cluster = HAPPINESS_CLUSTER if cov_type == "cluster" else None
        return self.fit(df, HAPPINESS_X, cov_type, cluster=cluster, **options)

    def fit_beauty(self, cov_type: str, **options):
        """Wooldridge `beauty`（`y = looks`）を推定する。"""
        return self.fit(load_beauty(), BEAUTY_X, cov_type, **options)

    def fit_dataset(self, dataset: pl.DataFrame, **options):
        """`ordered_dataset`を`X`で推定する（API・バリデーションのテスト用）。"""
        return self.estimator_cls(
            dataset, y="y", x=X, options=self.options_cls(**options)
        ).fit()


# ── 参照値との照合の部品 ─────────────────────────────────────────────


def _predict_lists(res, **kwargs) -> dict[str, list[float]]:
    """`predict()`の`dict[str, Series]`を、値を`list[float]`にして返す。"""
    return {
        key: series.to_list() for key, series in res.predict(**kwargs).items()
    }


def _check_inference(res, ref: dict, label: str, tol: Tolerances) -> None:
    assert_same_keys(res.params, ref["params"], f"{label}/params")
    assert list(res.params) == list(ref["params"]), f"{label}/params: 並び"
    assert_dict_close(
        res.params,
        ref["params"],
        f"{label}/params",
        rtol=tol.rtol_params,
        atol=tol.atol,
    )
    assert_dict_close(
        res.std_errors,
        ref["std_errors"],
        f"{label}/std_errors",
        rtol=tol.rtol_se,
        atol=tol.atol,
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=tol.rtol_se
    )
    for field in ("test_stats", "p_values"):
        assert_dict_close(
            getattr(res, field),
            ref[field],
            f"{label}/{field}",
            rtol=tol.rtol_inference,
            atol=tol.atol,
        )
    assert_same_keys(res.conf_int, ref["conf_int"], f"{label}/conf_int")
    for name, ref_bounds in ref["conf_int"].items():
        for side, ours, theirs in zip(
            ("lower", "upper"), res.conf_int[name], ref_bounds, strict=True
        ):
            assert_close(
                ours,
                theirs,
                f"{label}/conf_{side}/{name}",
                rtol=tol.rtol_inference,
                atol=tol.atol,
            )


def _check_pred_table(res, ref: dict, label: str) -> None:
    """`pred_table()`を参照の表と整数で比べる。

    最大確率の2カテゴリが拮抗する観測があると、実装間の確率の微小なずれで分類が
    分かれるので、その余裕があることを先に確かめる（Logit/Probit と同じ考え方）。
    """
    probs = _predict_lists(res)
    columns = [probs[str(code)] for code in res.categories]
    margin = min(
        top - runner_up
        for top, runner_up, *_ in (
            sorted(row, reverse=True) for row in zip(*columns, strict=True)
        )
    )
    assert margin > PRED_TABLE_MIN_MARGIN, (
        f"{label}/pred_table: two categories have probabilities within "
        f"{margin!r} for some observation, so the table cannot be compared"
    )
    assert res.pred_table() == ref["pred_table"], (
        f"{label}/pred_table: ours={res.pred_table()}, ref={ref['pred_table']}"
    )


def check_result(res, ref: dict, label: str, tol: Tolerances) -> None:
    """推論・適合度・件数・閾値・的中表を参照値と比べる（両リファレンス共通）。"""
    _check_inference(res, ref, label, tol)
    for field in FIT_FIELDS:
        assert_close(
            getattr(res, field),
            ref[field],
            f"{label}/{field}",
            rtol=tol.rtol_params,
            atol=tol.atol,
        )
    assert res.n_obs == ref["n_obs"], f"{label}/n_obs"
    for field in ("df_model", "df_resid"):
        if field in ref:
            assert getattr(res, field) == ref[field], f"{label}/{field}"
    # 参照側の収束フラグは比べない（statsmodels は newton の収束判定を tol=1e-14 まで
    # 締めたので、値が安定していても maxiter に達して False を返す）。
    assert res.converged, f"{label}/converged"
    assert res.cutpoints == [res.params[n] for n in res.cutpoint_names], (
        f"{label}/cutpoints"
    )
    _check_pred_table(res, ref, label)


def check_in_sample_predict(
    res, ref: dict, label: str, tol: Tolerances
) -> None:
    """学習データのカテゴリ別確率（全行）を statsmodels の`predict`と比べる。"""
    ours = _predict_lists(res)
    assert list(ours) == list(ref["predict"]), f"{label}/predict/keys"
    for code, ref_column in ref["predict"].items():
        assert len(ours[code]) == len(ref_column), f"{label}/predict/{code}"
        for i, (a, b) in enumerate(zip(ours[code], ref_column, strict=True)):
            assert_close(
                a,
                b,
                f"{label}/predict/{code}/{i}",
                rtol=tol.rtol_params,
                atol=0.0,
            )


def check_r_predictions(res, ref: dict, label: str, tol: Tolerances) -> None:
    """R の参照値（先頭10行・列和・新規データ）とカテゴリ別確率を比べる。

    `polr`の`predict()`は確率を累積分布関数の差で計算するので、ごく小さい確率は桁落ちして
    0 や数 eps の絶対誤差を持つ値になる。比較の絶対誤差の下限は`tol.atol_r_probability`。
    """
    ours = _predict_lists(res)
    assert list(ours) == list(ref["predict_head"]), f"{label}/predict/keys"
    for code, head in ref["predict_head"].items():
        assert len(head) == min(PREDICT_HEAD_ROWS, res.n_obs)
        for i, value in enumerate(head):
            assert_close(
                ours[code][i],
                value,
                f"{label}/predict_head/{code}/{i}",
                rtol=tol.rtol_params,
                atol=tol.atol_r_probability,
            )
        assert_close(
            sum(ours[code]),
            ref["predict_sum"][code],
            f"{label}/predict_sum/{code}",
            rtol=tol.rtol_params,
            atol=tol.atol_r_probability,
        )
    new_data = pl.DataFrame(ref["new_x"])
    ours_new = _predict_lists(res, new_data=new_data)
    for code, values in ref["predict_new_data"].items():
        for i, value in enumerate(values):
            assert_close(
                ours_new[code][i],
                value,
                f"{label}/predict_new_data/{code}/{i}",
                rtol=tol.rtol_params,
                atol=tol.atol_r_probability,
            )


# ── 主リファレンス（statsmodels）との照合 ────────────────────────────


@dataclass(frozen=True)
class ReferenceTolerances:
    """主リファレンスとの照合の許容誤差（`ordered_<link>_reference`）。

    `real_data`は実データ（0 に近い係数で statsmodels の数値勾配の誤差が点推定に出る）、
    `large_means`は statsmodels の数値 Hessian が悪条件になるシナリオの SE 系。
    """

    default: Tolerances
    real_data: Tolerances
    large_means: Tolerances
    rtol_solver: float

    @classmethod
    def of(cls, model: OrderedChoiceModel) -> ReferenceTolerances:
        tol = model.tolerances("reference")
        return cls(
            default=Tolerances(
                rtol_params=tol["rtol_params"],
                rtol_se=tol["rtol_se"],
                rtol_inference=tol["rtol_inference"],
                atol=tol["atol"],
            ),
            real_data=Tolerances(
                rtol_params=tol["rtol_params_real_data"],
                rtol_se=tol["rtol_se"],
                rtol_inference=tol["rtol_inference"],
                atol=tol["atol"],
            ),
            large_means=Tolerances(
                rtol_params=tol["rtol_params"],
                rtol_se=tol["rtol_se_large_means"],
                rtol_inference=tol["rtol_se_large_means"],
                atol=tol["atol"],
            ),
            rtol_solver=tol["rtol_solver"],
        )

    def for_scenario(self, scenario: str) -> Tolerances:
        return self.large_means if scenario == "large_means" else self.default

    def for_solver(self, scenario: str) -> Tolerances:
        """bfgs/lbfgs を newton の参照値と比べるとき（停止点の差が点推定に乗る）。"""
        base = (
            self.real_data
            if scenario == "happiness"
            else self.for_scenario(scenario)
        )
        return Tolerances(
            rtol_params=self.rtol_solver,
            rtol_se=base.rtol_se,
            rtol_inference=base.rtol_inference,
            atol=base.atol,
        )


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


def check_matches_statsmodels(model, fixtures, scenario, cov_type) -> None:
    """`NUMERIC_SCENARIOS`×`cov_type`（`scale_variance`の参照値は尺度を戻したデータで
    推定して変換したもの。`_ordered_fixtures.py`の docstring 参照）。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    check_result(
        model.fit_scenario(scenario, cov_type),
        ref,
        f"{scenario}/{cov_type}",
        ReferenceTolerances.of(model).for_scenario(scenario),
    )


def check_predict_matches_statsmodels(model, fixtures) -> None:
    """学習データのカテゴリ別確率（全行）。"""
    ref = fixtures["synthetic"]["baseline"]["classical"]
    check_in_sample_predict(
        model.fit_scenario("baseline", "classical"),
        ref,
        "baseline/predict",
        ReferenceTolerances.of(model).default,
    )


def check_cluster_case_matches_statsmodels(model, fixtures, case) -> None:
    """baseline のクラスターの派生（`cluster_g4`はクラスター数の境界`G = q + 1 = 4`。
    `q`は傾きの数で、閾値は数えない）。"""
    ref = fixtures["synthetic"]["baseline"][case]
    check_result(
        model.fit_baseline_cluster(case),
        ref,
        case,
        ReferenceTolerances.of(model).default,
    )


def check_shifted_codes_matches_statsmodels(model, fixtures, offset) -> None:
    """`y`のコードをずらしても baseline の参照値と同じ推定値になり、閾値の名前・
    `pred_table()`のコードだけがずれる（参照値のキーを読み替えて比べる）。"""
    df, x = model.load_scenario("baseline")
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
        model.fit(shifted, x, "classical"),
        renamed,
        f"shifted_codes/{offset}",
        ReferenceTolerances.of(model).default,
    )


def check_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    model, fixtures, scenario
) -> None:
    ref = fixtures["synthetic"][scenario]["hc0"]
    _check_hc1_against_scaled_hc0(
        model.fit_scenario(scenario, "hc1"),
        ref,
        f"{scenario}/hc1_from_hc0",
        ReferenceTolerances.of(model).for_scenario(scenario),
    )


def check_confidence_level_matches_statsmodels(
    model, fixtures, cov_type
) -> None:
    ref = fixtures["synthetic"]["baseline"]["confidence_level"][cov_type]
    res = model.fit_scenario(
        "baseline", cov_type, confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    check_result(
        res,
        ref,
        f"confidence_level/{cov_type}",
        ReferenceTolerances.of(model).default,
    )


def check_confidence_level_cluster_matches_statsmodels(
    model, fixtures
) -> None:
    ref = fixtures["synthetic"]["baseline"]["confidence_level"]["cluster"]
    res = model.fit_baseline_cluster(
        "cluster", confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    check_result(
        res,
        ref,
        "confidence_level/cluster",
        ReferenceTolerances.of(model).default,
    )


def check_solver_matches_statsmodels_newton(
    model, fixtures, scenario, cov_type, solver
) -> None:
    """bfgs/lbfgs が newton と同じ最尤解・標準誤差に収束する（参照は statsmodels の
    newton の葉）。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    res = model.fit_scenario(scenario, cov_type, solver=solver)
    check_result(
        res,
        ref,
        f"solver/{solver}/{scenario}/{cov_type}",
        ReferenceTolerances.of(model).for_solver(scenario),
    )


def check_solver_cluster_matches_statsmodels_newton(
    model, fixtures, case, solver
) -> None:
    ref = fixtures["synthetic"]["baseline"][case]
    res = model.fit_baseline_cluster(case, solver=solver)
    check_result(
        res,
        ref,
        f"solver/{solver}/{case}",
        ReferenceTolerances.of(model).for_solver(case),
    )


def check_solver_happiness_cluster_matches_statsmodels_newton(
    model, fixtures, solver
) -> None:
    ref = fixtures["wooldridge"]["happiness"]["cluster"]
    res = model.fit_happiness("cluster", solver=solver)
    check_result(
        res,
        ref,
        f"solver/{solver}/happiness/cluster",
        ReferenceTolerances.of(model).for_solver("happiness"),
    )


def check_happiness_matches_statsmodels(model, fixtures, cov_type) -> None:
    """GSS の`happiness`（K=3、n=16991。`cluster`は地域`region`で G=9）。"""
    ref = fixtures["wooldridge"]["happiness"][cov_type]
    check_result(
        model.fit_happiness(cov_type),
        ref,
        f"happiness/{cov_type}",
        ReferenceTolerances.of(model).real_data,
    )


def check_beauty_matches_statsmodels(model, fixtures, cov_type) -> None:
    """`beauty`（`y = looks`、K=5、両端のカテゴリが13・19観測）。"""
    ref = fixtures["wooldridge"]["beauty"][cov_type]
    check_result(
        model.fit_beauty(cov_type),
        ref,
        f"beauty/{cov_type}",
        ReferenceTolerances.of(model).real_data,
    )


def check_real_data_hc1_matches_statsmodels_hc0_with_small_sample_factor(
    model, fixtures, dataset
) -> None:
    ref = fixtures["wooldridge"][dataset]["hc0"]
    fit = model.fit_happiness if dataset == "happiness" else model.fit_beauty
    _check_hc1_against_scaled_hc0(
        fit("hc1"),
        ref,
        f"{dataset}/hc1_from_hc0",
        ReferenceTolerances.of(model).real_data,
    )


def check_predict_new_data_matches_statsmodels(model) -> None:
    """`predict(new_data=...)`を statsmodels の`predict(exog=...)`と比べる
    （学習データに無い行。列の並びを入れ替えて名前で対応づけることも確かめる）。"""
    df, x = model.load_scenario("baseline")
    res = model.fit(df, x, "classical")
    new_data = pl.DataFrame(
        {
            "x3": [0.3, -1.2, 2.0],
            "x1": [-0.5, 0.0, 1.5],
            "x2": [1.0, 0.2, -2.0],
        }
    )
    pdf = df.to_pandas()
    sm_model = OrderedModel(pdf["y"], pdf[x], distr=model.link)
    with warnings.catch_warnings():
        # 収束判定をフィクスチャと同じ tol=1e-14 まで締めると maxiter に達して警告が
        # 出るが、推定値は安定している（`check_result`の注記）。
        warnings.simplefilter("ignore")
        fitted = sm_model.fit(
            method="newton", disp=False, tol=1e-14, maxiter=200
        )
    expected = np.asarray(
        fitted.predict(
            exog=pd.DataFrame(new_data.select(x).to_dict(as_series=False))
        )
    )
    ours = _predict_lists(res, new_data=new_data)
    rtol = ReferenceTolerances.of(model).default.rtol_params
    for j, code in enumerate(res.categories):
        for i in range(new_data.height):
            assert_close(
                ours[str(code)][i],
                float(expected[i, j]),
                f"predict_new_data/{code}/{i}",
                rtol=rtol,
                atol=0.0,
            )


# ── クロスチェック（R `polr`）との照合 ────────────────────────────────


def crosscheck_tolerances(model: OrderedChoiceModel) -> Tolerances:
    tol = model.tolerances("crosscheck")
    return Tolerances(
        rtol_params=tol["rtol_params"],
        rtol_se=tol["rtol_se"],
        rtol_inference=tol["rtol_inference"],
        atol=tol["atol"],
        atol_r_probability=tol["atol_r_probability"],
    )


# marginaleffects の数値微分のヤコビアンが不安定な（シナリオ, at）。`large_means`は平均の大きい列で
# 刻みが相対的に小さくなり、`near_separation`の代表点は効果の勾配が急。実測は
# `_tolerances_nonlinear.py`の`ordered_<link>_crosscheck`。
MARGEFF_UNSTABLE = {
    ("large_means", "overall"),
    ("large_means", "mean"),
    ("large_means", "median"),
    ("near_separation", "mean"),
    ("near_separation", "median"),
}

# 実データ（Wooldridge）のシナリオ。限界効果の効果は polr の点推定の誤差をそのまま受けるので、
# 実データ用の許容誤差で比べる（`rtol_margeff_effect_real_data`）。
MARGEFF_REAL_DATA_SCENARIOS = {"happiness", "beauty"}

# erer::ocME は`vcov.polr`（ginv）を使うので、`large_means`では SE が本実装と最大50%ずれる
# （`run_polr_crosscheck.R`の`solve`を使う理由と同じ）。比べない。
ERER_EXCLUDED_SCENARIOS = {"large_means"}


def _margeff_rows(res, at: str, confidence_level: float) -> dict:
    rows = res.marginal_effects(at=at, confidence_level=confidence_level)
    return {(row["param_name"], str(row["category"])): row for row in rows}


def check_r_margeff(
    model,
    res,
    ref: dict,
    label: str,
    *,
    scenario: str,
    confidence_level: float = 0.95,
) -> None:
    """限界効果を R の marginaleffects（全 at）と erer::ocME（平均点）の参照値と比べる。"""
    tol = model.tolerances("crosscheck")
    assert set(ref["margeff"]) == set(MARGEFF_AT), label
    for at, by_var in ref["margeff"].items():
        got = _margeff_rows(res, at, confidence_level)
        expected_keys = {
            (name, code)
            for name, by_code in by_var.items()
            for code in by_code
        }
        assert set(got) == expected_keys, f"{label}/{at}: 行の集合"
        # 確率の和が1であることからの不変条件。全シナリオ・全 cov_type で見る。
        atol_sum = model.tolerances("api")["atol_marginal_effect_sum"]
        for name in by_var:
            total = sum(
                row["effect"] for (n, _), row in got.items() if n == name
            )
            assert abs(total) <= atol_sum, f"{label}/{at}/{name}: 和 {total}"
        unstable = (scenario, at) in MARGEFF_UNSTABLE
        rtol_effect = tol[
            "rtol_margeff_effect_real_data"
            if scenario in MARGEFF_REAL_DATA_SCENARIOS
            else "rtol_margeff_effect"
        ]
        suffix = "_unstable" if unstable else ""
        rtol_se = tol[f"rtol_margeff_se{suffix}"]
        rtol_inference = tol[f"rtol_margeff_inference{suffix}"]
        for (name, code), ours in got.items():
            theirs = by_var[name][code]
            where = f"{label}/{at}/{name}|{code}"
            assert_close(
                ours["effect"],
                theirs["effect"],
                f"{where}/effect",
                rtol=rtol_effect,
                atol=tol["atol"],
            )
            for key in ("std_error", "test_stat"):
                assert_close(
                    ours[key],
                    theirs[key],
                    f"{where}/{key}",
                    rtol=rtol_se,
                    atol=tol["atol"],
                )
            # 係数の p 値と同じく絶対誤差の下限を付ける。R の裾の p 値は 0 に
            # 潰れることがあり、そこは同じ行の z が守る。
            assert_close(
                ours["p_value"],
                theirs["p_value"],
                f"{where}/p_value",
                rtol=rtol_inference,
                atol=tol["atol"],
            )
            scale = max(theirs["std_error"], tol["atol"])
            for key in ("conf_lower", "conf_upper"):
                assert_close(
                    ours[key],
                    theirs[key],
                    f"{where}/{key}",
                    rtol=rtol_inference,
                    atol=rtol_inference * scale,
                )
    # erer::ocME は vcov.polr しか使えず、説明変数1つでは失敗するので、フィクスチャは
    # classical かつ説明変数2つ以上のときだけ`margeff_erer`を持つ。欠けたフィクスチャを
    # 黙ってスキップしないよう、有無をここで決める。
    if res.cov_type == "classical" and len(ref["margeff"]["overall"]) >= 2:
        assert ref["margeff_erer"] is not None, f"{label}/margeff_erer"
    else:
        assert ref["margeff_erer"] is None, f"{label}/margeff_erer"
        return
    if scenario in ERER_EXCLUDED_SCENARIOS:
        return
    got = _margeff_rows(res, "mean", confidence_level)
    for name, by_code in ref["margeff_erer"].items():
        for code, theirs in by_code.items():
            where = f"{label}/erer/{name}|{code}"
            assert_close(
                got[(name, code)]["effect"],
                theirs["effect"],
                f"{where}/effect",
                rtol=tol["rtol_erer_effect"],
                atol=tol["atol"],
            )
            assert_close(
                got[(name, code)]["std_error"],
                theirs["std_error"],
                f"{where}/std_error",
                rtol=tol["rtol_erer_se"],
                atol=tol["atol"],
            )


def _check_r(
    model,
    res,
    ref: dict,
    label: str,
    *,
    scenario: str,
    confidence_level: float = 0.95,
) -> None:
    tol = crosscheck_tolerances(model)
    check_result(res, ref, label, tol)
    check_r_predictions(res, ref, label, tol)
    check_r_margeff(
        model,
        res,
        ref,
        label,
        scenario=scenario,
        confidence_level=confidence_level,
    )


def check_matches_r_polr(model, fixtures, scenario, cov_type) -> None:
    ref = fixtures["synthetic"][scenario][cov_type]
    _check_r(
        model,
        model.fit_scenario(scenario, cov_type),
        ref,
        f"{scenario}/{cov_type}",
        scenario=scenario,
    )


def check_cluster_case_matches_r_polr(model, fixtures, case) -> None:
    ref = fixtures["synthetic"]["baseline"][case]
    _check_r(
        model, model.fit_baseline_cluster(case), ref, case, scenario="baseline"
    )


def check_confidence_level_matches_r_polr(model, fixtures, cov_type) -> None:
    ref = fixtures["synthetic"]["baseline"]["confidence_level"][cov_type]
    res = model.fit_scenario(
        "baseline", cov_type, confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    _check_r(
        model,
        res,
        ref,
        f"confidence_level/{cov_type}",
        scenario="baseline",
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )


def check_confidence_level_cluster_matches_r_polr(model, fixtures) -> None:
    ref = fixtures["synthetic"]["baseline"]["confidence_level"]["cluster"]
    res = model.fit_baseline_cluster(
        "cluster", confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
    )
    _check_r(
        model,
        res,
        ref,
        "confidence_level/cluster",
        scenario="baseline",
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )


def check_solver_matches_r_polr(
    model, fixtures, scenario, cov_type, solver
) -> None:
    """bfgs/lbfgs の opg・hc1 が R と一致する（R は solver によらないので newton と同じ葉。
    bfgs/lbfgs と newton の差は点推定の許容誤差に収まる）。"""
    ref = fixtures["synthetic"][scenario][cov_type]
    res = model.fit_scenario(scenario, cov_type, solver=solver)
    _check_r(
        model,
        res,
        ref,
        f"solver/{solver}/{scenario}/{cov_type}",
        scenario=scenario,
    )


def check_happiness_matches_r_polr(model, fixtures, cov_type) -> None:
    ref = fixtures["wooldridge"]["happiness"][cov_type]
    _check_r(
        model,
        model.fit_happiness(cov_type),
        ref,
        f"happiness/{cov_type}",
        scenario="happiness",
    )


def check_beauty_matches_r_polr(model, fixtures, cov_type) -> None:
    ref = fixtures["wooldridge"]["beauty"][cov_type]
    _check_r(
        model,
        model.fit_beauty(cov_type),
        ref,
        f"beauty/{cov_type}",
        scenario="beauty",
    )


# ── API（成功パスの構造・オプションの反映・predict/augment/pred_table） ──


def _with_shifted_codes(dataset: pl.DataFrame, offset: int) -> pl.DataFrame:
    return dataset.with_columns((pl.col("y") + offset).alias("y"))


def check_fit_succeeds_and_returns_results(model, dataset) -> None:
    res = model.estimator_cls(dataset, y="y", x=X).fit()
    assert isinstance(res, model.results_cls)


def check_default_options_use_classical_and_converge(model, dataset) -> None:
    res = model.estimator_cls(dataset, y="y", x=X).fit()
    assert res.cov_type == "classical"
    assert res.solver == "newton"
    assert res.converged


def check_categories_cutpoints_and_cutpoint_names_correspond(
    model, dataset
) -> None:
    """`cutpoints[j]`は`categories[j]`と`categories[j+1]`の間の閾値で、`params`の
    同名の値と同じ。閾値は狭義単調増加。"""
    res = model.fit_dataset(dataset)
    assert res.categories == [1, 2, 3, 4]
    assert res.cutpoint_names == CUTPOINT_NAMES
    assert res.cutpoints == [res.params[name] for name in CUTPOINT_NAMES]
    assert all(a < b for a, b in pairwise(res.cutpoints))


def check_df_model_and_df_resid_count_cutpoints(model, dataset) -> None:
    """`df_model`は傾きの数、`df_resid`は`n`から傾きと閾値の総数を引いたもの。"""
    res = model.fit_dataset(dataset)
    assert res.df_model == len(X)
    assert res.df_resid == res.n_obs - len(X) - len(CUTPOINT_NAMES)
    assert res.lr_df == len(X)


def check_shifted_codes_rename_cutpoints_and_keep_estimates(
    model, dataset, offset
) -> None:
    """コードをずらしても推定値は同じで、閾値の名前・`categories`・`predict()`の
    キーだけがコードに合わせて変わる（負のコード・0 を含む）。"""
    base = model.fit_dataset(dataset)
    res = model.fit_dataset(_with_shifted_codes(dataset, offset))
    codes = [c + offset for c in [1, 2, 3, 4]]
    names = [f"{a}|{b}" for a, b in pairwise(codes)]
    assert res.categories == codes
    assert res.cutpoint_names == names
    assert list(res.params.values()) == list(base.params.values())
    assert list(res.std_errors.values()) == list(base.std_errors.values())
    assert list(res.predict()) == [str(c) for c in codes]


def check_cov_type_is_case_insensitive(
    model, dataset, cov_type, spelling
) -> None:
    kwargs = {"cluster": "cluster"} if cov_type == "cluster" else {}
    res = model.fit_dataset(
        dataset, cov_type=respell(cov_type, spelling), **kwargs
    )
    assert res.cov_type == cov_type
    assert_same_estimates(
        res, model.fit_dataset(dataset, cov_type=cov_type, **kwargs)
    )


def check_confidence_level_changes_interval_width(model, dataset) -> None:
    wide = model.fit_dataset(dataset, confidence_level=0.99)
    narrow = model.fit_dataset(dataset, confidence_level=0.80)
    for name in wide.param_names:
        wide_width = wide.conf_int[name][1] - wide.conf_int[name][0]
        narrow_width = narrow.conf_int[name][1] - narrow.conf_int[name][0]
        assert narrow_width < wide_width, name


def check_solver_option_converges(model, dataset, solver) -> None:
    res = model.fit_dataset(dataset, solver=solver)
    assert res.solver == solver
    assert res.converged


def check_solver_is_case_insensitive(model, dataset, solver, spelling) -> None:
    assert_option_case_insensitive(
        lambda label: model.fit_dataset(dataset, solver=label),
        "solver",
        solver,
        spelling,
    )


def check_raise_on_non_convergence_false_returns_result_without_raising(
    model, dataset, cov_type
) -> None:
    """`raise_on_non_convergence=False`なら未収束でも`converged=False`の結果を返し、
    打ち切り点での共分散（`cov_type`ごとに経路が違う）が有限値になる。"""
    kwargs = {"cluster": "cluster"} if cov_type == "cluster" else {}
    res = model.fit_dataset(
        dataset,
        max_iter=1,
        raise_on_non_convergence=False,
        cov_type=cov_type,
        **kwargs,
    )
    assert res.converged is False
    assert res.n_iter == 1
    for name, se in res.std_errors.items():
        assert math.isfinite(se), f"std_errors[{name}]={se} is not finite"


def check_predict_returns_category_probabilities(model, dataset) -> None:
    """キーはカテゴリのコードの文字列（昇順）で、各行の確率の和は1。"""
    res = model.fit_dataset(dataset)
    probs = _predict_lists(res)
    assert list(probs) == CODES
    for column in probs.values():
        assert len(column) == res.n_obs
        # 確率の値域の確認
        assert all(0.0 < p < 1.0 for p in column)
    for i, row in enumerate(zip(*probs.values(), strict=True)):
        assert_close(
            sum(row),
            1.0,
            f"predict/row_sum/{i}",
            rtol=0.0,
            atol=model.tolerances("api")["atol_probability_sum"],
        )


def check_predict_new_data_with_training_rows_matches_in_sample(
    model, dataset
) -> None:
    """学習データの`x`を`new_data`に渡すと、学習データの予測と同じ値になる。"""
    res = model.fit_dataset(dataset)
    assert _predict_lists(res, new_data=dataset.select(X)) == _predict_lists(
        res
    )


def check_predict_new_data_returns_probabilities_for_new_rows(
    model, dataset
) -> None:
    """`new_data`は`y`を持たなくてよく、行数は`new_data`に従う。"""
    res = model.fit_dataset(dataset)
    new_data = pl.DataFrame({"x1": [1.0, 2.0], "x2": [0.5, -0.5]})
    probs = _predict_lists(res, new_data=new_data)
    assert list(probs) == CODES
    assert all(len(column) == 2 for column in probs.values())


def check_predict_new_data_at_an_extreme_linear_predictor(
    model, dataset
) -> None:
    """線形予測子が極端に大きい、または`±inf`に溢れる行は、端のカテゴリの
    確率が1で他は0になる（`NaN`にならない）。
    """
    # x1を縮めて係数を1より大きくし、`x1 * β`が`inf`に溢れるようにする。
    res = model.fit_dataset(dataset.with_columns(pl.col("x1") / 100))
    assert res.params["x1"] > 1.0
    big, largest = 1e200, sys.float_info.max
    new_data = pl.DataFrame(
        {"x1": [big, -big, largest, -largest], "x2": [0.0] * 4}
    )
    assert _predict_lists(res, new_data=new_data) == {
        "1": [0.0, 1.0, 0.0, 1.0],
        "2": [0.0] * 4,
        "3": [0.0] * 4,
        "4": [1.0, 0.0, 1.0, 0.0],
    }


def check_augment_none_returns_training_data_with_probability_columns(
    model, dataset
) -> None:
    """学習データの全列の後に`predicted_probability_<コード>`を昇順で足し、値は
    `predict()`と同じ。"""
    res = model.fit_dataset(dataset)
    augmented = res.augment()
    assert isinstance(augmented, pl.DataFrame)
    new_columns = [f"predicted_probability_{c}" for c in CODES]
    assert augmented.columns == [*dataset.columns, *new_columns]
    for col in dataset.columns:
        assert augmented[col].to_list() == dataset[col].to_list()
    probs = _predict_lists(res)
    for code, col in zip(CODES, new_columns, strict=True):
        assert augmented[col].dtype == pl.Float64
        assert augmented[col].to_list() == probs[code]


def check_augment_new_data_returns_new_data_with_probability_columns(
    model, dataset
) -> None:
    res = model.fit_dataset(dataset)
    new_data = pl.DataFrame({"x1": [1.0, 2.0], "x2": [0.5, -0.5]})
    augmented = res.augment(new_data=new_data)
    new_columns = [f"predicted_probability_{c}" for c in CODES]
    assert augmented.columns == ["x1", "x2", *new_columns]
    probs = _predict_lists(res, new_data=new_data)
    for code, col in zip(CODES, new_columns, strict=True):
        assert augmented[col].to_list() == probs[code]


def check_augment_column_names_follow_shifted_codes(model, dataset) -> None:
    res = model.fit_dataset(_with_shifted_codes(dataset, -1))
    augmented = res.augment()
    assert augmented.columns[-4:] == [
        f"predicted_probability_{c}" for c in [0, 1, 2, 3]
    ]


def check_pred_table_rows_and_columns_follow_categories(
    model, dataset
) -> None:
    """`K`行`K`列が必ず揃い（予測されないカテゴリの列も0で残る）、合計は`n_obs`、
    行の合計は実際のカテゴリの観測数。"""
    res = model.fit_dataset(dataset)
    table = res.pred_table()
    assert [row["actual"] for row in table] == res.categories
    for row in table:
        assert list(row) == ["actual", *[f"predicted_{c}" for c in CODES]]
    actual_counts = dataset["y"].value_counts().sort("y")["count"]
    for row, count in zip(table, actual_counts, strict=True):
        assert sum(v for k, v in row.items() if k != "actual") == count
    assert (
        sum(v for row in table for k, v in row.items() if k != "actual")
        == res.n_obs
    )


def check_pred_table_classifies_by_highest_probability(model, dataset) -> None:
    """分類は`predict()`の確率が最大のカテゴリ（同点は小さいコード）。"""
    res = model.fit_dataset(dataset)
    probs = _predict_lists(res)
    predicted = [
        int(max(CODES, key=lambda c, i=i: (probs[c][i], -int(c))))
        for i in range(res.n_obs)
    ]
    expected = {(a, p): 0 for a in res.categories for p in res.categories}
    for actual, pred in zip(dataset["y"].to_list(), predicted, strict=True):
        expected[(actual, pred)] += 1
    for row in res.pred_table():
        for code in res.categories:
            assert row[f"predicted_{code}"] == expected[(row["actual"], code)]


# ── marginal_effects() ────────────────────────────────────────────────

MARGINAL_EFFECT_KEYS = [
    "param_name",
    "category",
    "effect",
    "std_error",
    "test_stat",
    "p_value",
    "conf_lower",
    "conf_upper",
]


def check_marginal_effects_rows_follow_regressors_then_categories(
    model, dataset
) -> None:
    """行は（`x`の列, カテゴリ）ごとで、`x`の列の順、列の中ではカテゴリの昇順。キーの順も固定。

    コードを0始まりにずらしても、`category`はそのコード（`int`）になる。
    """
    res = model.fit_dataset(_with_shifted_codes(dataset, -1))
    for at in MARGEFF_AT:
        rows = res.marginal_effects(at=at)
        assert [(row["param_name"], row["category"]) for row in rows] == [
            (name, code) for name in X for code in res.categories
        ]
        assert res.categories == [0, 1, 2, 3]
        for row in rows:
            assert list(row) == MARGINAL_EFFECT_KEYS
            assert type(row["category"]) is int


def check_marginal_effects_sum_to_zero_over_categories(model, dataset) -> None:
    """各列の効果のカテゴリ方向の和は0（確率の和が1）。数値の正しさは R との照合が担う。"""
    atol = model.tolerances("api")["atol_marginal_effect_sum"]
    res = model.fit_dataset(dataset)
    for at in MARGEFF_AT:
        rows = res.marginal_effects(at=at)
        for name in X:
            total = sum(
                row["effect"] for row in rows if row["param_name"] == name
            )
            assert abs(total) <= atol, f"{at}/{name}: {total}"


def check_marginal_effects_mean_and_median_differ_from_overall(
    model, dataset
) -> None:
    res = model.fit_dataset(dataset)
    effects = {
        at: [row["effect"] for row in res.marginal_effects(at=at)]
        for at in MARGEFF_AT
    }
    assert effects["overall"] != effects["mean"]
    assert effects["overall"] != effects["median"]


def check_marginal_effects_at_is_case_insensitive(
    model, dataset, at, spelling
) -> None:
    res = model.fit_dataset(dataset)
    assert_argument_case_insensitive(
        lambda label: res.marginal_effects(at=label), at, spelling
    )


def check_marginal_effects_confidence_level_is_independent_of_fit(
    model, dataset
) -> None:
    """`marginal_effects()`の信頼水準は`fit()`の`confidence_level`と独立（引数でだけ変わる）。"""
    base = model.fit_dataset(dataset)
    low_option = model.fit_dataset(dataset, confidence_level=0.80)
    assert low_option.marginal_effects() == base.marginal_effects()

    wide = base.marginal_effects(confidence_level=0.99)
    default = base.marginal_effects()
    narrow = base.marginal_effects(confidence_level=0.80)
    for w, d, n in zip(wide, default, narrow, strict=True):
        assert (
            n["conf_upper"] - n["conf_lower"]
            < d["conf_upper"] - d["conf_lower"]
            < w["conf_upper"] - w["conf_lower"]
        )
        assert w["effect"] == d["effect"] == n["effect"]
        assert w["std_error"] == d["std_error"] == n["std_error"]


# ── バリデーション（順序モデル固有の ValidationError・ComputationError） ──


def raises_separation(solver: str):
    """分離データが`solver`で失敗するときの`code`を検査するコンテキスト。

    newton は分離の検出（`SEPARATION_DETECTED`）で失敗する。bfgs/lbfgs は分離の検出か
    最大反復到達（`NOT_CONVERGED`）のどちらか（Logit/Probit と同じ）。
    """
    if solver == "newton":
        return raises_error(ErrorCode.SEPARATION_DETECTED)
    return raises_one_of_errors(_SEPARATION_OR_NON_CONVERGENCE)


def _with_y(dataset: pl.DataFrame, values: list) -> pl.DataFrame:
    return dataset.head(len(values)).with_columns(pl.Series("y", values))


def check_non_integer_y_raises(model, dataset, row, value) -> None:
    """`y`の値は整数でなければならず、最初の行と値を報告する。"""
    y = dataset["y"].cast(pl.Float64).to_list()
    y[row] = value
    df = dataset.with_columns(pl.Series("y", y))
    with raises_error(
        ErrorCode.OUTCOME_NOT_INTEGER,
        column="y",
        argument="y",
        data_argument="data",
        row=row,
        value=value,
    ):
        model.estimator_cls(df, y="y", x=X).fit()


def check_category_count_out_of_range_raises(
    model, dataset, n_categories
) -> None:
    """カテゴリ数は3以上30以下（2カテゴリは Logit/Probit へ誘導する）。"""
    n = dataset.height
    y = [i % n_categories for i in range(n)]
    df = dataset.with_columns(pl.Series("y", y))
    with raises_error(
        ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
        column="y",
        argument="y",
        data_argument="data",
        n_categories=n_categories,
        min_categories=3,
        max_categories=ORDERED_K_MAX,
    ):
        model.estimator_cls(df, y="y", x=X).fit()


def check_category_count_at_bounds_succeeds(model, dataset) -> None:
    """カテゴリ数の境界ちょうど（3と30）は受け付ける（30は`k_max`シナリオ）。"""
    df_min = dataset.with_columns(
        pl.Series("y", [i % 3 for i in range(dataset.height)])
    )
    assert len(model.estimator_cls(df_min, y="y", x=X).fit().categories) == 3
    df_max, x_max = model.load_scenario("k_max")
    res = model.estimator_cls(df_max, y="y", x=x_max).fit()
    assert len(res.categories) == ORDERED_K_MAX


def check_non_consecutive_categories_raise(model, dataset) -> None:
    """欠番は自動で詰めず、欠けた最小のコードと最小・最大を報告する。"""
    df = dataset.with_columns(
        pl.when(pl.col("y") >= 3)
        .then(pl.col("y") + 2)
        .otherwise(pl.col("y"))
        .alias("y")
    )
    with raises_error(
        ErrorCode.OUTCOME_CATEGORIES_NOT_CONSECUTIVE,
        column="y",
        argument="y",
        data_argument="data",
        missing=3,
        lowest=1,
        highest=6,
    ):
        model.estimator_cls(df, y="y", x=X).fit()


def check_constant_y_raises(model, dataset) -> None:
    """値が1種類の`y`はカテゴリ数ではなく`OUTCOME_CONSTANT`で報告する。"""
    df = dataset.with_columns(pl.lit(2).alias("y"))
    with raises_error(
        ErrorCode.OUTCOME_CONSTANT,
        column="y",
        argument="y",
        data_argument="data",
    ):
        model.estimator_cls(df, y="y", x=X).fit()


def check_constant_regressors_raise_with_all_columns(model, dataset) -> None:
    """定数列は閾値と区別できないので、`x`の定数列を全て渡した順に報告する。"""
    df = dataset.with_columns(
        pl.lit(1.0).alias("ones"), pl.lit(-3.0).alias("level")
    )
    with raises_error(
        ErrorCode.REGRESSOR_CONSTANT_WITH_CUTPOINTS,
        argument="x",
        data_argument="data",
        columns=["level", "ones"],
    ):
        model.estimator_cls(df, y="y", x=["x1", "level", "x2", "ones"]).fit()


def check_column_named_like_a_cutpoint_raises(model, dataset) -> None:
    """`x`の列名が閾値の名前（`"1|2"`等）と同じなら`params`のキーが衝突する。"""
    df = dataset.with_columns(pl.col("x2").alias("2|3"))
    with raises_error(
        ErrorCode.CUTPOINT_NAME_COLLISION,
        column="2|3",
        argument="x",
        data_argument="data",
    ):
        model.estimator_cls(df, y="y", x=["x1", "2|3"]).fit()


def check_column_named_like_a_non_existent_cutpoint_succeeds(
    model, dataset
) -> None:
    """データに無いカテゴリの閾値の名前（`"4|5"`）は衝突しない。"""
    df = dataset.with_columns(pl.col("x2").alias("4|5"))
    res = model.estimator_cls(df, y="y", x=["x1", "4|5"]).fit()
    assert res.param_names == ["x1", "4|5", "1|2", "2|3", "3|4"]


def check_insufficient_observations_raises(model, dataset) -> None:
    """小標本補正が要る`hc1`は、観測数が傾きと閾値の総数より多くなければならない。

    `n = k + K - 1`でも、他の`cov_type`は観測数だけでは弾かない。
    """
    df = _with_y(dataset, [1, 2, 3, 2])
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=4,
        n_params=4,
        min_obs=5,
    ):
        model.estimator_cls(
            df,
            y="y",
            x=X,
            options=model.options_cls(cov_type="hc1"),
        ).fit()


def check_observations_not_above_slopes_raises(model, dataset) -> None:
    """`n <= k`は、暗黙の切片を加えた設計が必ずランク落ちになるので観測数不足。"""
    df = _with_y(dataset, [1, 2, 3]).with_columns(
        (pl.col("x1") ** 2).alias("x3")
    )
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=3,
        n_params=3,
        min_obs=4,
    ):
        model.estimator_cls(df, y="y", x=["x1", "x2", "x3"]).fit()


def check_opg_and_cluster_need_more_observations_than_parameters(
    model, dataset
) -> None:
    """`opg`・`cluster`も`hc1`と同じく`n > k + K - 1`を要する。

    OPG行列はMLEでスコアの和が0なので階数が`n - 1`以下になり、`n <= p`では逆行列が
    定義できない。`cluster`は小標本補正が定義できない。
    """
    df = _with_y(dataset, [1, 2, 3, 2]).with_columns(
        pl.Series("g", ["a", "b", "a", "b"])
    )
    for opts in (
        model.options_cls(cov_type="opg"),
        model.options_cls(cov_type="cluster", cluster="g"),
    ):
        with raises_error(
            ErrorCode.INSUFFICIENT_OBSERVATIONS,
            n_obs=4,
            n_params=4,
            min_obs=5,
        ):
            model.estimator_cls(df, y="y", x=X, options=opts).fit()


def check_fewer_observations_than_parameters_is_reported_by_the_fit(
    model, dataset
) -> None:
    """`k < n < k + K - 1`（`df_resid`が負になる入力）は、観測数ではなく分離として報告する。

    `classical`・`hc0`は観測数だけでは弾かず、有限のMLEが無いことを収束後の検査が見つける。
    """
    df = _with_y(dataset, [1, 2, 3])
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        model.estimator_cls(df, y="y", x=X).fit()


def check_boundary_df1_succeeds(model) -> None:
    """`n = k + K`（`df_resid = 1`）は成功する（参照との照合は reference）。"""
    df, x = model.load_scenario("boundary_df1")
    res = model.estimator_cls(df, y="y", x=x).fit()
    assert res.df_resid == 1
    assert res.converged


def check_augment_column_collision_raises(model, dataset) -> None:
    df = dataset.with_columns(pl.lit(0.0).alias("predicted_probability_3"))
    res = model.estimator_cls(df, y="y", x=X).fit()
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_3"
    ):
        res.augment()


def check_augment_multiple_collisions_report_first_and_add_no_columns(
    model, dataset
) -> None:
    """複数の列が同時に衝突するときは、足す順（コードの昇順）で最初に衝突した名前を
    報告し、元のデータにも`new_data`にも列を1つも足さない。"""
    new_data = dataset.select(X).with_columns(
        pl.lit(0.0).alias("predicted_probability_4"),
        pl.lit(0.0).alias("predicted_probability_2"),
    )
    columns_before = list(new_data.columns)
    res = model.estimator_cls(dataset, y="y", x=X).fit()
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_2"
    ):
        res.augment(new_data=new_data)
    assert new_data.columns == columns_before

    df = dataset.with_columns(
        pl.lit(0.0).alias("predicted_probability_3"),
        pl.lit(0.0).alias("predicted_probability_1"),
    )
    res_df = model.estimator_cls(df, y="y", x=X).fit()
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_1"
    ):
        res_df.augment()
    assert df.columns == [
        *dataset.columns,
        "predicted_probability_3",
        "predicted_probability_1",
    ]


def check_cluster_cov_type_requires_at_least_two_groups(model) -> None:
    df = pl.DataFrame(
        {
            "y": [1, 2, 3, 1, 2, 3],
            "x1": [1.0, 2.0, 3.0, 2.5, 1.5, 0.5],
            "cluster": ["a"] * 6,
        }
    )
    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        model.fit(df, ["x1"], "cluster", cluster="cluster")


def check_cluster_count_at_most_slopes_raises_validation_error(
    model, n_groups
) -> None:
    """クラスター数`G`は傾きの数`q`（閾値は数えない）より多くなければならない。
    baseline（`q=3`）で`G=2`・`G=3`は`ValidationError`。"""
    df, x = model.load_scenario("baseline")
    grouped = with_cluster_groups(df, n_groups)
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=n_groups,
        n_slopes=3,
        min_clusters=4,
    ):
        model.fit(grouped, x, "cluster", cluster="cluster_group")


def check_cluster_count_just_above_slopes_succeeds(model) -> None:
    """`G = q + 1 = 4`は収束する（閾値の数`K-1=3`を足した総パラメータ数6より少ない
    `G`でも成功する。参照との照合は`cluster_g4`）。"""
    df, x = model.load_scenario("baseline")
    grouped = with_cluster_groups(df, 4)
    res = model.fit(grouped, x, "cluster", cluster="cluster_group")
    assert res.converged


def check_perfect_multicollinearity_raises_computation_error(
    model, solver
) -> None:
    """`x3 = x1 + x2`。報告する列は元の`x`の名前（閾値が担う暗黙の切片は含まない）。"""
    df, x = model.load_scenario("perfect_multicollinearity")
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x2", "x3"]
    ):
        model.fit(df, x, solver=solver)


def check_separation_raises_computation_error(model, scenario, solver) -> None:
    """有限の MLE が無いデータ（カテゴリが`x1`の区間で決まる完全分離、最上位カテゴリ
    にだけ現れるダミーの準完全分離）は、収束したように見えても結果を返さない。"""
    df, x = model.load_scenario(scenario)
    with raises_separation(solver):
        model.fit(df, x, solver=solver)


def check_lowest_category_dummy_separation_raises_computation_error(
    model,
) -> None:
    """最下位カテゴリにだけ現れるダミーも準完全分離（係数が-∞へ発散する）。"""
    df, x = model.load_scenario("quasi_complete_separation")
    flipped = df.with_columns(
        pl.when(pl.col("x3") == 1.0).then(1).otherwise(pl.col("y")).alias("y")
    )
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        model.fit(flipped, x)


def check_dummy_overlapping_by_one_observation_is_not_flagged_as_separation(
    model,
) -> None:
    """ダミーが1の観測のうち1つだけを隣のカテゴリに移すと分離ではなくなり、収束する
    （分離の判定が境界の内側を誤って弾かないことの回帰ガード）。"""
    df, x = model.load_scenario("quasi_complete_separation")
    first_dummy_row = df["x3"].to_list().index(1.0)
    y = df["y"].to_list()
    y[first_dummy_row] = y[first_dummy_row] - 1
    near_miss = df.with_columns(pl.Series("y", y))
    assert model.fit(near_miss, x).converged


def _middle_cutpoint_dummy_data(model) -> tuple[pl.DataFrame, list[str]]:
    """baseline の`x3`を2値ダミー`d`にし、`d = 1`なら`y ≥ 3`、`d = 0`なら`y ≤ 3`にした
    データ（中間のカテゴリ3を境にダミーで分かれる準完全分離。カテゴリ3だけが両方に現れ、
    最上位・最下位のカテゴリに限らない分離になる）。"""
    df, _ = model.load_scenario("baseline")
    with_dummy = df.with_columns(
        (pl.col("x3") > 0.5).cast(pl.Float64).alias("d")
    )
    separated = with_dummy.with_columns(
        pl.when(pl.col("d") == 1.0)
        .then(pl.max_horizontal("y", pl.lit(3)))
        .otherwise(pl.min_horizontal("y", pl.lit(3)))
        .alias("y")
    )
    return separated, ["x1", "x2", "d"]


def check_middle_cutpoint_dummy_separation_raises_computation_error(
    model, solver
) -> None:
    """端のカテゴリではなく中間の閾値で分かれるダミーも準完全分離（順序モデルの分離の
    判定は、どの閾値の上下で分かれるかを問わない）。"""
    df, x = _middle_cutpoint_dummy_data(model)
    with raises_separation(solver):
        model.fit(df, x, solver=solver)


def check_middle_cutpoint_dummy_overlapping_by_one_observation_converges(
    model,
) -> None:
    """`d = 0`の行のうちカテゴリ3の1行をカテゴリ4に移すと、ダミーの両側に4が現れて分離
    ではなくなり、収束する（中間の閾値の分離の判定が境界の内側を弾かないことの回帰ガード）。"""
    df, x = _middle_cutpoint_dummy_data(model)
    y = df["y"].to_list()
    d = df["d"].to_list()
    row = next(
        i for i, (yi, di) in enumerate(zip(y, d)) if di == 0.0 and yi == 3
    )
    y[row] = 4
    assert model.fit(df.with_columns(pl.Series("y", y)), x).converged


def check_separation_with_raise_on_non_convergence_false(
    model, scenario, solver
) -> None:
    """`raise_on_non_convergence=False`では分離を検出しても例外を送出せず、
    `converged=False`の結果を返す。収束判定と独立な行列の特異性のエラー（停止点の
    Hessian・共分散がほぼ特異）は`raise_on_non_convergence`によらず出うるので
    （solver ごと・データごとの軌道による。リンクによっても変わり、engine のテストが
    手法ごとの実際の結果を固定している）、結果を返したときに`converged=False`で標準誤差が
    有限であることを保証する（Logit/Probit と同じ契約）。"""
    df, x = model.load_scenario(scenario)
    try:
        res = model.fit(df, x, solver=solver, raise_on_non_convergence=False)
    except ComputationError:
        return
    assert res.converged is False
    for name, se in res.std_errors.items():
        assert math.isfinite(se), f"std_errors[{name}]={se} is not finite"


def check_separation_returns_unconverged_result_for_newton(
    model, scenario
) -> None:
    """newton は分離データで`raise_on_non_convergence=False`なら必ず結果を返し、分離を
    「収束」と報告しない。"""
    df, x = model.load_scenario(scenario)
    res = model.fit(df, x, solver="newton", raise_on_non_convergence=False)
    assert res.converged is False


def check_beauty_with_derived_dummy_raises_separation(model) -> None:
    """`beauty`の`belavg`（`looks ≤ 2`のダミー）は`y = looks`から作られた列で、
    実データの準完全分離になる。"""
    df = load_wooldridge("beauty").select(
        pl.col("looks").alias("y"), *BEAUTY_X, "belavg"
    )
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        model.estimator_cls(df, y="y", x=[*BEAUTY_X, "belavg"]).fit()


def _random_small_sample(
    rng: np.random.Generator, link: str
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """無作為な小標本（`n`は10〜40、`x`は1〜2列で先頭は半分の確率で0/1のダミー、
    カテゴリは3〜5個、効果の大きさは3水準）。返り値は`x`、カテゴリ番号（`0..K`）、`K`。
    どのカテゴリにも観測があるように潜在変数の順位で等分する。ダミーが定数になったら
    `None`。"""
    n = int(rng.integers(10, 41))
    k = int(rng.integers(1, 3))
    n_categories = int(rng.integers(3, 6))
    x = rng.normal(size=(n, k))
    if rng.random() < 0.5:
        x[:, 0] = rng.integers(0, 2, n)
    if (np.ptp(x, axis=0) == 0.0).any():
        return None
    beta = rng.normal(size=k) * rng.choice([0.5, 2.0, 6.0])
    noise = rng.logistic if link == "logit" else rng.standard_normal
    latent = x @ beta + noise(size=n)
    category = np.empty(n, dtype=np.int64)
    category[np.argsort(latent)] = np.arange(n) * n_categories // n
    return x, category, n_categories


def _is_separated_by_independent_lp(
    x: np.ndarray, category: np.ndarray, n_categories: int
) -> bool:
    """順序モデルの有限の MLE が無いか（全観測で`η_{c-1} ≤ x'δ ≤ η_c`を満たす
    `(δ, η) ≠ 0`があるか）を、scipy の LP ソルバー（HiGHS）で判定する。本実装の
    LP ソルバーと行の組み立ては使わない。`x`は列フルランクであること。"""
    n, k = x.shape
    standardized = (x - x.mean(axis=0)) / x.std(axis=0)
    rows = []
    for i in range(n):
        c = category[i]
        # 上側の制約 `η_c - x'δ ≥ 0` と、下側の制約 `x'δ - η_{c-1} ≥ 0`。
        for cutpoint, sign in ((c, 1.0), (c - 1, -1.0)):
            if not 0 <= cutpoint < n_categories - 1:
                continue
            row = np.zeros(k + n_categories - 1)
            row[:k] = -sign * standardized[i]
            row[k + cutpoint] = sign
            rows.append(row / np.linalg.norm(row))
    matrix = np.array(rows)
    solution = linprog(
        -matrix.sum(axis=0),
        A_ub=-matrix,
        b_ub=np.zeros(len(matrix)),
        bounds=[(-1.0, 1.0)] * matrix.shape[1],
        method="highs",
    )
    assert solution.success, solution.message
    # 分離が無ければ許容解は原点だけで、どの制約のマージンも 0。
    return bool((matrix @ solution.x).max() > 1e-6)


def _fit_outcome(model, df: pl.DataFrame, x: list[str], **options) -> str:
    """推定の結果の種類: `"converged"`・`"unconverged"`、または`ComputationError`の
    `code`。"""
    try:
        res = model.fit(df, x, **options)
    except ComputationError as error:
        return error.code
    return "converged" if res.converged else "unconverged"


def check_separation_verdict_matches_independent_lp(model) -> None:
    """無作為な小標本600件で、`fit()`が分離を報告するのは、独立な LP ソルバーが分離と
    判定するデータだけで、そのすべてで報告する（それ以外は収束した結果を返す）。LP の判定
    と有限の MLE の存在の一致は、engine の単体テストが確かめる。

    分離の判定は収束した後にだけ行うので、分離データでは既定の`max_iter`に達して
    `NOT_CONVERGED`が先に出ることがある。そのときは`max_iter`を増やして、分離が報告される
    ことを確かめる。"""
    rng = np.random.default_rng(20260101)
    counts = {True: 0, False: 0}
    mismatches = []
    case = 0
    while case < 600:
        sample = _random_small_sample(rng, model.link)
        if sample is None:
            continue
        case += 1
        x, category, n_categories = sample
        names = [f"x{j + 1}" for j in range(x.shape[1])]
        df = pl.DataFrame(
            {"y": category + 1, **dict(zip(names, x.T, strict=True))}
        )
        expected = _is_separated_by_independent_lp(x, category, n_categories)
        counts[expected] += 1
        outcome = _fit_outcome(model, df, names)
        if expected and outcome == ErrorCode.NOT_CONVERGED:
            outcome = _fit_outcome(model, df, names, max_iter=500)
        wanted = ErrorCode.SEPARATION_DETECTED if expected else "converged"
        if outcome != wanted:
            mismatches.append((case, wanted, outcome))
    assert mismatches == []
    # どちらの判定も十分な件数がある（データの生成が片方に偏っていない）。
    assert counts[True] >= 30 and counts[False] >= 400, counts


def check_marginal_effects_unknown_at_raises(model, dataset) -> None:
    res = model.fit_dataset(dataset)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="at",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_AT,
    ):
        res.marginal_effects(at="bogus")


def check_marginal_effects_confidence_level_out_of_range_raises(
    model, dataset, confidence_level
) -> None:
    res = model.fit_dataset(dataset)
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        res.marginal_effects(confidence_level=confidence_level)
