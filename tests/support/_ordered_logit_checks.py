"""OrderedLogit のテスト（`tests/nonlinear/test_ordered_logit_*.py`）が共有する照合の部品。

参照値は`benchmark/nonlinear/fixtures/generate_ordered_logit{,_crosscheck}_fixtures.py`が
作る凍結フィクスチャ。比べる量の分け方（許容誤差の3区分）:

- `rtol_params`: 係数・閾値（`params`・`cutpoints`）、対数尤度・帰無対数尤度・LR とその
  p 値・擬似R²・AIC・BIC、カテゴリ別確率。
- `rtol_se`: 標準誤差と係数の分散共分散行列。
- `rtol_inference`: z 統計量・p 値・信頼区間の端点（点推定と SE の両方の誤差を受ける）。

`pred_table()`は整数で完全に一致させる。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_same_keys,
)
from _nonlinear_helpers import PRED_TABLE_MIN_MARGIN, PREDICT_HEAD_ROWS
from econometricsmodels import OrderedLogit, OrderedLogitOptions

from benchmark.common import BEAUTY_X, HAPPINESS_CLUSTER, HAPPINESS_X
from benchmark.common.load_wooldridge import load_happiness_ordered
from benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures import (
    baseline_cluster_groups,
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


@dataclass(frozen=True)
class Tolerances:
    """照合の許容誤差（モジュール docstring の3区分と、絶対誤差の下限）。"""

    rtol_params: float
    rtol_se: float
    rtol_inference: float
    atol: float


def fit(
    df: pl.DataFrame,
    x: list[str],
    cov_type: str,
    *,
    cluster: str | None = None,
    confidence_level: float = 0.95,
    solver: str = "newton",
):
    """`OrderedLogit(df, y="y", x=x)`を指定のオプションで推定する。"""
    options = OrderedLogitOptions(
        cov_type=cov_type,
        cluster=cluster,
        confidence_level=confidence_level,
        solver=solver,
    )
    return OrderedLogit(df, y="y", x=x, options=options).fit()


def fit_scenario(scenario: str, cov_type: str, **kwargs):
    """凍結CSVのシナリオを推定する。"""
    df, x = load_scenario(scenario)
    return fit(df, x, cov_type, **kwargs)


def fit_baseline_cluster(case: str, **kwargs):
    """baseline に`case`（`cluster`・`cluster_imbalanced`・`cluster_g4`）のクラスターを足して推定する。"""
    df, x = load_scenario("baseline")
    groups = baseline_cluster_groups(df.height)[case]
    grouped = df.with_columns(pl.Series(CLUSTER_COLUMN, groups))
    return fit(grouped, x, "cluster", cluster=CLUSTER_COLUMN, **kwargs)


def fit_happiness(cov_type: str, **kwargs):
    """Wooldridge `happiness`（`cluster`は`region`）を推定する。"""
    df = load_happiness_ordered()
    cluster = HAPPINESS_CLUSTER if cov_type == "cluster" else None
    return fit(df, HAPPINESS_X, cov_type, cluster=cluster, **kwargs)


def fit_beauty(cov_type: str, **kwargs):
    """Wooldridge `beauty`（`y = looks`）を推定する。"""
    return fit(load_beauty(), BEAUTY_X, cov_type, **kwargs)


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
    probs = res.predict()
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
    ours = res.predict()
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
    """R の参照値（先頭10行・列和・新規データ）とカテゴリ別確率を比べる。"""
    ours = res.predict()
    assert list(ours) == list(ref["predict_head"]), f"{label}/predict/keys"
    for code, head in ref["predict_head"].items():
        assert len(head) == min(PREDICT_HEAD_ROWS, res.n_obs)
        for i, value in enumerate(head):
            assert_close(
                ours[code][i],
                value,
                f"{label}/predict_head/{code}/{i}",
                rtol=tol.rtol_params,
                atol=0.0,
            )
        assert_close(
            sum(ours[code]),
            ref["predict_sum"][code],
            f"{label}/predict_sum/{code}",
            rtol=tol.rtol_params,
            atol=0.0,
        )
    new_data = pl.DataFrame(ref["new_x"])
    ours_new = res.predict(new_data=new_data)
    for code, values in ref["predict_new_data"].items():
        for i, value in enumerate(values):
            assert_close(
                ours_new[code][i],
                value,
                f"{label}/predict_new_data/{code}/{i}",
                rtol=tol.rtol_params,
                atol=0.0,
            )
