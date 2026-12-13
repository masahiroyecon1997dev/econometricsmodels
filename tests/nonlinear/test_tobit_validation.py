"""Tobit の `ValidationError`/`ComputationError` パスの検証。

入力データ・`predict()`の`new_data`・`augment()`・オプション・
`marginal_effects()`の不正値が想定した例外クラスとメッセージで弾かれること、
完全な多重共線性・準分離・未収束といった計算過程の問題が `ComputationError` に
なる（またはならない）ことを確認する。成功パスの構造・API・オプション反映は
`test_tobit_api.py`、主リファレンス（R `AER::tobit`）との数値照合は
`test_tobit_reference.py`、R クロスチェック（`censReg`）は
`test_tobit_crosscheck.py`（`test_logit_validation.py` と同じ分割）。
"""

from __future__ import annotations

import json
import math
import random

import _error_expectations as msgs
import numpy as np
import pandas as pd
import polars as pl
import pytest
from _constants import DATA_DIR
from _error_expectations import escaped
from _errors import approx_param, raises_error
from _helpers import (
    assert_unit_change_invariant,
    name_collision_frame,
    with_cluster_groups,
)
from _nonlinear_helpers import (
    censored_separation_dataset,
    heavily_censored_tobit_dataset,
)
from econometricsmodels import (
    ErrorCode,
    Tobit,
    TobitOptions,
)
from scipy.optimize import linprog

from benchmark.nonlinear.constants import (
    MLE_COV_TYPES,
    MLE_SOLVERS,
    NON_CLUSTER_COV_TYPES,
)

_TOBIT_CENSORING_BOUNDS = json.loads(
    (DATA_DIR / "tobit_censoring_bounds.json").read_text()
)

# censored_datasetフィクスチャ（`dataset`のyを0.0で左打ち切り、打ち切り率21%）は
# conftest.pyで定義。


# ── ValidationError（入力データ） ─────────────────────────────────────


def test_y_in_x_raises(censored_dataset):
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="x",
    ):
        Tobit(censored_dataset, y="y", x=["y", "x1"]).fit()


def test_y_empty_string_raises(censored_dataset):
    """`y`に空文字列を渡した場合`ValidationError`
    （`test_ols_validation.py::test_y_empty_string_raises`参照）。
    """
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="",
        argument="y",
        data_argument="data",
    ):
        Tobit(censored_dataset, y="", x=["x1", "x2"]).fit()


def test_duplicate_x_column_raises(censored_dataset):
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x1", argument="x"
    ):
        Tobit(censored_dataset, y="y", x=["x1", "x1"]).fit()


def test_const_collision_with_include_intercept_raises():
    df = name_collision_frame([0.0, 1.0, 0.0, 1.0])
    with raises_error(ErrorCode.INTERCEPT_NAME_COLLISION, argument="x"):
        Tobit(df, y="y", x=["const"]).fit()


def test_sigma_collision_raises():
    """`x`に`"sigma"`という列名があると、`TobitResult`が`param_names`の末尾に
    追加する合成パラメータ名`"sigma"`と衝突する（`"const"`列衝突と同型、
    `engine_pybind`の`validate_no_sigma_collision`のPython API境界での確認）。
    """
    df = name_collision_frame([0.0, 1.0, 0.0, 1.0], "sigma")
    with raises_error(ErrorCode.TOBIT_SIGMA_NAME_COLLISION):
        Tobit(df, y="y", x=["sigma"]).fit()


def test_empty_x_raises(censored_dataset):
    with raises_error(ErrorCode.ROLE_EMPTY, argument="x"):
        Tobit(censored_dataset, y="y", x=[]).fit()


def test_missing_column_raises(censored_dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="x",
        data_argument="data",
    ):
        Tobit(censored_dataset, y="y", x=["does_not_exist"]).fit()


def test_missing_y_column_raises(censored_dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="y",
        data_argument="data",
    ):
        Tobit(censored_dataset, y="does_not_exist", x=["x1", "x2"]).fit()


def test_data_not_polars_raises(censored_dataset):
    """`data`/`new_data`にpolars以外のDataFrame（pandas等）を渡すと、内部実装
    （`pyo3-polars`の`get_columns`呼び出し）が漏れた`AttributeError`ではなく
    `TypeError`になること（`test_ols_validation.py`と同じ検証）。
    """
    bad = pd.DataFrame({"y": [0.0, 1.0, 2.0], "x1": [1.0, 2.0, 3.0]})
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="data",
        ),
    ):
        Tobit(bad, y="y", x=["x1"]).fit()

    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    bad_new_data = pd.DataFrame({"x1": [1.0], "x2": [0.5]})
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="new_data",
        ),
    ):
        res.predict(new_data=bad_new_data)
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="new_data",
        ),
    ):
        res.augment(new_data=bad_new_data)


def test_null_values_raise():
    df = pl.DataFrame({"y": [0.0, None, 1.0], "x1": [1.0, 2.0, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="y",
        count=1,
        argument="y",
        data_argument="data",
    ):
        Tobit(df, y="y", x=["x1"]).fit()


def test_null_values_in_x_raise():
    """`x` 列に null が含まれる場合も `ValidationError`（`y` だけでなく `x` も
    欠損チェックの対象）。"""
    df = pl.DataFrame({"y": [0.0, 1.0, 2.0, 3.0], "x1": [1.0, None, 3.0, 4.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="x1",
        count=1,
        argument="x",
        data_argument="data",
    ):
        Tobit(df, y="y", x=["x1"]).fit()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_values_raise(bad):
    """`y`/`x` に NaN・無限大が含まれる場合 `ValidationError`。

    null（`test_null_values_raise` / `test_null_values_in_x_raise`）と NaN/無限大は
    `column_extraction/` 内で別ロジックのため個別に確認する（OLS の
    `test_non_finite_values_raise` と同じ）。
    """
    df_y = pl.DataFrame(
        {"y": [0.0, bad, 1.0, 2.0], "x1": [1.0, 2.0, 3.0, 4.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value=approx_param(bad),
        row=1,
        argument="y",
        data_argument="data",
    ):
        Tobit(df_y, y="y", x=["x1"]).fit()

    df_x = pl.DataFrame(
        {"y": [0.0, 1.0, 2.0, 3.0], "x1": [1.0, bad, 3.0, 4.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value=approx_param(bad),
        row=1,
        argument="x",
        data_argument="data",
    ):
        Tobit(df_x, y="y", x=["x1"]).fit()


def test_non_numeric_dtype_raises():
    """文字列列は、dtypeの時点で`ValidationError`
    （`test_ols_validation.py::test_non_numeric_dtype_raises`参照）。
    """
    df = pl.DataFrame({"y": ["a", "b", "c"], "x1": [1.0, 2.0, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="y",
        dtype="String",
        argument="y",
        data_argument="data",
    ):
        Tobit(df, y="y", x=["x1"]).fit()


def test_insufficient_observations_raises(censored_dataset):
    """観測数nが説明変数の数k（定数項込み）以下の場合`ValidationError`。

    Tobitの`n <= k`は、`X`が正方になり`sigma -> 0`で尤度が非有界になる入力。
    `sigma`も数えた`n == k + 1`は、`hc1`/`cluster`以外なら推定できる。
    """
    df = censored_dataset.head(2)
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=2,
        n_params=3,
        min_obs=4,
    ):
        Tobit(df, y="y", x=["x1", "x2"]).fit()


def test_observations_equal_to_slopes_raises(censored_dataset):
    """`n == k`（定数項込み）は、`X`が正方で`sigma -> 0`で尤度が非有界になるので観測数不足。"""
    df = censored_dataset.head(3)
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=3,
        n_params=3,
        min_obs=4,
    ):
        Tobit(df, y="y", x=["x1", "x2"]).fit()


def test_hc1_opg_and_cluster_need_more_observations_than_parameters(
    censored_dataset,
):
    """`n == k + 1`（`sigma`を含む総パラメータ数`k + 1`以下）で、`hc1`・`opg`・`cluster`は観測数不足。

    `hc1`・`cluster`は小標本補正が定義できず、`opg`はスコアの外積和の階数が`n - 1`以下で、
    通すと標準誤差が桁違いに大きくなる。`classical`・`hc0`は推定できる。
    """
    df = censored_dataset.head(4).with_columns(
        pl.Series("g", ["a", "b", "a", "b"])
    )
    for opts in (
        TobitOptions(cov_type="hc1"),
        TobitOptions(cov_type="opg"),
        TobitOptions(cov_type="cluster", cluster="g"),
    ):
        with raises_error(
            ErrorCode.INSUFFICIENT_OBSERVATIONS,
            n_obs=4,
            n_params=4,
            min_obs=5,
        ):
            Tobit(df, y="y", x=["x1", "x2"], options=opts).fit()


def test_censoring_bounds_missing_raises(censored_dataset):
    """`lower`/`upper`が両方`None`は`ValidationError`（`CENSORING_BOUNDS_MISSING`）。"""
    with raises_error(ErrorCode.CENSORING_BOUNDS_MISSING):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(lower=None, upper=None),
        ).fit()


@pytest.mark.parametrize("bounds", [(5.0, 5.0), (10.0, 5.0)])
def test_censoring_bounds_not_ordered_raises(censored_dataset, bounds):
    """`lower >= upper`は`ValidationError`（`CENSORING_BOUNDS_NOT_ORDERED`）。"""
    lower, upper = bounds
    with raises_error(
        ErrorCode.CENSORING_BOUNDS_NOT_ORDERED, lower=lower, upper=upper
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(lower=lower, upper=upper),
        ).fit()


def test_censoring_bound_not_finite_reports_both_bounds(censored_dataset):
    """片側が`inf`のとき、`params`はもう片側の値を`None`も含めてそのまま返す。
    （全パターンは`tests/cross_method/test_option_types.py`）
    """
    with raises_error(
        ErrorCode.CENSORING_BOUND_NOT_FINITE, lower="-inf", upper=None
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(lower=float("-inf"), upper=None),
        ).fit()


def test_y_out_of_censoring_bounds_raises():
    """`y`が指定した打ち切り境界の範囲外の値を含む場合`ValidationError`
    （`OUTCOME_OUTSIDE_CENSORING_BOUNDS`）。
    """
    df = pl.DataFrame({"y": [-1.0, 0.0, 1.0, 2.0], "x1": [1.0, 2.0, 3.0, 4.0]})
    with raises_error(
        ErrorCode.OUTCOME_OUTSIDE_CENSORING_BOUNDS,
        column="y",
        argument="y",
        data_argument="data",
        row=0,
        value=-1.0,
        lower=0.0,
        upper=None,
    ):
        Tobit(df, y="y", x=["x1"], options=TobitOptions(lower=0.0)).fit()


def test_y_above_upper_bound_raises():
    """`upper`側の違反でも`OUTCOME_OUTSIDE_CENSORING_BOUNDS`になる。"""
    df = pl.DataFrame({"y": [0.0, 1.0, 2.0, 5.0], "x1": [1.0, 2.0, 3.0, 4.0]})
    with raises_error(
        ErrorCode.OUTCOME_OUTSIDE_CENSORING_BOUNDS,
        column="y",
        argument="y",
        data_argument="data",
        row=3,
        value=5.0,
        lower=None,
        upper=2.0,
    ):
        Tobit(
            df, y="y", x=["x1"], options=TobitOptions(lower=None, upper=2.0)
        ).fit()


def test_no_uncensored_observations_raises():
    """非打ち切り観測が1件も無い（全観測が`lower`ちょうど）場合`ValidationError`
    （`NO_UNCENSORED_OBSERVATIONS`）。
    """
    df = pl.DataFrame({"y": [0.0, 0.0, 0.0, 0.0], "x1": [1.0, 2.0, 3.0, 4.0]})
    with raises_error(
        ErrorCode.NO_UNCENSORED_OBSERVATIONS, lower=0.0, upper=None
    ):
        Tobit(df, y="y", x=["x1"]).fit()


# ── ValidationError（predict()のnew_data） ────────────────────────────


def test_predict_unknown_target_raises(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="target",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_TARGET,
    ):
        res.predict(target="bogus")


def test_predict_missing_column_raises(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def test_predict_non_numeric_dtype_raises(censored_dataset):
    """`test_non_numeric_dtype_raises`と同じdtypeのメッセージになる。"""
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame({"x1": ["a", "b"], "x2": [1.0, 2.0]})

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="x1",
        dtype="String",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def test_predict_null_or_non_finite_values_raise(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()

    new_data_null = pl.DataFrame({"x1": [1.0, None], "x2": [1.0, 2.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="x1",
        count=1,
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data_null)

    new_data_inf = pl.DataFrame({"x1": [1.0, float("inf")], "x2": [1.0, 2.0]})
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value="inf",
        row=1,
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data_inf)


# ── ValidationError（augment()） ──────────────────────────────────────


def test_augment_unknown_target_raises(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="target",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_TARGET,
    ):
        res.augment(target="bogus")


def test_augment_column_collision_raises(censored_dataset):
    """元データ（`new_data=None`）・`new_data`のいずれかに既に
    `"predicted_expected_observed"`列がある場合`ValidationError`
    （黙って上書きしない）。
    """
    df_with_predicted = censored_dataset.with_columns(
        pl.lit(0.0).alias("predicted_expected_observed")
    )
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_expected_observed"
    ):
        Tobit(df_with_predicted, y="y", x=["x1", "x2"]).fit().augment()

    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame(
        {"x1": [1.0], "x2": [0.5], "predicted_expected_observed": [0.0]}
    )
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_expected_observed"
    ):
        res.augment(new_data=new_data)


def test_augment_missing_column_raises(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.augment(new_data=new_data)


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["bogus", ""])
def test_unknown_cov_type_raises(censored_dataset, cov_type):
    """未知の`cov_type`（空文字列を含む）は`ValidationError`。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_NONLINEAR,
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(cov_type=cov_type),
        ).fit()


@pytest.mark.parametrize("cov_type", ["nonrobust", "NONROBUST", "NonRobust"])
def test_nonrobust_is_rejected(censored_dataset, cov_type):
    """`"nonrobust"`は別名として受け付けない（概念ごとに文字列を1つに絞る）。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_NONLINEAR,
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(cov_type=cov_type),
        ).fit()


@pytest.mark.parametrize("solver", ["bogus", ""])
def test_unknown_solver_raises(censored_dataset, solver):
    """未知の`solver`（空文字列を含む）は`ValidationError`。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="solver",
        value=solver,
        allowed=msgs.ALLOWED_SOLVERS,
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(solver=solver),
        ).fit()


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_invalid_confidence_level_raises(censored_dataset, confidence_level):
    options = TobitOptions(confidence_level=confidence_level)
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        Tobit(censored_dataset, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize("tol", [0.0, -1.0])
def test_non_positive_tol_raises(censored_dataset, tol):
    with raises_error(
        ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE, option="tol", value=tol
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(tol=tol),
        ).fit()


@pytest.mark.parametrize("max_iter", [0, -1])
def test_non_positive_max_iter_raises(censored_dataset, max_iter):
    with raises_error(
        ErrorCode.MAX_ITER_OUT_OF_RANGE, value=max_iter, min=1, max=10_000
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(max_iter=max_iter),
        ).fit()


def test_cluster_cov_type_requires_at_least_two_groups():
    df = pl.DataFrame(
        {
            "y": [0.0, 1.0, 0.0, 1.0],
            "x1": [1.0, 2.0, 3.0, 4.0],
            "cluster": ["a", "a", "a", "a"],
        }
    )
    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        Tobit(
            df,
            y="y",
            x=["x1"],
            options=TobitOptions(cov_type="cluster", cluster="cluster"),
        ).fit()


def test_cluster_count_at_most_slopes_raises_validation_error(
    censored_dataset,
):
    """クラスター数G≤傾き係数の数q（ここで`G=2 == q=2`、x1/x2）は`ValidationError`
    （engine側の`CommonError::InsufficientClustersForInference`）。

    `rank(Ŝ)≤G-1`のため全体Wald検定のq×q部分行列がG≤qで構造的に特異になる。
    GもqもR行列計算なしで即座に判定できるため、`wald_quadratic_form`内の
    `ComputationError`ではなく`fit()`冒頭の`ValidationError`で弾く（mroz
    `hours`クラスターケースがこの経路。`G<q`側はOLSの同名テストで確認）。
    """
    df = with_cluster_groups(censored_dataset, 2, col="cluster")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=2,
        n_slopes=2,
        min_clusters=3,
    ):
        Tobit(
            df,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(cov_type="cluster", cluster="cluster"),
        ).fit()


def test_mroz_hours_cluster_cov_type_raises_validation_error():
    """実データでの`G <= q`境界の顕在化ケース。

    Wooldridge mroz `hours` Tobit（Wooldridge Example 17.2、RHS 7変数 → q=7）を
    `cluster="city"`（都市部居住ダミー、G=2）で推定すると`G=2 <= q=7`。
    `rank(Ŝ) <= G-1 = 1`のため全体Wald検定の`7×7`部分行列が構造的に特異になり、
    `fit()`冒頭のバリデーションが`ValidationError`
    （`CommonError::InsufficientClustersForInference`）で弾く
    （参照実装Rの`linearHypothesis`相当も同データで計算不能）。
    """
    from _constants import MROZ_X
    from _helpers import load_wooldridge_dataset

    mroz = load_wooldridge_dataset("mroz")
    options = TobitOptions(cov_type="cluster", cluster="city", lower=0.0)
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=2,
        n_slopes=len(MROZ_X),
        min_clusters=len(MROZ_X) + 1,
    ):
        Tobit(mroz, y="hours", x=MROZ_X, options=options).fit()


def test_cluster_without_col_raises(censored_dataset):
    """`cov_type="cluster"`なのに`cluster`未指定の場合`ValidationError`
    （OLS/WLS/IV/Logit/Probitと同じ検証、共通化された経路）。
    """
    options = TobitOptions(cov_type="cluster")
    with raises_error(ErrorCode.CLUSTER_REQUIRED, setting="cov_type"):
        Tobit(censored_dataset, y="y", x=["x1", "x2"], options=options).fit()


def test_cluster_nonexistent_column_raises(censored_dataset):
    options = TobitOptions(cov_type="cluster", cluster="does_not_exist")
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="cluster",
        data_argument="data",
    ):
        Tobit(censored_dataset, y="y", x=["x1", "x2"], options=options).fit()


def test_cluster_with_null_raises(censored_dataset):
    """`cluster` に null（欠損）が含まれる場合 `ValidationError`
    （`extract_group_key_column` の null チェック）。"""
    n = censored_dataset.height
    groups = [None] + [str(i % 5) for i in range(n - 1)]
    df = censored_dataset.with_columns(pl.Series("grp", groups, dtype=pl.Utf8))
    options = TobitOptions(cov_type="cluster", cluster="grp")
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="grp",
        count=1,
        argument="cluster",
        data_argument="data",
    ):
        Tobit(df, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_cluster_unused_by_cov_type_raises(censored_dataset, cov_type):
    """`cov_type="cluster"`以外で`cluster`が指定されたら黙って無視せず
    `ValidationError`。
    """
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="cluster",
        condition='cov_type="cluster"',
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(cov_type=cov_type, cluster="cluster"),
        ).fit()


# ── ValidationError（marginal_effects()） ─────────────────────────────


def test_marginal_effects_unknown_at_raises(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="at",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_AT,
    ):
        res.marginal_effects(at="bogus")


def test_marginal_effects_unknown_target_raises(censored_dataset):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="target",
        value="bogus",
        allowed=msgs.ALLOWED_MARGINAL_EFFECTS_TARGET,
    ):
        res.marginal_effects(target="bogus")


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_marginal_effects_confidence_level_out_of_range_raises(
    censored_dataset, confidence_level
):
    res = Tobit(censored_dataset, y="y", x=["x1", "x2"]).fit()
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        res.marginal_effects(confidence_level=confidence_level)


# ── ComputationError ──────────────────────────────────────────────────


def _narrow_interval_dataset(n_interior: int) -> pl.DataFrame:
    """ほぼ全観測が下限0・上限1に打ち切られたデータ（内側は`n_interior`件だけ）。
    `[0, 1]`で両側打ち切りにすると`sigma`が区間幅の100倍近く以上に推定され、
    非打ち切り区間が`sigma`に比べて極端に狭くなる。"""
    n = 2000
    x = [((i * 7919) % 1009) / 1009 for i in range(n)]
    y = [
        0.5 if i < n_interior else (0.0 if i % 2 == 0 else 1.0)
        for i in range(n)
    ]
    return pl.DataFrame({"y": y, "x1": x})


def test_expected_uncensored_raises_computation_error_for_narrow_interval():
    """非打ち切り区間が`sigma`の1%未満（`sigma`が区間幅の100倍超）だと
    `expected_uncensored`は数値的に信頼できない（`W`で割る量が桁落ち）ため、
    `predict`・`augment`・`marginal_effects`が`ComputationError`
    （`UNCENSORED_INTERVAL_TOO_NARROW`）になる。他の
    3つのtargetは同じ当てはめで通常どおり計算できる（エラーは固有）。
    `new_data`付きの`predict`も同様。"""
    data = _narrow_interval_dataset(n_interior=5)
    res = Tobit(
        data, y="y", x=["x1"], options=TobitOptions(lower=0.0, upper=1.0)
    ).fit()
    assert 1.0 / res.sigma < 0.01
    expected = {
        "lower": 0.0,
        "upper": 1.0,
        # エラーの`params`は当てはめた`sigma`そのもの（同じ値を渡す）。
        "sigma": res.sigma,
    }
    new_data = pl.DataFrame({"x1": [0.2, 0.8]})

    with raises_error(ErrorCode.UNCENSORED_INTERVAL_TOO_NARROW, **expected):
        res.predict(target="expected_uncensored")
    with raises_error(ErrorCode.UNCENSORED_INTERVAL_TOO_NARROW, **expected):
        res.predict(target="expected_uncensored", new_data=new_data)
    with raises_error(ErrorCode.UNCENSORED_INTERVAL_TOO_NARROW, **expected):
        res.augment(target="expected_uncensored")
    with raises_error(ErrorCode.UNCENSORED_INTERVAL_TOO_NARROW, **expected):
        res.marginal_effects(target="expected_uncensored")

    for target in ["expected_latent", "expected_observed", "prob_uncensored"]:
        assert len(res.predict(target=target).to_list()) == data.height
        assert (
            len(res.predict(target=target, new_data=new_data).to_list()) == 2
        )
        assert res.augment(target=target).height == data.height
        assert len(res.marginal_effects(target=target)) == 1


def test_expected_uncensored_is_computed_when_the_interval_is_wide_enough():
    """境界の内側（`sigma`が区間幅の100倍未満）では同じ構成でも`expected_uncensored`
    が計算でき、値は非打ち切り区間`[0, 1]`に収まる。"""
    data = _narrow_interval_dataset(n_interior=20)
    res = Tobit(
        data, y="y", x=["x1"], options=TobitOptions(lower=0.0, upper=1.0)
    ).fit()
    assert 1.0 / res.sigma >= 0.01
    predicted = res.predict(target="expected_uncensored").to_list()
    assert all(0.0 <= value <= 1.0 for value in predicted)
    assert len(res.marginal_effects(target="expected_uncensored")) == 1


def test_perfect_multicollinearity_raises_computation_error():
    """完全な多重共線性は数値比較の対象外（`testing-policy.md`「テストの3系統」）。
    想定エラー（`ComputationError`の`DESIGN_MATRIX_SINGULAR`）が発生する
    ことのみを確認する。OLS/WLS/Logit と同じく凍結 CSV
    （`tobit_perfect_multicollinearity.csv`、`x3 = 2·x1 + 3·x2`）を使う。

    Logit とは異なり、Tobit は設計行列の QR 分解（直交座標）でのランク判定が `solver` に
    関わらず常に最初に実行されるため、完全な多重共線性は常にこの経路で検出される
    （`solver` を parametrize する必要が無い、`docs/spec/tobit-spec.md` 3.2節参照）。
    """
    df = pl.read_csv(DATA_DIR / "tobit_perfect_multicollinearity.csv")
    lower, upper = _TOBIT_CENSORING_BOUNDS["perfect_multicollinearity"]
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR):
        Tobit(
            df,
            y="y",
            x=["x1", "x2", "x3"],
            options=TobitOptions(lower=lower, upper=upper),
        ).fit()


@pytest.mark.parametrize("cov_type", NON_CLUSTER_COV_TYPES)
def test_scale_variance_is_invariant_to_the_units(cov_type):
    """変数間のスケールが極端に異なる設計行列（x1 を `*1e6`、x2 を `*1e-3`）でも失敗せず、
    単位を揃えたデータと同じ全体 Wald 統計量・p 値になり、係数と標準誤差は列の倍率に従う。
    Tobit の全体 Wald 検定は OLS の F 検定と二次形式（`wald_quadratic_form`）を共有し、
    相関スケール化した部分行列で判定するため、classical を含む全 cov_type で単位に依らない。
    """
    df = pl.read_csv(DATA_DIR / "tobit_scale_variance.csv")
    lower, upper = _TOBIT_CENSORING_BOUNDS["scale_variance"]
    options = TobitOptions(cov_type=cov_type, lower=lower, upper=upper)
    assert_unit_change_invariant(
        lambda d: Tobit(d, y="y", x=["x1", "x2", "x3"], options=options).fit(),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("wald_statistic", "wald_p_value"),
    )


def test_non_convergence_raises_computation_error_with_tiny_max_iter(
    censored_dataset,
):
    with raises_error(
        ErrorCode.NOT_CONVERGED, n_iter=1, iter_option="max_iter"
    ):
        Tobit(
            censored_dataset,
            y="y",
            x=["x1", "x2"],
            options=TobitOptions(max_iter=1),
        ).fit()


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_large_true_coefficient_dgp_converges_and_recovers_truth(solver):
    """大きい真の係数（`x1`の係数=100）でもノイズがあれば識別可能で、真値を回復する
    回帰テスト。

    DGPは`y* = 100·x1 + 0.5·x2 + N(0,1)`（n=200、左打ち切り約52%）。`y`の標準偏差が
    約65と大きく、`y`のスケールだけを根拠にした分離判定だと真の分離と取り違える。
    Newton/BFGS/LBFGSのいずれでも`x1≈100`・`σ≈1`（真値`β1=100`, `σ=1`）で収束する。

    真の（準完全）分離が`ComputationError`になることは
    `test_true_separation_noise_free_dgp_raises_computation_error`で検証する。
    """
    df = censored_separation_dataset(noise_sd=1.0)

    res = Tobit(
        df, y="y", x=["x1", "x2"], options=TobitOptions(solver=solver)
    ).fit()

    # これはリファレンス数値照合ではなく分離誤検知に対する回帰テスト。参照値（真値）との
    # 差の許容幅が`TOLERANCES`の「リファレンスとの実測の最大差＋マージン」ではなく、
    # 回復を判定するバウンドなので、`assert_close`ではなく明示的な`abs`・範囲比較で書く。
    # 許容幅は「真値を回復し、
    # かつσ→0退化に倒れていない」ことだけを担保する緩いバンド。実測は（既定solverで）
    # x1≈99.91・x2≈0.52・const≈0.15・σ≈0.94だが、将来の
    # ソルバー変更でのメソッド間変動を吸収するためマージンを広く取る。σの下限0.5は
    # 「(準)分離で σ→0 へ退化していない」ことの実質的なガード。
    assert res.converged
    assert abs(res.params["x1"] - 100.0) < 2.0
    assert abs(res.params["x2"] - 0.5) < 0.5
    assert abs(res.params["const"]) < 5.0
    assert 0.5 < res.sigma < 2.0


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_true_separation_noise_free_dgp_raises_computation_error(solver):
    """ノイズを除いた完全分離DGP（`y* = 100·x1 + 0.5·x2`）は`LIKELIHOOD_UNBOUNDED`。

    Tobitの「真の」分離は、Logit/Probitのように係数が±∞へ発散するのではなく
    `σ→0`退化として現れる。非打ち切り観測を厳密に当てはめる係数があり、打ち切り観測が
    それと矛盾しないので、尤度は非有界。最適化の前に全solverで同じエラーにする
    （以前は`NOT_CONVERGED`）。打ち切りの有無の分離（`CENSORING_SEPARATION_DETECTED`）
    ではない（`test_quasi_separation_on_censored_rows_raises_for_every_solver`）。

    **全件打ち切りとの棲み分け**: 非打ち切り観測が1件も無い（全観測が境界値
    ちょうど）ケースは`validate_has_uncensored_observations`が
    `ValidationError`（`NoUncensoredObservations`）で先に弾く
    （`test_no_uncensored_observations_raises`）。
    """
    df = censored_separation_dataset(noise_sd=0.0)

    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(
            df, y="y", x=["x1", "x2"], options=TobitOptions(solver=solver)
        ).fit()


def test_exact_fit_with_few_uncensored_rows_raises_likelihood_unbounded():
    """非打ち切りが`k`件で厳密に当てはまり、打ち切り行が矛盾しない（`y=7-3x`）。"""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 1.0, 0.0, 0.0]})
    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(df, y="y", x=["x"], options=TobitOptions()).fit()


def test_exact_fit_contradicted_by_a_censored_row_is_estimated():
    """同じ形でも、厳密な当てはまり（`y=4-x`）が打ち切り行（x=3で1>0）と矛盾すれば推定できる。"""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [3.0, 2.0, 0.0, 0.0]})
    res = Tobit(df, y="y", x=["x"], options=TobitOptions()).fit()
    assert res.converged


_EXACT_FIT_DF = pl.DataFrame(
    {"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 1.0, 0.0, 0.0]}
)


@pytest.mark.parametrize(
    "options",
    [
        TobitOptions(cov_type="classical"),
        TobitOptions(cov_type="hc0"),
        TobitOptions(cov_type="hc0", solver="bfgs"),
        TobitOptions(cov_type="hc0", solver="lbfgs"),
    ],
)
def test_exact_fit_is_reported_for_every_solver_and_cov_type(options):
    """退化の判定は最適化の前で、`solver`・`cov_type`によらない。"""
    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(_EXACT_FIT_DF, y="y", x=["x"], options=options).fit()


def test_exact_fit_with_n_equal_k_plus_1_precedes_the_cov_type_check():
    """`hc1`は`n<=k+1`（総パラメータ数）を`INSUFFICIENT_OBSERVATIONS`で先に弾く（退化の判定より前）。"""
    with raises_error(ErrorCode.INSUFFICIENT_OBSERVATIONS, n_obs=3, n_params=3):
        Tobit(
            pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 0.0, 0.0]}),
            y="y",
            x=["x"],
            options=TobitOptions(cov_type="hc1"),
        ).fit()


def test_exact_fit_is_reported_for_an_upper_bound_only():
    df = _EXACT_FIT_DF.with_columns(y=-pl.col("y"))
    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(
            df, y="y", x=["x"], options=TobitOptions(lower=None, upper=0.0)
        ).fit()


@pytest.mark.parametrize("offset", [0.0, 1.0e3, 1.0e5, 1.0e9])
def test_exact_fit_is_reported_with_a_large_offset_and_a_nonzero_bound(offset):
    """`y`の平均が標準偏差に比べて桁違いに大きくても判定は変わらない。"""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [offset + 3.0, offset + 1.0, offset, offset],
        }
    )
    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(
            df, y="y", x=["x"], options=TobitOptions(lower=offset)
        ).fit()


def test_exact_fit_is_reported_without_an_intercept():
    df = pl.DataFrame(
        {"x": [-1.0, -2.0, 3.0, 4.0], "y": [1.0, 2.0, 0.0, 0.0]}
    )
    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(
            df,
            y="y",
            x=["x"],
            options=TobitOptions(include_intercept=False),
        ).fit()


def test_exact_fit_without_raising_stops_at_the_covariance_with_the_same_code():
    """`raise_on_non_convergence=False`でも、発散した点で共分散が作れず原因のコードで止まる。"""
    with raises_error(ErrorCode.LIKELIHOOD_UNBOUNDED):
        Tobit(
            _EXACT_FIT_DF,
            y="y",
            x=["x"],
            options=TobitOptions(raise_on_non_convergence=False),
        ).fit()


@pytest.mark.parametrize("noise", [1.0e-1, 1.0e-3, 1.0e-5])
def test_small_noise_beyond_the_rank_is_not_an_exact_fit(noise):
    """非打ち切り4件が直線の上（`y=9-2x`）でも、1件が`noise`ずれていれば有界で推定できる。"""
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [7.0, 5.0, 3.0, 1.0 + noise, 0.0, 0.0],
        }
    )
    res = Tobit(df, y="y", x=["x"]).fit()
    assert res.sigma > 0.0


def _dummy_on_part_of_censored_rows() -> pl.DataFrame:
    """ダミー`d`が下限に打ち切られた行の一部だけで1になるデータ（準完全分離）。

    `d`の係数を-∞へ動かすと対数尤度が増え続け、有限の最尤推定量は存在しない。
    """
    rng = random.Random(1)
    n = 200
    x = [rng.gauss(0, 1) for _ in range(n)]
    y = [max(0.0, 0.5 + v + rng.gauss(0, 1)) for v in x]
    d = [float(v == 0 and rng.random() < 0.5) for v in y]
    return pl.DataFrame({"y": y, "x": x, "d": d})


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_quasi_separation_on_censored_rows_raises_for_every_solver(solver):
    """打ち切りの有無が説明変数で準完全に分離するデータは、全solverで
    `CENSORING_SEPARATION_DETECTED`（`ComputationError`）。

    以前は`newton`が`d`の係数-5.8・標準誤差約960で`converged=True`と報告し、
    `bfgs`/`lbfgs`は原因の分からない`NOT_CONVERGED`だった。判定は最適化の前に行う。
    """
    df = _dummy_on_part_of_censored_rows()

    with raises_error(ErrorCode.CENSORING_SEPARATION_DETECTED):
        Tobit(
            df, y="y", x=["x", "d"], options=TobitOptions(solver=solver)
        ).fit()


def test_quasi_separation_on_censored_rows_returns_unconverged_when_not_raising():
    """`raise_on_non_convergence=False`なら、分離でも結果を返し`converged=False`。"""
    df = _dummy_on_part_of_censored_rows()

    res = Tobit(
        df,
        y="y",
        x=["x", "d"],
        options=TobitOptions(raise_on_non_convergence=False),
    ).fit()

    assert res.converged is False


def test_dummy_on_both_censored_and_uncensored_rows_is_not_separated():
    """ダミーが非打ち切りの行にもあれば`θ_d=0`が強いられ、分離しない。"""
    df = _dummy_on_part_of_censored_rows().with_columns(
        d=pl.when(pl.col("y") > 0)
        .then((pl.int_range(pl.len()) % 5 == 0).cast(pl.Float64))
        .otherwise(pl.col("d"))
    )

    res = Tobit(df, y="y", x=["x", "d"]).fit()

    assert res.converged is True


def _separation_exists(
    df: pl.DataFrame, cols: list[str], lower: float | None, upper: float | None
) -> bool:
    """scipyの線形計画で、打ち切りの有無の分離方向が存在するかを独立に判定する。

    `θ`で非打ち切りは`x'θ=0`、下限は`x'θ<=0`、上限は`x'θ>=0`、`|θ_j|<=1`のもとで、
    打ち切り行の`s·x'θ`の和（`s`は下限で-1、上限で+1）を最大化し、正なら分離。
    """
    x = np.column_stack(
        [np.ones(df.height)] + [df[c].to_numpy() for c in cols]
    )
    y = df["y"].to_numpy()
    sign = np.zeros(df.height)
    if lower is not None:
        sign[y == lower] = -1.0
    if upper is not None:
        sign[y == upper] = 1.0
    free = sign == 0.0
    res = linprog(
        -(sign[:, None] * x).sum(axis=0),
        A_ub=-(sign[~free, None] * x[~free]),
        b_ub=np.zeros(int((~free).sum())),
        A_eq=x[free],
        b_eq=np.zeros(int(free.sum())),
        bounds=[(-1.0, 1.0)] * x.shape[1],
        method="highs",
    )
    return bool(res.status == 0 and -res.fun > 1e-7)


def _random_censored_dataset(seed: int) -> pl.DataFrame:
    """2つのダミーを持つ小標本（下限0・上限2で両側打ち切り）。"""
    rng = np.random.default_rng(seed)
    n = 40
    x = rng.normal(size=n)
    y = np.clip(0.3 + 0.8 * x + rng.normal(size=n), 0.0, 2.0)
    # ダミーは打ち切りの行に偏らせ、内部の行にも稀に置く（分離する・しないが混ざる）。
    censored = (y == 0.0) | (y == 2.0)
    d1 = (rng.random(n) < np.where(censored, 0.5, 0.02)).astype(float)
    d2 = (rng.random(n) < np.where(censored, 0.4, 0.02)).astype(float)
    return pl.DataFrame({"y": y, "x": x, "d1": d1, "d2": d2})


@pytest.mark.parametrize("seed", range(60))
def test_separation_verdict_matches_an_independent_linear_program(seed):
    """検出の有無が、scipyのLPによる独立な判定と、両側打ち切りの小標本で一致する。

    分離なら`CENSORING_SEPARATION_DETECTED`、そうでなければ収束して返る。ダミーが
    下限の行だけ・上限の行だけ・両方・内部の行にもある場合が乱数で混ざる。
    """
    df = _random_censored_dataset(seed)
    cols = ["x", "d1", "d2"]
    options = TobitOptions(lower=0.0, upper=2.0)

    if _separation_exists(df, cols, 0.0, 2.0):
        with raises_error(ErrorCode.CENSORING_SEPARATION_DETECTED):
            Tobit(df, y="y", x=cols, options=options).fit()
    else:
        assert Tobit(df, y="y", x=cols, options=options).fit().converged


def test_separation_is_detected_for_an_upper_bound_only():
    """上限だけの打ち切り（`lower=None`）でも、上限の行の一部だけのダミーを検出する。"""
    df = _dummy_on_part_of_censored_rows().with_columns(y=-pl.col("y"))

    with raises_error(ErrorCode.CENSORING_SEPARATION_DETECTED):
        Tobit(
            df,
            y="y",
            x=["x", "d"],
            options=TobitOptions(lower=None, upper=0.0),
        ).fit()


def test_separation_is_detected_with_two_sided_censoring():
    """両側打ち切りで、下限の行の一部だけのダミーを検出する。"""
    df = _dummy_on_part_of_censored_rows().with_columns(
        y=pl.col("y").clip(upper_bound=2.0)
    )

    with raises_error(ErrorCode.CENSORING_SEPARATION_DETECTED):
        Tobit(
            df,
            y="y",
            x=["x", "d"],
            options=TobitOptions(lower=0.0, upper=2.0),
        ).fit()


def test_dummy_on_lower_and_upper_censored_rows_is_not_separated():
    """同じダミーが下限と上限の両方の行にあると、`θ_d`の符号が衝突して分離しない。"""
    base = _dummy_on_part_of_censored_rows()
    df = base.with_columns(y=pl.col("y").clip(upper_bound=2.0)).with_columns(
        d=pl.when(pl.col("y") == 2.0).then(1.0).otherwise(pl.col("d"))
    )
    assert (df.filter(pl.col("y") == 2.0)["d"] == 1.0).all()
    assert (df.filter(pl.col("y") == 0.0)["d"] == 1.0).any()

    res = Tobit(
        df, y="y", x=["x", "d"], options=TobitOptions(lower=0.0, upper=2.0)
    ).fit()

    assert res.converged is True


@pytest.mark.parametrize("cov_type", ["classical", "hc0", "hc1"])
def test_separated_fit_without_raising_reports_unconverged_for_every_cov_type(
    cov_type,
):
    """`raise_on_non_convergence=False`なら、どの`cov_type`でも推定結果を返し`converged=False`。"""
    df = _dummy_on_part_of_censored_rows()

    res = Tobit(
        df,
        y="y",
        x=["x", "d"],
        options=TobitOptions(
            raise_on_non_convergence=False, cov_type=cov_type
        ),
    ).fit()

    assert res.converged is False
    assert math.isfinite(res.params["x"])


def test_separation_is_reported_when_opg_cannot_be_computed_without_raising():
    """`cov_type="opg"`では、発散した点でOPG行列が特異になり共分散を作れない。
    `raise_on_non_convergence=False`でも、原因の分離を`CENSORING_SEPARATION_DETECTED`で
    知らせる（`MATRIX_NEAR_SINGULAR`にしない）。
    """
    df = _dummy_on_part_of_censored_rows()

    with raises_error(ErrorCode.CENSORING_SEPARATION_DETECTED):
        Tobit(
            df,
            y="y",
            x=["x", "d"],
            options=TobitOptions(
                raise_on_non_convergence=False, cov_type="opg"
            ),
        ).fit()


def test_quasi_separation_tiny_noise_converges_to_true_values():
    """境界レジーム（軽度の準完全分離＋ごく小さいノイズ）が、
    `raise_on_non_convergence`の値によらず`converged=True`で真値にほぼ完全一致
    することを固定する（`y* = 100·x1 + 0.5·x2 + N(0, 0.001)`に対し
    `x1≈99.9999`, `x2≈0.4998`, `σ≈0.00094`）。

    回帰ガード: `censored_contribution`（`engine/src/nonlinear/tobit/problem.rs`）の
    Hessian項`A(u)=λ(u+λ)`の計算でクランプ済み`λ`と生の`zeta`を混在させると、
    `|zeta|>U_CLAMP`の領域で`A(u)`が負になってHessianの正定値性が崩れ、
    Newtonが`max_iter`まで収束しない（Probitの`ProbitProblem`と同型）。
    打ち切り境界付近の`zeta`は`U_CLAMP`を超えやすいため、この境界レジームが
    その影響を受ける。
    """
    df = censored_separation_dataset(noise_sd=0.001, seed=7)

    res = Tobit(df, y="y", x=["x1", "x2"]).fit()

    assert res.converged is True
    # リファレンス数値照合ではなく、DGPの真値の回復バウンド（`assert_close`を使わない理由は
    # 上のテストのコメント参照）。ノイズが極小（0.001）なので真値からの差は数値最適化の
    # 精度で決まり、`x`の係数は真値±0.01、σ（真値0.001、実測≈0.00094）は0より大きく
    # 真値の2倍未満に収まることを固定する。
    assert abs(res.params["x1"] - 100.0) < 0.01
    assert abs(res.params["x2"] - 0.5) < 0.01
    assert abs(res.sigma - 0.001) < 0.001


def test_many_regressors_no_false_separation():
    """説明変数を15本に増やしても、健全なDGPで偽の分離判定無しに収束する。

    当時あったノルム基準の分離ヒューリスティックは、多変量モデルで標準化パラメータの
    ノルムが`√k`オーダーで増え偽陽性が再発しうる懸念があった（Tobitでは係数由来でも
    ノルムが増える）。Tobitは分離検出を呼ばないため、ここで`ComputationError`に
    なってはいけない。`TobitScaling`が設計行列を列標準化・平均センタリングして
    ノルムを抑える回帰ガードでもある。
    """
    rng = np.random.default_rng(3)
    n = 400
    k = 15
    x = rng.normal(0.0, 1.0, size=(n, k))
    betas = np.where(np.arange(k) % 2 == 0, 1.0, -0.7)
    y_star = 2.0 + x @ betas + rng.normal(0.0, 1.5, size=n)
    df = pl.DataFrame(
        {"y": np.maximum(y_star, 0.0)} | {f"x{j}": x[:, j] for j in range(k)}
    )

    res = Tobit(df, y="y", x=[f"x{j}" for j in range(k)]).fit()

    assert res.converged
    # リファレンス数値照合ではなく、DGPの真値の回復バウンド（`assert_close`を使わない理由は
    # `test_large_true_coefficient_dgp_converges_and_recovers_truth`のコメント参照）。
    # 代表的な係数（x0の真値1.0、x1の真値-0.7）が真値の近傍にあり、σが真値1.5の近傍に
    # あること。厳密照合は数値テストの領分。
    assert abs(res.params["x0"] - 1.0) < 0.5
    assert abs(res.params["x1"] - (-0.7)) < 0.5
    assert 1.0 < res.sigma < 2.0


def test_mroz_hours_raw_scale_converges_without_false_separation():
    """実データ（Wooldridge mroz `hours`、生スケール）で偽の分離判定無しに
    収束する（当時あったノルム基準の分離ヒューリスティック誤発火の実データ回帰）。

    `hours`（0〜4950、左打ち切り約43%）を Example 17.2 の RHS 7変数で推定する。
    `y`の標準偏差が大きく（σ̂≈1122）、修正前は標準化パラメータノルムが
    閾値100を超え`ComputationError`になっていた。R `AER::tobit`（survreg）との
    厳密な数値照合は別テストの領分。ここでは「生スケールでも
    収束し、教科書的な係数（`educ`≈80）を返す」ことのみ確認する。
    """
    from _constants import MROZ_X
    from _helpers import load_wooldridge_dataset

    mroz = load_wooldridge_dataset("mroz")
    res = Tobit(
        mroz, y="hours", x=MROZ_X, options=TobitOptions(lower=0.0)
    ).fit()

    assert res.converged
    assert res.n_obs == 753
    # リファレンス数値照合ではなく、教科書の水準（Wooldridge Example 17.2のeducの係数
    # ≈ 80.6）の近傍にあることのバウンド（`assert_close`を使わない理由は
    # `test_large_true_coefficient_dgp_converges_and_recovers_truth`のコメント参照）。
    assert abs(res.params["educ"] - 80.6) < 5.0
    assert 1000.0 < res.sigma < 1250.0


@pytest.mark.parametrize("solver", MLE_SOLVERS)
@pytest.mark.parametrize("cov_type", MLE_COV_TYPES)
def test_truncated_point_returns_unconverged_result_for_every_solver(
    solver, cov_type
):
    """`max_iter=1`・`raise_on_non_convergence=False`で、重く打ち切られた
    データ（85%が左打ち切り）の打ち切り点でも、全solver・全`cov_type`で未収束の結果を返し、
    標準誤差は有限値になる。newton（LM減衰で凹な領域に留まる）・bfgs・lbfgs（初期点のHessianが
    正定値なら厳密な逆行列から出発し、1手目がNewtonステップと一致）が同じ振る舞いになる。
    かつてlbfgsは初期点のHessianを使わず1手目が勾配方向だったため、凹でない領域に着地して
    Hessianの逆行列を使う`cov_type`が`ComputationError`（`SingularHessian`）になっていた。
    """
    kwargs = {"cluster": "g"} if cov_type == "cluster" else {}
    res = Tobit(
        heavily_censored_tobit_dataset(),
        y="y",
        x=["x1", "x2"],
        options=TobitOptions(
            solver=solver,
            cov_type=cov_type,
            lower=0.0,
            max_iter=1,
            tol=1e-12,
            raise_on_non_convergence=False,
            **kwargs,
        ),
    ).fit()
    assert res.converged is False
    for name, se in res.std_errors.items():
        assert math.isfinite(se), f"std_errors[{name}]={se} is not finite"
