"""WLS の入力・オプションのバリデーション（`ValidationError` パス）の検証。

重み列固有の検証（欠損・非正・NaN・`y`/`x` との衝突）と、OLS と共通化された
経路の検証（cov_type・cluster・confidence_level・hac_bandwidth 等）。想定した例外
クラスが送出されることのみを確認する（`.claude/rules/testing-policy.md`
「テストの3系統」）。成功パスの構造・API は `test_wls_api.py`、主リファレンス
との数値照合は `test_wls_reference.py`、R クロスチェックは
`test_wls_crosscheck.py`。
"""

from __future__ import annotations

import _error_expectations as msgs
import pandas as pd
import polars as pl
import pytest
from _assertions import assert_unit_change_invariant
from _constants import DATA_DIR
from _error_expectations import escaped
from _errors import approx_param, raises_error
from _hac_helpers import (
    ROW_TIME,
    TIED_TIME_COLUMNS,
    hac_time_for,
    with_row_time,
)
from _helpers import name_collision_frame, with_cluster_groups
from econometricsmodels import (
    WLS,
    ErrorCode,
    WLSOptions,
)

from benchmark.linear.constants import COV_TYPES

# ── ValidationError（入力データ: 重み列） ─────────────────────────────


def test_missing_weight_column_raises(dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="weight",
        data_argument="data",
    ):
        WLS(dataset, y="y", x=["x1", "x2"], weight="nonexistent").fit()


def test_weight_empty_string_raises(unit_weight_dataset):
    """`weight`に空文字列を渡した場合も、`y`と同じ「列が存在しない」経路の
    `ValidationError`になる（空文字列は存在しない列名の一種）。
    """
    df = unit_weight_dataset
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="",
        argument="weight",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="").fit()


def test_weight_equals_y_raises(dataset):
    """`weight`に`y`と同じ列名を指定した場合`ValidationError`。"""
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="weight",
        other_argument="y",
    ):
        WLS(dataset, y="y", x=["x1", "x2"], weight="y").fit()


def test_y_in_x_is_reported_before_weight_equals_y(dataset):
    """`y`が`x`にもあり、`weight`も`y`のときは、`y`と`x`の重複が先に報告される。"""
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="x",
    ):
        WLS(dataset, y="y", x=["y", "x1"], weight="y").fit()


def test_weight_in_x_succeeds(dataset):
    """`weight`と同じ列を`x`にも含めても成功する（許容に変更）。

    重みに使った列を説明変数としても含める実務上の利用例（例: 人口規模で
    重み付けしつつ人口規模自体を説明変数として含める）を許容するための緩和。
    定数の重みだと`include_intercept=True`の既定の切片列と衝突し完全な
    多重共線性になるため、分散のある列を重みに使う。数値の妥当性は
    `test_wls_reference.py::test_weight_in_x_matches_statsmodels`で確認し、
    ここでは`ValidationError`にならないことのみを確認する。
    """
    df = dataset.with_columns((pl.col("x1").abs() + 1.0).alias("weight"))
    res = WLS(df, y="y", x=["x1", "x2", "weight"], weight="weight").fit()
    assert "weight" in res.param_names


@pytest.mark.parametrize("bad_weight", [0.0, -1.0])
def test_non_positive_weight_raises(dataset, bad_weight):
    """重みに0以下の値が含まれる場合`ValidationError`（analytic weightとして不正）。"""
    n = dataset.height
    weight = [1.0] * (n - 1) + [bad_weight]
    df = dataset.with_columns(pl.Series("weight", weight))
    with raises_error(
        ErrorCode.WEIGHT_NOT_POSITIVE,
        column="weight",
        argument="weight",
        data_argument="data",
        row=n - 1,
        value=bad_weight,
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()


def test_nan_weight_raises(dataset):
    """重みにNaNが含まれる場合`ValidationError`。"""
    n = dataset.height
    weight = [1.0] * (n - 1) + [float("nan")]
    df = dataset.with_columns(pl.Series("weight", weight))
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="weight",
        value=approx_param(float("nan")),
        row=n - 1,
        argument="weight",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()


def test_null_weight_raises(dataset):
    """重みに欠損値（null）が含まれる場合`ValidationError`。"""
    n = dataset.height
    weight: list[float | None] = [1.0] * (n - 1) + [None]
    df = dataset.with_columns(pl.Series("weight", weight))
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="weight",
        count=1,
        argument="weight",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()


# ── ValidationError（入力データ） ─────────────────────────────────────


def test_y_in_x_raises(unit_weight_dataset):
    """`y`と同じ列名が`x`にも含まれる場合`ValidationError`（OLSと同じ検証）。"""
    df = unit_weight_dataset
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="x",
    ):
        WLS(df, y="y", x=["y", "x1"], weight="weight").fit()


def test_duplicate_x_column_raises(unit_weight_dataset):
    """`x`に同じ列名が重複して含まれる場合`ValidationError`（OLSと同じ検証）。"""
    df = unit_weight_dataset
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x1", argument="x"
    ):
        WLS(df, y="y", x=["x1", "x1"], weight="weight").fit()


def test_const_collision_with_include_intercept_raises():
    """`include_intercept=True`のとき`x`に`"const"`を含めると`ValidationError`。"""
    df = name_collision_frame([1.0, 2.0, 3.0]).with_columns(
        pl.lit(1.0).alias("weight")
    )
    with raises_error(ErrorCode.INTERCEPT_NAME_COLLISION, argument="x"):
        WLS(df, y="y", x=["const"], weight="weight").fit()


def test_empty_x_raises(unit_weight_dataset):
    """`x`が空リストの場合`ValidationError`（OLSと同じ検証）。"""
    df = unit_weight_dataset
    with raises_error(ErrorCode.ROLE_EMPTY, argument="x"):
        WLS(df, y="y", x=[], weight="weight").fit()


def test_insufficient_observations_raises(unit_weight_dataset):
    """観測数nが説明変数の数k（定数項込み）以下の場合`ValidationError`。"""
    df = unit_weight_dataset.head(2)
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=2,
        n_params=3,
        min_obs=4,
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()


def test_missing_column_raises(unit_weight_dataset):
    """`y`/`x`に存在しない列名を指定した場合`ValidationError`
    （`weight`列自体の検証は`test_missing_weight_column_raises`が対象、
    OLSと同じ検証）。
    """
    df = unit_weight_dataset
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="x",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "nonexistent"], weight="weight").fit()


def test_missing_y_column_raises(unit_weight_dataset):
    """`y`に存在しない列名を指定した場合`ValidationError`（`x`側の
    `test_missing_column_raises`と対称）。
    """
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="y",
        data_argument="data",
    ):
        WLS(
            unit_weight_dataset,
            y="nonexistent",
            x=["x1", "x2"],
            weight="weight",
        ).fit()


def test_data_not_polars_raises(unit_weight_dataset):
    """`data`/`new_data`にpolars以外のDataFrame（pandas等）を渡すと、内部実装
    （`pyo3-polars`の`get_columns`呼び出し）が漏れた`AttributeError`ではなく
    `TypeError`になること（`test_ols_validation.py`と同じ検証）。
    """
    bad = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "x1": [1.0, 2.0, 3.0],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="data",
        ),
    ):
        WLS(bad, y="y", x=["x1"], weight="weight").fit()

    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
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


def test_y_empty_string_raises(unit_weight_dataset):
    """`y`に空文字列を渡した場合`ValidationError`（OLSと同じ検証、
    `test_ols_validation.py::test_y_empty_string_raises`参照）。
    """
    df = unit_weight_dataset
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="",
        argument="y",
        data_argument="data",
    ):
        WLS(df, y="", x=["x1", "x2"], weight="weight").fit()


def test_null_values_raise():
    """`y`/`x`に欠損値が含まれる場合`ValidationError`（OLSと同じ検証、
    `weight`列自体の欠損値検証は`test_null_weight_raises`が対象）。
    """
    df_y = pl.DataFrame(
        {"y": [1.0, None, 3.0], "x1": [1.0, 2.0, 3.0], "weight": [1.0] * 3}
    )
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="y",
        count=1,
        argument="y",
        data_argument="data",
    ):
        WLS(df_y, y="y", x=["x1"], weight="weight").fit()

    df_x = pl.DataFrame(
        {"y": [1.0, 2.0, 3.0], "x1": [1.0, None, 3.0], "weight": [1.0] * 3}
    )
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="x1",
        count=1,
        argument="x",
        data_argument="data",
    ):
        WLS(df_x, y="y", x=["x1"], weight="weight").fit()


def test_non_finite_values_raise():
    """`y`/`x`にNaN・無限大が含まれる場合`ValidationError`
    （OLSと同じ検証、`test_ols_validation.py::test_non_finite_values_raise`
    参照。`weight`列自体のNaN検証は`test_nan_weight_raises`が対象）。
    """
    df_y_nan = pl.DataFrame(
        {
            "y": [1.0, float("nan"), 3.0],
            "x1": [1.0, 2.0, 3.0],
            "weight": [1.0] * 3,
        }
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value=approx_param(float("nan")),
        row=1,
        argument="y",
        data_argument="data",
    ):
        WLS(df_y_nan, y="y", x=["x1"], weight="weight").fit()

    df_y_inf = pl.DataFrame(
        {
            "y": [1.0, float("inf"), 3.0],
            "x1": [1.0, 2.0, 3.0],
            "weight": [1.0] * 3,
        }
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value="inf",
        row=1,
        argument="y",
        data_argument="data",
    ):
        WLS(df_y_inf, y="y", x=["x1"], weight="weight").fit()

    df_x_nan = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "x1": [1.0, float("nan"), 3.0],
            "weight": [1.0] * 3,
        }
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value=approx_param(float("nan")),
        row=1,
        argument="x",
        data_argument="data",
    ):
        WLS(df_x_nan, y="y", x=["x1"], weight="weight").fit()

    df_x_inf = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "x1": [1.0, float("inf"), 3.0],
            "weight": [1.0] * 3,
        }
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value="inf",
        row=1,
        argument="x",
        data_argument="data",
    ):
        WLS(df_x_inf, y="y", x=["x1"], weight="weight").fit()


def test_non_numeric_dtype_raises():
    """`y`が非数値型の場合`ValidationError`（OLSと同じ検証、
    `test_ols_validation.py::test_non_numeric_dtype_raises`参照）。
    """
    df = pl.DataFrame(
        {"y": ["a", "b", "c"], "x1": [1.0, 2.0, 3.0], "weight": [1.0] * 3}
    )
    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="y",
        dtype="String",
        argument="y",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1"], weight="weight").fit()


# ── ValidationError（predict()のnew_data） ────────────────────────────


def test_predict_missing_column_raises(unit_weight_dataset):
    """`predict()`に`x`列が欠けた`new_data`を渡すと`ValidationError`
    （`test_ols_validation.py::test_predict_missing_column_raises`と同じ検証。
    `WLSResult::predict()`もOLSと同じ`extract_f64_column`経路を通ることの
    確認）。
    """
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def test_predict_non_numeric_dtype_raises(unit_weight_dataset):
    """`test_ols_validation.py::test_predict_non_numeric_dtype_raises`と
    同じdtypeのメッセージになる。
    """
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame({"x1": ["a", "b"], "x2": [1.0, 2.0]})

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="x1",
        dtype="String",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def test_predict_null_or_non_finite_values_raise(unit_weight_dataset):
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()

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


def test_augment_column_collision_raises(unit_weight_dataset):
    """元データ（`new_data=None`）・`new_data`のいずれかに既に`"predicted"`列が
    ある場合`ValidationError`（黙って上書きしない）。
    """
    df = unit_weight_dataset
    df_with_predicted = df.with_columns(pl.lit(0.0).alias("predicted"))
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted"):
        WLS(
            df_with_predicted, y="y", x=["x1", "x2"], weight="weight"
        ).fit().augment()

    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame({"x1": [1.0], "x2": [0.5], "predicted": [0.0]})
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted"):
        res.augment(new_data=new_data)


def test_augment_missing_column_raises(unit_weight_dataset):
    """`augment()`も`predict()`と同じ`extract_f64_column`経路を通るため、
    `new_data`に`x`列が欠けていると`ValidationError`。
    """
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.augment(new_data=new_data)


def test_augment_prediction_interval_needs_the_weight_column(
    unit_weight_dataset,
):
    """WLSの予測区間は新規観測の重みが要るので、`new_data`に重み列が無ければ
    `ValidationError`（重み1とみなさない）。信頼区間は重みを使わないので計算できる。
    """
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0], "x2": [0.5, 0.1]})

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="weight",
        argument="weight",
        data_argument="new_data",
    ):
        res.augment(new_data=new_data, interval="prediction")
    assert res.augment(new_data=new_data, interval="confidence").height == 2


@pytest.mark.parametrize("bad_weight", [0.0, -1.0])
def test_augment_prediction_interval_rejects_non_positive_new_weight(
    unit_weight_dataset, bad_weight
):
    """`new_data`の重みが0以下の行があれば`ValidationError`（`WEIGHT_NOT_POSITIVE`。
    `data_argument`は`new_data`）。
    """
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame(
        {"x1": [1.0, 2.0], "x2": [0.5, 0.1], "weight": [1.0, bad_weight]}
    )

    with raises_error(
        ErrorCode.WEIGHT_NOT_POSITIVE,
        column="weight",
        argument="weight",
        data_argument="new_data",
        row=1,
        value=bad_weight,
    ):
        res.augment(new_data=new_data, interval="prediction")


@pytest.mark.parametrize(
    "cov_type", ["hc0", "hc1", "hc2", "hc3", "hac", "cluster"]
)
def test_augment_prediction_interval_needs_classical_cov_type(
    unit_weight_dataset, cov_type
):
    """予測区間は`cov_type="classical"`だけ（OLSと同じ。classical以外の全`cov_type`で拒否する）。"""
    df = with_row_time(unit_weight_dataset)
    options = WLSOptions(
        cov_type=cov_type,
        cluster="cluster" if cov_type == "cluster" else None,
        **hac_time_for(cov_type),
    )
    res = WLS(
        df, y="y", x=["x1", "x2"], weight="weight", options=options
    ).fit()

    with raises_error(
        ErrorCode.PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL,
        cov_type=cov_type,
    ):
        res.augment(interval="prediction")
    assert res.augment(interval="confidence").height == df.height


def test_augment_interval_column_collision_raises(unit_weight_dataset):
    """`interval`を指定したとき、元データ・`new_data`に既に`"lower"`・`"upper"`列があれば
    `ValidationError`（黙って上書きしない）。`interval`を指定しなければ、これらの列名は
    衝突しない。
    """
    df = unit_weight_dataset
    res = WLS(df, y="y", x=["x1", "x2"], weight="weight").fit()
    new_data = pl.DataFrame({"x1": [1.0], "x2": [0.5], "upper": [0.0]})

    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="upper"):
        res.augment(new_data=new_data, interval="confidence")
    assert res.augment(new_data=new_data).columns == [
        "x1",
        "x2",
        "upper",
        "predicted",
    ]

    with_lower = df.with_columns(pl.lit(0.0).alias("lower"))
    fitted = WLS(with_lower, y="y", x=["x1", "x2"], weight="weight").fit()
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="lower"):
        fitted.augment(interval="prediction")


@pytest.mark.parametrize("interval", ["", "mean", "Confidence", "both"])
def test_augment_unknown_interval_raises(unit_weight_dataset, interval):
    """`interval`は`"confidence"`・`"prediction"`・`None`だけ（大文字小文字も区別する）。"""
    res = WLS(
        unit_weight_dataset, y="y", x=["x1", "x2"], weight="weight"
    ).fit()
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="interval",
        value=interval,
        allowed=["confidence", "prediction"],
    ):
        res.augment(interval=interval)


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.5, 1.5])
@pytest.mark.parametrize("interval", ["confidence", "prediction"])
def test_augment_confidence_level_out_of_range_raises(
    unit_weight_dataset, interval, confidence_level
):
    """`confidence_level`は開区間`(0, 1)`だけ。`interval`を指定しないときは使わないので検査しない。"""
    res = WLS(
        unit_weight_dataset, y="y", x=["x1", "x2"], weight="weight"
    ).fit()
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        res.augment(interval=interval, confidence_level=confidence_level)
    assert res.augment(confidence_level=confidence_level).height > 0


def test_augment_validates_arguments_before_reading_the_data(
    unit_weight_dataset,
):
    """引数だけで分かる誤りは、列（`x`・重み）の取り込みより先に報告する。順は`interval`の値、
    予測区間の`cov_type`、`confidence_level`の範囲、`new_data`の列。
    """
    res = WLS(
        unit_weight_dataset,
        y="y",
        x=["x1", "x2"],
        weight="weight",
        options=WLSOptions(cov_type="hc1"),
    ).fit()
    no_columns = pl.DataFrame({"unrelated": [1.0]})

    with raises_error(ErrorCode.OPTION_UNKNOWN_VALUE, option="interval"):
        res.augment(new_data=no_columns, interval="both", confidence_level=2.0)
    with raises_error(ErrorCode.PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL):
        res.augment(
            new_data=no_columns, interval="prediction", confidence_level=2.0
        )
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE):
        res.augment(
            new_data=no_columns, interval="confidence", confidence_level=2.0
        )
    with raises_error(ErrorCode.COLUMN_NOT_FOUND):
        res.augment(new_data=no_columns, interval="confidence")


def _wls_new_data(weight: list) -> pl.DataFrame:
    return pl.DataFrame({"x1": [1.0, 2.0], "x2": [0.5, 0.1], "weight": weight})


def test_augment_prediction_interval_rejects_nan_new_weight(
    unit_weight_dataset,
):
    """`new_data`の重みにNaN・無限大があれば`ValidationError`
    （`fit()`の重みと同じ取り込み。`data_argument`は`new_data`）。信頼区間は重みを読まないので
    計算できる。
    """
    res = WLS(
        unit_weight_dataset, y="y", x=["x1", "x2"], weight="weight"
    ).fit()
    for bad in (float("nan"), float("inf"), float("-inf")):
        new_data = _wls_new_data([1.0, bad])
        with raises_error(
            ErrorCode.COLUMN_NON_FINITE,
            column="weight",
            value=approx_param(bad),
            row=1,
            argument="weight",
            data_argument="new_data",
        ):
            res.augment(new_data=new_data, interval="prediction")
        assert (
            res.augment(new_data=new_data, interval="confidence").height == 2
        )


def test_augment_prediction_interval_rejects_null_new_weight(
    unit_weight_dataset,
):
    """`new_data`の重みに欠損値（null）があれば`ValidationError`。"""
    res = WLS(
        unit_weight_dataset, y="y", x=["x1", "x2"], weight="weight"
    ).fit()
    new_data = _wls_new_data([1.0, None])

    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="weight",
        count=1,
        argument="weight",
        data_argument="new_data",
    ):
        res.augment(new_data=new_data, interval="prediction")
    assert res.augment(new_data=new_data, interval="confidence").height == 2


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["invalid", ""])
def test_invalid_cov_type_raises(unit_weight_dataset, cov_type):
    """`cov_type`が未知の文字列（空文字列を含む）の場合`ValidationError`
    （OLSと同じ検証、共通化された経路）。
    """
    df = unit_weight_dataset
    options = WLSOptions(cov_type=cov_type)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_LINEAR,
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


@pytest.mark.parametrize("cov_type", ["nonrobust", "NONROBUST", "NonRobust"])
def test_nonrobust_is_rejected(unit_weight_dataset, cov_type):
    """`"nonrobust"`は別名として受け付けない（概念ごとに文字列を1つに絞る）。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_LINEAR,
    ):
        WLS(
            unit_weight_dataset,
            y="y",
            x=["x1", "x2"],
            weight="weight",
            options=WLSOptions(cov_type=cov_type),
        ).fit()


def test_cluster_without_col_raises(unit_weight_dataset):
    """`cov_type="cluster"`なのに`cluster`未指定の場合`ValidationError`
    （OLSと同じ検証、共通化された経路）。
    """
    df = unit_weight_dataset
    options = WLSOptions(cov_type="cluster")
    with raises_error(ErrorCode.CLUSTER_REQUIRED, setting="cov_type"):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


def test_cluster_nonexistent_column_raises(unit_weight_dataset):
    """`cluster`が実在しない列名を指すと`ValidationError`
    （`test_ols_validation.py`と同じ理由）。
    """
    df = unit_weight_dataset
    options = WLSOptions(cov_type="cluster", cluster="does_not_exist")
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="cluster",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


def test_cluster_empty_string_raises(unit_weight_dataset):
    """`cluster=""`も「未指定」（`CLUSTER_REQUIRED`）ではなく、存在しない
    列名として`ValidationError`になる。
    """
    df = unit_weight_dataset
    options = WLSOptions(cov_type="cluster", cluster="")
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="",
        argument="cluster",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


def test_insufficient_clusters_raises(unit_weight_dataset):
    """クラスターが1種類しかない場合`ValidationError`（OLSと同じ検証、
    共通化された経路）。
    """
    df = unit_weight_dataset.with_columns(pl.lit(0).alias("single_cluster"))
    options = WLSOptions(cov_type="cluster", cluster="single_cluster")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_invalid_confidence_level_raises(
    unit_weight_dataset, confidence_level
):
    """`confidence_level`が(0, 1)の範囲外（境界値0.0を含む）の場合
    `ValidationError`（OLSと同じ検証、共通化された経路）。
    """
    df = unit_weight_dataset
    options = WLSOptions(confidence_level=confidence_level)
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


@pytest.mark.parametrize(
    "hac_bandwidth", [-1, 100]
)  # 100 == dataset の n_obs（上限側境界）
def test_invalid_hac_bandwidth_raises(unit_weight_dataset, hac_bandwidth):
    """`hac_bandwidth`が`[0, n)`の範囲外の場合`ValidationError`（OLSと同じ検証、
    共通化された経路）。
    """
    df = with_row_time(unit_weight_dataset)
    options = WLSOptions(
        cov_type="hac", hac_bandwidth=hac_bandwidth, hac_time=ROW_TIME
    )
    with raises_error(
        ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE,
        value=hac_bandwidth,
        n_obs=100,
        max=99,
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


@pytest.mark.parametrize("hac_kernel", [None, "bartlett", "parzen"])
def test_fractional_hac_bandwidth_is_rejected_except_for_qs(
    unit_weight_dataset, hac_kernel
):
    """非整数の`hac_bandwidth`は、重みを持つ最大のラグがバンド幅のBartlett・
    Parzenでは`ValidationError`。
    """
    options = WLSOptions(
        cov_type="hac",
        hac_bandwidth=2.5,
        hac_kernel=hac_kernel,
        hac_time=ROW_TIME,
    )
    with raises_error(ErrorCode.HAC_BANDWIDTH_NOT_INTEGER, value=2.5):
        WLS(
            with_row_time(unit_weight_dataset),
            y="y",
            x=["x1", "x2"],
            weight="weight",
            options=options,
        ).fit()


def test_fractional_hac_bandwidth_is_accepted_by_qs(unit_weight_dataset):
    options = WLSOptions(
        cov_type="hac",
        hac_bandwidth=2.5,
        hac_kernel="qs",
        hac_time=ROW_TIME,
    )
    assert (
        WLS(
            with_row_time(unit_weight_dataset),
            y="y",
            x=["x1", "x2"],
            weight="weight",
            options=options,
        )
        .fit()
        .hac_bandwidth_used
        == 2.5
    )


@pytest.mark.parametrize("hac_bandwidth", [-0.5, float("nan"), float("inf")])
def test_qs_bandwidth_outside_the_range_raises(
    unit_weight_dataset, hac_bandwidth
):
    """非整数を受けるQSでも、`[0, n - 1]`の外と非有限値は範囲外。"""
    options = WLSOptions(
        cov_type="hac",
        hac_bandwidth=hac_bandwidth,
        hac_kernel="qs",
        hac_time=ROW_TIME,
    )
    with raises_error(
        ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE,
        value=approx_param(hac_bandwidth),
        n_obs=100,
        max=100 - 1,
    ):
        WLS(
            with_row_time(unit_weight_dataset),
            y="y",
            x=["x1", "x2"],
            weight="weight",
            options=options,
        ).fit()


def test_unknown_hac_kernel_raises(unit_weight_dataset):
    options = WLSOptions(
        cov_type="hac", hac_kernel="newey_west", hac_time=ROW_TIME
    )
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="hac_kernel",
        value="newey_west",
        allowed=["bartlett", "parzen", "qs"],
    ):
        WLS(
            with_row_time(unit_weight_dataset),
            y="y",
            x=["x1", "x2"],
            weight="weight",
            options=options,
        ).fit()


@pytest.mark.parametrize("n_groups", [2, 3])
def test_cluster_count_at_most_slopes_raises_validation_error(n_groups):
    """クラスター数G≤傾き係数の数q（ここでq=3）は`ValidationError`（
    OLSと同じ挙動・同じ理由。`rank(Ŝ)≤G-1`のためG≤qでロバストWald/F検定の
    q×q部分行列が構造的に特異）。G=2（G<q）とG=3（G==q）の両方を確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df = with_cluster_groups(df, n_groups)
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=n_groups,
        n_slopes=3,
        min_clusters=4,
    ):
        WLS(
            df, y="y", x=["x1", "x2", "x3"], weight="weight", options=options
        ).fit()


@pytest.mark.parametrize(
    ("cov_type", "option", "value", "condition"),
    [
        ("classical", "cluster", "cluster", 'cov_type="cluster"'),
        ("hc1", "cluster", "cluster", 'cov_type="cluster"'),
        ("cluster", "hac_bandwidth", 2, 'cov_type="hac"'),
        ("classical", "hac_bandwidth", 2, 'cov_type="hac"'),
        ("classical", "hac_kernel", "qs", 'cov_type="hac"'),
        ("cluster", "hac_kernel", "parzen", 'cov_type="hac"'),
        ("cluster", "hac_time", "x1", 'cov_type="hac"'),
        ("classical", "hac_time", "x1", 'cov_type="hac"'),
        ("hc1", "hac_time", "x1", 'cov_type="hac"'),
    ],
)
def test_option_unused_by_cov_type_raises(
    unit_weight_dataset, cov_type, option, value, condition
):
    """選んだ`cov_type`で使われない`cluster`/`hac_bandwidth`/`hac_time`が指定
    されたら黙って無視せず`ValidationError`（`cov_type="cluster"`の
    書き忘れでclassicalの標準誤差が返るのを防ぐ）。
    """
    options = WLSOptions(cov_type=cov_type, **{option: value})
    with raises_error(
        ErrorCode.OPTION_UNUSED, option=option, condition=condition
    ):
        WLS(
            unit_weight_dataset,
            y="y",
            x=["x1", "x2"],
            weight="weight",
            options=options,
        ).fit()


@pytest.mark.parametrize("cov_type", ["hac", "HAC"])
def test_hac_requires_hac_time(unit_weight_dataset, cov_type):
    """`cov_type="hac"`で`hac_time`が未指定だと`ValidationError`（OLSと同じ）。"""
    df = unit_weight_dataset
    options = WLSOptions(cov_type=cov_type, hac_bandwidth=2)
    with raises_error(ErrorCode.HAC_TIME_REQUIRED, setting="cov_type"):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


@pytest.mark.parametrize(("time_expr", "rows"), TIED_TIME_COLUMNS)
def test_hac_time_with_tied_values_raises(
    unit_weight_dataset, time_expr, rows
):
    """`hac_time`に同じ値が1組でもあれば`ValidationError`にする（時点の順序が
    定まらず、行順に黙ってフォールバックするのを防ぐ）。
    """
    df = unit_weight_dataset.with_columns(time_expr.alias("t"))
    options = WLSOptions(cov_type="hac", hac_bandwidth=2, hac_time="t")
    with raises_error(
        ErrorCode.COLUMN_VALUES_TIED,
        column="t",
        first_row=rows[0],
        second_row=rows[1],
        argument="hac_time",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1", "x2"], weight="weight", options=options).fit()


# ── ComputationError ──────────────────────────────────────────────────


def test_perfect_multicollinearity_raises_computation_error():
    """完全な多重共線性は数値比較の対象外（`testing-policy.md`「テストの3系統」）。
    想定エラー（`ComputationError`の`DESIGN_MATRIX_SINGULAR`）が
    発生することのみを確認する（OLS・Logitと同じ凍結CSVパターンに統一）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_perfect_multicollinearity.csv")
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR):
        WLS(df, y="y", x=["x1", "x2", "x3"], weight="weight").fit()


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_scale_variance_is_invariant_to_the_units(cov_type):
    """変数間のスケールが極端に異なる設計行列（x1を`*1e6`、x2を`*1e-3`）でも失敗せず、
    単位を揃えたデータと同じ全体F統計量・p値になる（OLSと同じ理由、
    `test_ols_validation.py`参照）。係数と標準誤差は列の倍率に従う。
    """
    df = with_row_time(pl.read_csv(DATA_DIR / "synthetic_scale_variance.csv"))
    kwargs = {"hac_time": ROW_TIME} if cov_type == "hac" else {}
    options = WLSOptions(cov_type=cov_type, **kwargs)
    assert_unit_change_invariant(
        lambda d: WLS(
            d, y="y", x=["x1", "x2", "x3"], weight="weight", options=options
        ).fit(),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )


def test_scale_variance_cluster_is_invariant_to_the_units():
    """`cluster`も上記と同じ。`cov_type="cluster"`は`cluster`列の指定が別途必要なため
    専用テストとして確認する（OLS`test_ols_validation.py`の同名テストと同じ理由）。
    均等な疑似グループ（行番号%10、`G=10>q=3`）を使う。
    """
    df = with_cluster_groups(
        pl.read_csv(DATA_DIR / "synthetic_scale_variance.csv"), 10
    )
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    assert_unit_change_invariant(
        lambda d: WLS(
            d, y="y", x=["x1", "x2", "x3"], weight="weight", options=options
        ).fit(),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )
