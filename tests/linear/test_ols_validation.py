"""OLS の入力・オプションのバリデーション（`ValidationError` パス）と
計算過程の失敗（`ComputationError` パス）の検証。

想定した例外クラスが送出されることのみを確認する（数値比較はしない、
`.claude/rules/testing-policy.md`「テストの3系統」）。成功パスの構造・API は
`test_ols_api.py`、主リファレンスとの数値照合は `test_ols_reference.py`、
R クロスチェックは `test_ols_crosscheck.py`。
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
from _ols_helpers import our_fit
from econometricsmodels import (
    OLS,
    ComputationError,
    ErrorCode,
    OLSOptions,
    ValidationError,
)

from benchmark.linear.constants import COV_TYPES

# ── ValidationError（入力データ） ─────────────────────────────────────


def test_missing_column_raises(dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="x",
        data_argument="data",
    ):
        OLS(dataset, y="y", x=["x1", "nonexistent"]).fit()


def test_missing_y_column_raises(dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="y",
        data_argument="data",
    ):
        OLS(dataset, y="nonexistent", x=["x1", "x2"]).fit()


def test_y_empty_string_raises(dataset):
    """`y`に空文字列を渡した場合`ValidationError`（`x`側の`test_empty_x_raises`と
    対称。空文字列は存在しない列名の一種のため、`test_missing_column_raises`と
    同じ`column_extraction`の「列が存在しない」経路を通る）。
    """
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="",
        argument="y",
        data_argument="data",
    ):
        OLS(dataset, y="", x=["x1", "x2"]).fit()


def test_null_values_raise():
    df_y = pl.DataFrame({"y": [1.0, None, 3.0], "x1": [1.0, 2.0, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="y",
        count=1,
        argument="y",
        data_argument="data",
    ):
        OLS(df_y, y="y", x=["x1"]).fit()

    df_x = pl.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [1.0, None, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="x1",
        count=1,
        argument="x",
        data_argument="data",
    ):
        OLS(df_x, y="y", x=["x1"]).fit()


def test_non_finite_values_raise():
    """`y`/`x`にNaN・無限大が含まれる場合`ValidationError`。

    null（`test_null_values_raise`）とNaN/無限大は`column_extraction/`内で
    別ロジックのため個別に確認する。
    `x`側も`y`側と同じ`extract_f64_column`を通るため対称に確認する
    （predict()側の`test_predict_null_or_non_finite_values_raise`との
    非対称を解消）。
    """
    df_y_nan = pl.DataFrame(
        {"y": [1.0, float("nan"), 3.0], "x1": [1.0, 2.0, 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value=approx_param(float("nan")),
        row=1,
        argument="y",
        data_argument="data",
    ):
        OLS(df_y_nan, y="y", x=["x1"]).fit()

    df_y_inf = pl.DataFrame(
        {"y": [1.0, float("inf"), 3.0], "x1": [1.0, 2.0, 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value="inf",
        row=1,
        argument="y",
        data_argument="data",
    ):
        OLS(df_y_inf, y="y", x=["x1"]).fit()

    df_x_nan = pl.DataFrame(
        {"y": [1.0, 2.0, 3.0], "x1": [1.0, float("nan"), 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value=approx_param(float("nan")),
        row=1,
        argument="x",
        data_argument="data",
    ):
        OLS(df_x_nan, y="y", x=["x1"]).fit()

    df_x_inf = pl.DataFrame(
        {"y": [1.0, 2.0, 3.0], "x1": [1.0, float("inf"), 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value="inf",
        row=1,
        argument="x",
        data_argument="data",
    ):
        OLS(df_x_inf, y="y", x=["x1"]).fit()


def test_non_numeric_dtype_raises():
    """文字列列は、値が数値として読めなくてもdtypeの時点で`ValidationError`
    （欠損値のメッセージではなく、dtypeを指摘するメッセージになる）。
    """
    df = pl.DataFrame({"y": ["a", "b", "c"], "x1": [1.0, 2.0, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="y",
        dtype="String",
        argument="y",
        data_argument="data",
    ):
        OLS(df, y="y", x=["x1"]).fit()


def test_y_in_x_raises(dataset):
    """`y`と同じ列名が`x`にも含まれる場合`ValidationError`。"""
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="x",
    ):
        OLS(dataset, y="y", x=["y", "x1"]).fit()


def test_duplicate_x_column_raises(dataset):
    """`x`に同じ列名が重複して含まれる場合`ValidationError`。"""
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x1", argument="x"
    ):
        OLS(dataset, y="y", x=["x1", "x1"]).fit()


def test_const_collision_with_include_intercept_raises():
    """`include_intercept=True`のとき`x`に`"const"`という列名を含めると

    自動追加される定数項と衝突し`ValidationError`になること。
    """
    df = name_collision_frame([1.0, 2.0, 3.0])
    with raises_error(ErrorCode.INTERCEPT_NAME_COLLISION, argument="x"):
        OLS(df, y="y", x=["const"]).fit()


def test_empty_x_raises(dataset):
    """`x`が空リストの場合`ValidationError`。"""
    with raises_error(ErrorCode.ROLE_EMPTY, argument="x"):
        OLS(dataset, y="y", x=[]).fit()


def test_insufficient_observations_raises(dataset):
    """観測数nが説明変数の数k（定数項込み）以下の場合`ValidationError`。"""
    df = dataset.head(2)  # n=2、include_intercept=trueでk=3（const, x1, x2）
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS, n_obs=2, n_params=3, min_obs=4
    ):
        OLS(df, y="y", x=["x1", "x2"]).fit()


def test_data_not_polars_raises(dataset):
    """`data`/`new_data`にpolars以外のDataFrame（pandas等）を渡すと、内部実装
    （`pyo3-polars`の`get_columns`呼び出し）が漏れた`AttributeError`ではなく
    `TypeError`になること。
    """
    bad = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [1.0, 2.0, 3.0]})
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="data",
        ),
    ):
        OLS(bad, y="y", x=["x1"]).fit()

    res = our_fit(dataset)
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


def test_lazyframe_data_raises_with_collect_hint(dataset):
    """`LazyFrame`は内部実装が漏れたメッセージではなく、`.collect()`の案内付きの
    `TypeError`になること（`data`・`new_data`とも）。
    """
    lazy = pl.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [1.0, 2.0, 3.0]}).lazy()
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_LAZY,
            param_name="data",
        ),
    ):
        OLS(lazy, y="y", x=["x1"]).fit()

    res = our_fit(dataset)
    lazy_new = pl.DataFrame({"x1": [1.0], "x2": [0.5]}).lazy()
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_LAZY,
            param_name="new_data",
        ),
    ):
        res.predict(new_data=lazy_new)


def test_series_data_raises(dataset):
    """`polars.Series`も、内部実装が漏れたメッセージではなく通常の
    「DataFrameではない」`TypeError`になること。
    """
    series = pl.Series("y", [1.0, 2.0, 3.0])
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME,
            param_name="data",
            type_name=msgs.fully_qualified_type_name(series),
        ),
    ):
        OLS(series, y="y", x=["x1"]).fit()


# ── ValidationError（predict()のnew_data） ────────────────────────────


def test_predict_missing_column_raises(dataset):
    res = our_fit(dataset)
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def test_predict_non_numeric_dtype_raises(dataset):
    """`predict()`の`new_data`の列が数値でない（文字列）場合も、`fit()`と同じ
    dtypeのメッセージで`ValidationError`になる。
    """
    res = our_fit(dataset)
    new_data = pl.DataFrame({"x1": ["a", "b"], "x2": [1.0, 2.0]})

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="x1",
        dtype="String",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def test_predict_null_or_non_finite_values_raise(dataset):
    res = our_fit(dataset)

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


def test_augment_column_collision_raises(dataset):
    """元データ（`new_data=None`）・`new_data`のいずれかに既に`"predicted"`列が
    ある場合`ValidationError`（黙って上書きしない）。
    """
    df_with_predicted = dataset.with_columns(pl.lit(0.0).alias("predicted"))
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted"):
        OLS(df_with_predicted, y="y", x=["x1", "x2"]).fit().augment()

    res = our_fit(dataset)
    new_data = pl.DataFrame({"x1": [1.0], "x2": [0.5], "predicted": [0.0]})
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted"):
        res.augment(new_data=new_data)


def test_augment_missing_column_raises(dataset):
    """`augment()`も`predict()`と同じ`extract_f64_column`経路を通るため、
    `new_data`に`x`列が欠けていると`ValidationError`。
    """
    res = our_fit(dataset)
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.augment(new_data=new_data)


def test_augment_interval_column_collision_raises(dataset):
    """`interval`を指定したとき、元データ・`new_data`に既に`"lower"`・`"upper"`列が
    あれば`ValidationError`（黙って上書きしない）。`interval`を指定しなければ、
    これらの列名は衝突しない。
    """
    res = our_fit(dataset)
    new_data = pl.DataFrame({"x1": [1.0], "x2": [0.5], "upper": [0.0]})

    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="upper"):
        res.augment(new_data=new_data, interval="confidence")
    assert res.augment(new_data=new_data).columns == [
        "x1",
        "x2",
        "upper",
        "predicted",
    ]

    with_lower = dataset.with_columns(pl.lit(0.0).alias("lower"))
    fitted = OLS(with_lower, y="y", x=["x1", "x2"]).fit()
    with raises_error(ErrorCode.AUGMENT_COLUMN_EXISTS, column="lower"):
        fitted.augment(interval="prediction")


@pytest.mark.parametrize("interval", ["", "mean", "Confidence", "both"])
def test_augment_unknown_interval_raises(dataset, interval):
    """`interval`は`"confidence"`・`"prediction"`・`None`だけ（大文字小文字も区別する）。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="interval",
        value=interval,
        allowed=["confidence", "prediction"],
    ):
        our_fit(dataset).augment(interval=interval)


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.5, 1.5])
@pytest.mark.parametrize("interval", ["confidence", "prediction"])
def test_augment_confidence_level_out_of_range_raises(
    dataset, interval, confidence_level
):
    """`confidence_level`は開区間`(0, 1)`だけ。"""
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        our_fit(dataset).augment(
            interval=interval, confidence_level=confidence_level
        )
    # `interval`を指定しないときは`confidence_level`を使わないので検査しない
    assert (
        our_fit(dataset).augment(confidence_level=confidence_level).height > 0
    )


@pytest.mark.parametrize(
    "cov_type", ["hc0", "hc1", "hc2", "hc3", "hac", "cluster"]
)
def test_augment_prediction_interval_needs_classical_cov_type(
    dataset, cov_type
):
    """予測区間は誤差分散の項が同分散を仮定するため`cov_type="classical"`だけ
    （classical以外の全`cov_type`で拒否する）。信頼区間は同じ`cov_type`でも計算できる。
    """
    options = OLSOptions(
        cov_type=cov_type,
        cluster="cluster" if cov_type == "cluster" else None,
        **hac_time_for(cov_type),
    )
    res = OLS(
        with_row_time(dataset), y="y", x=["x1", "x2"], options=options
    ).fit()

    with raises_error(
        ErrorCode.PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL,
        cov_type=cov_type,
    ):
        res.augment(interval="prediction")
    assert res.augment(interval="confidence").height == dataset.height


def test_augment_validates_arguments_before_reading_the_data(dataset):
    """引数だけで分かる誤りは、列の取り込みより先に報告する。順は`interval`の値、
    予測区間の`cov_type`、`confidence_level`の範囲、`new_data`の列。
    """
    res = our_fit(dataset, cov_type="hc1")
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


@pytest.mark.parametrize("confidence_level", ["0.9", True, None])
def test_augment_confidence_level_type_error(dataset, confidence_level):
    """`confidence_level`は実数（`bool`・文字列は`TypeError`）。`None`は既定（fit時の値）。"""
    res = our_fit(dataset)
    if confidence_level is None:
        res.augment(interval="confidence", confidence_level=None)
        return
    with pytest.raises(TypeError):
        res.augment(interval="confidence", confidence_level=confidence_level)


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["invalid", ""])
def test_invalid_cov_type_raises(dataset, cov_type):
    """未知の文字列（空文字列を含む）は`ValidationError`
    （空文字列が`.is_empty()`等の特別扱いで`match`の網羅から漏れていないこと）。
    """
    options = OLSOptions(cov_type=cov_type)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_LINEAR,
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize("cov_type", ["nonrobust", "NONROBUST", "NonRobust"])
def test_nonrobust_is_rejected(dataset, cov_type):
    """`"nonrobust"`は別名として受け付けない（概念ごとに文字列を1つに絞る）。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_LINEAR,
    ):
        our_fit(dataset, cov_type)


def test_cluster_without_col_raises(dataset):
    options = OLSOptions(cov_type="cluster")
    with raises_error(
        ErrorCode.CLUSTER_REQUIRED,
        setting="cov_type",
        example="firm_id",
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


def test_cluster_nonexistent_column_raises(dataset):
    """`cluster`が実在しない列名を指すと`ValidationError`
    （`column_extraction`の責務）。
    """
    options = OLSOptions(cov_type="cluster", cluster="does_not_exist")
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="cluster",
        data_argument="data",
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


def test_insufficient_clusters_raises(dataset):
    """クラスターが1種類しかない場合`ValidationError`。"""
    df = dataset.with_columns(pl.lit(0).alias("single_cluster"))
    options = OLSOptions(cov_type="cluster", cluster="single_cluster")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        OLS(df, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_invalid_confidence_level_raises(dataset, confidence_level):
    """`confidence_level`が(0, 1)の範囲外（境界値0.0を含む）の場合`ValidationError`。"""
    options = OLSOptions(confidence_level=confidence_level)
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize(
    "hac_bandwidth", [-1, 100]
)  # 100 == dataset の n_obs（上限側境界）
def test_invalid_hac_bandwidth_raises(dataset, hac_bandwidth):
    """`hac_bandwidth`が`[0, n)`の範囲外の場合`ValidationError`。"""
    options = OLSOptions(
        cov_type="hac", hac_bandwidth=hac_bandwidth, hac_time=ROW_TIME
    )
    with raises_error(
        ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE,
        value=hac_bandwidth,
        n_obs=100,
        max=99,
    ):
        OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()


@pytest.mark.parametrize("hac_kernel", [None, "bartlett", "parzen"])
def test_fractional_hac_bandwidth_is_rejected_except_for_qs(
    dataset, hac_kernel
):
    """非整数の`hac_bandwidth`は、重みを持つ最大のラグがバンド幅のBartlett・
    Parzenでは`ValidationError`。
    """
    options = OLSOptions(
        cov_type="hac",
        hac_bandwidth=2.5,
        hac_kernel=hac_kernel,
        hac_time=ROW_TIME,
    )
    with raises_error(ErrorCode.HAC_BANDWIDTH_NOT_INTEGER, value=2.5):
        OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()


def test_fractional_hac_bandwidth_is_accepted_by_qs(dataset):
    options = OLSOptions(
        cov_type="hac",
        hac_bandwidth=2.5,
        hac_kernel="qs",
        hac_time=ROW_TIME,
    )
    assert (
        OLS(with_row_time(dataset), y="y", x=["x1", "x2"], options=options)
        .fit()
        .hac_bandwidth_used
        == 2.5
    )


@pytest.mark.parametrize("hac_bandwidth", [-0.5, float("nan"), float("inf")])
def test_qs_bandwidth_outside_the_range_raises(dataset, hac_bandwidth):
    """非整数を受けるQSでも、`[0, n - 1]`の外と非有限値は範囲外。"""
    options = OLSOptions(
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
        OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()


def test_unknown_hac_kernel_raises(dataset):
    options = OLSOptions(
        cov_type="hac", hac_kernel="newey_west", hac_time=ROW_TIME
    )
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="hac_kernel",
        value="newey_west",
        allowed=["bartlett", "parzen", "qs"],
    ):
        OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()


@pytest.mark.parametrize("n_groups", [2, 3])
def test_cluster_count_at_most_slopes_raises_validation_error(n_groups):
    """クラスター数G≤傾き係数の数q（ここでq=3）は`ValidationError`。

    クラスターロバスト共分散はクラスター寄与スコアの総和がゼロ（正規方程式
    `X'e=0`）で`rank(Ŝ)≤G-1`のため、G≤qだとロバストWald/F検定のq×q部分行列が
    構造的に特異になる。GもqもデータからR行列計算なしで即座に判定できるため、
    `fit()`冒頭で`ValidationError`（`CommonError::InsufficientClustersForInference`）。
    G=2（G<q）とG=3（G==q、`rank(Ŝ)≤2<3`で依然特異）の両方を確認する。
    G>qでも準多重共線性で数値的にほぼ特異なケースは`ComputationError`が
    backstop（`tests/cross_method/test_unit_invariance.py`で固定）。列の単位が極端に
    違うだけでは失敗しない（`cov_type="cluster"`は`cluster`列の指定が別途必要なため専用の
    `test_scale_variance_cluster_is_invariant_to_the_units`、他のcov_typeは
    `test_scale_variance_is_invariant_to_the_units`）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df = with_cluster_groups(df, n_groups)
    options = OLSOptions(cov_type="cluster", cluster="cluster_group")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=n_groups,
        n_slopes=3,
        min_clusters=4,
    ):
        OLS(df, y="y", x=["x1", "x2", "x3"], options=options).fit()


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
    dataset, cov_type, option, value, condition
):
    """選んだ`cov_type`で使われない`cluster`/`hac_bandwidth`/`hac_time`が指定
    されたら黙って無視せず`ValidationError`（`cov_type="cluster"`の
    書き忘れでclassicalの標準誤差が返るのを防ぐ）。
    """
    options = OLSOptions(cov_type=cov_type, **{option: value})
    with raises_error(
        ErrorCode.OPTION_UNUSED, option=option, condition=condition
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize(
    ("cov_type", "kwargs"),
    [
        ("cluster", {"cluster": "cluster"}),
        ("CLUSTER", {"cluster": "cluster"}),
        ("hac", {"hac_bandwidth": 2, "hac_time": "x1"}),
        ("HAC", {"hac_bandwidth": 2, "hac_time": "x1"}),
    ],
)
def test_option_used_by_cov_type_is_accepted(dataset, cov_type, kwargs):
    """使われる`cov_type`（大文字小文字を問わない）では指定を受理する。"""
    options = OLSOptions(cov_type=cov_type, **kwargs)
    OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize("cov_type", ["hac", "HAC"])
def test_hac_requires_hac_time(dataset, cov_type):
    """`cov_type="hac"`で`hac_time`が未指定だと`ValidationError`。行順を時間順と
    みなす暗黙の既定は置かない（時間順に並んでいないデータでも、時系列順のHACに
    見える誤った結果が黙って返るのを防ぐ）。
    """
    options = OLSOptions(cov_type=cov_type, hac_bandwidth=2)
    with raises_error(ErrorCode.HAC_TIME_REQUIRED, setting="cov_type"):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


@pytest.mark.parametrize(("time_expr", "rows"), TIED_TIME_COLUMNS)
def test_hac_time_with_tied_values_raises(dataset, time_expr, rows):
    """`hac_time`に同じ値が1組でもあれば`ValidationError`にする。時点の順序が
    定まらず、行順に黙ってフォールバックした結果を時系列順のHACとして
    返してしまうため。
    """
    df = dataset.with_columns(time_expr.alias("t"))
    options = OLSOptions(cov_type="hac", hac_bandwidth=2, hac_time="t")
    with raises_error(
        ErrorCode.COLUMN_VALUES_TIED,
        column="t",
        first_row=rows[0],
        second_row=rows[1],
        argument="hac_time",
        data_argument="data",
    ):
        OLS(df, y="y", x=["x1", "x2"], options=options).fit()


def test_option_unused_check_is_case_insensitive(dataset):
    options = OLSOptions(cov_type="CLASSICAL", cluster="cluster")
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="cluster",
        condition='cov_type="cluster"',
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


def test_unknown_cov_type_is_reported_before_unused_option(dataset):
    """`cov_type`のtypoは、未使用オプションの指摘ではなく`OPTION_UNKNOWN_VALUE`で
    報告する（`cluster`を消す方向へ誤誘導しない）。
    """
    options = OLSOptions(cov_type="clusterr", cluster="cluster")
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value="clusterr",
        allowed=msgs.ALLOWED_COV_TYPES_LINEAR,
    ):
        OLS(dataset, y="y", x=["x1", "x2"], options=options).fit()


# ── ComputationError ──────────────────────────────────────────────────


def test_perfect_multicollinearity_raises_computation_error():
    """完全な多重共線性（設計行列が特異）は数値比較の対象外
    （`testing-policy.md`「テストの3系統」）。想定エラー（`ComputationError`の
    `DESIGN_MATRIX_SINGULAR`）が発生することのみを確認する。

    入力は固定済みベンチマーク CSV を使う。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_perfect_multicollinearity.csv")
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR):
        OLS(df, y="y", x=["x1", "x2", "x3"]).fit()


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_scale_variance_is_invariant_to_the_units(cov_type):
    """変数間のスケールが極端に異なる設計行列（x1を`*1e6`、x2を`*1e-3`）でも失敗せず、
    単位を揃えたデータと同じ全体F統計量・p値になり、係数と標準誤差は列の倍率に従う。
    傾き係数の分散の比は1e18を超えるが、全体Wald/F検定は相関スケール化した部分行列で
    判定するため、単位に依らない（classicalを含む全cov_type）。真の準共線で失敗する
    経路は`tests/cross_method/test_unit_invariance.py`が固定する。
    """
    df = with_row_time(pl.read_csv(DATA_DIR / "synthetic_scale_variance.csv"))
    kwargs = {"hac_time": ROW_TIME} if cov_type == "hac" else {}
    options = OLSOptions(cov_type=cov_type, **kwargs)
    assert_unit_change_invariant(
        lambda d: OLS(d, y="y", x=["x1", "x2", "x3"], options=options).fit(),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )


def test_scale_variance_cluster_is_invariant_to_the_units():
    """`cluster`も上記`test_scale_variance_is_invariant_to_the_units`と同じ。
    `cov_type="cluster"`は`cluster`列の指定が別途必要なため`COV_TYPES`パラメトライズには
    含められず、専用テストとして確認する。均等な疑似グループ（行番号%10、`G=10>q=3`）を使う。
    """
    df = with_cluster_groups(
        pl.read_csv(DATA_DIR / "synthetic_scale_variance.csv"), 10
    )
    options = OLSOptions(cov_type="cluster", cluster="cluster_group")
    assert_unit_change_invariant(
        lambda d: OLS(d, y="y", x=["x1", "x2", "x3"], options=options).fit(),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )


# ── 例外クラスの継承 ──────────────────────────────────────────────────


def test_validation_error_is_value_error():
    """ValidationErrorがValueErrorのサブクラスであること。

    素の`except ValueError`でも捕まえられる
    （`.claude/rules/rust-style.md`「エラーハンドリング」参照）。
    """
    assert issubclass(ValidationError, ValueError)


def test_computation_error_is_runtime_error():
    """ComputationErrorがRuntimeErrorのサブクラスであること。"""
    assert issubclass(ComputationError, RuntimeError)
