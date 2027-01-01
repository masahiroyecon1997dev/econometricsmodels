"""Logit・Probit・OrderedLogit・OrderedProbitが共有する、バリデーションと失敗の検査。

列の指定・欠損・dtype・オプションの値・クラスター・非収束を扱う。呼び出し側は
`tests/nonlinear/test_{logit,probit,ordered_logit,ordered_probit}_validation.py`で、
手法のクラスとデータを渡す。Logit/Probitだけの検査は`_binary_choice_checks.py`、
順序モデルだけの検査は`_ordered_choice_checks.py`に置く。
"""

from __future__ import annotations

import _error_expectations as msgs
import pandas as pd
import polars as pl
import pytest
from _error_expectations import escaped
from _errors import approx_param, raises_error
from econometricsmodels import ErrorCode

from benchmark.nonlinear.constants import NON_CLUSTER_COV_TYPES


def check_y_in_x_raises(dataset, estimator_cls):
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="x",
    ):
        estimator_cls(dataset, y="y", x=["y", "x1"]).fit()


def check_y_empty_string_raises(dataset, estimator_cls):
    """`y`に空文字列を渡した場合`ValidationError`（`x`側の`check_empty_x_raises`と
    対称。`test_ols_validation.py::test_y_empty_string_raises`参照）。
    """
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="",
        argument="y",
        data_argument="data",
    ):
        estimator_cls(dataset, y="", x=["x1", "x2"]).fit()


def check_duplicate_x_column_raises(dataset, estimator_cls):
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x1", argument="x"
    ):
        estimator_cls(dataset, y="y", x=["x1", "x1"]).fit()


def check_empty_x_raises(dataset, estimator_cls):
    with raises_error(ErrorCode.ROLE_EMPTY, argument="x"):
        estimator_cls(dataset, y="y", x=[]).fit()


def check_missing_column_raises(dataset, estimator_cls):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="x",
        data_argument="data",
    ):
        estimator_cls(dataset, y="y", x=["does_not_exist"]).fit()


def check_missing_y_column_raises(dataset, estimator_cls):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="y",
        data_argument="data",
    ):
        estimator_cls(dataset, y="does_not_exist", x=["x1", "x2"]).fit()


def check_data_not_polars_raises(dataset, estimator_cls):
    """`data`/`new_data`にpolars以外のDataFrame（pandas等）を渡すと、内部実装
    （`pyo3-polars`の`get_columns`呼び出し）が漏れた`AttributeError`ではなく
    `TypeError`になること（`test_ols_validation.py`と同じ検証）。
    """
    bad = pd.DataFrame({"y": [0.0, 1.0, 0.0], "x1": [1.0, 2.0, 3.0]})
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="data",
        ),
    ):
        estimator_cls(bad, y="y", x=["x1"]).fit()

    res = estimator_cls(dataset, y="y", x=["x1", "x2"]).fit()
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


def check_null_values_raise(estimator_cls):
    """欠損値は`column_extraction`の責務で`ValidationError`（OLSの
    `test_null_values_raise`と同型）。
    """
    df_y = pl.DataFrame({"y": [0.0, None, 1.0], "x1": [1.0, 2.0, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="y",
        count=1,
        argument="y",
        data_argument="data",
    ):
        estimator_cls(df_y, y="y", x=["x1"]).fit()

    df_x = pl.DataFrame({"y": [0.0, 1.0, 0.0], "x1": [1.0, None, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="x1",
        count=1,
        argument="x",
        data_argument="data",
    ):
        estimator_cls(df_x, y="y", x=["x1"]).fit()


def check_non_finite_values_raise(estimator_cls):
    """`y`/`x`にNaN・無限大が含まれる場合`ValidationError`
    （OLSの`test_non_finite_values_raise`と同型。null（`check_null_values_raise`）
    とNaN/Inf は`column_extraction/`内で別ロジックのため個別に確認する。
    `predict()`側は`check_predict_null_or_non_finite_values_raise`が`x1`を
    カバー済み）。
    """
    df_y_nan = pl.DataFrame(
        {"y": [0.0, float("nan"), 1.0], "x1": [1.0, 2.0, 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value=approx_param(float("nan")),
        row=1,
        argument="y",
        data_argument="data",
    ):
        estimator_cls(df_y_nan, y="y", x=["x1"]).fit()

    df_y_inf = pl.DataFrame(
        {"y": [0.0, float("inf"), 1.0], "x1": [1.0, 2.0, 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="y",
        value="inf",
        row=1,
        argument="y",
        data_argument="data",
    ):
        estimator_cls(df_y_inf, y="y", x=["x1"]).fit()

    df_x_nan = pl.DataFrame(
        {"y": [0.0, 1.0, 0.0], "x1": [1.0, float("nan"), 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value=approx_param(float("nan")),
        row=1,
        argument="x",
        data_argument="data",
    ):
        estimator_cls(df_x_nan, y="y", x=["x1"]).fit()

    df_x_inf = pl.DataFrame(
        {"y": [0.0, 1.0, 0.0], "x1": [1.0, float("inf"), 3.0]}
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        value="inf",
        row=1,
        argument="x",
        data_argument="data",
    ):
        estimator_cls(df_x_inf, y="y", x=["x1"]).fit()


def check_non_numeric_dtype_raises(estimator_cls):
    """文字列列は、dtypeの時点で`ValidationError`（OLSの
    `test_non_numeric_dtype_raises`と同型）。
    """
    df = pl.DataFrame({"y": ["a", "b", "c"], "x1": [1.0, 2.0, 3.0]})
    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="y",
        dtype="String",
        argument="y",
        data_argument="data",
    ):
        estimator_cls(df, y="y", x=["x1"]).fit()


def check_predict_missing_column_raises(dataset, estimator_cls):
    res = estimator_cls(dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def check_predict_non_numeric_dtype_raises(dataset, estimator_cls):
    """`check_non_numeric_dtype_raises`と同じdtypeのメッセージになる。"""
    res = estimator_cls(dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame({"x1": ["a", "b"], "x2": [1.0, 2.0]})

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="x1",
        dtype="String",
        argument="x",
        data_argument="new_data",
    ):
        res.predict(new_data=new_data)


def check_predict_null_or_non_finite_values_raise(dataset, estimator_cls):
    res = estimator_cls(dataset, y="y", x=["x1", "x2"]).fit()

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


def check_augment_missing_column_raises(dataset, estimator_cls):
    """`augment()`も`predict()`と同じ`extract_f64_column`経路を通るため、
    `new_data`に`x`列が欠けていると`ValidationError`。
    """
    res = estimator_cls(dataset, y="y", x=["x1", "x2"]).fit()
    new_data = pl.DataFrame({"x1": [1.0, 2.0]})  # x2が無い

    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="x2",
        argument="x",
        data_argument="new_data",
    ):
        res.augment(new_data=new_data)


def check_unknown_cov_type_raises(
    dataset, estimator_cls, options_cls, cov_type="bogus"
):
    """未知の`cov_type`（空文字列を含む）は`ValidationError`。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_NONLINEAR,
    ):
        estimator_cls(
            dataset,
            y="y",
            x=["x1", "x2"],
            options=options_cls(cov_type=cov_type),
        ).fit()


def check_nonrobust_is_rejected(dataset, estimator_cls, options_cls, cov_type):
    """`"nonrobust"`は別名として受け付けない（概念ごとに文字列を1つに絞る）。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_NONLINEAR,
    ):
        estimator_cls(
            dataset,
            y="y",
            x=["x1", "x2"],
            options=options_cls(cov_type=cov_type),
        ).fit()


def check_unknown_method_raises(
    dataset, estimator_cls, options_cls, solver="bogus"
):
    """未知の`solver`（空文字列を含む）は`ValidationError`。"""
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="solver",
        value=solver,
        allowed=msgs.ALLOWED_SOLVERS,
    ):
        estimator_cls(
            dataset,
            y="y",
            x=["x1", "x2"],
            options=options_cls(solver=solver),
        ).fit()


def check_invalid_confidence_level_raises(
    dataset, estimator_cls, options_cls, confidence_level
):
    """`confidence_level`が(0, 1)の範囲外（境界値0.0を含む）の場合
    `ValidationError`。

    `marginal_effects(confidence_level=...)`側は
    `check_marginal_effects_confidence_level_out_of_range_raises`で確認する
    （OLS/WLSの`test_invalid_confidence_level_raises`と同型）。
    """
    options = options_cls(confidence_level=confidence_level)
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        estimator_cls(dataset, y="y", x=["x1", "x2"], options=options).fit()


def check_non_positive_tol_raises(dataset, estimator_cls, options_cls, tol):
    """`tol<=0`は勾配ノルム基準の収束条件が理論上満たされないため
    `ValidationError`（engine側の`MleError::InvalidTol`）。
    """
    with raises_error(
        ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE, option="tol", value=tol
    ):
        estimator_cls(
            dataset,
            y="y",
            x=["x1", "x2"],
            options=options_cls(tol=tol),
        ).fit()


def check_non_positive_max_iter_raises(
    dataset, estimator_cls, options_cls, max_iter
):
    """`max_iter<=0`は`ValidationError`（engine側の`MleError::InvalidMaxIter`）。

    `tol<=0`側は`check_non_positive_tol_raises`で確認する。
    """
    with raises_error(
        ErrorCode.MAX_ITER_OUT_OF_RANGE, value=max_iter, min=1, max=10_000
    ):
        estimator_cls(
            dataset,
            y="y",
            x=["x1", "x2"],
            options=options_cls(max_iter=max_iter),
        ).fit()


def check_cluster_without_col_raises(dataset, estimator_cls, options_cls):
    """`cov_type="cluster"`なのに`cluster`未指定の場合`ValidationError`
    （OLS/WLS/IVと同じ検証、共通化された経路）。
    """
    options = options_cls(cov_type="cluster")
    with raises_error(ErrorCode.CLUSTER_REQUIRED, setting="cov_type"):
        estimator_cls(dataset, y="y", x=["x1", "x2"], options=options).fit()


def check_cluster_nonexistent_column_raises(
    dataset, estimator_cls, options_cls
):
    """`cluster`が実在しない列名を指すと`ValidationError`（OLSと同じ理由）。"""
    options = options_cls(cov_type="cluster", cluster="does_not_exist")
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="cluster",
        data_argument="data",
    ):
        estimator_cls(dataset, y="y", x=["x1", "x2"], options=options).fit()


def check_non_convergence_raises_computation_error_with_tiny_max_iter(
    dataset, estimator_cls, options_cls
):
    """`max_iter`を人為的に1に絞ると`raise_on_non_convergence=True`
    （既定）で`NOT_CONVERGED`（`n_iter=1`、`iter_option="max_iter"`）。

    完全分離等の病理的なデータは`NOT_CONVERGED`ではなく専用の
    `SEPARATION_DETECTED`（`check_separated_data_raises_computation_error`参照）を
    返すため、`NOT_CONVERGED`自体の発生確認には使えない。そのため
    `NOT_CONVERGED`の発生確認は、専用データセットに頼らずmax_iterを
    人為的に小さくする方法で行う（`docs/spec/<solver>-spec.md`参照）。
    """
    with raises_error(
        ErrorCode.NOT_CONVERGED, n_iter=1, iter_option="max_iter"
    ):
        estimator_cls(
            dataset,
            y="y",
            x=["x1", "x2"],
            options=options_cls(max_iter=1),
        ).fit()


def check_cluster_unused_by_cov_type_raises(
    dataset, estimator_cls, options_cls
):
    """`cov_type="cluster"`以外で`cluster`が指定されたら黙って無視せず
    `ValidationError`。
    """
    for cov_type in NON_CLUSTER_COV_TYPES:
        options = options_cls(cov_type=cov_type, cluster="cluster")
        with raises_error(
            ErrorCode.OPTION_UNUSED,
            option="cluster",
            condition='cov_type="cluster"',
        ):
            estimator_cls(
                dataset, y="y", x=["x1", "x2"], options=options
            ).fit()
