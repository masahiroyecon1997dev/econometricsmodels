"""全手法共通の、キー列（`effects`・`cluster`・`dk_time`）のdtypeと値の検証のテスト。

キー列の抽出は手法ごとに別の呼び出し箇所を持つため（OLS/WLS・Logit/Probit/Tobit・IV・
FE・RE）、すべての手法と役割の組み合わせで確認する。許可するdtypeは役割ごとに異なる
（同一性だけのキー: `effects[0]`・`cluster`、時点のキー: `effects[1]`・`dk_time`）。
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _dtype_helpers import (
    EXTENSION_DTYPES,
    MAP_DTYPES,
    NESTED_LOOKALIKE_DTYPES,
    NESTED_UINT128_DTYPES,
    make_frame,
    unused_column,
)
from _errors import approx_param, raises_error
from _tolerances import TOLERANCES
from econometricsmodels import (
    DID,
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    DIDOptions,
    ErrorCode,
    FEIVOptions,
    FEOptions,
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    REOptions,
    Tobit,
    TobitOptions,
    WLSOptions,
)


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return make_frame()


# ── 役割ごとの`fit()`（キー列は常に列名`cluster`・`entity`・`t`） ──────────

CLUSTER = {"cov_type": "cluster", "cluster": "cluster"}

# nullを入れる、先頭でも末尾でもない行。
MIDDLE_ROW = 2
CLUSTER_FITS = {
    "OLS": lambda d: OLS(d, "y", ["x1"], options=OLSOptions(**CLUSTER)).fit(),
    "WLS": lambda d: WLS(
        d, "y", ["x1"], "w", options=WLSOptions(**CLUSTER)
    ).fit(),
    "Logit": lambda d: Logit(
        d, "y01", ["x1"], options=LogitOptions(**CLUSTER)
    ).fit(),
    "Probit": lambda d: Probit(
        d, "y01", ["x1"], options=ProbitOptions(**CLUSTER)
    ).fit(),
    "Tobit": lambda d: Tobit(
        d, "yc", ["x1"], options=TobitOptions(**CLUSTER)
    ).fit(),
    "Heckman": lambda d: Heckman(
        d,
        "ys",
        ["x1"],
        "s",
        ["x1", "z"],
        options=HeckmanOptions(**CLUSTER),
    ).fit(),
    "MultinomialLogit": lambda d: MultinomialLogit(
        d, "yo", ["x1"], options=MultinomialLogitOptions(**CLUSTER)
    ).fit(),
    "OrderedLogit": lambda d: OrderedLogit(
        d, "yo", ["x1"], options=OrderedLogitOptions(**CLUSTER)
    ).fit(),
    "OrderedProbit": lambda d: OrderedProbit(
        d, "yo", ["x1"], options=OrderedProbitOptions(**CLUSTER)
    ).fit(),
    "IV": lambda d: IV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        options=IVOptions(**CLUSTER),
    ).fit(),
    # GMMの重み行列用のクラスター列は、`cov_type`用とは別の抽出箇所を通る
    # （`cov_type`はclassicalのまま、重みだけがクラスター列を使う）。
    "IV.gmm_weight": lambda d: IV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        options=IVOptions(
            estimator="gmm", gmm_weight_type="cluster", cluster="cluster"
        ),
    ).fit(),
    "FE": lambda d: FE(
        d, "y", ["x1"], ["entity"], options=FEOptions(**CLUSTER)
    ).fit(),
    "FEIV": lambda d: FEIV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity"],
        options=FEIVOptions(**CLUSTER),
    ).fit(),
    "FEIV_GMM": lambda d: FEIV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity"],
        options=FEIVOptions(estimator="gmm", **CLUSTER),
    ).fit(),
    "RE": lambda d: RE(
        d, "y", ["x1"], ["entity"], options=REOptions(**CLUSTER)
    ).fit(),
    # `cluster`は個体内で変わるので、反復クロスセクションにする。
    "DID": lambda d: DID(
        d,
        "y",
        "d",
        "start",
        None,
        "t",
        options=DIDOptions(repeated_cross_section=True, **CLUSTER),
    ).fit(),
}

ENTITY_FITS = {
    "FE": lambda d: FE(d, "y", ["x1"], ["entity"]).fit(),
    # FEの3つ目以降の効果は、`effects[0]`と同じ同一性だけのキーとして抽出する。
    "FE.effects_third": lambda d: FE(
        d, "y", ["x1"], ["cluster", "t", "entity"]
    ).fit(),
    "FEIV": lambda d: FEIV(
        d, "y", ["x2"], ["x1"], ["z", "z2"], ["entity"]
    ).fit(),
    "FEIV_GMM": lambda d: FEIV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity"],
        options=FEIVOptions(estimator="gmm"),
    ).fit(),
    "RE": lambda d: RE(d, "y", ["x1"], ["entity"]).fit(),
    "DID": lambda d: DID(d, "y", "d", "start", "entity", "t").fit(),
}


def _did_by_time(d: pl.DataFrame) -> object:
    """`treatment_time`は`time`と同じdtypeが要るので、差し替えられた`t`の値から作り直す。

    入れ子のdtype（`List`等）の`t`では作り直さない。`time`が先に拒否されるので`start`は読まれず、
    欠損を含む入れ子の列は取り込み自体が失敗しうる。
    """
    if not d["t"].dtype.is_nested():
        start = (
            pl.when(pl.col("start") == 3)
            .then(pl.col("t").get(3))
            .when(pl.col("start") == 4)
            .then(pl.col("t").get(4))
        )
        d = d.with_columns(start=start)
    return DID(d, "y", "d", "start", "entity", "t").fit()


TIME_FITS = {
    "FE.effects_time": lambda d: FE(d, "y", ["x1"], ["entity", "t"]).fit(),
    "FE.dk_time": lambda d: FE(
        d,
        "y",
        ["x1"],
        ["entity"],
        options=FEOptions(cov_type="dk", dk_time="t"),
    ).fit(),
    "FEIV.effects_time": lambda d: FEIV(
        d, "y", ["x2"], ["x1"], ["z", "z2"], ["entity", "t"]
    ).fit(),
    "FEIV.dk_time": lambda d: FEIV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity"],
        options=FEIVOptions(cov_type="dk", dk_time="t"),
    ).fit(),
    "FEIV_GMM.effects_time": lambda d: FEIV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity", "t"],
        options=FEIVOptions(estimator="gmm"),
    ).fit(),
    "FEIV_GMM.dk_time": lambda d: FEIV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity"],
        options=FEIVOptions(estimator="gmm", cov_type="dk", dk_time="t"),
    ).fit(),
    "RE.effects_time": lambda d: RE(d, "y", ["x1"], ["entity", "t"]).fit(),
    "RE.dk_time": lambda d: RE(
        d,
        "y",
        ["x1"],
        ["entity"],
        options=REOptions(cov_type="dk", dk_time="t"),
    ).fit(),
    "DID.time": _did_by_time,
}

# 同一性だけのキーに使えないdtype / 時点のキーに使えないdtypeと、メッセージ中の呼び名。
UNSUPPORTED_IDENTITY_DTYPES = [
    (pl.UInt128, "UInt128"),
    (pl.Duration, "Duration"),
    (pl.Time, "Time"),
    (pl.Decimal(18, 0), "Decimal"),
    (pl.Binary, "Binary"),
    (pl.List(pl.Int64), "List"),
    (pl.Array(pl.Int64, 2), "Array"),
    (pl.Struct({"a": pl.Int64}), "Struct"),
    (pl.Struct({"UInt128": pl.Int64}), "Struct"),
    *NESTED_UINT128_DTYPES,
    *NESTED_LOOKALIKE_DTYPES,
    *EXTENSION_DTYPES,
    *MAP_DTYPES,
]
UNSUPPORTED_TIME_DTYPES = [
    (pl.Boolean, "Boolean"),
    *UNSUPPORTED_IDENTITY_DTYPES,
]


def _with_key(frame, column, dtype):
    """`column`を、グループ構造を保ったまま`dtype`のキー列に置き換える。"""
    base = pl.col(column)
    if dtype == pl.String:
        expr = base.cast(pl.String)
    elif dtype == pl.Categorical:
        expr = base.cast(pl.String).cast(pl.Categorical)
    elif dtype == pl.Enum([str(i) for i in range(10)]):
        expr = base.cast(pl.String).cast(dtype)
    elif dtype == pl.Date:
        expr = base.cast(pl.Int32).cast(pl.Date)
    elif dtype == pl.Datetime or isinstance(dtype, pl.Datetime):
        expr = base.cast(pl.Int64).cast(dtype)
    else:
        expr = base.cast(dtype)
    return frame.with_columns(expr.alias(column))


def _assert_same_result(result, expected):
    assert result.params == expected.params
    assert result.std_errors == expected.std_errors


# ── 同一性だけのキー: entity・cluster ───────────────────────────────

IDENTITY_OK = [
    pl.Int8,
    pl.UInt16,
    pl.Int64,
    pl.Float64,
    pl.Float32,
    pl.String,
    pl.Categorical,
    pl.Enum([str(i) for i in range(10)]),
    pl.Date,
    pl.Datetime,
    pl.Datetime("ns"),
]


@pytest.mark.parametrize("method", list(CLUSTER_FITS))
@pytest.mark.parametrize("dtype", IDENTITY_OK, ids=str)
def test_supported_cluster_dtypes_give_the_same_result(frame, method, dtype):
    """整数・浮動小数・文字列・カテゴリ・Dateのクラスター列は、同じグループなら全手法で
    整数の列と同じ結果になる。
    """
    fit = CLUSTER_FITS[method]

    _assert_same_result(fit(_with_key(frame, "cluster", dtype)), fit(frame))


@pytest.mark.parametrize("method", list(ENTITY_FITS))
@pytest.mark.parametrize("dtype", IDENTITY_OK, ids=str)
def test_supported_entity_dtypes_give_the_same_result(frame, method, dtype):
    fit = ENTITY_FITS[method]

    _assert_same_result(fit(_with_key(frame, "entity", dtype)), fit(frame))


def test_boolean_cluster_matches_the_same_grouping_as_strings(frame):
    """`Boolean`は2グループのクラスター列として使える（文字列の同じ分け方と同じ結果）。"""
    keyed = frame.with_columns((pl.col("cluster") % 2 == 0).alias("cluster"))
    as_text = keyed.with_columns(pl.col("cluster").cast(pl.String))

    _assert_same_result(
        CLUSTER_FITS["OLS"](keyed), CLUSTER_FITS["OLS"](as_text)
    )


@pytest.mark.parametrize("method", list(CLUSTER_FITS))
@pytest.mark.parametrize(
    ("dtype", "label"),
    UNSUPPORTED_IDENTITY_DTYPES,
    ids=[x[1] for x in UNSUPPORTED_IDENTITY_DTYPES],
)
def test_unsupported_dtype_as_cluster_raises(frame, method, dtype, label):
    """`cluster`に使えないdtypeを渡すと、全手法でdtype名入りの`ValidationError`。"""
    df = frame.with_columns(unused_column(dtype).alias("cluster"))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="cluster",
        dtype=label,
        argument="cluster",
        data_argument="data",
    ):
        CLUSTER_FITS[method](df)


@pytest.mark.parametrize("method", list(CLUSTER_FITS))
@pytest.mark.parametrize(
    ("storage", "name"),
    [
        (pl.Int64, "my_ext"),
        (pl.UInt128, "my_ext"),
        (pl.Int64, "registered_ext"),
    ],
    ids=["Int64", "UInt128", "registered"],
)
def test_extension_cluster_with_values_is_a_validation_error(
    frame, method, storage, name
):
    """値の入った`Extension`の列（`register_extension_type`で登録した型を含む）を
    `cluster`に渡すと、ストレージ型によらず`COLUMN_UNSUPPORTED_DTYPE`
    （列の取り込み時の`INTERNAL_ERROR`にならない）。
    """
    # polars 1.38.1では`cast`でExtensionにならない（元の型のまま）ので、
    # コンストラクタでdtypeを指定して作る。
    values = frame["cluster"].cast(pl.Int64).cast(storage).to_list()
    extension = pl.Series("cluster", values, dtype=pl.Extension(name, storage))
    df = frame.with_columns(extension)

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="cluster",
        dtype="Extension",
        argument="cluster",
        data_argument="data",
    ):
        CLUSTER_FITS[method](df)


@pytest.mark.parametrize("method", list(ENTITY_FITS))
@pytest.mark.parametrize(
    ("dtype", "label"),
    UNSUPPORTED_IDENTITY_DTYPES,
    ids=[x[1] for x in UNSUPPORTED_IDENTITY_DTYPES],
)
def test_unsupported_dtype_as_entity_raises(frame, method, dtype, label):
    df = frame.with_columns(unused_column(dtype).alias("entity"))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="entity",
        dtype=label,
        argument=_key_argument("entity", method),
        data_argument="data",
    ):
        ENTITY_FITS[method](df)


# ── 時点のキー: effects[1]・dk_time ───────────────────────────────────────

# 時点は0..5の1桁のため、文字列としての順序と時点の順序が一致する。
TIME_OK = [
    pl.Int8,
    pl.Int64,
    pl.Float64,
    pl.String,
    pl.Categorical,
    pl.Date,
    pl.Datetime,
    pl.Datetime("ns"),
]


@pytest.mark.parametrize("method", list(TIME_FITS))
@pytest.mark.parametrize("dtype", TIME_OK, ids=str)
def test_supported_time_dtypes_give_the_same_result(frame, method, dtype):
    fit = TIME_FITS[method]

    _assert_same_result(fit(_with_key(frame, "t", dtype)), fit(frame))


@pytest.mark.parametrize("method", list(TIME_FITS))
@pytest.mark.parametrize(
    ("dtype", "label"),
    UNSUPPORTED_TIME_DTYPES,
    ids=[x[1] for x in UNSUPPORTED_TIME_DTYPES],
)
def test_unsupported_dtype_as_time_raises(frame, method, dtype, label):
    """`effects[1]`・`dk_time`に使えないdtypeを渡すと、時点列用のメッセージで拒否する。"""
    df = frame.with_columns(unused_column(dtype).alias("t"))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="t",
        dtype=label,
        argument=_key_argument("t", method),
        data_argument="data",
    ):
        TIME_FITS[method](df)


# ── 浮動小数のキーのNaN・無限大 ─────────────────────────────────────

NON_FINITE = [
    (float("nan"), "NaN"),
    (float("inf"), "inf"),
    (float("-inf"), "-inf"),
]


def _scatter(frame, column, value):
    return frame.with_columns(
        frame[column].cast(pl.Float64).scatter(2, value).alias(column)
    )


@pytest.mark.parametrize(
    "bad", [x[0] for x in NON_FINITE], ids=[x[1] for x in NON_FINITE]
)
@pytest.mark.parametrize(
    ("column", "fits"),
    [
        ("cluster", CLUSTER_FITS),
        ("entity", ENTITY_FITS),
        ("t", TIME_FITS),
    ],
    ids=["cluster", "entity", "time"],
)
def test_non_finite_float_key_raises_for_every_method(
    frame, column, fits, bad
):
    """浮動小数のキー列のNaN・無限大は、全手法・全役割で数値列と同じメッセージで拒否する。"""
    df = _scatter(frame, column, bad)

    for method, fit in fits.items():
        with raises_error(
            ErrorCode.COLUMN_NON_FINITE,
            column=column,
            value=approx_param(bad),
            row=2,
            argument=_key_argument(column, method),
            data_argument="data",
        ):
            fit(df)


def test_non_finite_float_key_error_counts_every_bad_value(frame):
    """キー列でも`count`は列内の全件数で、`row`・`value`は最初の1件（行2のNaN）。"""
    bad = (
        frame["cluster"]
        .cast(pl.Float64)
        .scatter([2, 5, 7], [float("nan"), float("inf"), float("-inf")])
    )
    df = frame.with_columns(bad.alias("cluster"))

    for method, fit in CLUSTER_FITS.items():
        with raises_error(
            ErrorCode.COLUMN_NON_FINITE,
            column="cluster",
            value=approx_param(float("nan")),
            row=2,
            count=3,
            argument=_key_argument("cluster", method),
            data_argument="data",
        ):
            fit(df)


# 許可するdtype（役割ごと）× 役割 × 手法。nullの検査はdtypeに依らない共通の経路だが、
# dtypeごとの抽出（文字列・カテゴリ・日時などの因子化）の前に確実に走ることを、
# 許可するdtypeすべてで確かめる。手法ごとに別のテストにして、落ちた手法が分かるようにする。
KEY_ROLES = [
    ("cluster", CLUSTER_FITS, IDENTITY_OK),
    ("entity", ENTITY_FITS, IDENTITY_OK),
    ("t", TIME_FITS, TIME_OK),
]
NULL_KEY_CASES = [
    (column, method, fit, dtype)
    for column, fits, dtypes in KEY_ROLES
    for method, fit in fits.items()
    for dtype in dtypes
]


def _key_argument(column, method):
    """キー列`column`を渡した引数名（時点の列は、手法によって`effects`・`dk_time`・`time`）。"""
    if column == "entity":
        return "entity" if method.startswith("DID") else "effects"
    if column != "t":
        return column
    if method.startswith("DID"):
        return "time"
    return "dk_time" if method.endswith("dk_time") else "effects"


def _assert_missing_key_raises(fit, df, column, method, count):
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column=column,
        count=count,
        argument=_key_argument(column, method),
        data_argument="data",
    ):
        fit(df)


@pytest.mark.parametrize(
    ("column", "method", "fit", "dtype"),
    NULL_KEY_CASES,
    ids=[
        f"{column}-{method}-{dtype}"
        for column, method, _, dtype in NULL_KEY_CASES
    ],
)
def test_null_key_raises_for_every_method(frame, column, method, fit, dtype):
    """キー列のnullは、全手法・全役割・許可する全dtypeで拒否する。

    nullの検査は列の`null_count`だけを見るので、位置は変えない
    （位置による違いは`test_null_key_is_rejected_at_any_row`が確かめる）。
    """
    df = _with_key(frame, column, dtype)
    df = df.with_columns(df[column].scatter(MIDDLE_ROW, None).alias(column))

    _assert_missing_key_raises(fit, df, column, method, count=1)


@pytest.mark.parametrize("position", ["first", "middle", "last"])
def test_null_key_is_rejected_at_any_row(frame, position):
    """nullの行が先頭・中間・末尾のどこでも、同じエラーで拒否する。

    検査が行ごとの走査に変わっても位置で取りこぼさないための、1手法・1dtypeの
    ガード。他の手法・dtypeは`test_null_key_raises_for_every_method`が覆う。
    """
    row = {"first": 0, "middle": MIDDLE_ROW, "last": frame.height - 1}[
        position
    ]
    method = "OLS"
    df = _with_key(frame, "cluster", pl.Int64)
    df = df.with_columns(df["cluster"].scatter(row, None).alias("cluster"))

    _assert_missing_key_raises(
        CLUSTER_FITS[method], df, "cluster", method, count=1
    )


@pytest.mark.parametrize("dtype", [pl.Null, pl.Int64, pl.String], ids=str)
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    [
        (column, method, fit)
        for column, fits, _ in KEY_ROLES
        for method, fit in fits.items()
    ],
    ids=[
        f"{column}-{method}"
        for column, fits, _ in KEY_ROLES
        for method in fits
    ],
)
def test_all_null_key_column_counts_every_row_as_missing(
    frame, column, method, fit, dtype
):
    """全てnullの列は、`Null`dtypeでも型を持つ列でも、全行が欠損したキー列として拒否する。

    全行がnullなら「グループが2つ未満」のような別の理由より先に欠損を報告する。
    """
    df = frame.with_columns(
        pl.Series(column, [None] * frame.height, dtype=dtype)
    )

    _assert_missing_key_raises(fit, df, column, method, count=frame.height)


def test_null_boolean_cluster_raises_for_every_method(frame):
    """`Boolean`のクラスター列（2グループとして使える）のnullも拒否する。"""
    df = frame.with_columns((pl.col("cluster") % 2 == 0).alias("cluster"))
    df = df.with_columns(df["cluster"].scatter(2, None).alias("cluster"))

    for method, fit in CLUSTER_FITS.items():
        _assert_missing_key_raises(fit, df, "cluster", method, count=1)


# ── 空・空白だけのラベル: 欠損値が`""`に書き換わったものを1グループにしない ────
# 文字列・`Categorical`・`Enum`のラベルが空文字列・空白だけ（Unicodeの`White_Space`だけでできた文字列。Rustの`str::trim`で空になるもの）
# のキー列は、全手法・全役割で拒否する。数値・日時のラベルは空にならないので対象外。
# `"NA"`・`"null"`や前後に空白のあるラベルは、正当なラベルとしてそのまま使う。

# `Enum`は、カテゴリに空白のラベルを含める必要があるので、列ごとに作る。
ENUM = "enum"
BLANK_LABELS = ["", " ", "   ", "\t", "\n", "\u3000", "\u00a0"]
BLANK_CASES = [
    *[(pl.String, blank) for blank in BLANK_LABELS],
    (pl.Categorical, ""),
    (pl.Categorical, " "),
    (ENUM, ""),
    (ENUM, " "),
]
ROLE_CASES = [
    (column, method, fit)
    for column, fits, _ in KEY_ROLES
    for method, fit in fits.items()
]


def _labelled_key(frame, column, dtype, labels):
    """`column`をグループ構造を保ったまま文字列ラベルにし、`labels`（行→ラベル）で上書きして
    `dtype`（`String`・`Categorical`・`ENUM`）の列にする。
    """
    values = frame[column].cast(pl.String).to_list()
    for row, label in labels.items():
        values[row] = label
    if dtype == ENUM:
        dtype = pl.Enum(sorted({*values, *(str(i) for i in range(10))}))
    series = pl.Series(column, values, dtype=pl.String).cast(dtype)
    return frame.with_columns(series)


def _assert_blank_key_raises(fit, df, column, method, count, row):
    with raises_error(
        ErrorCode.COLUMN_BLANK_LABEL,
        column=column,
        count=count,
        row=row,
        argument=_key_argument(column, method),
        data_argument="data",
    ):
        fit(df)


@pytest.mark.parametrize(
    ("dtype", "blank"),
    BLANK_CASES,
    ids=[f"{dtype}-{blank!r}" for dtype, blank in BLANK_CASES],
)
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_blank_key_label_raises_for_every_method(
    frame, column, method, fit, dtype, blank
):
    """空・空白だけのラベルは、全手法・全役割・ラベルを持つ全dtypeで、件数と最初の行つきで拒否する。"""
    df = _labelled_key(frame, column, dtype, {2: blank, 40: blank})

    _assert_blank_key_raises(fit, df, column, method, count=2, row=2)


@pytest.mark.parametrize("row", [0, 30, 59], ids=["first", "middle", "last"])
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_single_blank_key_label_is_found_at_any_row(
    frame, column, method, fit, row
):
    df = _labelled_key(frame, column, pl.String, {row: ""})

    _assert_blank_key_raises(fit, df, column, method, count=1, row=row)


@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_different_blank_labels_are_counted_together(
    frame, column, method, fit
):
    """空文字列と空白だけの別のラベルは別々のグループでも、まとめて数え、最初の行を報告する。"""
    df = _labelled_key(frame, column, pl.String, {7: " ", 3: "", 20: "\t"})

    _assert_blank_key_raises(fit, df, column, method, count=3, row=3)


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, ENUM], ids=str)
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_all_blank_key_column_counts_every_row(
    frame, column, method, fit, dtype
):
    df = _labelled_key(
        frame, column, dtype, {row: " " for row in range(frame.height)}
    )

    _assert_blank_key_raises(
        fit, df, column, method, count=frame.height, row=0
    )


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, ENUM], ids=str)
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_null_key_is_reported_before_a_blank_label(
    frame, column, method, fit, dtype
):
    """nullと空白ラベルが混在する列は、欠損値として報告する（欠損値の検査が先）。"""
    df = _labelled_key(frame, column, dtype, {2: ""})
    df = df.with_columns(df[column].scatter(5, None).alias(column))

    _assert_missing_key_raises(fit, df, column, method, count=1)


# 順序が整数の0..9と同じになるよう、ラベルは辞書順に並べる（グループの並びが変わると、
# 標準誤差が丸めの範囲で変わりうる）。
IDENTITY_TOKENS = sorted(
    [" A", "-", "A", "A ", "N/A", "NA", "NaN", "None", "n/a", "null"]
)
TIME_TOKENS = sorted(["NA", "NaN", "None", "null", "A ", " A"])


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, ENUM], ids=str)
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_missing_value_tokens_and_padded_labels_are_ordinary_labels(
    frame, column, method, fit, dtype
):
    """`"NA"`・`"null"`・`"None"`・`"NaN"`や、前後に空白のあるラベル（`"A "`と`" A"`と`"A"`）は
    別々の正当なラベルで、整数のキーと同じグループ分け・同じ結果になる。
    """
    tokens = TIME_TOKENS if column == "t" else IDENTITY_TOKENS
    labels = {
        row: tokens[value] for row, value in enumerate(frame[column].to_list())
    }
    df = _labelled_key(frame, column, dtype, labels)

    _assert_same_result(fit(df), fit(frame))


@pytest.mark.parametrize("char", ["\u200b", "\ufeff", "\u2060"], ids=repr)
def test_invisible_characters_outside_white_space_are_ordinary_labels(
    frame, char
):
    """空白の定義はUnicodeの`White_Space`で、ゼロ幅スペース等（`White_Space`ではない）は
    見た目が空でも拒否しない。前後に空白のあるラベルと同じく、そのまま別のラベルとして使う。
    """
    fit = CLUSTER_FITS["OLS"]
    labels = {row: f"g{value}" for row, value in enumerate(frame["cluster"])}
    labels[2] = char

    fit(_labelled_key(frame, "cluster", pl.String, labels))


@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_blank_enum_category_absent_from_the_data_is_accepted(
    frame, column, method, fit
):
    """データに現れない`Enum`のカテゴリが空・空白だけでも拒否しない（行に現れるラベルだけを検査する）。"""
    dtype = pl.Enum([str(i) for i in range(10)] + ["", " "])
    series = frame[column].cast(pl.String).cast(dtype)
    df = frame.with_columns(series.alias(column))

    _assert_same_result(fit(df), fit(frame))


@pytest.mark.parametrize("present", [False, True], ids=["absent", "present"])
@pytest.mark.parametrize(
    ("column", "method", "fit"),
    ROLE_CASES,
    ids=[f"{column}-{method}" for column, method, _ in ROLE_CASES],
)
def test_enum_category_named_like_an_unreadable_dtype_is_accepted(
    frame, column, method, fit, present
):
    """カテゴリ名が`UInt128`の`Enum`は、取り込めないdtypeと取り違えずに受け付ける
    （dtypeの文字列表現にはカテゴリ名が入る）。カテゴリがデータに現れない場合と、
    最後のカテゴリの行ラベルを`UInt128`にして現れる場合の両方で、同じ結果になる
    （最後のラベルを置き換えるのは、グループの並びを保って結果の丸めを変えないため）。
    """
    labels = [str(i) for i in range(10)]
    if present:
        labels[-1] = "UInt128"
    dtype = pl.Enum(labels if present else [*labels, "UInt128"])
    series = frame[column].cast(pl.String).replace("9", labels[-1]).cast(dtype)
    df = frame.with_columns(series.alias(column))

    _assert_same_result(fit(df), fit(frame))


C_STAT_FITS = {
    "IV": CLUSTER_FITS["IV"],
    "FEIV_GMM": CLUSTER_FITS["FEIV_GMM"],
}


@pytest.mark.parametrize("method", list(C_STAT_FITS))
def test_enum_category_named_like_an_unreadable_dtype_is_read_again_after_fit(
    frame, method
):
    """推定後のメソッドは保持したデータからキー列を読み直すので、カテゴリ名が`UInt128`の
    `Enum`のクラスター列でも、`fit()`のときと同じく受け付ける。
    """
    labels = [*(str(i) for i in range(9)), "UInt128"]
    keyed = frame.with_columns(
        pl.col("cluster")
        .cast(pl.String)
        .replace("9", "UInt128")
        .cast(pl.Enum(labels))
        .alias("cluster")
    )

    got = C_STAT_FITS[method](keyed).c_stat(variables=["x1"])

    expected = C_STAT_FITS[method](frame).c_stat(variables=["x1"])
    assert got.statistic == expected.statistic


# ── 時点の順序: 桁が上がる・月や年をまたぐ時点でも、時系列順になる ───────────


def _long_panel() -> pl.DataFrame:
    """8エンティティ×15期。時点の共通ショックが強い系列相関を持ち、DKの重みが効く。"""
    rng = np.random.default_rng(5)
    n_entities, n_periods = 8, 15
    common = np.zeros(n_periods)
    for k in range(1, n_periods):
        common[k] = 0.9 * common[k - 1] + 0.4 * rng.normal()
    rows = [(e, t) for e in range(n_entities) for t in range(n_periods)]
    x1 = rng.normal(size=len(rows))
    u = np.array([common[t] * (1 + 0.3 * rng.normal()) for _, t in rows])
    return pl.DataFrame(
        {
            "entity": [e for e, _ in rows],
            "period": [t for _, t in rows],
            "x1": x1,
            "y": 0.5 * x1 + u + 0.3 * x1 * u,
        }
    )


def _dk_se(df: pl.DataFrame, column: str) -> float:
    options = FEOptions(cov_type="dk", dk_time=column, dk_bandwidth=3)
    return (
        FE(df, "y", ["x1"], ["entity"], options=options).fit().std_errors["x1"]
    )


def _assert_same_se(ours: float, ref: float, label: str) -> None:
    """時点列の型・行順だけが違うDKの標準誤差が一致する。"""
    assert_close(
        ours,
        ref,
        f"{label}/std_errors/x1",
        rtol=TOLERANCES["key_columns"]["rtol_invariant"],
        atol=0.0,
    )


def _month_start(period: int) -> dt.date:
    """2019年9月から`period`か月後の月初（年をまたぐ）。"""
    month0 = 8 + period
    return dt.date(2019 + month0 // 12, month0 % 12 + 1, 1)


def test_date_and_datetime_time_orders_follow_chronology():
    """月・年をまたぐ`Date`や、単位・小数秒の違う`Datetime`でも、DKの標準誤差は
    ゼロ埋め文字列の時点（辞書順＝時系列順）と一致する。
    """
    panel = _long_panel()
    padded = panel.with_columns(
        pl.col("period").cast(pl.String).str.zfill(3).alias("t_padded")
    )
    expected = _dk_se(padded, "t_padded")

    dates = [_month_start(p) for p in range(15)]
    as_date = panel.with_columns(
        pl.col("period").replace_strict(range(15), dates).alias("t_date")
    )
    _assert_same_se(_dk_se(as_date, "t_date"), expected, "date")

    for unit in ("us", "ns"):
        as_datetime = as_date.with_columns(
            pl.col("t_date").cast(pl.Datetime(unit)).alias("t_dt")
        )
        _assert_same_se(_dk_se(as_datetime, "t_dt"), expected, unit)

    fractional = as_date.with_columns(
        (
            pl.col("t_date").cast(pl.Datetime("us"))
            + pl.duration(seconds=3, microseconds=250000)
        ).alias("t_frac")
    )
    _assert_same_se(_dk_se(fractional, "t_frac"), expected, "fractional")


def test_row_order_does_not_change_the_dk_result():
    """行の並びを入れ替えても、時点の順序はキーの値で決まり結果は変わらない。"""
    panel = _long_panel()
    padded = panel.with_columns(
        pl.col("period").cast(pl.String).str.zfill(3).alias("t_padded")
    )

    shuffled = padded.sample(fraction=1.0, shuffle=True, seed=1)

    _assert_same_se(
        _dk_se(shuffled, "t_padded"), _dk_se(padded, "t_padded"), "shuffled"
    )


# ── タイムゾーン付きのDatetime ──────────────────────────────────────


def _aware(frame, column):
    return frame.with_columns(
        pl.col(column).cast(pl.Int64).cast(pl.Datetime("us", "UTC"))
    )


@pytest.mark.parametrize("method", list(CLUSTER_FITS))
def test_datetime_with_time_zone_is_rejected_as_cluster(frame, method):
    """タイムゾーン付きの`Datetime`は、対処法を示すメッセージで拒否する。"""
    with raises_error(
        ErrorCode.COLUMN_TIMEZONE_NOT_SUPPORTED,
        column="cluster",
        time_zone="UTC",
        argument="cluster",
        data_argument="data",
    ):
        CLUSTER_FITS[method](_aware(frame, "cluster"))


@pytest.mark.parametrize("method", list(ENTITY_FITS))
def test_datetime_with_time_zone_is_rejected_as_entity(frame, method):
    with raises_error(
        ErrorCode.COLUMN_TIMEZONE_NOT_SUPPORTED,
        column="entity",
        time_zone="UTC",
        argument=_key_argument("entity", method),
        data_argument="data",
    ):
        ENTITY_FITS[method](_aware(frame, "entity"))


@pytest.mark.parametrize("method", list(TIME_FITS))
def test_datetime_with_time_zone_is_rejected_as_time(frame, method):
    with raises_error(
        ErrorCode.COLUMN_TIMEZONE_NOT_SUPPORTED,
        column="t",
        time_zone="UTC",
        argument=_key_argument("t", method),
        data_argument="data",
    ):
        TIME_FITS[method](_aware(frame, "t"))


def test_removing_the_time_zone_makes_the_column_usable(frame):
    """メッセージが示す対処（`replace_time_zone(None)`）で、同じ結果が得られる。"""
    expected = TIME_FITS["FE.dk_time"](frame)
    aware = _aware(frame, "t")

    naive = aware.with_columns(pl.col("t").dt.replace_time_zone(None))

    _assert_same_result(TIME_FITS["FE.dk_time"](naive), expected)
