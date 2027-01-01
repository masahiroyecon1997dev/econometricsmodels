"""DIDの`ValidationError`・`ComputationError`の境界のテスト。

役割分担:
    - 構造・API・定義式との照合: `test_did_api.py`
    - `ValidationError`/`ComputationError` パス: このファイル
    - 主リファレンス（R `did`）との数値照合: `test_did_reference.py`
    - 独立実装（R `fixest`）とのクロスチェック: `test_did_crosscheck.py`
"""

from __future__ import annotations

import polars as pl
import pytest
from _did_helpers import (
    TIMES,
    fit_panel,
    noisy_panel,
    staggered_panel,
)
from _errors import raises_error
from econometricsmodels import (
    DID,
    ComputationError,
    DIDOptions,
    ErrorCode,
    ValidationError,
)

# `staggered_panel`の各列と、それを渡す引数・オプション。
_COLUMNS = [
    ("y", "y"),
    ("d", "treated"),
    ("adopt", "treatment_time"),
    ("id", "entity"),
    ("year", "time"),
    ("cl", "cluster"),
]
_CLUSTERED = {"cov_type": "cluster", "cluster": "cl"}


def _with_first(
    data: pl.DataFrame, column: str, value: object
) -> pl.DataFrame:
    """`column`の最初の行を`value`にする。"""
    return _with_row(data, column, 0, value)


def _with_row(
    data: pl.DataFrame, column: str, row: int, value: object
) -> pl.DataFrame:
    """`column`の`row`行目（0始まり）を`value`にする。"""
    return data.with_columns(
        pl.when(pl.int_range(pl.len()) == row)
        .then(pl.lit(value))
        .otherwise(column)
        .alias(column)
    )


def _as_strings(data: pl.DataFrame) -> pl.DataFrame:
    """時点と処置時点を`"p1"`のような文字列にする。"""
    return data.with_columns(
        pl.format("p{}", "year").alias("year"),
        pl.when(pl.col("d") == 1)
        .then(pl.format("p{}", "adopt"))
        .alias("adopt"),
    )


def _as_dates(data: pl.DataFrame, dtype: pl.DataType) -> pl.DataFrame:
    return data.with_columns(
        pl.date(2000 + pl.col("year"), 1, 1).cast(dtype).alias("year"),
        pl.date(2000 + pl.col("adopt"), 1, 1).cast(dtype).alias("adopt"),
    )


# ── ValidationError（入力データ） ─────────────────────────────────────


@pytest.mark.parametrize("column,argument", _COLUMNS)
def test_missing_columns(column: str, argument: str) -> None:
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND, column=column, argument=argument
    ):
        fit_panel(staggered_panel().drop(column), **_CLUSTERED)


@pytest.mark.parametrize("column,argument", _COLUMNS)
def test_missing_values(column: str, argument: str) -> None:
    # 処置群の行の`treatment_time`の欠損は別の`code`。
    if column == "adopt":
        data = staggered_panel().filter(pl.col("d") == 1)
        with raises_error(
            ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS, argument=argument
        ):
            fit_panel(
                pl.concat(
                    [
                        _with_first(data, column, None),
                        staggered_panel().filter(pl.col("d") == 0),
                    ]
                )
            )
        return
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL, column=column, argument=argument
    ):
        fit_panel(_with_first(staggered_panel(), column, None), **_CLUSTERED)


@pytest.mark.parametrize("column", ["y", "d", "year"])
def test_non_finite_values(column: str) -> None:
    data = staggered_panel().with_columns(pl.col(column).cast(pl.Float64))
    if column == "year":
        data = data.with_columns(pl.col("adopt").cast(pl.Float64))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column=column):
        fit_panel(_with_first(data, column, float("inf")))


@pytest.mark.parametrize("column,argument", _COLUMNS)
def test_unusable_dtypes(column: str, argument: str) -> None:
    data = staggered_panel().with_columns(pl.concat_list(column).alias(column))
    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column=column, argument=argument
    ):
        fit_panel(data, **_CLUSTERED)


@pytest.mark.parametrize("column", ["id", "cl", "year"])
def test_blank_labels(column: str) -> None:
    columns = ["year", "adopt"] if column == "year" else [column]
    data = staggered_panel().with_columns(pl.col(columns).cast(pl.String))
    with raises_error(ErrorCode.COLUMN_BLANK_LABEL, column=column, row=50):
        fit_panel(_with_row(data, column, 50, " "), **_CLUSTERED)


def test_outcome_out_of_the_supported_magnitude() -> None:
    with raises_error(ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE, column="y"):
        fit_panel(staggered_panel().with_columns(pl.col("y") * 1e80))


def test_outcome_and_time_values() -> None:
    data = staggered_panel()
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="y"):
        fit_panel(_with_first(data, "y", float("nan")))
    with raises_error(ErrorCode.COLUMN_CONTAINS_NULL, column="year"):
        fit_panel(_with_first(data, "year", None))
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="year"):
        fit_panel(data.with_columns(pl.col("year") > 3))


def test_empty_data() -> None:
    with raises_error(ErrorCode.TREATED_GROUP_EMPTY, column="d"):
        fit_panel(staggered_panel().clear())


@pytest.mark.parametrize(
    "roles,column,argument,other_argument",
    [
        (("y", "y", "adopt", "id", "year"), "y", "treated", "y"),
        (("y", "d", "d", "id", "year"), "d", "treatment_time", "treated"),
        (("y", "d", "year", "id", "year"), "year", "time", "treatment_time"),
        (("y", "d", "adopt", "year", "year"), "year", "entity", "time"),
        (("y", "d", "adopt", "id", "id"), "id", "entity", "time"),
        (("y", "id", "adopt", "id", "year"), "id", "entity", "treated"),
    ],
)
def test_the_same_column_cannot_have_two_roles(
    roles: tuple, column: str, argument: str, other_argument: str
) -> None:
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column=column,
        argument=argument,
        other_argument=other_argument,
    ):
        DID(staggered_panel(), *roles).fit()


def test_treatment_indicator_and_time_must_agree() -> None:
    data = staggered_panel()
    with raises_error(ErrorCode.TREATMENT_INDICATOR_NOT_BINARY, row=50):
        fit_panel(_with_row(data, "d", 50, 2))
    with raises_error(ErrorCode.TREATED_GROUP_EMPTY):
        fit_panel(
            data.with_columns(
                pl.lit(0).alias("d"), pl.lit(None).alias("adopt")
            )
        )
    with raises_error(ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS, column="adopt"):
        fit_panel(data.with_columns(pl.lit(None).alias("adopt")))
    with raises_error(
        ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS, column="adopt", row=20
    ):
        fit_panel(_with_row(data, "adopt", 20, 3))
    with raises_error(
        ErrorCode.TREATMENT_TIME_AFTER_LAST_PERIOD, count=114, row=48
    ):
        fit_panel(data.with_columns(pl.col("adopt") + 10))


def test_any_value_on_a_control_row_is_rejected_as_not_null() -> None:
    floats = staggered_panel().with_columns(
        pl.col("year", "adopt").cast(pl.Float64)
    )
    with raises_error(ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS):
        fit_panel(floats.with_columns(pl.col("adopt").fill_null(float("nan"))))
    labels = _as_strings(staggered_panel())
    with raises_error(ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS):
        fit_panel(labels.with_columns(pl.col("adopt").fill_null("")))


def test_treatment_time_values() -> None:
    data = staggered_panel()
    # 48行目は処置群の先頭の個体（個体8）の最初の行。
    floats = data.with_columns(pl.col("year", "adopt").cast(pl.Float64))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="adopt", row=48):
        fit_panel(_with_row(floats, "adopt", 48, float("nan")))
    labels = _as_strings(data)
    with raises_error(ErrorCode.COLUMN_BLANK_LABEL, column="adopt", row=48):
        fit_panel(_with_row(labels, "adopt", 48, " "))
    with raises_error(
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        column="adopt",
        dtype="i32",
        time_column="year",
        time_dtype="i64",
    ):
        fit_panel(data.with_columns(pl.col("adopt").cast(pl.Int32)))
    # 時間単位だけが違う`Datetime`は、単位まで表示する。
    dated = _as_dates(data, pl.Datetime("us"))
    with raises_error(
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        dtype="Datetime(ms)",
        time_dtype="Datetime(us)",
    ):
        fit_panel(dated.with_columns(pl.col("adopt").cast(pl.Datetime("ms"))))


def test_enum_columns_need_the_same_categories() -> None:
    labels = dict(zip(TIMES, "abcdef", strict=True))
    time = pl.Enum(list("abcdef"))
    data = staggered_panel().with_columns(
        pl.col("year", "adopt").replace_strict(labels, return_dtype=time)
    )
    wider = pl.Enum([*"abcdef", "z"])
    with raises_error(
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        dtype="Enum",
        time_dtype="Enum",
    ):
        fit_panel(
            data.with_columns(pl.col("adopt").cast(pl.String).cast(wider))
        )


@pytest.mark.parametrize(
    "dtype,name",
    [
        (pl.Float64, "f64"),
        (pl.String, "String"),
        (pl.Categorical, "Categorical"),
        (pl.Enum(list("123456")), "Enum"),
    ],
    ids=["float", "str", "categorical", "enum"],
)
def test_relative_time_in_values_needs_integer_times(
    dtype: pl.DataType, name: str
) -> None:
    data = staggered_panel()
    if dtype != pl.Float64:
        data = data.with_columns(pl.col("year", "adopt").cast(pl.String))
    data = data.with_columns(pl.col("year", "adopt").cast(dtype))
    with raises_error(
        ErrorCode.RELATIVE_TIME_VALUES_UNSUPPORTED,
        column="year",
        dtype=name,
    ):
        fit_panel(data, relative_time="values")


@pytest.mark.parametrize(
    "dtype,name",
    [(pl.Date, "Date"), (pl.Datetime, "Datetime")],
    ids=["date", "datetime"],
)
def test_relative_time_in_values_rejects_dates(
    dtype: pl.DataType, name: str
) -> None:
    with raises_error(
        ErrorCode.RELATIVE_TIME_VALUES_UNSUPPORTED,
        column="year",
        dtype=name,
    ):
        fit_panel(_as_dates(staggered_panel(), dtype), relative_time="values")


def test_values_that_cannot_be_counted_are_rejected() -> None:
    data = staggered_panel().with_columns(
        pl.col("year", "adopt").replace_strict(
            {1: -(2**63), 2: 0, 3: 1, 4: 2, 5: 3, 6: 2**63 - 1}
        )
    )
    with raises_error(ErrorCode.RELATIVE_TIME_VALUES_UNSUPPORTED):
        fit_panel(data, relative_time="values")
    # 期の順番で数える既定では推定できる。
    assert fit_panel(data).params == fit_panel(staggered_panel()).params


def test_cluster_column_errors() -> None:
    with raises_error(ErrorCode.CLUSTER_COUNT_TOO_SMALL):
        fit_panel(
            staggered_panel().with_columns(pl.lit(1).alias("cl")),
            **_CLUSTERED,
        )
    varying = staggered_panel().with_columns(pl.col("year").alias("cl"))
    with raises_error(ErrorCode.COLUMN_VARIES_WITHIN_ENTITY, column="cl"):
        fit_panel(varying, **_CLUSTERED)


def test_panel_structure() -> None:
    data = staggered_panel()
    with raises_error(
        ErrorCode.COLUMN_VARIES_WITHIN_ENTITY, column="d", row=1
    ):
        fit_panel(_with_first(data.with_columns(pl.col("d") * 0 + 1), "d", 0))
    with raises_error(
        ErrorCode.COLUMN_VARIES_WITHIN_ENTITY, column="adopt", row=49
    ):
        fit_panel(_with_row(data, "adopt", 49, 4))
    with raises_error(
        ErrorCode.TIME_DUPLICATED_WITHIN_ENTITY, column="year", row=162
    ):
        fit_panel(pl.concat([data, data.head(1)]))
    with raises_error(
        ErrorCode.TREATED_OBSERVATIONS_WITHOUT_BASE_PERIOD,
        count=36,
        row=48,
        anticipation=2,
    ):
        fit_panel(data, anticipation=2)
    with raises_error(ErrorCode.NEVER_TREATED_GROUP_EMPTY):
        fit_panel(data.filter(pl.col("d") == 1))
    with raises_error(ErrorCode.POST_TREATMENT_EFFECTS_NOT_ESTIMABLE):
        fit_panel(
            data.filter(
                (pl.col("d") == 0) | (pl.col("year") < pl.col("adopt"))
            ).with_columns(pl.col("adopt").replace_strict({3: 6, 4: 6, 5: 6}))
        )


# ── ValidationError（入力データ: 共変量） ───────────────────────────────


def _with_x(data: pl.DataFrame) -> pl.DataFrame:
    return data.with_columns(
        x=((pl.col("id") * 5 + pl.col("year") * 3) % 11) / 3.0
    )


def test_missing_covariate_column() -> None:
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND, column="x", argument="covariates"
    ):
        fit_panel(staggered_panel(), covariates=["x"])


@pytest.mark.parametrize(
    "value,code",
    [
        (None, ErrorCode.COLUMN_CONTAINS_NULL),
        (float("nan"), ErrorCode.COLUMN_NON_FINITE),
        (float("inf"), ErrorCode.COLUMN_NON_FINITE),
    ],
)
def test_covariate_values_must_be_finite(
    value: float | None, code: ErrorCode
) -> None:
    data = _with_first(_with_x(staggered_panel()), "x", value)

    with raises_error(code, column="x", argument="covariates"):
        fit_panel(data, covariates=["x"])


def test_covariates_must_be_numeric() -> None:
    data = staggered_panel().with_columns(x=pl.col("id").cast(pl.String))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="x", argument="covariates"
    ):
        fit_panel(data, covariates=["x"])


def test_covariate_out_of_the_supported_magnitude() -> None:
    data = _with_x(staggered_panel()).with_columns(pl.col("x") * 1e80)

    with raises_error(ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE, column="x"):
        fit_panel(data, covariates=["x"])


def test_a_covariate_listed_twice() -> None:
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x", argument="covariates"
    ):
        fit_panel(_with_x(staggered_panel()), covariates=["x", "x"])


@pytest.mark.parametrize(
    "column,argument",
    [
        ("y", "y"),
        ("d", "treated"),
        ("adopt", "treatment_time"),
        ("year", "time"),
        ("id", "entity"),
    ],
)
def test_a_covariate_cannot_have_another_role(
    column: str, argument: str
) -> None:
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column=column,
        argument=argument,
        other_argument="covariates",
    ):
        fit_panel(staggered_panel(), covariates=[column])


def test_the_cluster_column_can_also_be_a_covariate() -> None:
    res = fit_panel(
        staggered_panel(), cov_type="cluster", cluster="cl", covariates=["cl"]
    )

    assert (res.cluster_used, res.covariates) == ("cl", ["cl"])


def test_too_few_controls_for_the_outcome_regression() -> None:
    # 処置されない個体が2、処置される個体が8。回帰の係数は3個。
    rows = [
        (
            unit,
            t,
            float(unit * t % 7),
            int(unit >= 2),
            2 if unit >= 2 else None,
        )
        for unit in range(10)
        for t in (1, 2)
    ]
    data = pl.DataFrame(
        rows, schema=["id", "year", "y", "d", "adopt"], orient="row"
    ).with_columns(x1=pl.col("id") % 5, x2=pl.col("id") % 3)

    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        stage="OUTCOME_REGRESSION",
        group="control",
        cohort="2",
        time="2",
    ):
        fit_panel(data, covariates=["x1", "x2"])


def test_too_few_treated_rows_in_repeated_cross_sections() -> None:
    # 反復クロスセクションは、処置群の回帰も期ごとに当てはめる。各期の処置群が2行で、
    # 係数は3個。
    rows = [
        (t, float(i * t % 7), int(i < 2), 2 if i < 2 else None, i % 5, i % 3)
        for t in (1, 2)
        for i in range(12)
    ]
    data = pl.DataFrame(
        rows, schema=["year", "y", "d", "adopt", "x1", "x2"], orient="row"
    )

    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        stage="OUTCOME_REGRESSION",
        group="treated",
        cohort="2",
        time="2",
    ):
        fit_panel(
            data,
            entity=None,
            repeated_cross_section=True,
            covariates=["x1", "x2"],
        )


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize(
    "option,value",
    [
        ("cov_type", "hc1"),
        ("control_group", "never"),
        ("relative_time", "time"),
    ],
)
def test_unknown_option_values(option: str, value: str) -> None:
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE, option=option, value=value
    ):
        fit_panel(staggered_panel(), **{option: value})


def test_negative_anticipation() -> None:
    with raises_error(ErrorCode.ANTICIPATION_NEGATIVE, value=-1):
        fit_panel(staggered_panel(), anticipation=-1)


@pytest.mark.parametrize(
    "name,value",
    [
        ("anticipation", True),
        ("anticipation", 1.0),
        ("repeated_cross_section", 1),
        ("control_group", None),
        ("relative_time", 1),
    ],
)
def test_options_reject_other_types(name: str, value: object) -> None:
    with pytest.raises(TypeError, match=name):
        DIDOptions(**{name: value})
    options = DIDOptions()
    with pytest.raises(TypeError, match=name):
        setattr(options, name, value)


def test_entity_none_needs_repeated_cross_section() -> None:
    with raises_error(ErrorCode.REPEATED_CROSS_SECTION_REQUIRED):
        fit_panel(staggered_panel(), None)
    with raises_error(
        ErrorCode.OPTION_UNUSED, option="repeated_cross_section"
    ):
        fit_panel(staggered_panel(), repeated_cross_section=True)


def test_cluster_options() -> None:
    with raises_error(ErrorCode.CLUSTER_REQUIRED):
        fit_panel(staggered_panel(), cov_type="cluster")
    with raises_error(ErrorCode.OPTION_UNUSED, option="cluster"):
        fit_panel(staggered_panel(), cluster="cl")


@pytest.mark.parametrize("level", [0.0, 1.0, -0.5, 2.0])
def test_confidence_level_out_of_range(level: float) -> None:
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=level):
        fit_panel(staggered_panel(), confidence_level=level)


def test_settings_are_reported_before_the_data() -> None:
    not_binary = staggered_panel().with_columns(pl.col("d") + 2)
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE):
        fit_panel(not_binary, confidence_level=2.0)
    # 使われないオプションは、必須の指定の欠落より先。
    with raises_error(ErrorCode.OPTION_UNUSED, option="cluster"):
        fit_panel(staggered_panel(), None, cluster="cl")


# ── ValidationError（pre_trend_test()） ───────────────────────────────


def _one_cohort_panel() -> pl.DataFrame:
    """`staggered_panel`の、処置されない個体と時点3の群だけの時点2〜6。"""
    return (
        staggered_panel()
        .filter(pl.col("adopt").is_null() | (pl.col("adopt") == 3))
        .filter(pl.col("year") >= 2)
    )


def test_pre_trend_test_without_a_period_before_the_base() -> None:
    """処置前が基準期だけの群しか無いと、検定する係数が無い（`fit()`は成功する）。"""
    res = fit_panel(_one_cohort_panel())

    with raises_error(ErrorCode.PRE_TREND_PERIODS_EMPTY):
        res.pre_trend_test()


# ── ComputationError ──────────────────────────────────────────────────


def test_pre_trend_test_with_every_coefficient_left_out() -> None:
    # 時点1を時点2の写しにし、時点2の`y`を定数にすると、処置前の比較の標準誤差が0になる。
    one_period = (
        _one_cohort_panel()
        .filter(pl.col("year") <= 3)
        .with_columns(
            pl.when(pl.col("year") == 2).then(0.0).otherwise("y").alias("y")
        )
    )
    data = pl.concat(
        [
            one_period.filter(pl.col("year") == 2).with_columns(
                pl.lit(1, dtype=pl.Int64).alias("year")
            ),
            one_period,
        ]
    )
    res = fit_panel(data)

    with raises_error(
        ErrorCode.PRE_TREND_COEFFICIENTS_ALL_EXCLUDED,
        mixed_relative_times=[],
        zero_std_error_relative_times=["-2"],
    ):
        res.pre_trend_test()


def test_pre_trend_test_without_any_variation() -> None:
    """揺らぎが無ければ処置前の係数の標準誤差はすべて0で、検定できる係数が無い。"""
    res = fit_panel(noisy_panel(noise=frozenset()))

    with raises_error(
        ErrorCode.PRE_TREND_COEFFICIENTS_ALL_EXCLUDED,
        mixed_relative_times=[],
        zero_std_error_relative_times=["-3", "-2"],
    ):
        res.pre_trend_test()


def test_pre_trend_test_with_a_singular_covariance() -> None:
    res = fit_panel(
        staggered_panel().with_columns(pl.col("id") % 3),
        None,
        repeated_cross_section=True,
        cov_type="cluster",
        cluster="id",
    )

    with raises_error(
        ErrorCode.PRE_TREND_COVARIANCE_SINGULAR, n_coefficients=3, n_units=3
    ):
        res.pre_trend_test()


# 傾向スコアと回帰の失敗は、群と時点を`time`列の値で示す。
def test_a_covariate_that_separates_the_groups_names_the_cell() -> None:
    data = _as_dates(
        staggered_panel().with_columns(x=pl.col("d").cast(pl.Float64)),
        pl.Date,
    )

    with raises_error(
        ErrorCode.SEPARATION_DETECTED,
        stage="PROPENSITY_SCORE_MODEL",
        cohort="2003-01-01",
        time="2001-01-01",
    ):
        fit_panel(data, covariates=["x"])


def test_a_covariate_that_predicts_the_cohort_is_separation() -> None:
    data = _with_x(staggered_panel()).with_columns(
        x=pl.col("x") / 10 + pl.col("d") * 5
    )

    with raises_error(
        ErrorCode.SEPARATION_DETECTED,
        stage="PROPENSITY_SCORE_MODEL",
        cohort="p3",
        time="p1",
    ):
        fit_panel(_as_strings(data), covariates=["x"])


def test_a_constant_covariate_is_collinear_with_the_intercept() -> None:
    data = staggered_panel().with_columns(x=pl.lit(2.0))

    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR,
        stage="PROPENSITY_SCORE_MODEL",
        cohort="3",
        time="1",
    ):
        fit_panel(data, covariates=["x"])


def test_trimming_every_control_is_an_error() -> None:
    # 共変量がほぼ何も説明しないと、傾向スコアは処置群の割合（1200/1204 > 0.995）になる。
    rows = [
        (unit, t, float(unit % (9 - 2 * t)), int(unit >= 4), 2, unit % 2)
        for unit in range(1204)
        for t in (1, 2)
    ]
    data = pl.DataFrame(
        rows, schema=["id", "year", "y", "d", "adopt", "x"], orient="row"
    ).with_columns(adopt=pl.when(pl.col("d") == 1).then("adopt"))

    with raises_error(
        ErrorCode.PROPENSITY_SCORE_CONTROLS_ALL_TRIMMED,
        cohort="2",
        time="2",
    ):
        fit_panel(data, covariates=["x"])


def test_covariates_collinear_among_the_controls_name_the_regression() -> None:
    # `x2`は対照では`x1`の2倍で、処置群では違うので、傾向スコアは推定できる。
    data = _with_x(staggered_panel()).with_columns(
        x2=pl.when(pl.col("d") == 0)
        .then(pl.col("x") * 2)
        .otherwise(pl.col("x") * 2 + (pl.col("id") % 3) - 1)
    )

    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR,
        stage="OUTCOME_REGRESSION",
        group="control",
        cohort="3",
        time="1",
    ):
        fit_panel(data, covariates=["x", "x2"])


# ── 例外クラスの継承 ──────────────────────────────────────────────────


def test_validation_error_is_value_error() -> None:
    with pytest.raises(ValueError) as caught:
        fit_panel(staggered_panel(), anticipation=-1)
    assert isinstance(caught.value, ValidationError)


def test_computation_error_is_runtime_error() -> None:
    res = fit_panel(
        staggered_panel().with_columns(pl.col("id") % 3),
        None,
        repeated_cross_section=True,
        cov_type="cluster",
        cluster="id",
    )

    with pytest.raises(RuntimeError) as caught:
        res.pre_trend_test()
    assert isinstance(caught.value, ComputationError)
