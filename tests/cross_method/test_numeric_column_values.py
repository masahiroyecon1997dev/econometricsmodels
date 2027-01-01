"""全手法共通の、数値列の欠損値（null）・NaN・無限大と、値の大きさの窓のテスト。

数値として使う列は手法・ロールごとに別の抽出箇所を通り、複数列を順に処理する
ループもある。先頭の列だけを調べるループや、特定の列だけ検査を飛ばす経路を見逃さない
ように、各手法が使う数値列の全てに、nullとNaNと±infを入れて確認する（`fit()`の
`y`・`x`・IVの各変数、`predict()`・`augment()`の`new_data`の全ての`x`列）。
キー列（`cluster`・`effects`・`dk_time`）は`test_key_columns.py`が担う。

値の大きさの窓（最大絶対値が`[1e-70, 1e70]`の外の列を拒否する）は、下の「大きさの窓」の節が、
`fit()`の使う数値列の全てと重み、境界の内側の尺度不変性、窓の対象外の列（`predict()`の
`new_data`・時刻とクラスターのキー列）を確かめる。診断の`variables`は`test_ols_breusch_pagan.py`。
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import assert_close
from _dtype_helpers import make_frame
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
    Heckman,
    IVOptions,
    Logit,
    MultinomialLogit,
    OLSOptions,
    OrderedLogit,
    OrderedProbit,
    Probit,
    Tobit,
)

# 壊す行（`fit()`の入力、`new_data`のどちらでも同じ位置で報告される）。
ROW = 1


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return make_frame()


# 壊し方 → エラー。nullは件数、NaN・無限大は値と行番号を報告する。
BAD_VALUES = [
    pytest.param(None, id="null"),
    pytest.param(float("nan"), id="NaN"),
    pytest.param(float("inf"), id="inf"),
    pytest.param(float("-inf"), id="-inf"),
]


def _break(frame: pl.DataFrame, column: str, bad: float | None, row: int):
    """`column`の`row`行目だけを`bad`（`None`ならnull）に置き換える。"""
    return frame.with_columns(
        frame[column].cast(pl.Float64).scatter(row, bad).alias(column)
    )


def _assert_rejected(
    call,
    column: str,
    argument: str,
    data_argument: str,
    bad: float | None,
    row: int,
) -> None:
    where = {
        "column": column,
        "argument": argument,
        "data_argument": data_argument,
    }
    if bad is None:
        expected = {"code": ErrorCode.COLUMN_CONTAINS_NULL, "count": 1}
    else:
        expected = {
            "code": ErrorCode.COLUMN_NON_FINITE,
            "row": row,
            "value": approx_param(bad),
            "count": 1,
        }
    with raises_error(**expected, **where):
        call()


# ── fit(): 使う数値列の全て ───────────────────────────────────────────

# 手法 → (`fit()`、使う数値列と、その列を渡した引数の組)。複数の`x`を渡し、後ろの列も確かめる。重み（WLS）は
# 0以下・null・NaNを重み専用のメッセージで拒否するため、ここには含めない
# （`test_wls_validation.py`の`test_non_positive_weight_raises`・`test_nan_weight_raises`・
# `test_null_weight_raises`が担う）。重みの大きさの窓は、下の「大きさの窓」の節が別に確かめる。
FIT_CASES = {
    "OLS": (
        lambda d: OLS(d, "y", ["x1", "x2"]).fit(),
        [("y", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "WLS": (
        lambda d: WLS(d, "y", ["x1", "x2"], "w").fit(),
        [("y", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "Logit": (
        lambda d: Logit(d, "y01", ["x1", "x2"]).fit(),
        [("y01", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "Probit": (
        lambda d: Probit(d, "y01", ["x1", "x2"]).fit(),
        [("y01", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "Tobit": (
        lambda d: Tobit(d, "yc", ["x1", "x2"]).fit(),
        [("yc", "y"), ("x1", "x"), ("x2", "x")],
    ),
    # 選択されない行の値は、大きさの窓と欠損の検査の対象外（`y`はnullでなければならない）。
    # `x2`はアウトカム式だけ、`x1`・`z`は選択式（全行が対象）。
    "Heckman": (
        lambda d: Heckman(d, "ys", ["x2"], "s", ["x1", "z"]).fit(),
        [("ys", "y"), ("x2", "x"), ("x1", "x_select"), ("z", "x_select")],
    ),
    "MultinomialLogit": (
        lambda d: MultinomialLogit(d, "yo", ["x1", "x2"]).fit(),
        [("yo", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "OrderedLogit": (
        lambda d: OrderedLogit(d, "yo", ["x1", "x2"]).fit(),
        [("yo", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "OrderedProbit": (
        lambda d: OrderedProbit(d, "yo", ["x1", "x2"]).fit(),
        [("yo", "y"), ("x1", "x"), ("x2", "x")],
    ),
    # IVは役割ごとに別の抽出箇所を通る（被説明変数・内生・外生・操作変数）。
    "IV": (
        lambda d: IV(d, "y", ["x2"], ["x1"], ["z", "z2"]).fit(),
        [
            ("y", "y"),
            ("x2", "x_exog"),
            ("x1", "x_endog"),
            ("z", "instruments"),
            ("z2", "instruments"),
        ],
    ),
    "FE": (
        lambda d: FE(d, "y", ["x1", "x2"], ["entity"]).fit(),
        [("y", "y"), ("x1", "x"), ("x2", "x")],
    ),
    "FEIV": (
        lambda d: FEIV(d, "y", ["x2"], ["x1"], ["z", "z2"], ["entity"]).fit(),
        [
            ("y", "y"),
            ("x2", "x_exog"),
            ("x1", "x_endog"),
            ("z", "instruments"),
            ("z2", "instruments"),
        ],
    ),
    "FEIV_GMM": (
        lambda d: FEIV(
            d,
            "y",
            ["x2"],
            ["x1"],
            ["z", "z2"],
            ["entity"],
            options=FEIVOptions(estimator="gmm"),
        ).fit(),
        [
            ("y", "y"),
            ("x2", "x_exog"),
            ("x1", "x_endog"),
            ("z", "instruments"),
            ("z2", "instruments"),
        ],
    ),
    "RE": (
        lambda d: RE(d, "y", ["x1", "x2"], ["entity"]).fit(),
        [("y", "y"), ("x1", "x"), ("x2", "x")],
    ),
    # 時点の2列（`time`・`treatment_time`）は大きさの窓の対象外のキー列なので、下で別に確かめる。
    "DID": (
        lambda d: DID(
            d,
            "y",
            "d",
            "start",
            "entity",
            "t",
            options=DIDOptions(covariates=["x1"]),
        ).fit(),
        [("y", "y"), ("d", "treated"), ("x1", "covariates")],
    ),
}

FIT_COLUMN_CASES = [
    (method, column, argument)
    for method, (_, columns) in FIT_CASES.items()
    for column, argument in columns
]


@pytest.mark.parametrize("bad", BAD_VALUES)
@pytest.mark.parametrize(
    ("method", "column", "argument"),
    FIT_COLUMN_CASES,
    ids=[f"{method}-{column}" for method, column, _ in FIT_COLUMN_CASES],
)
def test_bad_value_in_any_used_column_raises_in_fit(
    frame, method, column, argument, bad
):
    """使う数値列のどれにnull・NaN・無限大があっても、その列名で拒否する。"""
    fit, _ = FIT_CASES[method]
    df = _break(frame, column, bad, ROW)

    # Heckmanの`y`・`x`の、選択された行の欠損は専用のエラーになる。
    if method == "Heckman" and bad is None and argument in ("y", "x"):
        assert frame["s"][ROW]
        with raises_error(
            ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS,
            column=column,
            argument=argument,
            selected="s",
            count=1,
        ):
            fit(df)
        return
    _assert_rejected(lambda: fit(df), column, argument, "data", bad, ROW)


@pytest.mark.parametrize("method", list(FIT_CASES))
def test_fit_succeeds_when_no_value_is_broken(frame, method):
    """対照: 同じ`fit()`でも壊さなければ成功する（上のテストの失敗は壊した値による）。"""
    fit, _ = FIT_CASES[method]

    fit(frame)


# `start`が値を持つ（処置群の）行。
TREATED_ROW = 6


@pytest.mark.parametrize("bad", BAD_VALUES)
@pytest.mark.parametrize(
    ("column", "argument", "row"),
    [("t", "time", ROW), ("start", "treatment_time", TREATED_ROW)],
    ids=["time", "treatment_time"],
)
def test_bad_value_in_a_did_period_column_raises(
    frame, column, argument, row, bad
):
    """時点の2列も、欠損・NaN・無限大を列名つきで拒否する。"""
    assert frame["start"][TREATED_ROW] is not None
    periods = frame.with_columns(pl.col("t", "start").cast(pl.Float64))
    df = _break(periods, column, bad, row)
    fit = partial(FIT_CASES["DID"][0], df)

    # `treatment_time`の処置群の行の欠損は、専用のエラーになる。
    if bad is None and column == "start":
        with raises_error(
            ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS,
            column=column,
            argument=argument,
            selected="d",
            count=1,
        ):
            fit()
        return
    _assert_rejected(fit, column, argument, "data", bad, row)


# ── predict()・augment(): new_dataの全てのx列 ─────────────────────────

# 手法 → `fit()`済みの結果（`x=["x1", "x2"]`）。`predict()`・`augment()`を持つ手法。
FITTED = {
    "OLS": lambda d: OLS(d, "y", ["x1", "x2"]).fit(),
    "WLS": lambda d: WLS(d, "y", ["x1", "x2"], "w").fit(),
    "Logit": lambda d: Logit(d, "y01", ["x1", "x2"]).fit(),
    "Probit": lambda d: Probit(d, "y01", ["x1", "x2"]).fit(),
    "Tobit": lambda d: Tobit(d, "yc", ["x1", "x2"]).fit(),
    "Heckman": lambda d: Heckman(
        d, "ys", ["x1", "x2"], "s", ["x1", "z"]
    ).fit(),
    "MultinomialLogit": lambda d: MultinomialLogit(
        d, "yo", ["x1", "x2"]
    ).fit(),
    "OrderedLogit": lambda d: OrderedLogit(d, "yo", ["x1", "x2"]).fit(),
    "OrderedProbit": lambda d: OrderedProbit(d, "yo", ["x1", "x2"]).fit(),
}

NEW_DATA_CASES = [
    (method, column, call)
    for method in FITTED
    for column in ["x1", "x2"]
    for call in ["predict", "augment"]
]


@pytest.mark.parametrize("bad", BAD_VALUES)
@pytest.mark.parametrize(
    ("method", "column", "call"),
    NEW_DATA_CASES,
    ids=[
        f"{method}-{column}-{call}" for method, column, call in NEW_DATA_CASES
    ],
)
def test_bad_value_in_any_new_data_column_raises(
    frame, method, column, call, bad
):
    """`new_data`のどの`x`列にnull・NaN・無限大があっても、その列名で拒否する。

    先頭の`x1`だけを調べるループは、`x2`の値を見逃す。
    """
    res = FITTED[method](frame)
    new_data = _break(frame.select("x1", "x2").head(5), column, bad, ROW)

    _assert_rejected(
        lambda: getattr(res, call)(new_data=new_data),
        column,
        "x",
        "new_data",
        bad,
        ROW,
    )


def test_new_data_with_valid_values_is_accepted(frame):
    """対照: 同じ`new_data`でも壊さなければ、全手法の`predict()`・`augment()`が通る。"""
    new_data = frame.select("x1", "x2").head(5)

    for fit in FITTED.values():
        res = fit(frame)
        prediction = res.predict(new_data=new_data)
        # 順序モデルの`predict()`はカテゴリごとの確率の列の`dict`
        columns = (
            prediction.values()
            if isinstance(prediction, dict)
            else [prediction]
        )
        assert all(len(column) == 5 for column in columns)
        assert res.augment(new_data=new_data).height == 5


# ── 大きさの窓: fit()の使う数値列の全て ───────────────────────────────

# 列の最大絶対値が`[1e-70, 1e70]`の外なら拒否する。2乗した量（平方和・分散）が溢れる・潰れる
# 領域を、誤った標準誤差を黙って返す代わりに入口で止める。窓は全手法・全数値列で共通。
LOWER, UPPER = 1e-70, 1e70

# 窓の外（境界の外側1%）と中（境界の内側1%）。
OUTSIDE = [
    pytest.param(1.01 * UPPER, id="too_large"),
    pytest.param(0.99 * LOWER, id="too_small"),
]
INSIDE = [
    pytest.param(0.99 * UPPER, id="upper_edge"),
    pytest.param(1.01 * LOWER, id="lower_edge"),
]


def _with_max_abs(
    frame: pl.DataFrame, column: str, target: float
) -> pl.DataFrame:
    """`column`を定数倍して、最大絶対値を`target`にする。"""
    values = frame[column].cast(pl.Float64)
    largest = values.abs().max()
    return frame.with_columns((values * (target / largest)).alias(column))


@pytest.mark.parametrize("target", OUTSIDE)
@pytest.mark.parametrize(
    ("method", "column", "argument"),
    FIT_COLUMN_CASES,
    ids=[f"{method}-{column}" for method, column, _ in FIT_COLUMN_CASES],
)
def test_column_outside_the_magnitude_window_raises_in_fit(
    frame, method, column, argument, target
):
    """使う数値列のどれが窓の外でも、その列名・最大絶対値・窓の端で拒否する。"""
    fit, _ = FIT_CASES[method]
    df = _with_max_abs(frame, column, target)

    with raises_error(
        ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE,
        column=column,
        argument=argument,
        data_argument="data",
        value=approx_param(target),
        lower=LOWER,
        upper=UPPER,
    ):
        fit(df)


# 尺度を変えても係数の検定統計量が変わらない列。`y`は、値そのものが意味を持つ二値・順序の
# 被説明変数（`y01`・`yo`）を除く。Tobitの`yc`は0で打ち切るので、正の定数倍でも同じモデル。
_NONLINEAR_BINARY_OR_ORDERED = {
    "Logit",
    "Probit",
    "MultinomialLogit",
    "OrderedLogit",
    "OrderedProbit",
}
INSIDE_CASES = [
    (method, column)
    for method, (_, columns) in FIT_CASES.items()
    for column, argument in columns
    if argument != "x" or column == "x1"
    if not (argument == "y" and method in _NONLINEAR_BINARY_OR_ORDERED)
    # 0/1の指示の列は、尺度を変えると値の検査で拒否される。
    if argument != "treated"
]
INSIDE_TOLERANCE = TOLERANCES["numeric_column_values"]


@pytest.mark.parametrize("target", INSIDE)
@pytest.mark.parametrize(
    ("method", "column"),
    INSIDE_CASES,
    ids=[f"{method}-{column}" for method, column in INSIDE_CASES],
)
def test_column_inside_the_magnitude_window_gives_the_same_t_statistics(
    frame, method, column, target
):
    """対照: 窓の端の内側まで列の尺度を変えても`fit()`が通り、検定統計量は尺度1のときと
    同じ（標準誤差が`0`・`inf`になる誤りは、ここで検出される）。"""
    fit, _ = FIT_CASES[method]
    # 多項ロジットは同じ係数名の行がカテゴリごとにあるので、カテゴリもキーに含める。
    expected = {
        (r["param_name"], r.get("category"), r.get("equation")): r["test_stat"]
        for r in fit(frame).params_table()
    }

    scaled = fit(_with_max_abs(frame, column, target))

    for row in scaled.params_table():
        key = (row["param_name"], row.get("category"), row.get("equation"))
        assert_close(
            row["test_stat"],
            expected[key],
            f"{method} {column} {key}",
            **INSIDE_TOLERANCE,
        )


@pytest.mark.parametrize("target", OUTSIDE)
def test_weight_outside_the_magnitude_window_raises(frame, target):
    """重みの列も窓の対象（WLSと、IVの`weight`オプション。`FIT_CASES`は重みを含まない）。"""
    df = _with_max_abs(frame, "w", target)
    where = {
        "column": "w",
        "data_argument": "data",
        "value": approx_param(target),
    }
    with raises_error(
        ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE, argument="weight", **where
    ):
        WLS(df, "y", ["x1", "x2"], "w").fit()
    with raises_error(
        ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE, argument="weight", **where
    ):
        IV(
            df, "y", ["x2"], ["x1"], ["z", "z2"], options=IVOptions(weight="w")
        ).fit()


@pytest.mark.parametrize("target", INSIDE)
def test_weight_inside_the_magnitude_window_gives_the_same_t_statistics(
    frame, target
):
    """対照: 重みを定数倍しても結果は変わらない（窓の端の内側まで）。"""
    options = IVOptions(weight="w")
    cases = [
        lambda d: WLS(d, "y", ["x1", "x2"], "w").fit(),
        lambda d: IV(
            d, "y", ["x2"], ["x1"], ["z", "z2"], options=options
        ).fit(),
    ]
    varying = frame.with_columns((1.0 + pl.col("x1") ** 2).alias("w"))
    for fit in cases:
        expected = {
            r["param_name"]: r["test_stat"]
            for r in fit(varying).params_table()
        }
        scaled = fit(_with_max_abs(varying, "w", target))
        for row in scaled.params_table():
            assert_close(
                row["test_stat"],
                expected[row["param_name"]],
                f"weight {row['param_name']}",
                **INSIDE_TOLERANCE,
            )


def test_all_zero_column_is_not_rejected_by_the_magnitude_window(frame):
    """全ゼロの列は窓の外とはみなさない。別の検査が、列ごとの理由で拒否する。"""
    with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR):
        OLS(
            frame.with_columns(pl.lit(0.0).alias("x1")), "y", ["x1", "x2"]
        ).fit()
    with raises_error(ErrorCode.OUTCOME_CONSTANT, column="y"):
        OLS(frame.with_columns(pl.lit(0.0).alias("y")), "y", ["x1"]).fit()
    with raises_error(ErrorCode.WEIGHT_NOT_POSITIVE):
        WLS(frame.with_columns(pl.lit(0.0).alias("w")), "y", ["x1"], "w").fit()


def test_a_few_tiny_values_in_a_well_scaled_column_are_accepted(frame):
    """窓は最大絶対値で判定する。一部の値だけが極小でも、2乗が0になるだけで結果は変わらない。"""
    tiny = frame["x1"].cast(pl.Float64).scatter(3, 1e-200)
    expected = OLS(frame.with_columns(tiny.alias("x1")), "y", ["x1"]).fit()
    zeroed = OLS(
        frame.with_columns(tiny.scatter(3, 0.0).alias("x1")), "y", ["x1"]
    ).fit()

    for name, value in expected.params.items():
        assert_close(
            value,
            zeroed.params[name],
            f"params {name}",
            **INSIDE_TOLERANCE,
        )


# ── 大きさの窓: 対象外の列 ────────────────────────────────────────────


@pytest.mark.parametrize("scale", [1e100, 1e-100], ids=["large", "small"])
def test_key_columns_are_not_subject_to_the_magnitude_window(frame, scale):
    """時刻（`hac_time`）とクラスターのキー列は数値として使わず、順位・ラベルとして扱うので、
    値が窓の外でも通る。"""
    keyed = frame.with_columns(
        (pl.col("t").cast(pl.Float64) * scale).alias("time_key"),
        ((pl.col("cluster") + 1).cast(pl.Float64) * scale).alias("group_key"),
    )
    # 時刻は行ごとに異なる必要があるので、1つのエンティティの時系列だけを使う。
    one_entity = keyed.filter(pl.col("entity") == 0)

    OLS(
        one_entity,
        "y",
        ["x1"],
        options=OLSOptions(
            cov_type="hac", hac_bandwidth=1, hac_time="time_key"
        ),
    ).fit()
    OLS(
        keyed,
        "y",
        ["x1"],
        options=OLSOptions(cov_type="cluster", cluster="group_key"),
    ).fit()


# ── 大きさの窓: predict()・augment()のnew_dataは対象外 ──────────────────

# 手法ごとに、`predict()`が返す値は`x'β`の符号で決まるので、上側と下側を別々に確かめる。
NEW_DATA_VALUES = [
    pytest.param(1e100, id="large"),
    pytest.param(-1e100, id="large_negative"),
    pytest.param(1e-100, id="small"),
]


@pytest.mark.parametrize("value", NEW_DATA_VALUES)
@pytest.mark.parametrize("method", list(FITTED))
def test_new_data_outside_the_magnitude_window_is_accepted(
    frame, method, value
):
    """新しいデータは有限なら受け付ける（`x'β`が飽和した予測値を返す用途があり、2乗を作らない）。"""
    res = FITTED[method](frame)
    new_data = pl.DataFrame({"x1": [value, value], "x2": [value, 0.0]})

    res.predict(new_data=new_data)
    assert res.augment(new_data=new_data).height == 2


@pytest.mark.parametrize("bad", BAD_VALUES)
@pytest.mark.parametrize("method", list(FITTED))
def test_new_data_still_rejects_non_finite_values_outside_the_window(
    frame, method, bad
):
    """窓を外しても、欠損値・NaN・無限大の検査は残る（極端な値と一緒でも同じ列名で拒否する）。"""
    res = FITTED[method](frame)
    new_data = pl.DataFrame({"x1": [1e100, 1.0], "x2": [1.0, 1.0]})

    _assert_rejected(
        lambda: res.predict(new_data=_break(new_data, "x1", bad, 1)),
        "x1",
        "x",
        "new_data",
        bad,
        1,
    )


# ── 非有限値の件数 ────────────────────────────────────────────────────


def test_non_finite_error_counts_every_non_finite_value_of_the_column(frame):
    """`count`は列内の非有限値の全件数で、`row`・`value`は最初の1件。"""
    bad = frame["x1"].cast(pl.Float64)
    bad = bad.scatter(2, float("inf")).scatter(4, float("nan"))
    bad = bad.scatter(6, float("-inf"))
    df = frame.with_columns(bad.alias("x1"))
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="x1",
        argument="x",
        data_argument="data",
        row=2,
        value="inf",
        count=3,
    ):
        OLS(df, "y", ["x1", "x2"]).fit()


def test_non_finite_error_counts_only_the_first_bad_column(frame):
    """列をまたいでは数えない。最初に失敗した列の件数だけを報告する。"""
    df = frame.with_columns(
        frame["x1"].cast(pl.Float64).scatter(1, float("nan")).alias("x1"),
        frame["x2"].cast(pl.Float64).scatter([0, 3], float("inf")).alias("x2"),
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE, column="x1", row=1, count=1
    ):
        OLS(df, "y", ["x1", "x2"]).fit()
