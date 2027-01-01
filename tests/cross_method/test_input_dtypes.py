"""全手法共通の入力列のdtypeのテスト。

polarsの数値dtype（小さい整数型・`Float16`・`Int128`・`Decimal`）が、推定に使わない列に
含まれていても`fit()`を壊さないこと、`x`・`y`として`Float64`列と同じ結果で使えることを
確認する。数値として使えないdtype（文字列・日付・時刻等）は`ValidationError`になる。
dtypeごとの許可・拒否の方針は`docs/guide/accepted-data.md`が正本。
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close
from _dtype_helpers import (
    MAP_DTYPES,
    NON_NUMERIC_DTYPES,
    NUMERIC_DTYPES,
    UNUSED_COLUMN_DTYPES,
    N,
    dtype_id,
    make_frame,
    unused_column,
)
from _errors import approx_param, raises_error
from _hac_helpers import ROW_TIME, with_row_time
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
    Heckman,
    IVOptions,
    Logit,
    MultinomialLogit,
    OLSOptions,
    OrderedLogit,
    OrderedProbit,
    Probit,
    Tobit,
    WLSOptions,
)

_TOL = TOLERANCES["input_dtypes"]
RTOL_DTYPE = _TOL["rtol_dtype"]
RTOL_HAC_TIME = _TOL["rtol_hac_time"]


def _flat_params(params: dict) -> dict[str, float]:
    """多項ロジットの入れ子の`params`は、`"カテゴリ/係数名"`の平坦な辞書にする。"""
    flat = {}
    for key, value in params.items():
        if isinstance(value, dict):
            flat |= {f"{key}/{name}": v for name, v in value.items()}
        else:
            flat[key] = value
    return flat


def _assert_same_params(result, expected) -> None:
    """入力の型だけが違う推定で、係数が一致する。"""
    assert_dict_close(
        _flat_params(result.params),
        _flat_params(expected.params),
        "params",
        rtol=RTOL_DTYPE,
        atol=0.0,
    )


@pytest.fixture(scope="module")
def base() -> pl.DataFrame:
    """整数値の`x1`・`x2`と、それに線形に依存する`y`（Float64）。"""
    rng = np.random.default_rng(7)
    x1 = rng.integers(0, 100, N)
    x2 = rng.integers(0, 100, N)
    y = 1.0 + 0.5 * x1 - 0.2 * x2 + rng.normal(0.0, 1.0, N)
    return pl.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.mark.parametrize("dtype", UNUSED_COLUMN_DTYPES, ids=dtype_id)
def test_unused_column_of_any_dtype_does_not_break_fit(base, dtype):
    """推定に使わない列がどのdtypeでも、`fit()`は未使用列を無視して成功する。

    指名されない列は読まないので、推定に使えないdtype（`UInt128`、中に`UInt128`を持つ
    ネスト型を含む）の列があっても失敗しない。
    """
    df = base.with_columns(unused_column(dtype))

    result = OLS(df, y="y", x=["x1", "x2"]).fit()

    expected = OLS(base, y="y", x=["x1", "x2"]).fit()
    assert result.params == expected.params


@pytest.mark.parametrize("dtype", NUMERIC_DTYPES, ids=dtype_id)
def test_numeric_dtype_as_x_matches_float64(base, dtype):
    """どの数値dtypeを`x`に使っても、`Float64`列と同じ推定結果になる。"""
    df = base.with_columns(pl.col("x1").cast(dtype), pl.col("x2").cast(dtype))

    result = OLS(df, y="y", x=["x1", "x2"]).fit()

    expected = OLS(base, y="y", x=["x1", "x2"]).fit()
    _assert_same_params(result, expected)


@pytest.mark.parametrize("dtype", NUMERIC_DTYPES, ids=dtype_id)
def test_numeric_dtype_as_y_matches_float64(base, dtype):
    """どの数値dtypeを`y`に使っても、`Float64`列と同じ推定結果になる。"""
    y_int = pl.Series("y", (np.arange(N) * 7 + base["x1"].to_numpy()) % 100)
    df = base.with_columns(y_int.cast(dtype))
    df_float = base.with_columns(y_int.cast(pl.Float64))

    result = OLS(df, y="y", x=["x1", "x2"]).fit()

    expected = OLS(df_float, y="y", x=["x1", "x2"]).fit()
    _assert_same_params(result, expected)


def test_to_dummies_columns_are_usable_as_regressors():
    """`DataFrame.to_dummies()`が返す`UInt8`のダミー変数をそのまま`x`に使える。"""
    rng = np.random.default_rng(11)
    group = rng.choice(["a", "b", "c"], N)
    df = pl.DataFrame(
        {"y": rng.normal(0.0, 1.0, N), "x1": rng.normal(0.0, 1.0, N)}
    ).with_columns(pl.Series("g", group))
    dummies = df.to_dummies(columns=["g"])
    assert dummies["g_a"].dtype == pl.UInt8

    result = OLS(dummies, y="y", x=["x1", "g_b", "g_c"]).fit()

    manual = df.with_columns(
        (pl.col("g") == "b").cast(pl.Float64).alias("g_b"),
        (pl.col("g") == "c").cast(pl.Float64).alias("g_c"),
    )
    expected = OLS(manual, y="y", x=["x1", "g_b", "g_c"]).fit()
    assert result.params == expected.params


def test_small_integer_entity_column_is_usable_as_group_key(base):
    """`Int8`のentity列でも固定効果推定ができる（グループキーとして文字列化される）。"""
    df = base.with_columns(
        (pl.int_range(pl.len()) // 6).cast(pl.Int8).alias("entity")
    )

    result = FE(df, y="y", x=["x1", "x2"], effects=["entity"]).fit()

    as_int64 = df.with_columns(pl.col("entity").cast(pl.Int64))
    expected = FE(as_int64, y="y", x=["x1", "x2"], effects=["entity"]).fit()
    assert result.params == expected.params


def test_boolean_y_is_usable_for_logit():
    """`Boolean`の`y`（`True`=1）をLogitの二値アウトカムに使える。"""
    rng = np.random.default_rng(5)
    x1 = rng.normal(0.0, 1.0, 200)
    y = rng.random(200) < 1.0 / (1.0 + np.exp(-(0.3 + 1.2 * x1)))
    df = pl.DataFrame({"y": y, "x1": x1})
    assert df["y"].dtype == pl.Boolean

    result = Logit(df, y="y", x=["x1"]).fit()

    expected = Logit(
        df.with_columns(pl.col("y").cast(pl.Float64)), y="y", x=["x1"]
    ).fit()
    assert result.params == expected.params


def _non_numeric_column(name: str, dtype: pl.DataType) -> pl.Series:
    """数値として使えないdtypeの列（`n`行）を作る。"""
    return unused_column(dtype).alias(name)


@pytest.mark.parametrize(
    ("dtype", "label"),
    NON_NUMERIC_DTYPES,
    ids=[x[1] for x in NON_NUMERIC_DTYPES],
)
@pytest.mark.parametrize("role", ["x", "y"])
def test_non_numeric_dtype_raises_for_numeric_role(base, dtype, label, role):
    """数値として使えないdtypeを`x`・`y`に使うと、dtype名入りの`ValidationError`。"""
    df = base.with_columns(
        _non_numeric_column(role if role == "y" else "x1", dtype)
    )

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="y" if role == "y" else "x1",
        dtype=label,
        argument=role,
        data_argument="data",
    ):
        OLS(df, y="y", x=["x1", "x2"]).fit()


def test_numeric_looking_strings_are_rejected(base):
    """`"1.0"`のような数値に見える文字列も、黙って数値化せず拒否する。"""
    df = base.with_columns(
        pl.col("x1").cast(pl.Float64).cast(pl.String).alias("x1")
    )

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="x1",
        dtype="String",
        argument="x",
        data_argument="data",
    ):
        OLS(df, y="y", x=["x1", "x2"]).fit()


def test_string_y_is_rejected_for_logit(base):
    """Logitの`y`に`"0"`/`"1"`の文字列を渡しても拒否する。"""
    df = pl.DataFrame(
        {"y": ["0", "1"] * (N // 2), "x1": base["x1"].cast(pl.Float64)}
    )

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="y",
        dtype="String",
        argument="y",
        data_argument="data",
    ):
        Logit(df, y="y", x=["x1"]).fit()


def test_non_numeric_weight_is_rejected(base):
    """WLSの重み列が文字列のときも拒否する。"""
    df = base.with_columns(pl.lit("1").alias("w"))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="w",
        dtype="String",
        argument="weight",
        data_argument="data",
    ):
        WLS(df, y="y", x=["x1"], weight="w").fit()


def test_non_numeric_instrument_is_rejected(base):
    """IVの操作変数が日付型のときも拒否する。"""
    df = base.with_columns(
        pl.Series("z", [0] * N, dtype=pl.Int32).cast(pl.Date)
    )

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="z",
        dtype="Date",
        argument="instruments",
        data_argument="data",
    ):
        IV(df, y="y", x_exog=["x2"], x_endog=["x1"], instruments=["z"]).fit()


@pytest.mark.parametrize("dtype", [pl.Date, pl.Datetime], ids=str)
def test_hac_time_accepts_date_and_datetime_in_the_same_order(base, dtype):
    """`hac_time`は順序だけに使われるため、`Date`/`Datetime`でも整数の時点と同じ結果になる。"""
    rng = np.random.default_rng(3)
    order = rng.permutation(N)
    base = base.with_columns(pl.Series("t_int", order, dtype=pl.Int32))
    options = OLSOptions(cov_type="hac", hac_bandwidth=2, hac_time="t")

    as_int = base.with_columns(pl.col("t_int").alias("t"))
    as_date = base.with_columns(
        pl.col("t_int").cast(pl.Int64).cast(dtype).alias("t")
    )

    expected = OLS(as_int, y="y", x=["x1"], options=options).fit()
    result = OLS(as_date, y="y", x=["x1"], options=options).fit()

    assert result.std_errors == expected.std_errors


def test_hac_time_accepts_date_for_iv(base):
    """IVの`hac_time`（GMMとは別の抽出経路）でも`Date`を受け付ける。"""
    rng = np.random.default_rng(4)
    z = rng.integers(0, 100, N)
    base = base.with_columns(
        pl.Series("z", z),
        pl.Series("t_int", rng.permutation(N), dtype=pl.Int32),
    )
    options = IVOptions(cov_type="hac", hac_bandwidth=2, hac_time="t")

    def fit(df):
        return IV(
            df,
            y="y",
            x_exog=["x2"],
            x_endog=["x1"],
            instruments=["z"],
            options=options,
        ).fit()

    as_int = base.with_columns(pl.col("t_int").alias("t"))
    as_date = base.with_columns(pl.col("t_int").cast(pl.Date).alias("t"))

    assert fit(as_date).std_errors == fit(as_int).std_errors


@pytest.mark.parametrize(
    ("dtype", "label"),
    [
        (pl.String, "String"),
        (pl.Time, "Time"),
        (pl.Duration, "Duration"),
        (pl.Categorical, "Categorical"),
    ],
    ids=["String", "Time", "Duration", "Categorical"],
)
def test_hac_time_rejects_non_orderable_dtypes(base, dtype, label):
    """`hac_time`に文字列・時刻・期間・カテゴリを使うと、時点列用のメッセージで拒否する。"""
    df = base.with_columns(_non_numeric_column("t", dtype))
    options = OLSOptions(cov_type="hac", hac_bandwidth=2, hac_time="t")

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="t",
        dtype=label,
        argument="hac_time",
        data_argument="data",
    ):
        OLS(df, y="y", x=["x1"], options=options).fit()


def test_all_null_column_reports_missing_values(base):
    """全値が欠損の列（`Null`型）は、dtypeではなく欠損値として報告する。"""
    df = base.with_columns(pl.Series("x1", [None] * N, dtype=pl.Null))

    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="x1",
        count=N,
        argument="x",
        data_argument="data",
    ):
        OLS(df, y="y", x=["x1"]).fit()


# ── 数値として使う全ロール × dtype ──────────────────────────────────
#
# 列の抽出は手法・ロールごとに別の呼び出し箇所を持つため、`weight`・IV/FEIVの各変数・
# OLS/WLS/FE/REの`y`/`x`・MLEの`y`/`x`についても、許可と拒否の両方を確認する。

# ロール名 → `fit()`（列名`col`をそのロールに使う）。
ROLE_FITS = {
    "wls.y": lambda d: WLS(d, "col", ["x1"], "w").fit(),
    "wls.x": lambda d: WLS(d, "y", ["col"], "w").fit(),
    "wls.weight": lambda d: WLS(d, "y", ["x1"], "col").fit(),
    "iv.y": lambda d: IV(d, "col", ["x2"], ["x1"], ["z", "z2"]).fit(),
    "iv.x_exog": lambda d: IV(d, "y", ["col"], ["x1"], ["z", "z2"]).fit(),
    "iv.x_endog": lambda d: IV(d, "y", ["x2"], ["col"], ["z", "z2"]).fit(),
    "iv.instruments": lambda d: IV(d, "y", ["x2"], ["x1"], ["z", "col"]).fit(),
    "iv.weight": lambda d: IV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        options=IVOptions(weight="col"),
    ).fit(),
    "feiv.y": lambda d: FEIV(
        d, "col", ["x2"], ["x1"], ["z", "z2"], ["entity"]
    ).fit(),
    "feiv.x_exog": lambda d: FEIV(
        d, "y", ["col"], ["x1"], ["z", "z2"], ["entity"]
    ).fit(),
    "feiv.x_endog": lambda d: FEIV(
        d, "y", ["x2"], ["col"], ["z", "z2"], ["entity"]
    ).fit(),
    "feiv.instruments": lambda d: FEIV(
        d, "y", ["x2"], ["x1"], ["z", "col"], ["entity"]
    ).fit(),
    "fe.y": lambda d: FE(d, "col", ["x1"], ["entity"]).fit(),
    "fe.x": lambda d: FE(d, "y", ["col"], ["entity"]).fit(),
    "re.y": lambda d: RE(d, "col", ["x1"], ["entity"]).fit(),
    "re.x": lambda d: RE(d, "y", ["col"], ["entity"]).fit(),
    "logit.y": lambda d: Logit(d, "col", ["x1"]).fit(),
    "probit.y": lambda d: Probit(d, "col", ["x1"]).fit(),
    "tobit.y": lambda d: Tobit(d, "col", ["x1"]).fit(),
    "logit.x": lambda d: Logit(d, "y01", ["col"]).fit(),
    "probit.x": lambda d: Probit(d, "y01", ["col"]).fit(),
    "tobit.x": lambda d: Tobit(d, "yc", ["col"]).fit(),
    # `y`・`x`は選択されない行のnullを許す別の抽出箇所を通る。
    "heckman.y": lambda d: Heckman(
        d.with_columns(col=pl.when(pl.col("s")).then(pl.col("col"))),
        "col",
        ["x1"],
        "s",
        ["x1", "z"],
    ).fit(),
    "heckman.selected": lambda d: Heckman(
        d, "ys", ["x1"], "col", ["x1", "z"]
    ).fit(),
    "heckman.x": lambda d: Heckman(d, "ys", ["col"], "s", ["x1", "z"]).fit(),
    "heckman.x_select": lambda d: Heckman(
        d, "ys", ["x1"], "s", ["x1", "col"]
    ).fit(),
    "multinomial_logit.y": lambda d: MultinomialLogit(d, "col", ["x1"]).fit(),
    "ordered_logit.y": lambda d: OrderedLogit(d, "col", ["x1"]).fit(),
    "ordered_probit.y": lambda d: OrderedProbit(d, "col", ["x1"]).fit(),
    "multinomial_logit.x": lambda d: MultinomialLogit(d, "yo", ["col"]).fit(),
    "ordered_logit.x": lambda d: OrderedLogit(d, "yo", ["col"]).fit(),
    "ordered_probit.x": lambda d: OrderedProbit(d, "yo", ["col"]).fit(),
    "ols.y": lambda d: OLS(d, "col", ["x1"]).fit(),
    "ols.x": lambda d: OLS(d, "y", ["col"]).fit(),
    "did.y": lambda d: DID(d, "col", "d", "start", "entity", "t").fit(),
    "did.treated": lambda d: DID(d, "y", "col", "start", "entity", "t").fit(),
    "did.covariates": lambda d: DID(
        d,
        "y",
        "d",
        "start",
        "entity",
        "t",
        options=DIDOptions(covariates=["col"]),
    ).fit(),
}

# 正の重みだけを取るロール。0（`Boolean`の`False`）は重みの検証で拒否される。
WEIGHT_ROLES = {"wls.weight", "iv.weight"}
BINARY_Y_ROLES = {"logit.y", "probit.y"}
# カテゴリのコード（1〜4の整数）を取るロールと、カテゴリ数の上限。2値にすると2カテゴリで拒否される。
CATEGORICAL_Y_MAX = {
    "multinomial_logit.y": 10,
    "ordered_logit.y": 30,
    "ordered_probit.y": 30,
}
CATEGORICAL_Y_ROLES = set(CATEGORICAL_Y_MAX)


def _role_argument(role: str) -> str:
    """ロール名（`"iv.x_exog"`等）から、列を渡した引数名（`"x_exog"`）を取り出す。"""
    return role.split(".", 1)[1]


@pytest.fixture(scope="module")
def roles_frame() -> pl.DataFrame:
    return make_frame()


def _role_column(role: str, dtype: pl.DataType) -> pl.Series:
    """ロールに合う値の列（`N`行）を`dtype`で作る。

    二値の`y`は0/1、順序モデル・多項ロジットの`y`は1〜4、重みは正の整数、Tobitの`y`は0以上、
    その他は整数値の乱数。
    """
    rng = np.random.default_rng(13)
    if role == "heckman.selected":
        # `ys`がnullの行と食い違わないように、`make_frame`の指示と同じ値にする。
        values = make_frame()["s"].cast(pl.Int64).to_numpy()
    elif role == "did.treated":
        # `start`がnullの行と食い違わないように、`make_frame`の指示と同じ値にする。
        values = make_frame()["d"].to_numpy()
    elif role == "did.covariates":
        # 群が3〜4個体なので、偶奇（`Boolean`の値）はどの群にも0と1が混ざるようにする。
        parity = (make_frame()["entity"].to_numpy() // 3) % 2
        values = 2 * rng.integers(0, 50, N) + parity
    elif role in BINARY_Y_ROLES:
        values = np.arange(N) % 2
        values[:4] = [0, 1, 1, 0]
        # 説明変数と無関係に交互にすると分離しないよう、少し崩す
        values = np.where(rng.random(N) < 0.5, values, 1 - values)
    elif role in CATEGORICAL_Y_ROLES:
        values = rng.integers(1, 5, N)
    elif role in WEIGHT_ROLES:
        values = rng.integers(1, 100, N)
    else:
        values = rng.integers(0, 100, N)
    return pl.Series("col", values, dtype=pl.Int64).cast(dtype)


@pytest.mark.parametrize("role", list(ROLE_FITS))
@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.UInt8,
        pl.UInt64,
        pl.Int128,
        pl.Float16,
        pl.Float32,
        pl.Decimal(18, 0),
    ],
    ids=str,
)
def test_numeric_dtypes_are_accepted_in_every_numeric_role(
    roles_frame, role, dtype
):
    """整数・浮動小数・Decimalの列は、全ての数値ロールで`Float64`列と同じ結果になる。"""
    df = roles_frame.with_columns(_role_column(role, dtype))
    as_float = roles_frame.with_columns(_role_column(role, pl.Float64))

    result = ROLE_FITS[role](df)
    expected = ROLE_FITS[role](as_float)

    assert result.n_obs == N
    _assert_same_params(result, expected)


@pytest.mark.parametrize(
    "role",
    [
        r
        for r in ROLE_FITS
        if r not in WEIGHT_ROLES and r not in CATEGORICAL_Y_ROLES
    ],
)
def test_boolean_is_accepted_in_every_numeric_role_except_weight(
    roles_frame, role
):
    """`Boolean`は`True`=1の数値として使える。重みは0を許さないため、順序モデル・多項ロジットの
    `y`は2カテゴリにしかならないため、別のテストで扱う。"""
    as_int = _role_column(role, pl.Int64) % 2
    df = roles_frame.with_columns((as_int == 1).alias("col"))
    as_float = roles_frame.with_columns(as_int.cast(pl.Float64).alias("col"))

    result = ROLE_FITS[role](df)
    expected = ROLE_FITS[role](as_float)

    _assert_same_params(result, expected)


@pytest.mark.parametrize("role", sorted(CATEGORICAL_Y_ROLES))
def test_boolean_categorical_outcome_is_rejected_as_two_categories(
    roles_frame, role
):
    """`Boolean`の`y`は0/1の数値として取り込み、2カテゴリなのでカテゴリ数の検査で拒否する。"""
    df = roles_frame.with_columns(
        (pl.int_range(pl.len()) % 2 == 0).alias("col")
    )
    with raises_error(
        ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
        column="col",
        argument="y",
        data_argument="data",
        n_categories=2,
        min_categories=3,
        max_categories=CATEGORICAL_Y_MAX[role],
    ):
        ROLE_FITS[role](df)


@pytest.mark.parametrize("role", sorted(WEIGHT_ROLES))
def test_boolean_weight_is_accepted_when_all_true_and_rejected_with_false(
    roles_frame, role
):
    """`Boolean`の重みは、全て`True`（=1）なら通り、`False`（=0）を含むと重みの検証で拒否する。"""
    all_true = roles_frame.with_columns(pl.lit(True).alias("col"))
    assert ROLE_FITS[role](all_true).n_obs == N

    with_false = roles_frame.with_columns(
        (pl.int_range(pl.len()) > 0).alias("col")
    )
    with raises_error(
        ErrorCode.WEIGHT_NOT_POSITIVE,
        column="col",
        argument="weight",
        data_argument="data",
        row=0,
        value=0.0,
    ):
        ROLE_FITS[role](with_false)


@pytest.mark.parametrize("role", list(ROLE_FITS))
@pytest.mark.parametrize(
    ("dtype", "label"),
    NON_NUMERIC_DTYPES,
    ids=[x[1] for x in NON_NUMERIC_DTYPES],
)
def test_non_numeric_dtypes_are_rejected_in_every_numeric_role(
    roles_frame, role, dtype, label
):
    """数値として使えないdtypeは、全ての数値ロールで列名とdtype名入りの`ValidationError`。"""
    df = roles_frame.with_columns(unused_column(dtype).alias("col"))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="col",
        dtype=label,
        argument=_role_argument(role),
        data_argument="data",
    ):
        ROLE_FITS[role](df)


@pytest.mark.parametrize("role", list(ROLE_FITS))
def test_all_null_column_reports_missing_values_in_every_numeric_role(
    roles_frame, role
):
    """全値が欠損の列（`Null`型）は、どのロールでも欠損値として報告する。"""
    df = roles_frame.with_columns(pl.Series("col", [None] * N, dtype=pl.Null))
    where = {
        "column": "col",
        "argument": _role_argument(role),
        "data_argument": "data",
    }

    # Heckmanの`y`・`x`は選択されない行のnullを許すので、選択された行の欠損として報告する。
    if role in ("heckman.y", "heckman.x"):
        with raises_error(
            ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS,
            selected="s",
            count=roles_frame["s"].sum(),
            **where,
        ):
            ROLE_FITS[role](df)
        return
    with raises_error(ErrorCode.COLUMN_CONTAINS_NULL, count=N, **where):
        ROLE_FITS[role](df)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float16], ids=str)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_values_are_rejected_for_narrow_floats(
    roles_frame, dtype, bad
):
    """幅の狭い浮動小数の列のNaN・無限大も、`Float64`と同じメッセージで拒否する。"""
    df = roles_frame.with_columns(
        pl.Series("col", np.arange(N) % 100, dtype=pl.Int64)
        .cast(dtype)
        .scatter(3, bad)
    )

    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="col",
        value=approx_param(bad),
        row=3,
        count=1,
        argument="x",
        data_argument="data",
    ):
        ROLE_FITS["ols.x"](df)


@pytest.mark.parametrize("dtype", [pl.Int8, pl.Decimal(18, 0)], ids=str)
def test_null_in_integer_and_decimal_columns_is_rejected(roles_frame, dtype):
    values = [None if i == 5 else i % 100 for i in range(N)]
    df = roles_frame.with_columns(
        pl.Series("col", values, dtype=pl.Int64).cast(dtype)
    )

    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="col",
        count=1,
        argument="x",
        data_argument="data",
    ):
        ROLE_FITS["ols.x"](df)


def test_decimal_with_scale_keeps_its_value(roles_frame):
    """小数部のあるDecimalが、桁をずらさずそのまま数値として使われる。"""
    values = np.round(np.random.default_rng(3).normal(size=N), 2)
    as_decimal = pl.Series("col", values).cast(pl.Decimal(18, 2))
    as_float = pl.Series("col", values)

    result = ROLE_FITS["ols.x"](roles_frame.with_columns(as_decimal))
    expected = ROLE_FITS["ols.x"](roles_frame.with_columns(as_float))

    assert_close(
        result.params["col"],
        expected.params["col"],
        "params/col",
        rtol=RTOL_DTYPE,
        atol=0.0,
    )


# ── hac_time（順序だけに使う数値列） ────────────────────────────────

# 手法/経路名 → `fit()`（時点列は既定で`t`、`hac_time`は必須）。IVは
# 2SLSの`cov_type`と、GMMの`cov_type`・重み行列（`gmm_weight_type`）の3経路を持つ
# （`hac_time`の抽出は`cov_type`側と`gmm_weight_type`側で別の関数）。
HAC_FITS = {
    "OLS": lambda d, hac_time="t": OLS(
        d,
        "y",
        ["x1"],
        options=OLSOptions(cov_type="hac", hac_bandwidth=2, hac_time=hac_time),
    ).fit(),
    "WLS": lambda d, hac_time="t": WLS(
        d,
        "y",
        ["x1"],
        "w",
        options=WLSOptions(cov_type="hac", hac_bandwidth=2, hac_time=hac_time),
    ).fit(),
    "IV": lambda d, hac_time="t": IV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        options=IVOptions(cov_type="hac", hac_bandwidth=2, hac_time=hac_time),
    ).fit(),
    "IV-GMM-cov": lambda d, hac_time="t": IV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        options=IVOptions(
            estimator="gmm", cov_type="hac", hac_bandwidth=2, hac_time=hac_time
        ),
    ).fit(),
    "IV-GMM-weight": lambda d, hac_time="t": IV(
        d,
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        options=IVOptions(
            estimator="gmm",
            gmm_weight_type="hac",
            hac_bandwidth=2,
            hac_time=hac_time,
        ),
    ).fit(),
}


@pytest.fixture(scope="module")
def shuffled_time_frame() -> pl.DataFrame:
    """行順と時点の順序が異なるデータ（`t`が0..59の並べ替え）。"""
    frame = make_frame()
    order = np.random.default_rng(3).permutation(N)
    return frame.with_columns(pl.Series("t", order, dtype=pl.Int64))


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int16,
        pl.UInt8,
        pl.Float32,
        pl.Float64,
        pl.Decimal(18, 0),
        pl.Date,
        pl.Datetime,
        pl.Datetime("ns"),
        pl.Datetime("us", "UTC"),
    ],
    ids=str,
)
def test_hac_time_accepts_orderable_dtypes_with_the_same_order(
    shuffled_time_frame, method, dtype
):
    """`hac_time`は順序だけに使われるため、整数・浮動小数・Decimal・Date・Datetime
    （単位・タイムゾーン違いを含む）でも、整数の時点と同じ結果になる。
    """
    # UInt8は0..255にしか収まらないため、時点を0..199へ折り返した並べ替えで比較する
    # （どのdtypeでも比較対象の整数の時点と同じ並びになる）。
    base_time = (pl.col("t") % 200).cast(pl.Int64)
    frame = shuffled_time_frame.with_columns(base_time.alias("t"))
    expected = HAC_FITS[method](frame)
    converted = frame.with_columns(pl.col("t").cast(dtype))

    result = HAC_FITS[method](converted)

    assert result.std_errors == expected.std_errors


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "dtype",
    [pl.Int64, pl.Datetime("ns"), pl.Datetime("ns", "UTC")],
    ids=str,
)
def test_hac_time_keeps_order_of_values_that_collapse_in_float64(
    shuffled_time_frame, method, dtype
):
    """2^53を超える整数・ナノ秒の`Datetime`で、f64に変換すると同値に潰れる
    ほど近い時点でも、元のdtypeで順序づけるので重複とは見なされず、
    小さな整数の時点と同じ結果になる。
    """
    base = 1_700_000_000_000_000_000
    assert float(base + 1) == float(base + 2)  # 前提: f64では区別できない
    expected = HAC_FITS[method](shuffled_time_frame)
    shifted = shuffled_time_frame.with_columns(
        (pl.col("t") + base).cast(pl.Int64).cast(dtype).alias("t")
    )

    result = HAC_FITS[method](shifted)

    assert result.std_errors == expected.std_errors


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    ("dtype", "label"),
    [
        (pl.UInt128, "UInt128"),
        (pl.String, "String"),
        (pl.Categorical, "Categorical"),
        (pl.Enum(["a", "b"]), "Enum"),
        (pl.Boolean, "Boolean"),
        (pl.Time, "Time"),
        (pl.Duration, "Duration"),
        (pl.Binary, "Binary"),
        (pl.List(pl.Int64), "List"),
        (pl.Array(pl.Int64, 2), "Array"),
        (pl.Struct({"a": pl.Int64}), "Struct"),
        (pl.List(pl.UInt128), "List"),
        (pl.Array(pl.UInt128, 2), "Array"),
        (pl.Struct({"a": pl.UInt128}), "Struct"),
        *MAP_DTYPES,
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_hac_time_rejects_non_orderable_dtypes_for_every_method(
    roles_frame, method, dtype, label
):
    df = roles_frame.with_columns(unused_column(dtype).alias("t"))

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="t",
        dtype=label,
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](df)


# ── hac_timeの列そのものの検証（存在・欠損・NaN/inf） ─────────────────


@pytest.mark.parametrize("method", list(HAC_FITS))
def test_hac_time_missing_column_raises(shuffled_time_frame, method):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="absent",
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](shuffled_time_frame, hac_time="absent")


@pytest.mark.parametrize("method", list(HAC_FITS))
def test_hac_time_all_null_column_reports_missing_values(
    shuffled_time_frame, method
):
    """全値が欠損の列（`Null`型）は、dtypeではなく欠損値として報告する。"""
    df = shuffled_time_frame.with_columns(
        pl.Series("t", [None] * N, dtype=pl.Null)
    )

    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="t",
        count=N,
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](df)


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
        pl.Decimal(18, 0),
        pl.Date,
        pl.Datetime,
        pl.Datetime("ns", "UTC"),
    ],
    ids=str,
)
def test_hac_time_null_value_raises(shuffled_time_frame, method, dtype):
    """欠損値を1つ含む`hac_time`は、整数・浮動小数・Decimal・日付時刻のどれでも
    拒否する（浮動小数とそれ以外は別の抽出経路）。
    """
    values = [None if i == 5 else i for i in range(N)]
    df = shuffled_time_frame.with_columns(
        pl.Series("t", values, dtype=pl.Int64).cast(dtype)
    )

    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="t",
        count=1,
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](df)


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "dtype", [pl.Float64, pl.Float32, pl.Float16], ids=str
)
@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf")], ids=str
)
def test_hac_time_non_finite_value_raises(
    shuffled_time_frame, method, dtype, bad
):
    df = shuffled_time_frame.with_columns(
        pl.Series("t", np.arange(N), dtype=pl.Int64)
        .cast(dtype)
        .scatter(3, bad)
    )

    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="t",
        value=approx_param(bad),
        row=3,
        count=1,
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](df)


# ── hac_timeの重複（dtype・精度を問わず拒否する） ───────────────────


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "dtype",
    [
        pl.Float64,
        pl.Float32,
        pl.Decimal(18, 0),
        pl.Date,
        pl.Datetime,
        pl.Datetime("us", "UTC"),
    ],
    ids=str,
)
def test_hac_time_tied_values_raise_for_every_orderable_dtype(
    shuffled_time_frame, method, dtype
):
    """同値を含む`hac_time`は、浮動小数・Decimal・日付時刻でも拒否する。"""
    ties = (pl.int_range(pl.len()) // 2).cast(pl.Int64).cast(dtype)
    df = shuffled_time_frame.with_columns(ties.alias("t"))

    with raises_error(
        ErrorCode.COLUMN_VALUES_TIED,
        column="t",
        first_row=0,
        second_row=1,
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](df)


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "dtype",
    [pl.Int64, pl.Datetime("ns"), pl.Datetime("ns", "UTC")],
    ids=str,
)
def test_hac_time_tied_values_beyond_float64_precision_raise(
    shuffled_time_frame, method, dtype
):
    """2^53を超える値でも、本当に同値の行は拒否する（f64に変換して比べると
    近い値が潰れる領域で、見逃しも誤検出もしない）。行3と行5だけが同値。
    """
    base = 1_700_000_000_000_000_000
    row = pl.int_range(pl.len())
    ties = (
        pl.when(row == 5).then(base + 3).otherwise(base + row).cast(pl.Int64)
    )
    df = shuffled_time_frame.with_columns(ties.cast(dtype).alias("t"))

    with raises_error(
        ErrorCode.COLUMN_VALUES_TIED,
        column="t",
        first_row=3,
        second_row=5,
        argument="hac_time",
        data_argument="data",
    ):
        HAC_FITS[method](df)


# ── 順位化の独立した検証（ソート済みデータの行順HACと一致する） ────────


@pytest.mark.parametrize("method", list(HAC_FITS))
@pytest.mark.parametrize(
    "time_expr",
    [
        pytest.param(pl.col("t"), id="int"),
        # 非整数・負値の時点（順序だけが意味を持つ）
        pytest.param(pl.col("t") * 0.37 - 11.1, id="float"),
        pytest.param(
            (pl.col("t") - 30).cast(pl.Datetime("us")), id="datetime_negative"
        ),
    ],
)
def test_hac_time_matches_row_order_hac_on_sorted_rows(
    shuffled_time_frame, method, time_expr
):
    """行をシャッフルして`hac_time`を渡した結果は、時点で事前に並べ替えて
    行番号を時間順（`ROW_TIME`）として当てた結果と一致する。順位化の方向や対応が
    間違っていると、整数版との比較（自己整合）では見逃すため、独立に確かめる。
    """
    frame = shuffled_time_frame.with_columns(time_expr.alias("t"))
    expected = HAC_FITS[method](
        with_row_time(frame.sort("t")), hac_time=ROW_TIME
    )

    result = HAC_FITS[method](frame)

    _assert_hac_close(result.std_errors, expected.std_errors, "std_errors")
    _assert_hac_dependent_stats_match(result, expected)


# HACの時間順に依存する公開統計量（残差は元の行順で返るため比較しない）。
_HAC_SCALAR_STATS = (
    "f_statistic",
    "f_p_value",
    "wald_statistic",
    "wald_p_value",
    "wu_hausman_statistic",
    "wu_hausman_p_value",
    "overid_statistic",
    "overid_p_value",
)
_HAC_DICT_STATS = (
    "p_values",
    "test_stats",
    "conf_int",
    "weak_instrument_f_statistics",
)


def _assert_hac_dependent_stats_match(result, expected) -> None:
    """`std_errors`以外のHAC依存の統計量（p値・信頼区間・F/Wald・IVの診断統計量・
    第一段階）も、並べ替え済みデータの結果と一致すること。結果型ごとに持つ属性が
    異なるため、存在する属性だけを比べる。
    """
    for name in _HAC_SCALAR_STATS:
        if not hasattr(expected, name):
            continue
        expected_value = getattr(expected, name)
        if expected_value is None:
            # 推定量によって定義されない統計量（`float | None`）は`None`同士で
            # 比べる（`assert_close`は`None`を受け付けない）。
            assert getattr(result, name) is None, name
        else:
            assert_close(
                getattr(result, name),
                expected_value,
                name,
                rtol=RTOL_HAC_TIME,
                atol=0.0,
            )
    for name in _HAC_DICT_STATS:
        if not hasattr(expected, name):
            continue
        ours, ref = getattr(result, name), getattr(expected, name)
        if name == "conf_int":
            for side, bound in (("lower", 0), ("upper", 1)):
                _assert_hac_close(
                    {k: v[bound] for k, v in ours.items()},
                    {k: v[bound] for k, v in ref.items()},
                    f"conf_int/{side}",
                )
        else:
            _assert_hac_close(ours, ref, name)
    if hasattr(expected, "first_stage"):
        for key, stage in expected.first_stage.items():
            actual = result.first_stage[key]
            for field in ("std_errors", "p_values"):
                _assert_hac_close(
                    getattr(actual, field),
                    getattr(stage, field),
                    f"first_stage/{key}/{field}",
                )


def _assert_hac_close(ours, ref, label) -> None:
    assert_dict_close(ours, ref, label, rtol=RTOL_HAC_TIME, atol=0.0)


# ── 複数のチャンクに分かれたネスト型の列 ─────────────────────────────
# `List`・`Array`の列を指名したとき、チャンクの分かれ方によらず
# `COLUMN_UNSUPPORTED_DTYPE`になる。内側の値が`Enum`・`Categorical`で、値の
# 無いチャンクがある列は、取り込むとpolarsの中で行数が壊れるかpanicする。

_ENUM_LIST = pl.List(pl.Enum(["a", "b"]))


def _chunked(dtype: pl.DataType, *parts: list) -> pl.Series:
    """`parts`の値を持つチャンクを連結し直さずに並べた`dtype`の列`col`。"""
    return pl.concat(
        [pl.Series("col", part, dtype=dtype) for part in parts],
        rechunk=False,
    )


CHUNKED_NESTED_COLUMNS = {
    # `shift`は、欠損値1行と残りの2チャンクになる
    "shift": (
        lambda: pl.Series("col", [["a"]] * N, dtype=_ENUM_LIST).shift(1),
        "List",
    ),
    "categorical-null-last": (
        lambda: _chunked(pl.List(pl.Categorical), [["a"]] * (N - 1), [None]),
        "List",
    ),
    "empty-list-first": (
        lambda: _chunked(_ENUM_LIST, [[]], [["a"]] * (N - 1)),
        "List",
    ),
    # 欠損値の後ろのチャンクが、その次のチャンクより長い
    "null-then-shorter-chunks": (
        lambda: _chunked(_ENUM_LIST, [None], [["a"]] * 40, [["a"]] * (N - 41)),
        "List",
    ),
    "nested-list-null-first": (
        lambda: _chunked(pl.List(_ENUM_LIST), [None], [[["a"]]] * (N - 1)),
        "List",
    ),
    "zero-width-array": (
        lambda: _chunked(
            pl.Array(pl.Enum(["a", "b"]), 0), [[]] * 30, [[]] * (N - 30)
        ),
        "Array",
    ),
}


def _chunked_nested_column(name: str) -> tuple[pl.Series, str]:
    build, label = CHUNKED_NESTED_COLUMNS[name]
    column = build()
    # 連結し直されると、このテストは何も確かめなくなる
    assert column.n_chunks() > 1
    assert len(column) == N
    return column, label


@pytest.mark.parametrize("name", list(CHUNKED_NESTED_COLUMNS))
def test_chunked_nested_column_is_rejected_by_dtype(roles_frame, name):
    column, label = _chunked_nested_column(name)
    df = roles_frame.with_columns(column)

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="col",
        dtype=label,
        argument="x",
        data_argument="data",
    ):
        OLS(df, "y", ["col"]).fit()


# 列の使われ方ごとに、列を引く経路が異なる
CHUNKED_ROLE_FITS = {
    "cluster": (
        "cluster",
        lambda d: OLS(
            d,
            "y",
            ["x1"],
            options=OLSOptions(cov_type="cluster", cluster="col"),
        ).fit(),
    ),
    "hac_time": (
        "hac_time",
        lambda d: HAC_FITS["OLS"](d, hac_time="col"),
    ),
    "entity-effects": (
        "effects",
        lambda d: FE(d, "y", ["x1"], ["col"]).fit(),
    ),
    "time-effects": (
        "effects",
        lambda d: FE(d, "y", ["x1"], ["entity", "col"]).fit(),
    ),
}


@pytest.mark.parametrize("role", list(CHUNKED_ROLE_FITS))
def test_chunked_nested_column_is_rejected_in_every_kind_of_role(
    roles_frame, role
):
    argument, fit = CHUNKED_ROLE_FITS[role]
    column, label = _chunked_nested_column("shift")

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="col",
        dtype=label,
        argument=argument,
        data_argument="data",
    ):
        fit(roles_frame.with_columns(column))


def test_chunked_nested_new_data_column_is_rejected_by_dtype(roles_frame):
    result = OLS(roles_frame, "y", ["x1"]).fit()
    column, label = _chunked_nested_column("shift")

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="x1",
        dtype=label,
        argument="x",
        data_argument="new_data",
    ):
        result.predict(new_data=pl.DataFrame([column.alias("x1")]))


# ── 組み込みのdtypeと同じ名前の拡張型 ────────────────────────────────


@pytest.fixture(scope="module")
def extension_column_named_list() -> pl.Series:
    """クラス名が`List`の拡張型の列`col`。

    `pl.Series(dtype=...)`では作れないので、拡張型の列をIPCに書き、同じ拡張名で
    クラスを登録してから読み戻す（登録はプロセスの間有効）。
    """
    extension_name = "extension_named_list"
    buffer = io.BytesIO()
    # NumPy配列から作ると、最古の対応版のpolarsでは拡張型が落ちて`Int64`になる
    storage = pl.Series(
        "col", list(range(N)), dtype=pl.Extension(extension_name, pl.Int64)
    )
    storage.to_frame().write_ipc(buffer)

    def init(self) -> None:
        pl.BaseExtension.__init__(self, extension_name, pl.Int64)

    pl.register_extension_type(
        extension_name,
        type("List", (pl.BaseExtension,), {"__init__": init}),
    )
    buffer.seek(0)
    column = pl.read_ipc(buffer)["col"]
    assert column.dtype.base_type().__name__ == "List"
    return column


def test_extension_type_named_like_a_builtin_is_reported_as_extension(
    roles_frame, extension_column_named_list
):
    df = roles_frame.with_columns(extension_column_named_list)

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="col",
        dtype="Extension",
        argument="x",
        data_argument="data",
    ):
        OLS(df, "y", ["col"]).fit()
