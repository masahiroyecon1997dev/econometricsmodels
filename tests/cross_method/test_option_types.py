"""全手法共通の、推定オプションの数値・真偽値フィールドの型・値の検証のテスト。

- 型の誤り（`bool`・文字列・`None`・整数に`float`）は`TypeError`
  （コンストラクタ引数と属性代入の両方）。`bool`は`int`のサブクラスだが、数値として渡す
  意図はないため拒否する。
- 真偽値のフィールドは`bool`と`numpy.bool_`だけを受け付ける（`1`・`0`・文字列は`TypeError`）。
- 値の誤り（範囲外・NaN・巨大な値）は`fit()`時の`ValidationError`。`i64`に収まらない
  巨大な整数は`OverflowError`ではなく、`i64`の端に丸められて範囲検査に到達する。
"""

from __future__ import annotations

import inspect

import _error_expectations as msgs
import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _dtype_helpers import N, make_frame
from _error_expectations import escaped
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

I64_MAX = 2**63 - 1
I64_MIN = -(2**63)


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    """`make_frame`に、HACの時間順序列`row`（行順を明示する。`hac_time`は必須）を足したもの。"""
    return make_frame(2).with_columns(pl.Series("row", np.arange(N)))


# (オプションクラス, フィールド名, 種類)。種類は`int`・`float`。`Option`のフィールド
# （`None`を許す）かどうかは`NULLABLE`で表す。
FIELDS = [
    (OLSOptions, "confidence_level", "float"),
    (OLSOptions, "hac_bandwidth", "float"),
    (WLSOptions, "confidence_level", "float"),
    (WLSOptions, "hac_bandwidth", "float"),
    (LogitOptions, "confidence_level", "float"),
    (LogitOptions, "max_iter", "int"),
    (LogitOptions, "tol", "float"),
    (ProbitOptions, "confidence_level", "float"),
    (ProbitOptions, "max_iter", "int"),
    (ProbitOptions, "tol", "float"),
    (TobitOptions, "confidence_level", "float"),
    (TobitOptions, "max_iter", "int"),
    (TobitOptions, "tol", "float"),
    (TobitOptions, "lower", "float"),
    (TobitOptions, "upper", "float"),
    (HeckmanOptions, "confidence_level", "float"),
    (HeckmanOptions, "max_iter", "int"),
    (HeckmanOptions, "tol", "float"),
    (MultinomialLogitOptions, "confidence_level", "float"),
    (MultinomialLogitOptions, "max_iter", "int"),
    (MultinomialLogitOptions, "tol", "float"),
    (MultinomialLogitOptions, "base_category", "int"),
    (OrderedLogitOptions, "confidence_level", "float"),
    (OrderedLogitOptions, "max_iter", "int"),
    (OrderedLogitOptions, "tol", "float"),
    (OrderedProbitOptions, "confidence_level", "float"),
    (OrderedProbitOptions, "max_iter", "int"),
    (OrderedProbitOptions, "tol", "float"),
    (IVOptions, "confidence_level", "float"),
    (IVOptions, "hac_bandwidth", "float"),
    (IVOptions, "gmm_max_iter", "int"),
    (IVOptions, "gmm_tol", "float"),
    (FEOptions, "confidence_level", "float"),
    (FEOptions, "dk_bandwidth", "float"),
    (FEOptions, "tol", "float"),
    (FEOptions, "max_iter", "int"),
    (FEIVOptions, "confidence_level", "float"),
    (FEIVOptions, "dk_bandwidth", "float"),
    (FEIVOptions, "gmm_max_iter", "int"),
    (FEIVOptions, "gmm_tol", "float"),
    (REOptions, "confidence_level", "float"),
    (REOptions, "dk_bandwidth", "float"),
    (REOptions, "tol", "float"),
    (REOptions, "max_iter", "int"),
    (DIDOptions, "confidence_level", "float"),
    (DIDOptions, "anticipation", "int"),
]

# `None`を渡せる（既定が`None`、または`None`が「自動」を表す）フィールド。
NULLABLE = {
    "hac_bandwidth",
    "base_category",
    "gmm_max_iter",
    "gmm_tol",
    "dk_bandwidth",
    "lower",
    "upper",
    "tol",  # コンストラクタ引数のみ。`tol`のsetterは実数を要求する。
}

FIELD_IDS = [f"{cls.__name__}.{name}" for cls, name, _ in FIELDS]


def _expected(name: str, kind: str, got: str) -> str:
    template = msgs.OPTION_NOT_INT if kind == "int" else msgs.OPTION_NOT_REAL
    return escaped(template, name=name, type_name=got)


# ── コンストラクタ引数（型の誤りと受理） ──────────────────────────────


@pytest.mark.parametrize(("cls", "name", "kind"), FIELDS, ids=FIELD_IDS)
@pytest.mark.parametrize("value", [True, False], ids=["True", "False"])
def test_bool_is_rejected_with_type_error(cls, name, kind, value):
    """`bool`は数値として受け付けない（コンストラクタ・属性代入とも`TypeError`）。"""
    with pytest.raises(TypeError, match=_expected(name, kind, "bool")):
        cls(**{name: value})

    options = cls()
    with pytest.raises(TypeError, match=_expected(name, kind, "bool")):
        setattr(options, name, value)


@pytest.mark.parametrize(("cls", "name", "kind"), FIELDS, ids=FIELD_IDS)
def test_non_numeric_value_is_rejected_with_type_error(cls, name, kind):
    """文字列は`TypeError`（コンストラクタ・属性代入とも）。"""
    with pytest.raises(TypeError, match=_expected(name, kind, "str")):
        cls(**{name: "1"})

    options = cls()
    with pytest.raises(TypeError, match=_expected(name, kind, "str")):
        setattr(options, name, "1")


@pytest.mark.parametrize(
    ("cls", "name"),
    [(c, n) for c, n, kind in FIELDS if kind == "int"],
    ids=[i for i, (_, _, kind) in zip(FIELD_IDS, FIELDS) if kind == "int"],
)
def test_float_is_rejected_for_int_fields(cls, name):
    """整数のフィールドに`float`（`1.5`）を渡すと`TypeError`。"""
    with pytest.raises(TypeError, match=_expected(name, "int", "float")):
        cls(**{name: 1.5})


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (c, n)
        for c, n, kind in FIELDS
        if n not in NULLABLE and kind in ("int", "float")
    ],
    ids=[
        i
        for i, (_, n, kind) in zip(FIELD_IDS, FIELDS)
        if n not in NULLABLE and kind in ("int", "float")
    ],
)
def test_none_is_rejected_for_required_fields(cls, name):
    """`None`を許さないフィールド（`confidence_level`・`max_iter`）に`None`を渡すと`TypeError`。"""
    kind = next(k for c, n, k in FIELDS if c is cls and n == name)
    with pytest.raises(TypeError, match=_expected(name, kind, "NoneType")):
        cls(**{name: None})


@pytest.mark.parametrize(
    ("cls", "name"),
    [(c, n) for c, n, _ in FIELDS if n in NULLABLE and n != "tol"],
    ids=[
        i
        for i, (_, n, _) in zip(FIELD_IDS, FIELDS)
        if n in NULLABLE and n != "tol"
    ],
)
def test_none_is_accepted_for_nullable_fields(cls, name):
    """`None`を許すフィールドは`None`を受け付け、そのまま保持する。"""
    options = cls(**{name: None})

    assert getattr(options, name) is None


def test_valid_values_round_trip():
    """正しい値（整数・実数）は受け付け、属性代入でも反映される。"""
    options = OLSOptions(
        cov_type="hac",
        confidence_level=0.9,
        hac_bandwidth=3,
        include_intercept=True,
    )
    assert options.hac_bandwidth == 3
    assert options.confidence_level == 0.9

    options.hac_bandwidth = 5
    options.confidence_level = 1 - 0.05  # 実数の計算結果
    assert options.hac_bandwidth == 5

    # 整数を実数のフィールドに渡してよい（`tol=1`は`1.0`）。
    assert LogitOptions(tol=1).tol == 1.0


# ── 属性代入（setter）──────────────────────────────────────────────
#
# setterはフィールドごとの手書き実装のため、コンストラクタとは別に全フィールドを検証する。


def _valid_value(kind: str):
    return 7 if kind == "int" else 0.25


@pytest.mark.parametrize(("cls", "name", "kind"), FIELDS, ids=FIELD_IDS)
def test_setter_stores_the_value_in_its_own_field(cls, name, kind):
    """正しい値を代入すると、同じフィールドにその値が入る（別のフィールドへの
    代入や代入忘れを検出する）。他のフィールドは変わらない。
    """
    options = cls()
    before = {n: getattr(options, n) for c, n, _ in FIELDS if c is cls}

    setattr(options, name, _valid_value(kind))

    assert getattr(options, name) == _valid_value(kind)
    for other, value in before.items():
        if other != name:
            assert getattr(options, other) == value


@pytest.mark.parametrize(
    ("cls", "name"),
    [(c, n) for c, n, _ in FIELDS if n in NULLABLE and n != "tol"],
    ids=[
        i
        for i, (_, n, _) in zip(FIELD_IDS, FIELDS)
        if n in NULLABLE and n != "tol"
    ],
)
def test_setter_accepts_none_for_nullable_fields(cls, name):
    """`None`を許すフィールドは、代入でも`None`に戻せる。"""
    options = cls(
        **{
            name: 3
            if any(s in name for s in ("iter", "lags", "band", "category"))
            else 0.5
        }
    )
    assert getattr(options, name) is not None

    setattr(options, name, None)

    assert getattr(options, name) is None


@pytest.mark.parametrize(
    ("cls", "name", "kind"),
    [(c, n, k) for c, n, k in FIELDS if n not in NULLABLE or n == "tol"],
    ids=[
        i
        for i, (_, n, _) in zip(FIELD_IDS, FIELDS)
        if n not in NULLABLE or n == "tol"
    ],
)
def test_setter_rejects_none_for_required_fields(cls, name, kind):
    """`None`を許さないフィールド（`tol`のsetterを含む）への`None`の代入は`TypeError`。"""
    with pytest.raises(TypeError, match=_expected(name, kind, "NoneType")):
        setattr(cls(), name, None)


@pytest.mark.parametrize(
    ("cls", "name"),
    [(c, n) for c, n, kind in FIELDS if kind == "int"],
    ids=[i for i, (_, _, kind) in zip(FIELD_IDS, FIELDS) if kind == "int"],
)
def test_setter_rejects_float_for_int_fields(cls, name):
    with pytest.raises(TypeError, match=_expected(name, "int", "float")):
        setattr(cls(), name, 1.5)


@pytest.mark.parametrize(("cls", "name", "kind"), FIELDS, ids=FIELD_IDS)
def test_setter_saturates_huge_numbers(cls, name, kind):
    """`i64`・`f64`に収まらない巨大な値は、代入でも`OverflowError`にならず端に丸められる。"""
    options = cls()
    if kind == "int":
        setattr(options, name, 2**70)
        assert getattr(options, name) == I64_MAX
        setattr(options, name, -(2**70))
        assert getattr(options, name) == I64_MIN
    else:
        setattr(options, name, 10**400)
        assert getattr(options, name) == float("inf")
        setattr(options, name, -(10**400))
        assert getattr(options, name) == float("-inf")


# ── 値の誤り: fit()時のValidationError ──────────────────────────────


def _fit(options, df):
    """オプションのクラスに対応する手法で`fit()`する。"""
    cls = type(options)
    if cls is OLSOptions:
        return OLS(df, y="y", x=["x1"], options=options).fit()
    if cls is WLSOptions:
        return WLS(df, y="y", x=["x1"], weight="w", options=options).fit()
    if cls is LogitOptions:
        return Logit(df, y="y01", x=["x1"], options=options).fit()
    if cls is ProbitOptions:
        return Probit(df, y="y01", x=["x1"], options=options).fit()
    if cls is TobitOptions:
        return Tobit(df, y="yc", x=["x1"], options=options).fit()
    if cls is HeckmanOptions:
        return Heckman(
            df,
            y="ys",
            x=["x1"],
            selected="s",
            x_select=["x1", "z"],
            options=options,
        ).fit()
    if cls is MultinomialLogitOptions:
        return MultinomialLogit(df, y="yo", x=["x1"], options=options).fit()
    if cls is OrderedLogitOptions:
        return OrderedLogit(df, y="yo", x=["x1"], options=options).fit()
    if cls is OrderedProbitOptions:
        return OrderedProbit(df, y="yo", x=["x1"], options=options).fit()
    if cls is IVOptions:
        return IV(
            df,
            y="y",
            x_exog=["x2"],
            x_endog=["x1"],
            instruments=["z", "z2"],
            options=options,
        ).fit()
    if cls is FEOptions:
        return FE(
            df, y="y", x=["x1"], effects=["entity"], options=options
        ).fit()
    if cls is FEIVOptions:
        return FEIV(
            df,
            y="y",
            x_exog=["x2"],
            x_endog=["x1"],
            instruments=["z", "z2"],
            effects=["entity"],
            options=options,
        ).fit()
    if cls is DIDOptions:
        return DID(df, "y", "d", "start", "entity", "t", options=options).fit()
    return RE(df, y="y", x=["x1"], effects=["entity"], options=options).fit()


ALL_OPTION_CLASSES = [
    OLSOptions,
    WLSOptions,
    LogitOptions,
    ProbitOptions,
    TobitOptions,
    HeckmanOptions,
    MultinomialLogitOptions,
    OrderedLogitOptions,
    OrderedProbitOptions,
    IVOptions,
    FEOptions,
    FEIVOptions,
    REOptions,
    DIDOptions,
]

# 値を保ったままオプションを作る方法の違い: コンストラクタか属性代入か。
SETTERS = ["constructor", "setter"]


def _with_value(cls, name, value, how, **kwargs):
    if how == "constructor":
        return cls(**{name: value}, **kwargs)
    options = cls(**kwargs)
    setattr(options, name, value)
    return options


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize("huge", [2**70, -(2**70)], ids=["+2^70", "-2^70"])
@pytest.mark.parametrize(
    "cls", [OLSOptions, WLSOptions, IVOptions], ids=["OLS", "WLS", "IV"]
)
def test_huge_hac_bandwidth_is_validation_error(df, cls, huge, how):
    options = _with_value(
        cls, "hac_bandwidth", huge, how, cov_type="hac", hac_time="row"
    )

    with raises_error(
        ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE,
        value=float(huge),
        n_obs=N,
        max=N - 1,
    ):
        _fit(options, df)


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize("huge", [2**70, -(2**70)], ids=["+2^70", "-2^70"])
@pytest.mark.parametrize(
    "cls",
    [FEOptions, FEIVOptions, REOptions],
    ids=["FE", "FEIV", "RE"],
)
def test_huge_dk_bandwidth_is_validation_error(df, cls, huge, how):
    kwargs = {"cov_type": "dk", "dk_time": "t"}
    options = _with_value(cls, "dk_bandwidth", huge, how, **kwargs)

    with raises_error(
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
        value=float(huge),
        n_periods=6,
        max=5,
    ):
        _fit(options, df)


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    "cls",
    [
        LogitOptions,
        ProbitOptions,
        TobitOptions,
        HeckmanOptions,
        MultinomialLogitOptions,
        OrderedLogitOptions,
        OrderedProbitOptions,
    ],
    ids=[
        "Logit",
        "Probit",
        "Tobit",
        "Heckman",
        "MultinomialLogit",
        "OrderedLogit",
        "OrderedProbit",
    ],
)
class TestMleOptionValues:
    def test_negative_huge_max_iter_is_validation_error(self, df, cls, how):
        options = _with_value(cls, "max_iter", -(2**70), how)

        with raises_error(
            ErrorCode.MAX_ITER_OUT_OF_RANGE, value=I64_MIN, min=1, max=10_000
        ):
            _fit(options, df)

    @pytest.mark.parametrize("above", [10_001, 2**70], ids=["limit+1", "2^70"])
    def test_max_iter_above_the_limit_is_validation_error(
        self, df, cls, how, above
    ):
        """`max_iter`は10,000まで。超える値（`i64`に収まらない巨大な値を含む）は
        `ValidationError`で、メッセージには丸めた値が出る。
        """
        options = _with_value(cls, "max_iter", above, how)

        with raises_error(
            ErrorCode.MAX_ITER_OUT_OF_RANGE,
            value=min(above, I64_MAX),
            min=1,
            max=10_000,
        ):
            _fit(options, df)

    @pytest.mark.parametrize("limit", [1, 10_000], ids=["lower", "upper"])
    def test_max_iter_limits_are_accepted(self, df, cls, how, limit):
        """範囲の両端（1と10,000）は有効。1回で収束しなくても`ValidationError`にはならず、
        `raise_on_non_convergence=False`なら結果が返る。
        """
        options = _with_value(
            cls, "max_iter", limit, how, raise_on_non_convergence=False
        )

        assert _fit(options, df).n_obs == N

    @pytest.mark.parametrize(
        ("tol", "value"),
        [
            (float("nan"), float("nan")),
            (float("inf"), float("inf")),
            (float("-inf"), float("-inf")),
            (0.0, 0.0),
            (-1.0, -1.0),
            (10**400, float("inf")),
        ],
        ids=["nan", "inf", "-inf", "zero", "negative", "huge_int"],
    )
    def test_invalid_tol_is_validation_error(self, df, cls, how, tol, value):
        """`tol`がNaN・無限大・0以下・巨大な値のときは`ValidationError`（NaNは
        以前は収束失敗の`ComputationError`になっていた）。`value`は`f64`に
        変換された値（`10**400`は`inf`になる）。
        """
        options = _with_value(cls, "tol", tol, how)

        with raises_error(
            ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
            option="tol",
            value=approx_param(value),
        ):
            _fit(options, df)


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    ("confidence_level", "value"),
    [
        (float("nan"), float("nan")),
        (float("inf"), float("inf")),
        (float("-inf"), float("-inf")),
        (2**70, float(2**70)),
        (-(2**70), -float(2**70)),
        (10**400, float("inf")),
        (0, 0.0),
        (1, 1.0),
    ],
    ids=["nan", "inf", "-inf", "2^70", "-2^70", "huge_int", "zero", "one"],
)
@pytest.mark.parametrize(
    "cls", ALL_OPTION_CLASSES, ids=[c.__name__ for c in ALL_OPTION_CLASSES]
)
def test_invalid_confidence_level_is_validation_error_for_every_method(
    df, cls, confidence_level, value, how
):
    """`confidence_level`の不正な値は、全手法で同じ`code`の`ValidationError`になる
    （検査は手法ごとに別の箇所にあり、IV・FE・REはエラーを別の文言で包みうる）。
    `value`は`f64`に変換された値（`10**400`は`inf`になる）。
    """
    options = _with_value(cls, "confidence_level", confidence_level, how)

    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE,
        value=approx_param(value),
    ):
        _fit(options, df)


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), float("-inf"), 10**400],
    ids=["nan", "inf", "-inf", "huge_int"],
)
@pytest.mark.parametrize("field", ["lower", "upper"])
def test_invalid_tobit_bound_is_validation_error(df, field, bad, how):
    """Tobitの打ち切り境界がNaN・無限大・巨大な値のときは`ValidationError`。
    `bad`は`f64`に変換された値（`10**400`は`inf`になる）。
    """
    options = _with_value(TobitOptions, field, bad, how)
    expected = float("inf") if isinstance(bad, int) else bad

    with raises_error(
        ErrorCode.CENSORING_BOUND_NOT_FINITE,
        **{field: approx_param(expected)},
    ):
        _fit(options, df)


# GMMを使うためにオプションの種類ごとに要る指定（IVは`estimator`、FEIVは常にGMM）。
_GMM_KWARGS = {
    IVOptions: {"estimator": "gmm"},
    FEIVOptions: {"estimator": "gmm"},
}


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    "invalid",
    [-(2**70), 2, 10_001, 2**70],
    ids=["-2^70", "2", "limit+1", "2^70"],
)
@pytest.mark.parametrize("cls", [IVOptions, FEIVOptions])
def test_gmm_max_iter_outside_the_range_is_validation_error(
    df, cls, invalid, how
):
    """`gmm_max_iter`は3から10,000まで。範囲外（`i64`に収まらない巨大な値を含む）は
    `OverflowError`ではなく`ValidationError`。
    """
    options = _with_value(
        cls,
        "gmm_max_iter",
        invalid,
        how,
        **_GMM_KWARGS[cls],
        gmm_type="iterated",
        raise_on_non_convergence=False,
    )

    with raises_error(
        ErrorCode.GMM_MAX_ITER_OUT_OF_RANGE,
        value=max(min(invalid, I64_MAX), I64_MIN),
        min=3,
        max=10_000,
    ):
        _fit(options, df)


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize("limit", [3, 10_000], ids=["lower", "upper"])
@pytest.mark.parametrize("cls", [IVOptions, FEIVOptions])
def test_gmm_max_iter_limits_are_accepted(df, cls, limit, how):
    options = _with_value(
        cls,
        "gmm_max_iter",
        limit,
        how,
        **_GMM_KWARGS[cls],
        gmm_type="iterated",
        raise_on_non_convergence=False,
    )

    assert _fit(options, df).n_obs == N


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    "tol",
    [float("nan"), float("inf"), float("-inf"), -1.0],
    ids=["nan", "inf", "-inf", "negative"],
)
@pytest.mark.parametrize("cls", [IVOptions, FEIVOptions])
def test_invalid_gmm_tol_is_validation_error(df, cls, tol, how):
    options = _with_value(
        cls,
        "gmm_tol",
        tol,
        how,
        **_GMM_KWARGS[cls],
        gmm_type="iterated",
    )

    with raises_error(
        ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
        option="gmm_tol",
        value=approx_param(tol),
    ):
        _fit(options, df)


# ── NumPyのスカラー ────────────────────────────────────────────────


@pytest.mark.parametrize(("cls", "name", "kind"), FIELDS, ids=FIELD_IDS)
@pytest.mark.parametrize("value", [np.True_, np.False_], ids=["True", "False"])
def test_numpy_bool_is_rejected_like_bool(cls, name, kind, value):
    """`numpy.bool_`も`bool`と同じく`TypeError`（実数のoptionに`__float__`経由で
    通り抜け、`tol=np.True_`が1.0になっていた）。コンストラクタ・属性代入とも。
    """
    template = msgs.OPTION_NOT_INT if kind == "int" else msgs.OPTION_NOT_REAL
    pattern = escaped(template, name=name, type_name="numpy.bool")
    with pytest.raises(TypeError, match=pattern):
        cls(**{name: value})

    with pytest.raises(TypeError, match=pattern):
        setattr(cls(), name, value)


def test_numpy_numbers_are_accepted():
    """NumPyの整数・実数のスカラーは通常の数値として受け付ける。"""
    options = OLSOptions(
        cov_type="hac",
        hac_bandwidth=np.int64(3),
        confidence_level=np.float64(0.9),
    )

    assert options.hac_bandwidth == 3
    assert options.confidence_level == 0.9
    # `np.float32(1e-3)`は単精度に丸めた値で受け取る（`float`との差は単精度の丸め誤差）。
    assert_close(
        LogitOptions(tol=np.float32(1e-3)).tol,
        1e-3,
        "tol",
        rtol=TOLERANCES["option_types"]["rtol_float32"],
        atol=0.0,
    )


@pytest.mark.parametrize("how", SETTERS)
def test_numpy_uint64_beyond_i64_is_validation_error(df, how):
    """`i64`を超える`numpy.uint64`も実数のバンド幅として受け、範囲外にする。"""
    options = _with_value(
        OLSOptions,
        "hac_bandwidth",
        np.uint64(2**63 + 5),
        how,
        cov_type="hac",
        hac_time="row",
    )

    with raises_error(
        ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE,
        value=float(2**63 + 5),
        n_obs=N,
        max=N - 1,
    ):
        _fit(options, df)


# ── 文字列のoption ─────────────────────────────────────────────────
#
# 列名（`cluster`・`hac_time`・`dk_time`）は`fit()`の列名引数と同じ形式、
# それ以外（`cov_type`・`solver`等の選択肢）は`must be a str`のメッセージになる。

# (オプションクラス, フィールド名, 種類, `None`を許すか)。種類は`column`・`text`。
STRING_FIELDS = [
    (OLSOptions, "cov_type", "text", False),
    (OLSOptions, "cluster", "column", True),
    (OLSOptions, "hac_time", "column", True),
    (OLSOptions, "hac_kernel", "text", True),
    (WLSOptions, "cov_type", "text", False),
    (WLSOptions, "cluster", "column", True),
    (WLSOptions, "hac_time", "column", True),
    (WLSOptions, "hac_kernel", "text", True),
    (LogitOptions, "cov_type", "text", False),
    (LogitOptions, "cluster", "column", True),
    (LogitOptions, "solver", "text", False),
    (ProbitOptions, "cov_type", "text", False),
    (ProbitOptions, "cluster", "column", True),
    (ProbitOptions, "solver", "text", False),
    (TobitOptions, "cov_type", "text", False),
    (TobitOptions, "cluster", "column", True),
    (TobitOptions, "solver", "text", False),
    (HeckmanOptions, "estimator", "text", False),
    (HeckmanOptions, "cov_type", "text", False),
    (HeckmanOptions, "cluster", "column", True),
    (HeckmanOptions, "solver", "text", False),
    (MultinomialLogitOptions, "cov_type", "text", False),
    (MultinomialLogitOptions, "cluster", "column", True),
    (MultinomialLogitOptions, "solver", "text", False),
    (OrderedLogitOptions, "cov_type", "text", False),
    (OrderedLogitOptions, "cluster", "column", True),
    (OrderedLogitOptions, "solver", "text", False),
    (OrderedProbitOptions, "cov_type", "text", False),
    (OrderedProbitOptions, "cluster", "column", True),
    (OrderedProbitOptions, "solver", "text", False),
    (IVOptions, "estimator", "text", False),
    (IVOptions, "cov_type", "text", False),
    (IVOptions, "cluster", "column", True),
    (IVOptions, "hac_time", "column", True),
    (IVOptions, "hac_kernel", "text", True),
    (IVOptions, "gmm_weight_type", "text", True),
    (IVOptions, "gmm_type", "text", True),
    (FEOptions, "cov_type", "text", False),
    (FEOptions, "cluster", "column", True),
    (FEOptions, "dk_time", "column", True),
    (FEOptions, "dk_kernel", "text", True),
    (FEIVOptions, "estimator", "text", False),
    (FEIVOptions, "cov_type", "text", False),
    (FEIVOptions, "cluster", "column", True),
    (FEIVOptions, "dk_time", "column", True),
    (FEIVOptions, "dk_kernel", "text", True),
    (FEIVOptions, "gmm_weight_type", "text", True),
    (FEIVOptions, "gmm_type", "text", True),
    (REOptions, "cov_type", "text", False),
    (REOptions, "dk_time", "column", True),
    (REOptions, "dk_kernel", "text", True),
    (REOptions, "cluster", "column", True),
    (DIDOptions, "cov_type", "text", False),
    (DIDOptions, "cluster", "column", True),
    (DIDOptions, "control_group", "text", False),
    (DIDOptions, "relative_time", "text", False),
]
STRING_IDS = [f"{c.__name__}.{n}" for c, n, _, _ in STRING_FIELDS]


def _string_message(name: str, kind: str, got: str) -> str:
    template = (
        msgs.COLUMN_NAME_NOT_STR if kind == "column" else msgs.OPTION_NOT_STR
    )
    return escaped(template, name=name, type_name=got)


@pytest.mark.parametrize(
    ("cls", "name", "kind", "nullable"), STRING_FIELDS, ids=STRING_IDS
)
@pytest.mark.parametrize(
    ("value", "got"),
    [(1, "int"), (["a"], "list"), (b"a", "bytes"), (1.5, "float")],
    ids=["int", "list", "bytes", "float"],
)
def test_string_option_rejects_non_str_with_type_error(
    cls, name, kind, nullable, value, got
):
    """文字列のoptionに`str`以外を渡すと、引数名と実際の型を含む`TypeError`
    （コンストラクタ・属性代入とも）。
    """
    pattern = _string_message(name, kind, got)
    with pytest.raises(TypeError, match=pattern):
        cls(**{name: value})

    with pytest.raises(TypeError, match=pattern):
        setattr(cls(), name, value)


@pytest.mark.parametrize(
    ("cls", "name", "kind", "nullable"), STRING_FIELDS, ids=STRING_IDS
)
def test_string_option_none_handling(cls, name, kind, nullable):
    """`None`は、`None`を許すoptionだけが受け付け、許さないoptionは`TypeError`。"""
    if nullable:
        assert getattr(cls(**{name: None}), name) is None
        options = cls(**{name: "abc"})
        setattr(options, name, None)
        assert getattr(options, name) is None
    else:
        pattern = _string_message(name, kind, "NoneType")
        with pytest.raises(TypeError, match=pattern):
            cls(**{name: None})
        with pytest.raises(TypeError, match=pattern):
            setattr(cls(), name, None)


@pytest.mark.parametrize(
    ("cls", "name", "kind", "nullable"), STRING_FIELDS, ids=STRING_IDS
)
def test_string_option_stores_the_value_in_its_own_field(
    cls, name, kind, nullable
):
    """正しい文字列は、コンストラクタでも属性代入でも同じフィールドに入り、
    他のフィールドは変わらない。
    """
    others = {n: getattr(cls(), n) for c, n, _, _ in STRING_FIELDS if c is cls}

    constructed = cls(**{name: "value_abc"})
    assigned = cls()
    setattr(assigned, name, "value_abc")

    for options in (constructed, assigned):
        assert getattr(options, name) == "value_abc"
        for other, default in others.items():
            if other != name:
                assert getattr(options, other) == default


# ── 真偽値のフィールド ──────────────────────────────────────────────

# (オプションクラス, フィールド名, `None`を許すか)
BOOL_FIELDS = [
    (OLSOptions, "include_intercept", False),
    (WLSOptions, "include_intercept", False),
    (IVOptions, "include_intercept", False),
    (LogitOptions, "include_intercept", False),
    (ProbitOptions, "include_intercept", False),
    (TobitOptions, "include_intercept", False),
    (HeckmanOptions, "include_intercept", False),
    (HeckmanOptions, "raise_on_non_convergence", False),
    (MultinomialLogitOptions, "include_intercept", False),
    (MultinomialLogitOptions, "raise_on_non_convergence", False),
    (IVOptions, "raise_on_non_convergence", True),
    (IVOptions, "windmeijer", False),
    (FEIVOptions, "raise_on_non_convergence", True),
    (FEIVOptions, "windmeijer", False),
    (LogitOptions, "raise_on_non_convergence", False),
    (ProbitOptions, "raise_on_non_convergence", False),
    (TobitOptions, "raise_on_non_convergence", False),
    (OrderedLogitOptions, "raise_on_non_convergence", False),
    (OrderedProbitOptions, "raise_on_non_convergence", False),
    (DIDOptions, "repeated_cross_section", False),
]

BOOL_FIELD_IDS = [f"{cls.__name__}.{name}" for cls, name, _ in BOOL_FIELDS]


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        (1, "int"),
        (0, "int"),
        (1.0, "float"),
        ("True", "str"),
        (np.int64(1), "numpy.int64"),
    ],
    ids=["1", "0", "1.0", "str", "np.int64"],
)
@pytest.mark.parametrize(
    ("cls", "name", "nullable"), BOOL_FIELDS, ids=BOOL_FIELD_IDS
)
def test_non_bool_value_is_rejected_for_bool_fields(
    cls, name, nullable, value, type_name, how
):
    match = escaped(msgs.OPTION_NOT_BOOL, name=name, type_name=type_name)

    with pytest.raises(TypeError, match=match):
        _with_value(cls, name, value, how)


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    "value",
    [True, False, np.True_, np.False_],
    ids=["True", "False", "np.True_", "np.False_"],
)
@pytest.mark.parametrize(
    ("cls", "name", "nullable"), BOOL_FIELDS, ids=BOOL_FIELD_IDS
)
def test_bool_value_is_stored_in_its_own_field(
    cls, name, nullable, value, how
):
    """`bool`と`numpy.bool_`は受け付け、Pythonの`bool`として同じフィールドに入る。"""
    others = [n for c, n, _ in BOOL_FIELDS if c is cls and n != name]
    before = {n: getattr(cls(), n) for n in others}

    options = _with_value(cls, name, value, how)

    assert getattr(options, name) is bool(value)
    assert {n: getattr(options, n) for n in others} == before


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    ("cls", "name", "nullable"), BOOL_FIELDS, ids=BOOL_FIELD_IDS
)
def test_none_for_bool_fields(cls, name, nullable, how):
    """`None`は、`None`を許すフィールドだけが受け付ける。"""
    if nullable:
        if how == "setter":
            # 代入が効いたことを見るため、`None`でない値から始める
            options = cls(**{name: False})
            setattr(options, name, None)
        else:
            options = cls(**{name: None})
        assert getattr(options, name) is None
    else:
        match = escaped(msgs.OPTION_NOT_BOOL, name=name, type_name="NoneType")
        with pytest.raises(TypeError, match=match):
            _with_value(cls, name, None, how)


# ── 全フィールドの網羅 ──────────────────────────────────────────────

ALL_PARAMETERS = [
    (cls, name)
    for cls in ALL_OPTION_CLASSES
    for name in inspect.signature(cls).parameters
]


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    ("cls", "name"),
    ALL_PARAMETERS,
    ids=[f"{cls.__name__}.{name}" for cls, name in ALL_PARAMETERS],
)
def test_every_option_names_itself_in_type_errors(cls, name, how):
    """どのオプションも、型の誤りのメッセージが引数名で始まる。PyO3の標準の抽出に
    任せたオプションが増えると、ここで検出する。
    """
    with pytest.raises(TypeError, match=f"^{name} must be "):
        _with_value(cls, name, object(), how)


# ── 列名のリストのoption ───────────────────────────────────────────


@pytest.mark.parametrize("how", SETTERS)
@pytest.mark.parametrize(
    ("value", "got"),
    [
        ("x1", "str"),
        (("x1",), "tuple"),
        (None, "NoneType"),
        (pl.Series(["x1"]), "Series"),
    ],
    ids=["str", "tuple", "None", "Series"],
)
def test_column_list_option_rejects_non_list_with_type_error(value, got, how):
    """`DIDOptions.covariates`は`list`だけを受け付ける（`x`と同じ）。"""
    match = escaped(
        msgs.COLUMN_LIST_NOT_LIST, name="covariates", type_name=got
    )

    with pytest.raises(TypeError, match=match):
        _with_value(DIDOptions, "covariates", value, how)


@pytest.mark.parametrize("how", SETTERS)
def test_column_list_option_rejects_non_str_element_with_type_error(how):
    match = escaped(
        msgs.COLUMN_LIST_ELEMENT_NOT_STR,
        name="covariates",
        index=1,
        type_name="int",
    )

    with pytest.raises(TypeError, match=match):
        _with_value(DIDOptions, "covariates", ["x1", 2], how)


def test_column_list_option_returns_a_copy():
    """属性が返すリストを書き換えても、オプションは変わらない（docstringに書いた仕様）。"""
    columns = ["x1"]
    options = DIDOptions(covariates=columns)

    columns.append("x2")
    options.covariates.append("x3")

    assert options.covariates == ["x1"]
