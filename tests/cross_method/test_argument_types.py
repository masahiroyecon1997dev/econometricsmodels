"""全手法共通の、列名引数（`y`・`x`・`effects`等）の型検証のテスト。

型の誤り（`x`が`list`でない、列名が`str`でない）は、`ValidationError`ではなく
Pythonの慣習どおり組み込みの`TypeError`になり、メッセージに引数名と実際の型が含まれる。
値の誤り（存在しない列名等）は各手法の`test_<手法>_validation.py`が`ValidationError`で扱う。
"""

from __future__ import annotations

import _error_expectations as msgs
import polars as pl
import pytest
from _dtype_helpers import N, make_frame
from _error_expectations import escaped
from econometricsmodels import (
    DID,
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    DIDOptions,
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
    ValidationError,
    WLSOptions,
)


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    """`make_frame`（60行の均衡パネル。全手法で使える列を持つ）。"""
    return make_frame(1)


# 引数の既定値を使うことを表す番兵（`None`も「`None`を渡す」テスト値として使うため）。
_UNSET = object()


def _or(value, default):
    return default if value is _UNSET else value


# 手法ごとに、引数を差し替えて推定量を構築する関数。`x`は手法の説明変数引数
# （IVでは`x_exog`）、`y`・`effects`・`weight`等を上書きできる。
def _build_ols(df, y="y", x=_UNSET):
    return OLS(df, y=y, x=_or(x, ["x1"]))


def _build_wls(df, y="y", x=_UNSET, weight="w"):
    return WLS(df, y=y, x=_or(x, ["x1"]), weight=weight)


def _build_logit(df, y="y01", x=_UNSET):
    return Logit(df, y=y, x=_or(x, ["x1"]))


def _build_probit(df, y="y01", x=_UNSET):
    return Probit(df, y=y, x=_or(x, ["x1"]))


def _build_tobit(df, y="y", x=_UNSET):
    return Tobit(df, y=y, x=_or(x, ["x1"]))


def _build_heckman(df, y="ys", x=_UNSET, selected="s", x_select=_UNSET):
    return Heckman(
        df,
        y=y,
        x=_or(x, ["x1"]),
        selected=selected,
        x_select=_or(x_select, ["x1", "z"]),
    )


def _build_multinomial_logit(df, y="yo", x=_UNSET):
    return MultinomialLogit(df, y=y, x=_or(x, ["x1"]))


def _build_ordered_logit(df, y="yo", x=_UNSET):
    return OrderedLogit(df, y=y, x=_or(x, ["x1"]))


def _build_ordered_probit(df, y="yo", x=_UNSET):
    return OrderedProbit(df, y=y, x=_or(x, ["x1"]))


def _build_fe(df, y="y", x=_UNSET, effects=_UNSET):
    return FE(df, y=y, x=_or(x, ["x1"]), effects=_or(effects, ["entity"]))


def _build_re(df, y="y", x=_UNSET, effects=_UNSET):
    return RE(df, y=y, x=_or(x, ["x1"]), effects=_or(effects, ["entity"]))


def _build_iv(df, y="y", x=_UNSET, x_endog=_UNSET, instruments=_UNSET):
    return IV(
        df,
        y=y,
        x_exog=_or(x, ["x2"]),
        x_endog=_or(x_endog, ["x1"]),
        instruments=_or(instruments, ["z"]),
    )


def _build_fe_iv(
    df,
    y="y",
    x=_UNSET,
    x_endog=_UNSET,
    instruments=_UNSET,
    effects=_UNSET,
):
    return FEIV(
        df,
        y=y,
        x_exog=_or(x, ["x2"]),
        x_endog=_or(x_endog, ["x1"]),
        instruments=_or(instruments, ["z"]),
        effects=_or(effects, ["entity"]),
    )


def _build_fe_iv_gmm(
    df,
    y="y",
    x=_UNSET,
    x_endog=_UNSET,
    instruments=_UNSET,
    effects=_UNSET,
):
    return FEIV(
        df,
        y=y,
        x_exog=_or(x, ["x2"]),
        x_endog=_or(x_endog, ["x1"]),
        instruments=_or(instruments, ["z"]),
        effects=_or(effects, ["entity"]),
        options=FEIVOptions(estimator="gmm"),
    )


# 手法と、エラーメッセージ上の説明変数の引数名（IVは`x_exog`）。
X_METHODS = {
    "OLS": (_build_ols, "x"),
    "WLS": (_build_wls, "x"),
    "Logit": (_build_logit, "x"),
    "Probit": (_build_probit, "x"),
    "Tobit": (_build_tobit, "x"),
    "Heckman": (_build_heckman, "x"),
    "MultinomialLogit": (_build_multinomial_logit, "x"),
    "OrderedLogit": (_build_ordered_logit, "x"),
    "OrderedProbit": (_build_ordered_probit, "x"),
    "FE": (_build_fe, "x"),
    "RE": (_build_re, "x"),
    "IV": (_build_iv, "x_exog"),
    "FEIV": (_build_fe_iv, "x_exog"),
    "FEIV_GMM": (_build_fe_iv_gmm, "x_exog"),
}


@pytest.fixture(params=list(X_METHODS), ids=list(X_METHODS))
def x_method(request):
    return X_METHODS[request.param]


def _msg_list(name: str, got: str) -> str:
    return escaped(msgs.COLUMN_LIST_NOT_LIST, name=name, type_name=got)


def _msg_name(name: str, got: str) -> str:
    return escaped(msgs.COLUMN_NAME_NOT_STR, name=name, type_name=got)


def _assert_type_error_at_fit(build, match):
    """構築は成功し（何も検査しない）、`fit()`が`TypeError`を送出する。

    値の検証と同じく、列名引数の型の検証も`fit()`で行う。`ValidationError`
    ではなく組み込みの`TypeError`であることも確認する。
    """
    model = build()  # 構築時には例外にならない
    with pytest.raises(TypeError, match=match) as info:
        model.fit()
    assert not isinstance(info.value, ValidationError)


SERIES = pl.Series(["x1"])


@pytest.mark.parametrize(
    ("value", "got"),
    [
        ("x1", "str"),
        (("x1",), "tuple"),
        (SERIES, msgs.fully_qualified_type_name(SERIES)),
        (None, "NoneType"),
        ({"x1"}, "set"),
    ],
    ids=["str", "tuple", "polars_series", "none", "set"],
)
def test_x_must_be_a_list(df, x_method, value, got):
    """`x`が`list`でないと、引数名・期待する形・実際の型を含む`TypeError`になる。"""
    builder, arg_name = x_method

    _assert_type_error_at_fit(
        lambda: builder(df, x=value), _msg_list(arg_name, got)
    )


@pytest.mark.parametrize(
    ("value", "position", "got"),
    [
        ([1], 0, "int"),
        (["x1", 2.5], 1, "float"),
        ([None], 0, "NoneType"),
        ([b"x1"], 0, "bytes"),
    ],
    ids=["int", "float_second", "none", "bytes"],
)
def test_x_elements_must_be_str(df, x_method, value, position, got):
    """`x`の要素が`str`でないと、要素の位置を含む`TypeError`になる。"""
    builder, arg_name = x_method

    _assert_type_error_at_fit(
        lambda: builder(df, x=value),
        escaped(
            msgs.COLUMN_LIST_ELEMENT_NOT_STR,
            name=arg_name,
            index=position,
            type_name=got,
        ),
    )


# 列名を受け取る単一の`str`引数: `y`（全手法）、`weight`（WLS）。
BAD_NAMES = [
    (["y"], "list"),
    (None, "NoneType"),
    (1, "int"),
    (b"y", "bytes"),
]


@pytest.mark.parametrize(
    ("value", "got"), BAD_NAMES, ids=[x[1] for x in BAD_NAMES]
)
def test_y_must_be_a_str(df, x_method, value, got):
    """`y`が`str`でないと、引数名と実際の型を含む`TypeError`になる。"""
    builder, _ = x_method

    _assert_type_error_at_fit(
        lambda: builder(df, y=value), _msg_name("y", got)
    )


@pytest.mark.parametrize(
    ("value", "got"),
    [
        ("entity", "str"),
        (("entity",), "tuple"),
        (SERIES, msgs.fully_qualified_type_name(SERIES)),
        (None, "NoneType"),
        ({"entity"}, "set"),
    ],
    ids=["str", "tuple", "polars_series", "none", "set"],
)
@pytest.mark.parametrize(
    "builder",
    [_build_fe, _build_re, _build_fe_iv, _build_fe_iv_gmm],
    ids=["FE", "RE", "FEIV", "FEIV_GMM"],
)
def test_effects_must_be_a_list(df, builder, value, got):
    """`effects`が`list`でないと（`str`を含む）、`TypeError`になる。"""
    _assert_type_error_at_fit(
        lambda: builder(df, effects=value), _msg_list("effects", got)
    )


@pytest.mark.parametrize(
    ("value", "position", "got"),
    [
        ([1], 0, "int"),
        (["entity", 2.5], 1, "float"),
        ([None], 0, "NoneType"),
        ([b"entity"], 0, "bytes"),
    ],
    ids=["int", "float_second", "none", "bytes"],
)
@pytest.mark.parametrize(
    "builder",
    [_build_fe, _build_re, _build_fe_iv, _build_fe_iv_gmm],
    ids=["FE", "RE", "FEIV", "FEIV_GMM"],
)
def test_effects_elements_must_be_str(df, builder, value, position, got):
    _assert_type_error_at_fit(
        lambda: builder(df, effects=value),
        escaped(
            msgs.COLUMN_LIST_ELEMENT_NOT_STR,
            name="effects",
            index=position,
            type_name=got,
        ),
    )


@pytest.mark.parametrize(
    ("value", "got"), BAD_NAMES, ids=[x[1] for x in BAD_NAMES]
)
def test_weight_must_be_a_str(df, value, got):
    _assert_type_error_at_fit(
        lambda: _build_wls(df, weight=value), _msg_name("weight", got)
    )


@pytest.mark.parametrize(
    "builder",
    [_build_iv, _build_fe_iv, _build_fe_iv_gmm],
    ids=["IV", "FEIV", "FEIV_GMM"],
)
@pytest.mark.parametrize("name", ["x_endog", "instruments"])
@pytest.mark.parametrize(
    ("value", "got"),
    [
        ("z", "str"),
        (("z",), "tuple"),
        (SERIES, msgs.fully_qualified_type_name(SERIES)),
        (None, "NoneType"),
        ({"z"}, "set"),
    ],
    ids=["str", "tuple", "polars_series", "none", "set"],
)
def test_iv_column_lists_must_be_lists(df, builder, name, value, got):
    """IV・FEIV・FEIV（GMM）の`x_endog`・`instruments`も`list`のみを受け付ける。"""
    _assert_type_error_at_fit(
        lambda: builder(df, **{name: value}), _msg_list(name, got)
    )


@pytest.mark.parametrize(
    "builder",
    [_build_iv, _build_fe_iv, _build_fe_iv_gmm],
    ids=["IV", "FEIV", "FEIV_GMM"],
)
@pytest.mark.parametrize("name", ["x_endog", "instruments"])
@pytest.mark.parametrize(
    ("value", "position", "got"),
    [([1], 0, "int"), (["z", 2.5], 1, "float"), ([b"z"], 0, "bytes")],
    ids=["int", "float_second", "bytes"],
)
def test_iv_column_list_elements_must_be_str(
    df, builder, name, value, position, got
):
    _assert_type_error_at_fit(
        lambda: builder(df, **{name: value}),
        escaped(
            msgs.COLUMN_LIST_ELEMENT_NOT_STR,
            name=name,
            index=position,
            type_name=got,
        ),
    )


@pytest.mark.parametrize(
    ("value", "got"), BAD_NAMES, ids=[x[1] for x in BAD_NAMES]
)
def test_selected_must_be_a_str(df, value, got):
    _assert_type_error_at_fit(
        lambda: _build_heckman(df, selected=value),
        _msg_name("selected", got),
    )


@pytest.mark.parametrize(
    ("value", "got"),
    [("z", "str"), (("z",), "tuple"), (None, "NoneType"), ({"z"}, "set")],
    ids=["str", "tuple", "none", "set"],
)
def test_x_select_must_be_a_list(df, value, got):
    _assert_type_error_at_fit(
        lambda: _build_heckman(df, x_select=value), _msg_list("x_select", got)
    )


def test_x_select_elements_must_be_str(df):
    _assert_type_error_at_fit(
        lambda: _build_heckman(df, x_select=["z", 2.5]),
        escaped(
            msgs.COLUMN_LIST_ELEMENT_NOT_STR,
            name="x_select",
            index=1,
            type_name="float",
        ),
    )


def test_list_arguments_still_work(df):
    """正しい`list`・`str`の引数は推定できる（回帰確認）。"""
    assert _build_ols(df, x=["x1", "x2"]).fit().n_obs == N
    assert FE(df, y="y", x=["x1"], effects=["entity"]).fit().n_obs == N
    assert (
        FE(
            df,
            y="y",
            x=["x1"],
            effects=["entity", "t"],
        )
        .fit()
        .n_obs
        == N
    )
    assert (
        IV(df, y="y", x_exog=["x2"], x_endog=["x1"], instruments=["z"])
        .fit()
        .n_obs
        == N
    )
    assert RE(df, y="y", x=["x1"], effects=["entity"]).fit().n_obs == N


# ── options ──────────────────────────────────────────────────────────

# 手法ごとに、`options`を差し替えて構築する関数と、その手法の`*Options`クラス。
OPTIONS_METHODS = {
    "OLS": (lambda d, o: OLS(d, "y", ["x1"], options=o), OLSOptions),
    "WLS": (lambda d, o: WLS(d, "y", ["x1"], "w", options=o), WLSOptions),
    "Logit": (lambda d, o: Logit(d, "y01", ["x1"], options=o), LogitOptions),
    "Probit": (
        lambda d, o: Probit(d, "y01", ["x1"], options=o),
        ProbitOptions,
    ),
    "Tobit": (lambda d, o: Tobit(d, "y", ["x1"], options=o), TobitOptions),
    "Heckman": (
        lambda d, o: Heckman(d, "ys", ["x1"], "s", ["x1", "z"], options=o),
        HeckmanOptions,
    ),
    "MultinomialLogit": (
        lambda d, o: MultinomialLogit(d, "yo", ["x1"], options=o),
        MultinomialLogitOptions,
    ),
    "OrderedLogit": (
        lambda d, o: OrderedLogit(d, "yo", ["x1"], options=o),
        OrderedLogitOptions,
    ),
    "OrderedProbit": (
        lambda d, o: OrderedProbit(d, "yo", ["x1"], options=o),
        OrderedProbitOptions,
    ),
    "IV": (
        lambda d, o: IV(d, "y", ["x2"], ["x1"], ["z"], options=o),
        IVOptions,
    ),
    "FE": (lambda d, o: FE(d, "y", ["x1"], ["entity"], options=o), FEOptions),
    "FEIV": (
        lambda d, o: FEIV(
            d, "y", ["x2"], ["x1"], ["z"], ["entity"], options=o
        ),
        FEIVOptions,
    ),
    "RE": (lambda d, o: RE(d, "y", ["x1"], ["entity"], options=o), REOptions),
    "DID": (
        lambda d, o: DID(d, "y", "d", "start", "entity", "t", options=o),
        DIDOptions,
    ),
}


@pytest.mark.parametrize("method", list(OPTIONS_METHODS))
@pytest.mark.parametrize(
    ("value", "got"),
    [(3, "int"), ("hc1", "str"), ({"cov_type": "hc1"}, "dict")],
    ids=["int", "str", "dict"],
)
def test_options_must_be_the_options_class_of_the_method(
    df, method, value, got
):
    """`options`が手法の`*Options`でないと、引数名・期待するクラス・実際の型を含む
    `TypeError`になる（構築は成功し、`fit()`が送出する）。
    """
    build, options_cls = OPTIONS_METHODS[method]

    _assert_type_error_at_fit(
        lambda: build(df, value),
        escaped(
            msgs.OPTIONS_NOT_INSTANCE,
            name="options",
            class_name=options_cls.__name__,
            type_name=got,
        ),
    )


@pytest.mark.parametrize("method", list(OPTIONS_METHODS))
def test_options_of_another_method_is_rejected(df, method):
    """別の手法の`*Options`（`OLS`に`WLSOptions`等）は、型の名前だけで示して拒否する。"""
    build, options_cls = OPTIONS_METHODS[method]
    other = WLSOptions() if options_cls is not WLSOptions else OLSOptions()

    _assert_type_error_at_fit(
        lambda: build(df, other),
        escaped(
            msgs.OPTIONS_NOT_INSTANCE,
            name="options",
            class_name=options_cls.__name__,
            type_name=type(other).__name__,
        ),
    )


# ── DIDの列引数 ───────────────────────────────────────────────────

_DID_COLUMNS = {
    "y": "y",
    "treated": "d",
    "treatment_time": "start",
    "entity": "entity",
    "time": "t",
}


@pytest.mark.parametrize(
    ("value", "got"), BAD_NAMES, ids=[name for _, name in BAD_NAMES]
)
@pytest.mark.parametrize("name", ["y", "treated", "treatment_time", "time"])
def test_did_column_must_be_a_str(df, name, value, got):
    build = lambda: DID(df, **{**_DID_COLUMNS, name: value})

    _assert_type_error_at_fit(build, _msg_name(name, got))


@pytest.mark.parametrize(
    ("value", "got"),
    [(value, got) for value, got in BAD_NAMES if value is not None],
    ids=[got for value, got in BAD_NAMES if value is not None],
)
def test_did_entity_must_be_a_str_or_none(df, value, got):
    build = lambda: DID(df, **{**_DID_COLUMNS, "entity": value})

    _assert_type_error_at_fit(build, _msg_name("entity", got))
