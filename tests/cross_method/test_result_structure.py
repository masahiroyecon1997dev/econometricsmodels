"""全手法共通の、推定結果の構造（API構造）のテスト。

`params`・`std_errors`・`test_stats`・`p_values`・`conf_int`・`params_table()`・
`n_obs`・`dep_var_name`が、手法によらず同じ形で公開されていることを確かめる。
手法ごとに違うのは、呼び方と、パラメータ名の並び（`Case.param_names`）だけ。新しい手法は
`CASES`に足せば、構造の検査がすべて掛かる（`_api.py`に同じ検査を書き写さない）。

手法固有の構造（FE/REの`n_groups`、Tobitの`sigma`、順序モデルのカテゴリと閾値、IVの
第一段階など）は、各手法の`_api.py`が確かめる。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import pytest
from _assertions import assert_params_table_matches_attributes
from _constants import WIDE_X
from _dtype_helpers import make_frame
from _nonlinear_helpers import heckman_dataset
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
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedProbit,
    Probit,
    ProbitOptions,
    REOptions,
    Tobit,
    TobitOptions,
    WLSOptions,
)

_X = ["x1", "x2"]
_IV_ARGS = {
    "y": "y",
    "x_exog": ["x2"],
    "x_endog": ["x1"],
    "instruments": ["z", "z2"],
}
_PANEL_ARGS = {"y": "y", "x": _X, "effects": ["entity"]}
_TWO_WAY = ["entity", "t"]
_FE_IV_ARGS = {**_IV_ARGS, "effects": ["entity"]}
_DID_ARGS = {
    "y": "y",
    "treated": "d",
    "treatment_time": "start",
    "entity": "entity",
    "time": "t",
}

_ROW_KEYS = {
    "param_name",
    "param",
    "std_error",
    "test_stat",
    "p_value",
    "conf_lower",
    "conf_upper",
}


def _base_frame() -> pl.DataFrame:
    return make_frame(7)


def _wide_frame() -> pl.DataFrame:
    """説明変数を`x1`〜`x8`にし、重み`w`を1ではない値にした入力。

    列の数が多いときに並びが保たれることと、重みが1でないWLSで構造が変わらない
    ことを確かめるための入力。
    """
    rng = np.random.default_rng(11)
    frame = make_frame(7)
    extra = {name: rng.normal(0.0, 1.0, frame.height) for name in WIDE_X[2:]}
    return frame.with_columns(
        pl.Series("w", rng.uniform(0.5, 1.5, frame.height)),
        *(pl.Series(name, values) for name, values in extra.items()),
    )


def _unbalanced_frame() -> pl.DataFrame:
    """パネルから数行を除いた不均衡パネル（全エンティティ・全時点は残る）。"""
    frame = make_frame(7)
    return (
        frame.with_row_index("row")
        .filter(~pl.col("row").is_in([1, 20, 33]))
        .drop("row")
    )


@dataclass(frozen=True)
class Case:
    """手法ごとの呼び出し方と、期待するパラメータ名の並び。"""

    name: str
    # `fit()`を呼んで結果を返す。
    fit: Callable[[pl.DataFrame], Any]
    # 被説明変数の列名（`dep_var_name`の期待値）。
    y: str
    # `param_names`の期待値。
    param_names: tuple[str, ...]
    # 入力の作り方。
    data: Callable[[], pl.DataFrame] = _base_frame


def _fit(model_cls, args: dict[str, Any], options=None):
    def run(df):
        kwargs = {} if options is None else {"options": options}
        return model_cls(df, **args, **kwargs).fit()

    return run


CASES = [
    Case("ols", _fit(OLS, {"y": "y", "x": _X}), "y", ("const", "x1", "x2")),
    Case(
        "wls",
        _fit(WLS, {"y": "y", "x": _X, "weight": "w"}),
        "y",
        ("const", "x1", "x2"),
    ),
    Case(
        "ols_wide",
        _fit(OLS, {"y": "y", "x": WIDE_X}),
        "y",
        ("const", *WIDE_X),
        _wide_frame,
    ),
    Case(
        "wls_wide",
        _fit(WLS, {"y": "y", "x": WIDE_X, "weight": "w"}),
        "y",
        ("const", *WIDE_X),
        _wide_frame,
    ),
    Case(
        "logit",
        _fit(Logit, {"y": "y01", "x": _X}),
        "y01",
        ("const", "x1", "x2"),
    ),
    Case(
        "probit",
        _fit(Probit, {"y": "y01", "x": _X}),
        "y01",
        ("const", "x1", "x2"),
    ),
    # `sigma`は最後。
    Case(
        "tobit",
        _fit(Tobit, {"y": "yc", "x": _X}),
        "yc",
        ("const", "x1", "x2", "sigma"),
    ),
    # 傾き → 閾値（`<下のコード>|<上のコード>`）。
    Case(
        "ordered_logit",
        _fit(OrderedLogit, {"y": "yo", "x": _X}),
        "yo",
        ("x1", "x2", "1|2", "2|3", "3|4"),
    ),
    Case(
        "ordered_probit",
        _fit(OrderedProbit, {"y": "yo", "x": _X}),
        "yo",
        ("x1", "x2", "1|2", "2|3", "3|4"),
    ),
    # 定数項 → `x_exog` → `x_endog`。
    Case("iv", _fit(IV, _IV_ARGS), "y", ("const", "x2", "x1")),
    Case(
        "iv_gmm",
        _fit(IV, _IV_ARGS, IVOptions(estimator="gmm")),
        "y",
        ("const", "x2", "x1"),
    ),
    Case(
        "iv_liml",
        _fit(IV, _IV_ARGS, IVOptions(estimator="liml")),
        "y",
        ("const", "x2", "x1"),
    ),
    Case(
        "iv_kclass",
        _fit(IV, _IV_ARGS, IVOptions(estimator="kclass", kappa=0.5)),
        "y",
        ("const", "x2", "x1"),
    ),
    # 固定効果が切片を吸収するので`const`は無い。
    Case("fe", _fit(FE, _PANEL_ARGS), "y", ("x1", "x2")),
    Case("feiv", _fit(FEIV, _FE_IV_ARGS), "y", ("x2", "x1")),
    Case(
        "feiv_gmm",
        _fit(FEIV, _FE_IV_ARGS, FEIVOptions(estimator="gmm")),
        "y",
        ("x2", "x1"),
    ),
    Case("re", _fit(RE, _PANEL_ARGS), "y", ("const", "x1", "x2")),
    Case(
        "re_null_model",
        _fit(RE, {**_PANEL_ARGS, "x": []}, REOptions(null_model=True)),
        "y",
        ("const",),
    ),
    Case(
        "fe_two_way",
        _fit(FE, {**_PANEL_ARGS, "effects": _TWO_WAY}),
        "y",
        ("x1", "x2"),
    ),
    Case(
        "re_two_way",
        _fit(RE, {**_PANEL_ARGS, "effects": _TWO_WAY}),
        "y",
        ("const", "x1", "x2"),
    ),
    Case(
        "re_two_way_unbalanced",
        _fit(RE, {**_PANEL_ARGS, "effects": _TWO_WAY}),
        "y",
        ("const", "x1", "x2"),
        _unbalanced_frame,
    ),
    Case(
        "feiv_two_way",
        _fit(FEIV, {**_FE_IV_ARGS, "effects": _TWO_WAY}),
        "y",
        ("x2", "x1"),
    ),
    Case(
        "feiv_gmm_two_way",
        _fit(
            FEIV,
            {**_FE_IV_ARGS, "effects": _TWO_WAY},
            FEIVOptions(estimator="gmm"),
        ),
        "y",
        ("x2", "x1"),
    ),
    # 係数は全体ATTの1件だけ。
    Case("did", _fit(DID, _DID_ARGS), "y", ("att",)),
    Case(
        "did_unbalanced",
        _fit(DID, _DID_ARGS),
        "y",
        ("att",),
        _unbalanced_frame,
    ),
    Case(
        "did_repeated_cross_section",
        _fit(
            DID,
            {**_DID_ARGS, "entity": None},
            DIDOptions(repeated_cross_section=True),
        ),
        "y",
        ("att",),
    ),
    # `include_intercept=False`では定数項が無い。
    Case(
        "ols_no_intercept",
        _fit(OLS, {"y": "y", "x": _X}, OLSOptions(include_intercept=False)),
        "y",
        ("x1", "x2"),
    ),
    Case(
        "wls_no_intercept",
        _fit(
            WLS,
            {"y": "y", "x": _X, "weight": "w"},
            WLSOptions(include_intercept=False),
        ),
        "y",
        ("x1", "x2"),
    ),
    Case(
        "logit_no_intercept",
        _fit(
            Logit, {"y": "y01", "x": _X}, LogitOptions(include_intercept=False)
        ),
        "y01",
        ("x1", "x2"),
    ),
    Case(
        "probit_no_intercept",
        _fit(
            Probit,
            {"y": "y01", "x": _X},
            ProbitOptions(include_intercept=False),
        ),
        "y01",
        ("x1", "x2"),
    ),
    Case(
        "tobit_no_intercept",
        _fit(
            Tobit, {"y": "yc", "x": _X}, TobitOptions(include_intercept=False)
        ),
        "yc",
        ("x1", "x2", "sigma"),
    ),
    Case(
        "iv_no_intercept",
        _fit(IV, _IV_ARGS, IVOptions(include_intercept=False)),
        "y",
        ("x2", "x1"),
    ),
    Case(
        "iv_gmm_no_intercept",
        _fit(
            IV,
            _IV_ARGS,
            IVOptions(estimator="gmm", include_intercept=False),
        ),
        "y",
        ("x2", "x1"),
    ),
]


@pytest.fixture(scope="module", params=CASES, ids=lambda case: case.name)
def fitted(request):
    """`(ケース, 入力, 推定結果)`。"""
    case = request.param
    df = case.data()
    return case, df, case.fit(df)


def test_param_names_follow_the_documented_order(fitted):
    """`param_names`は手法ごとの並び（定数項・傾き・`sigma`・閾値の位置）になる。"""
    case, _, res = fitted
    assert res.param_names == list(case.param_names)


def test_params_table_has_one_row_per_parameter(fitted):
    """`params_table()`は、パラメータ1つにつき1行で、行のキーと値が属性と一致する。"""
    case, _, res = fitted
    table = res.params_table()

    assert isinstance(table, list)
    assert [row["param_name"] for row in table] == list(case.param_names)
    for row in table:
        assert set(row) == _ROW_KEYS
    assert_params_table_matches_attributes(res)


def test_conf_int_has_an_ordered_interval_per_parameter(fitted):
    """`conf_int`は、パラメータ名をキーにした（下限, 上限）で、下限が上限より小さい。"""
    case, _, res = fitted
    assert isinstance(res.conf_int, dict)
    assert list(res.conf_int) == list(case.param_names)
    for name, (lower, upper) in res.conf_int.items():
        assert lower < upper, name


def test_estimate_dicts_share_the_parameter_names(fitted):
    """`params`・`std_errors`・`test_stats`・`p_values`は、同じキーを同じ順に持つ。"""
    case, _, res = fitted
    expected = list(case.param_names)
    for field in ("params", "std_errors", "test_stats", "p_values"):
        assert list(getattr(res, field)) == expected, field


def test_n_obs_and_dep_var_name(fitted):
    """`n_obs`は入力の行数、`dep_var_name`は`y`に渡した列名。"""
    case, df, res = fitted
    assert res.n_obs == df.height
    assert res.dep_var_name == case.y


# ── 多項ロジット（係数はカテゴリと係数名の入れ子） ────────────────────


@pytest.mark.parametrize(
    ("options", "names"),
    [
        ({}, ["const", "x1", "x2"]),
        ({"include_intercept": False}, ["x1", "x2"]),
        ({"base_category": 3}, ["const", "x1", "x2"]),
    ],
    ids=["default", "no_intercept", "base_category"],
)
def test_multinomial_results_are_nested_by_category_then_name(options, names):
    """外側のキーは基準以外のカテゴリ（昇順）、内側は`param_names`。`params_table()`は同じ順の行で、
    `param_name`の直後に`category`がある。"""
    df = make_frame()
    res = MultinomialLogit(
        df, "yo", _X, options=MultinomialLogitOptions(**options)
    ).fit()

    base = options.get("base_category", 1)
    codes = [code for code in (1, 2, 3, 4) if code != base]
    keys = [str(code) for code in codes]
    assert res.categories == [1, 2, 3, 4]
    assert res.base_category == base
    assert res.param_names == names
    for field in ("params", "std_errors", "test_stats", "p_values"):
        nested = getattr(res, field)
        assert list(nested) == keys, field
        assert all(list(block) == names for block in nested.values()), field
    assert list(res.conf_int) == keys
    for block in res.conf_int.values():
        assert list(block) == names
        assert all(lower < upper for lower, upper in block.values())

    table = res.params_table()
    assert [(row["category"], row["param_name"]) for row in table] == [
        (code, name) for code in codes for name in names
    ]
    for row in table:
        key, name = str(row["category"]), row["param_name"]
        assert list(row)[:2] == ["param_name", "category"]
        assert set(row) == _ROW_KEYS | {"category"}
        assert row["param"] == res.params[key][name]
        assert row["std_error"] == res.std_errors[key][name]
        assert row["test_stat"] == res.test_stats[key][name]
        assert row["p_value"] == res.p_values[key][name]
        assert (row["conf_lower"], row["conf_upper"]) == res.conf_int[key][
            name
        ]
    assert res.n_obs == df.height
    assert res.dep_var_name == "yo"


# ── Heckman（係数は方程式と係数名の入れ子） ────────────────────────────


@pytest.mark.parametrize(
    ("options", "constant", "auxiliary"),
    [
        ({}, ["const"], ["inverse_mills_ratio"]),
        ({"include_intercept": False}, [], ["inverse_mills_ratio"]),
        ({"estimator": "mle"}, ["const"], ["rho", "sigma"]),
    ],
    ids=["default", "no_intercept", "mle"],
)
def test_heckman_results_are_nested_by_equation_then_name(
    options, constant, auxiliary
):
    """外側のキーは`outcome`・`selection`・`auxiliary`、内側は`param_names`。`params_table()`は同じ順の
    行で、`param_name`の直後に`equation`がある。"""
    # 最尤推定は、60行の共通のデータでは境界解になるので、別のデータを使う。
    df = (
        heckman_dataset().rename({"y": "ys", "z1": "z"})
        if options.get("estimator") == "mle"
        else make_frame()
    )
    res = Heckman(
        df, "ys", _X, "s", ["x1", "z"], options=HeckmanOptions(**options)
    ).fit()

    names = {
        "outcome": [*constant, "x1", "x2"],
        "selection": [*constant, "x1", "z"],
        "auxiliary": auxiliary,
    }
    assert res.param_names == names
    assert res.n_obs == df.height
    assert res.n_selected == df["s"].sum()
    assert res.dep_var_name == "ys"
    assert res.selected_name == "s"
    for field in ("params", "std_errors", "test_stats", "p_values"):
        nested = getattr(res, field)
        assert list(nested) == list(names), field
        for equation, block in nested.items():
            assert list(block) == names[equation], field
    assert list(res.conf_int) == list(names)
    for equation, block in res.conf_int.items():
        assert list(block) == names[equation]
        assert all(lower < upper for lower, upper in block.values())

    table = res.params_table()
    assert [(row["equation"], row["param_name"]) for row in table] == [
        (equation, name) for equation, block in names.items() for name in block
    ]
    for row in table:
        equation, name = row["equation"], row["param_name"]
        assert list(row)[:2] == ["param_name", "equation"]
        assert set(row) == _ROW_KEYS | {"equation"}
        assert row["param"] == res.params[equation][name]
        assert row["std_error"] == res.std_errors[equation][name]
        assert row["test_stat"] == res.test_stats[equation][name]
        assert row["p_value"] == res.p_values[equation][name]
        assert (row["conf_lower"], row["conf_upper"]) == res.conf_int[
            equation
        ][name]
