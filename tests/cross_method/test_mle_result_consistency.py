"""Logit/Probit/Tobit/順序モデル/多項ロジット/Heckmanの`*Results`が共通の属性を全て公開していることのテスト。

各手法の結果オブジェクトは、共通の属性をそれぞれ独立に宣言・構築している
（共通化しない設計判断、`docs/spec/nonlinear-common.md`10章参照）。共通属性を
足すとき1クラスだけ公開し忘れると、その手法でだけ属性が欠ける。ここでは
利用者が触れる`LogitResults`等（ラッパー）と、その裏の`_lib`の生の結果オブジェクト
（`_raw`）の両方を対象に、次を確認する。

- 公開属性の集合が「共通＋その手法固有」に一致する（公開し忘れ・想定外の追加の検出）。
  Logit/Probit、OrderedLogit/OrderedProbitはそれぞれ互いに一致し、Tobit・順序モデル・多項ロジットは
  共通部分を含む。多項ロジットは限界効果が未実装で、係数の辞書はカテゴリと係数名の入れ子。
  Heckmanの係数の辞書は方程式と係数名の入れ子で、`_lib`は`param_names`の代わりに方程式ごとの
  2つの名前の配列を持つ。two-stepは尤度が無いので、`log_likelihood`等は`None`。
- メソッドとプロパティの区別が表の通りである（`@property`の付け忘れの検出）。
- ラッパーのプロパティが対応する`_raw`の属性を返す（読み先の取り違えの検出）。
- 係数ごとの配列・辞書の長さが係数の数に揃う。

値の正しさは`test_*_reference.py`等が見る。新しい属性を足したら下の集合を更新する
（共通属性は全クラスに足す）。
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from _assertions import assert_close
from _dtype_helpers import make_frame
from _nonlinear_helpers import heckman_dataset
from _tolerances import TOLERANCES
from econometricsmodels import (
    Heckman,
    HeckmanOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    Tobit,
    TobitOptions,
)

X = ["x1", "x2"]

# 共通の公開属性（スカラー・配列。メソッドは`METHODS`）。ラッパーと`_raw`で名前が同じ
COMMON_VALUES = {
    "params",
    "std_errors",
    "cov_params",
    "cov_params_rank_deficient",
    "n_clusters",
    "test_stats",
    "stat_dist",
    "stat_df",
    "p_values",
    "param_names",
    "dep_var_name",
    "log_likelihood",
    "aic",
    "bic",
    "n_obs",
    "df_model",
    "df_resid",
    "converged",
    "n_iter",
    "cov_type",
    "solver",
}
COMMON_METHODS = {"predict", "augment", "marginal_effects"}
# ラッパーだけが持つ（`_raw`の`conf_lower`/`conf_upper`から組み立てる）もの
WRAPPER_ONLY_VALUES = {"conf_int"}
WRAPPER_ONLY_METHODS = {"params_table"}
RAW_ONLY_VALUES = {"conf_lower", "conf_upper"}

# 手法固有。Tobitに`log_likelihood_null`/`lr_*`/`pseudo_r_squared`が無く`wald_*`が
# あるのは意図的な差（打ち切りで閉形式の帰無モデルが無い、`docs/spec/
# nonlinear-common.md`5章）。公開し忘れではない。
BINARY_CHOICE_VALUES = {
    "log_likelihood_null",
    "lr_statistic",
    "lr_p_value",
    "lr_df",
    "pseudo_r_squared",
}
BINARY_CHOICE_METHODS = {"pred_table", "marginal_effects_cov"}
# 順序モデルは2値モデルの適合度（閾値だけのモデルとのLR検定）に、カテゴリと閾値の構造を足す。
ORDERED_VALUES = {
    *BINARY_CHOICE_VALUES,
    "categories",
    "cutpoints",
    "cutpoint_names",
}
ORDERED_METHODS = {"pred_table", "marginal_effects_cov"}
# 閾値の識別の診断は、Pythonラッパーが`cutpoint_identification_check()`として公開し、
# `_lib`側は線形予測子の範囲`linear_index_range()`だけを返す。
ORDERED_WRAPPER_METHODS = {"cutpoint_identification_check"}
ORDERED_RAW_METHODS = {"linear_index_range"}
# 多項ロジットは2値モデルの適合度に、カテゴリの構造を足す。
MULTINOMIAL = "MultinomialLogit"
MULTINOMIAL_VALUES = {*BINARY_CHOICE_VALUES, "categories", "base_category"}
MULTINOMIAL_METHODS = {"pred_table", "marginal_effects_cov"}
TOBIT_VALUES = {
    "sigma",
    "lower",
    "upper",
    "wald_statistic",
    "wald_p_value",
    "wald_dist",
    "wald_df",
}
TOBIT_METHODS = {"censoring_fit_check", "marginal_effects_cov"}
HECKMAN = "Heckman"
HECKMAN_VALUES = {
    "selected_name",
    "sigma",
    "rho",
    "rho_truncated",
    "n_selected",
    "estimator",
    "selection_bias_statistic",
    "selection_bias_p_value",
    "wald_statistic",
    "wald_p_value",
    "wald_dist",
    "wald_df",
}
HECKMAN_METHODS = {"pred_table", "marginal_effects_cov"}
HECKMAN_RAW_NAMES = {"outcome_param_names", "selection_param_names"}

SPECIFIC_VALUES = {
    "Logit": BINARY_CHOICE_VALUES,
    "Probit": BINARY_CHOICE_VALUES,
    "Tobit": TOBIT_VALUES,
    "Heckman": HECKMAN_VALUES,
    "MultinomialLogit": MULTINOMIAL_VALUES,
    "OrderedLogit": ORDERED_VALUES,
    "OrderedProbit": ORDERED_VALUES,
}
SPECIFIC_METHODS = {
    "Logit": BINARY_CHOICE_METHODS,
    "Probit": BINARY_CHOICE_METHODS,
    "Tobit": TOBIT_METHODS,
    "Heckman": HECKMAN_METHODS,
    "MultinomialLogit": MULTINOMIAL_METHODS,
    "OrderedLogit": ORDERED_METHODS,
    "OrderedProbit": ORDERED_METHODS,
}
NAMES = tuple(SPECIFIC_VALUES)


def _expected(name: str, layer: str) -> tuple[set[str], set[str]]:
    """`(値の属性, メソッド)`の期待集合。layerは`wrapper`か`raw`。"""
    values = COMMON_VALUES | SPECIFIC_VALUES[name]
    methods = COMMON_METHODS | SPECIFIC_METHODS[name]
    ordered = name.startswith("Ordered")
    if layer == "wrapper":
        if ordered:
            methods = methods | ORDERED_WRAPPER_METHODS
        return values | WRAPPER_ONLY_VALUES, methods | WRAPPER_ONLY_METHODS
    if ordered:
        methods = methods | ORDERED_RAW_METHODS
    if name == HECKMAN:
        values = (values - {"param_names"}) | HECKMAN_RAW_NAMES
    return values | RAW_ONLY_VALUES, methods


@pytest.fixture(scope="module")
def datasets(
    binary_dataset: Any, censored_dataset: Any, ordered_dataset: Any
) -> dict[str, Any]:
    return {
        "Logit": binary_dataset,
        "Probit": binary_dataset,
        "Tobit": censored_dataset,
        "Heckman": make_frame().select(y="ys", x1="x1", x2="x2", z="z", s="s"),
        "MultinomialLogit": ordered_dataset,
        "OrderedLogit": ordered_dataset,
        "OrderedProbit": ordered_dataset,
    }


@pytest.fixture(scope="module")
def results(datasets: dict[str, Any]) -> dict[str, Any]:
    return {
        "Logit": Logit(
            datasets["Logit"], "y", X, options=LogitOptions()
        ).fit(),
        "Probit": Probit(
            datasets["Probit"], "y", X, options=ProbitOptions()
        ).fit(),
        "Tobit": Tobit(
            datasets["Tobit"], "y", X, options=TobitOptions()
        ).fit(),
        "Heckman": Heckman(
            datasets["Heckman"],
            "y",
            X,
            "s",
            ["x1", "z"],
            options=HeckmanOptions(),
        ).fit(),
        "MultinomialLogit": MultinomialLogit(
            datasets["MultinomialLogit"],
            "y",
            X,
            options=MultinomialLogitOptions(),
        ).fit(),
        "OrderedLogit": OrderedLogit(
            datasets["OrderedLogit"], "y", X, options=OrderedLogitOptions()
        ).fit(),
        "OrderedProbit": OrderedProbit(
            datasets["OrderedProbit"], "y", X, options=OrderedProbitOptions()
        ).fit(),
    }


def _public(obj: object) -> set[str]:
    return {name for name in dir(obj) if not name.startswith("_")}


def _layer(results: dict[str, Any], name: str, layer: str) -> Any:
    return results[name] if layer == "wrapper" else results[name]._raw


def _hint(name: str, layer: str) -> str:
    return (
        f"{name} ({layer}): update COMMON_*/SPECIFIC_* in this file; a common "
        "attribute must be added to every maximum likelihood model"
    )


LAYERS = ("wrapper", "raw")


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("name", NAMES)
def test_exposes_exactly_the_expected_attributes(
    results: dict[str, Any], name: str, layer: str
) -> None:
    values, methods = _expected(name, layer)
    expected = values | methods
    actual = _public(_layer(results, name, layer))
    assert not expected - actual, (
        f"missing {sorted(expected - actual)}; {_hint(name, layer)}"
    )
    assert not actual - expected, (
        f"unexpected {sorted(actual - expected)}; {_hint(name, layer)}"
    )


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize(
    ("logit_name", "probit_name"),
    [("Logit", "Probit"), ("OrderedLogit", "OrderedProbit")],
)
def test_logit_and_probit_variants_expose_the_same_attributes(
    results: dict[str, Any], logit_name: str, probit_name: str, layer: str
) -> None:
    logit = _public(_layer(results, logit_name, layer))
    probit = _public(_layer(results, probit_name, layer))
    assert logit == probit, {
        f"only_in_{logit_name}": sorted(logit - probit),
        f"only_in_{probit_name}": sorted(probit - logit),
    }


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize(
    "name",
    ["Tobit", "Heckman", "MultinomialLogit", "OrderedLogit", "OrderedProbit"],
)
def test_other_models_expose_every_common_attribute(
    results: dict[str, Any], name: str, layer: str
) -> None:
    common = COMMON_VALUES | COMMON_METHODS
    if name == HECKMAN and layer == "raw":
        common = (common - {"param_names"}) | HECKMAN_RAW_NAMES
    missing = common - _public(_layer(results, name, layer))
    assert not missing, sorted(missing)


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("name", NAMES)
def test_methods_are_callable_and_values_are_not(
    results: dict[str, Any], name: str, layer: str
) -> None:
    # ラッパーで`@property`を付け忘れると値がbound methodになる
    obj = _layer(results, name, layer)
    values, methods = _expected(name, layer)
    for attr in methods:
        assert callable(getattr(obj, attr)), f"{attr} should be a method"
    for attr in values:
        assert not callable(getattr(obj, attr)), f"{attr} should be a value"


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def _equation_keys(wrapper: Any) -> list[str]:
    """多項ロジットの係数の辞書の外側のキー（基準以外のカテゴリ）。"""
    return [
        str(code)
        for code in wrapper.categories
        if code != wrapper.base_category
    ]


def _nest(wrapper: Any, values: list) -> dict[str, dict[str, Any]]:
    """`_lib`の平坦な配列を、カテゴリと係数名の入れ子にする。"""
    names = wrapper.param_names
    k = len(names)
    return {
        key: dict(zip(names, values[i * k : (i + 1) * k], strict=True))
        for i, key in enumerate(_equation_keys(wrapper))
    }


def _nest_equations(wrapper: Any, values: list) -> dict[str, dict[str, Any]]:
    """Heckmanの`_lib`の平坦な配列を、方程式と係数名の入れ子にする。"""
    nested = {}
    start = 0
    for equation, names in wrapper.param_names.items():
        nested[equation] = dict(
            zip(names, values[start : start + len(names)], strict=True)
        )
        start += len(names)
    assert start == len(values)
    return nested


def _n_params(name: str, result: Any) -> int:
    """推定したパラメータの数。多項ロジットは`(J - 1) * k`、Heckmanは全方程式の和。"""
    if name == HECKMAN:
        return sum(map(len, result.param_names.values()))
    blocks = len(result.categories) - 1 if name == MULTINOMIAL else 1
    return len(result.param_names) * blocks


@pytest.mark.parametrize("name", NAMES)
def test_wrapper_returns_the_matching_raw_attribute(
    results: dict[str, Any], name: str
) -> None:
    wrapper = results[name]
    raw = wrapper._raw
    by_param = {"params", "std_errors", "test_stats", "p_values"}
    # `cov_params`は行列（名前→名前→値）なので、`_raw`の行ごとの配列と別に照合する
    nested_only = {"cov_params"}
    if name == HECKMAN:
        nested_only = nested_only | {"param_names"}
    for attr in (
        (COMMON_VALUES | SPECIFIC_VALUES[name]) - by_param - nested_only
    ):
        assert _same(getattr(wrapper, attr), getattr(raw, attr)), attr
    if name == HECKMAN:
        _assert_equations_match_raw(wrapper, raw, by_param)
        return
    if name == MULTINOMIAL:
        _assert_nested_matches_raw(wrapper, raw, by_param)
        return
    for attr in by_param:
        expected = dict(zip(raw.param_names, getattr(raw, attr), strict=True))
        got = getattr(wrapper, attr)
        assert list(got) == list(expected), attr
        assert all(_same(got[k], expected[k]) for k in expected), attr
    assert list(wrapper.cov_params) == list(raw.param_names)
    for row_name, row in zip(raw.param_names, raw.cov_params, strict=True):
        assert wrapper.cov_params[row_name] == dict(
            zip(raw.param_names, row, strict=True)
        )
    assert wrapper.conf_int == {
        p: (lo, hi)
        for p, lo, hi in zip(
            raw.param_names, raw.conf_lower, raw.conf_upper, strict=True
        )
    }


def _assert_equations_match_raw(
    wrapper: Any, raw: Any, by_param: set[str]
) -> None:
    assert wrapper.param_names["outcome"] == raw.outcome_param_names
    assert wrapper.param_names["selection"] == raw.selection_param_names
    for attr in by_param:
        assert getattr(wrapper, attr) == _nest_equations(
            wrapper, getattr(raw, attr)
        )
    assert wrapper.conf_int == _nest_equations(
        wrapper, list(zip(raw.conf_lower, raw.conf_upper, strict=True))
    )
    rows = [_nest_equations(wrapper, row) for row in raw.cov_params]
    assert wrapper.cov_params == _nest_equations(wrapper, rows)


def _assert_nested_matches_raw(
    wrapper: Any, raw: Any, by_param: set[str]
) -> None:
    for attr in by_param:
        assert getattr(wrapper, attr) == _nest(wrapper, getattr(raw, attr))
    assert wrapper.conf_int == _nest(
        wrapper, list(zip(raw.conf_lower, raw.conf_upper, strict=True))
    )
    rows = [_nest(wrapper, row) for row in raw.cov_params]
    assert wrapper.cov_params == _nest(wrapper, rows)


@pytest.mark.parametrize("name", NAMES)
def test_per_parameter_attributes_have_one_entry_per_parameter(
    results: dict[str, Any], name: str
) -> None:
    result = results[name]
    raw = result._raw
    if name == HECKMAN:
        n_params = _n_params(name, result)
        assert n_params == (len(X) + 1) + 3 + 1
        for attr in ("params", "std_errors", "test_stats", "p_values"):
            blocks = getattr(result, attr)
            assert sum(map(len, blocks.values())) == n_params, attr
        for attr in ("conf_lower", "conf_upper", "params", "std_errors"):
            assert len(getattr(raw, attr)) == n_params, attr
        assert [
            (row["equation"], row["param_name"])
            for row in result.params_table()
        ] == [
            (equation, param)
            for equation, names in result.param_names.items()
            for param in names
        ]
        return
    if name == MULTINOMIAL:
        n_params = _n_params(name, result)
        assert n_params == 3 * (len(X) + 1)
        for attr in ("params", "std_errors", "test_stats", "p_values"):
            blocks = getattr(result, attr)
            assert sum(map(len, blocks.values())) == n_params, attr
        for attr in ("conf_lower", "conf_upper", "params", "std_errors"):
            assert len(getattr(raw, attr)) == n_params, attr
        assert [
            (str(row["category"]), row["param_name"])
            for row in result.params_table()
        ] == [
            (key, param)
            for key in _equation_keys(result)
            for param in result.param_names
        ]
        return
    n_params = len(raw.param_names)
    # Tobitは`sigma`が末尾に加わるため、`x`の数＋切片より1つ多い。
    # 順序モデルは切片の代わりに4カテゴリの閾値3つが`x`の後に並ぶ
    expected = {
        "Tobit": len(X) + 2,
        "OrderedLogit": len(X) + 3,
        "OrderedProbit": len(X) + 3,
    }
    assert n_params == expected.get(name, len(X) + 1)
    for attr in ("params", "std_errors", "test_stats", "p_values"):
        assert len(getattr(result, attr)) == n_params, attr
    for attr in ("conf_lower", "conf_upper", "params", "std_errors"):
        assert len(getattr(raw, attr)) == n_params, attr
    assert set(result.conf_int) == set(raw.param_names)
    assert [row["param_name"] for row in result.params_table()] == list(
        raw.param_names
    )


@pytest.mark.parametrize("name", NAMES)
def test_scalar_attributes_are_consistent_with_each_other(
    results: dict[str, Any], datasets: dict[str, Any], name: str
) -> None:
    result = results[name]
    n_params = _n_params(name, result)
    assert result.dep_var_name == "y"
    assert result.n_obs == datasets[name].height
    # 検定分布と自由度の組（正規分布なら自由度なし）
    assert (result.stat_dist, result.stat_df) == ("normal", None)
    assert result.converged is True
    assert result.n_iter >= 1
    if name == HECKMAN:
        # two-stepは尤度も、モデルで1つの残差自由度も持たない。
        absent = (result.log_likelihood, result.aic, result.bic)
        assert (*absent, result.df_resid) == (None,) * 4
        return
    assert result.df_resid == result.n_obs - n_params
    for label, ours, want in (
        ("aic", result.aic, -2 * result.log_likelihood + 2 * n_params),
        (
            "bic",
            result.bic,
            -2 * result.log_likelihood + n_params * math.log(result.n_obs),
        ),
    ):
        assert_close(
            ours,
            want,
            f"{name}/{label}",
            rtol=TOLERANCES["mle_result_consistency"][
                "rtol_information_criterion"
            ],
            atol=0.0,
        )


def test_heckman_maximum_likelihood_wrapper_matches_the_raw_result() -> None:
    """最尤推定は、尤度の統計量が値を持ち、補助パラメータの方程式が2個になる。"""
    # 60行の共通のデータは境界解になるので、別のデータを使う。
    wrapper = Heckman(
        heckman_dataset(),
        "y",
        ["x1", "x2"],
        "s",
        ["x1", "z1"],
        options=HeckmanOptions(estimator="mle"),
    ).fit()
    raw = wrapper._raw
    by_param = {"params", "std_errors", "test_stats", "p_values"}
    nested_only = {"cov_params", "param_names"}
    for attr in (
        (COMMON_VALUES | SPECIFIC_VALUES[HECKMAN]) - by_param - nested_only
    ):
        assert _same(getattr(wrapper, attr), getattr(raw, attr)), attr
    _assert_equations_match_raw(wrapper, raw, by_param)
    for name in ("log_likelihood", "aic", "bic", "df_resid"):
        assert getattr(wrapper, name) is not None, name
