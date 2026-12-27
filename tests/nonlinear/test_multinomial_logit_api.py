"""MultinomialLogitの成功パス・結果の形・オプション・予測。

参照実装との数値照合はここには置かない。係数とカテゴリの対応は、`params`から作り直した確率が
`predict()`と一致することで確かめる。
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_option_case_insensitive,
    indexed,
)
from _helpers import CASE_SPELLINGS
from _tolerances import TOLERANCES
from econometricsmodels import (
    MultinomialLogit,
    MultinomialLogitOptions,
    MultinomialLogitResults,
)

from benchmark.nonlinear.constants import MLE_SOLVERS

_TOL = TOLERANCES["multinomial_logit_api"]
X = ["x1", "x2"]
# 2番目以降のカテゴリの`[定数項, x1, x2]`の係数（1番目は0）。
_TRUE = [[0.3, 0.8, -0.4], [1.0, -0.5, -0.3], [-1.2, 0.4, 0.5]]


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    """多項ロジットの確率で作った4カテゴリ（コード0〜3）のデータ。"""
    rng = np.random.default_rng(7)
    n = 500
    x1, x2 = rng.normal(size=n), rng.normal(1.0, 1.0, size=n)
    design = np.column_stack([np.ones(n), x1, x2])
    utility = np.column_stack([np.zeros(n), design @ np.array(_TRUE).T])
    y = np.argmax(utility + rng.gumbel(size=utility.shape), axis=1)
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "g": [f"g{i % 40}" for i in range(n)],
        }
    )


def _fit(data: pl.DataFrame, x=X, **options) -> MultinomialLogitResults:
    return MultinomialLogit(
        data, "y", x, options=MultinomialLogitOptions(**options)
    ).fit()


def _flat(nested: dict) -> dict[str, float]:
    return {
        f"{code}/{name}": value
        for code, block in nested.items()
        for name, value in block.items()
    }


def _probabilities_from_params(res, data: pl.DataFrame) -> dict:
    """`params`と列の値から、softmaxで各カテゴリの確率を作り直す。"""
    utility = {str(res.base_category): np.zeros(data.height)}
    for code, block in res.params.items():
        utility[code] = sum(
            value * (1.0 if name == "const" else data[name].to_numpy())
            for name, value in block.items()
        )
    total = sum(np.exp(v) for v in utility.values())
    return {code: np.exp(v) / total for code, v in utility.items()}


# ── 成功パス・結果型 ─────────────────────────────────────────────


def test_fit_succeeds_and_returns_multinomial_logit_results(df):
    res = MultinomialLogit(df, "y", X).fit()

    assert isinstance(res, MultinomialLogitResults)
    assert res.converged
    assert (res.stat_dist, res.stat_df) == ("normal", None)
    assert (res.df_model, res.lr_df, res.df_resid) == (6, 6, 500 - 9)
    assert res.lr_statistic > 0
    assert 0 < res.pseudo_r_squared < 1


def test_default_options_use_classical_newton_and_the_smallest_code(df):
    res = MultinomialLogit(df, "y", X).fit()

    assert (res.cov_type, res.solver) == ("classical", "newton")
    assert res.base_category == 0
    assert res.param_names == ["const", "x1", "x2"]


# ── API構造 ──────────────────────────────────────────────────────


def test_categories_include_the_base_category(df):
    res = _fit(df, base_category=2)

    assert res.categories == [0, 1, 2, 3]
    assert res.base_category == 2
    assert list(res.params) == ["0", "1", "3"]


def test_cov_params_is_nested_and_matches_std_errors(df):
    res = _fit(df)

    keys = [(code, name) for code in res.params for name in res.param_names]
    assert list(res.cov_params) == list(res.params)
    for code, name in keys:
        row = res.cov_params[code][name]
        assert [(c, n) for c, block in row.items() for n in block] == keys
        assert_close(
            res.std_errors[code][name],
            math.sqrt(row[code][name]),
            f"{code}/{name}",
            rtol=_TOL["rtol_identity"],
            atol=0.0,
        )


def test_statistics_follow_from_params_and_the_log_likelihoods(df):
    """結果の欄の取り違えが無いこと。"""
    res = _fit(df)
    rtol = _TOL["rtol_identity"]

    for code, block in res.params.items():
        for name, value in block.items():
            se = res.std_errors[code][name]
            assert_close(
                res.test_stats[code][name],
                value / se,
                f"test_stat/{code}/{name}",
                rtol=rtol,
                atol=0.0,
            )
            lower, upper = res.conf_int[code][name]
            assert_close(
                (lower + upper) / 2,
                value,
                f"conf_int/{code}/{name}",
                rtol=rtol,
                atol=0.0,
            )
    assert_close(
        res.lr_statistic,
        2 * (res.log_likelihood - res.log_likelihood_null),
        "lr_statistic",
        rtol=rtol,
        atol=0.0,
    )
    assert_close(
        res.pseudo_r_squared,
        1 - res.log_likelihood / res.log_likelihood_null,
        "pseudo_r_squared",
        rtol=rtol,
        atol=0.0,
    )


def test_null_log_likelihood_is_that_of_the_category_shares(df):
    res = _fit(df)

    counts = df["y"].value_counts()["count"].to_list()
    expected = sum(c * math.log(c / df.height) for c in counts)
    assert_close(
        res.log_likelihood_null,
        expected,
        "log_likelihood_null",
        rtol=_TOL["rtol_identity"],
        atol=0.0,
    )


# ── オプションの反映 ─────────────────────────────────────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize(
    "cov_type", ["classical", "opg", "hc0", "hc1", "cluster"]
)
def test_cov_type_is_case_insensitive(df, cov_type, spelling):
    cluster = "g" if cov_type == "cluster" else None
    assert_option_case_insensitive(
        lambda label: _fit(df, cov_type=label, cluster=cluster),
        "cov_type",
        cov_type,
        spelling,
    )


def test_confidence_level_changes_interval_width(df):
    wide, narrow = _fit(df), _fit(df, confidence_level=0.5)

    assert narrow.params == wide.params
    for code, block in wide.conf_int.items():
        for name, (lower, upper) in block.items():
            low, high = narrow.conf_int[code][name]
            assert lower < low < high < upper


def test_include_intercept_false_drops_const(df):
    res = _fit(df, include_intercept=False)

    assert res.param_names == X
    assert res.converged
    assert (res.df_model, res.df_resid) == (3, 500 - 6)


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_solver_is_case_insensitive(df, solver, spelling):
    assert_option_case_insensitive(
        lambda label: _fit(df, solver=label), "solver", solver, spelling
    )


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_every_solver_converges(df, solver):
    assert _fit(df, solver=solver, max_iter=200).converged


def test_a_loose_tol_stops_after_fewer_iterations(df):
    """`tol`が推定に渡っている。"""
    assert _fit(df, tol=10.0).n_iter < _fit(df).n_iter


def test_a_single_column_without_intercept_has_no_lr_degrees_of_freedom(df):
    """傾きの数の式`(J-1)(k-1)`が0になる場合。往復しても同じ。"""
    res = _fit(df, x=["x1"], include_intercept=False)

    for result in (res, pickle.loads(pickle.dumps(res))):
        assert (result.df_model, result.lr_df) == (0, None)
        assert math.isnan(result.lr_p_value)


@pytest.mark.parametrize("offset", [-5, 7])
def test_codes_can_start_at_any_integer(df, offset):
    """コードをずらしても推定値は同じで、キー・列名・表のコードだけがずれる。"""
    default = _fit(df, base_category=2)
    shifted = df.with_columns(pl.col("y") + offset)

    res = _fit(shifted, base_category=2 + offset)

    codes = [code + offset for code in range(4)]
    keys = [str(code + offset) for code in (0, 1, 3)]
    assert (res.categories, res.base_category) == (codes, 2 + offset)
    assert list(res.params) == keys
    assert list(res.params.values()) == list(default.params.values())
    assert list(res.predict()) == [str(code) for code in codes]
    assert res.augment().columns[-4:] == [
        f"predicted_probability_{code}" for code in codes
    ]
    assert [row["category"] for row in res.params_table()][::3] == [
        int(key) for key in keys
    ]
    assert [row["actual"] for row in res.pred_table()] == codes
    assert list(res.pred_table()[0])[1:] == [
        f"predicted_{code}" for code in codes
    ]
    assert repr(res).splitlines()[2].split()[0] == keys[0]


def test_base_category_reparameterizes_the_same_model(df):
    """基準を変えると係数は新しい基準との差になり、確率と対数尤度は変わらない。"""
    default, changed = _fit(df), _fit(df, base_category=3)

    zero = dict.fromkeys(default.param_names, 0.0)
    old = {"0": zero} | default.params
    expected = {
        code: {name: old[code][name] - old["3"][name] for name in zero}
        for code in ["0", "1", "2"]
    }
    rtol = _TOL["rtol_base_category"]
    assert_dict_close(
        _flat(changed.params), _flat(expected), "params", rtol=rtol, atol=0.0
    )
    assert_close(
        changed.log_likelihood,
        default.log_likelihood,
        "log_likelihood",
        rtol=rtol,
        atol=0.0,
    )
    assert changed.pred_table() == default.pred_table()
    # 新しい基準3との差の分散は、元の共分散の`V_jj + V_33 - 2 V_j3`。
    v = default.cov_params
    standard_errors = {
        code: {
            name: math.sqrt(
                v["3"][name]["3"][name]
                if code == "0"
                else v[code][name][code][name]
                + v["3"][name]["3"][name]
                - 2 * v[code][name]["3"][name]
            )
            for name in zero
        }
        for code in ["0", "1", "2"]
    }
    assert_dict_close(
        _flat(changed.std_errors),
        _flat(standard_errors),
        "std_errors",
        rtol=rtol,
        atol=0.0,
    )


# ── predict() ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "options",
    [{}, {"base_category": 2}, {"include_intercept": False}],
    ids=["default", "base_category", "no_intercept"],
)
def test_predict_matches_the_softmax_of_params(df, options):
    res = _fit(df, **options)

    predicted = res.predict()
    assert list(predicted) == ["0", "1", "2", "3"]
    expected = _probabilities_from_params(res, df)
    for code, series in predicted.items():
        assert series.name == f"predicted_probability_{code}"
        assert_dict_close(
            indexed(series.to_list()),
            indexed(expected[code].tolist()),
            f"predict/{code}",
            rtol=_TOL["rtol_probability"],
            atol=0.0,
        )
    total = sum(series.to_numpy() for series in predicted.values())
    assert_dict_close(
        indexed(total.tolist()),
        indexed([1.0] * df.height),
        "probability_sum",
        rtol=0.0,
        atol=_TOL["atol_probability_sum"],
    )


def test_predict_new_data_matches_columns_by_name(df):
    res = _fit(df)
    new_data = df.select("x2", "g", "x1").head(5)

    predicted = res.predict(new_data=new_data)

    for code, series in res.predict().items():
        assert predicted[code].equals(series.head(5))


# ── augment() ────────────────────────────────────────────────────


def test_augment_appends_one_column_per_category(df):
    res = _fit(df)

    augmented = res.augment()

    columns = [f"predicted_probability_{code}" for code in res.categories]
    assert augmented.columns == [*df.columns, *columns]
    for code, series in res.predict().items():
        assert augmented[f"predicted_probability_{code}"].equals(series)


def test_augment_new_data_keeps_its_columns(df):
    res = _fit(df)
    new_data = df.select("x1", "x2").head(3)

    augmented = res.augment(new_data=new_data)

    assert augmented.height == 3
    assert augmented.columns[:2] == ["x1", "x2"]


# ── pred_table() ─────────────────────────────────────────────────


def test_pred_table_counts_the_most_probable_category(df):
    res = _fit(df)

    table = res.pred_table()

    probabilities = np.column_stack(
        [series.to_numpy() for series in res.predict().values()]
    )
    predicted = np.argmax(probabilities, axis=1)
    y = df["y"].to_numpy()
    assert table == [
        {"actual": actual}
        | {
            f"predicted_{code}": float(
                np.sum((y == actual) & (predicted == code))
            )
            for code in res.categories
        }
        for actual in res.categories
    ]
