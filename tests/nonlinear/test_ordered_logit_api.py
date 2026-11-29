"""OrderedLogit の成功パスの構造・API・オプション反映・`predict()`/`augment()`/
`pred_table()` の検証。

結果型・辞書キー（係数の列名の後に閾値の`"<下のコード>|<上のコード>"`）・
`categories`/`cutpoints`/`cutpoint_names`の対応と、`OrderedLogitOptions` の各フィールドが
engine_pybind 経由で反映されることを確認する。`ValidationError`/`ComputationError` パスは
`test_ordered_logit_validation.py`、主リファレンス（statsmodels）との数値照合は
`test_ordered_logit_reference.py`、R クロスチェックは `test_ordered_logit_crosscheck.py`。

`ordered_dataset` フィクスチャ（共有`dataset`の y を四分位で 1〜4 にしたもの、
`cluster`列は 10 グループ）は conftest.py の定義。
"""

from __future__ import annotations

import math
from itertools import pairwise

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_option_case_insensitive,
    assert_params_table_matches_attributes,
    assert_same_estimates,
)
from _helpers import CASE_SPELLINGS, respell
from _tolerances import TOLERANCES
from econometricsmodels import (
    OrderedLogit,
    OrderedLogitOptions,
    OrderedLogitResults,
)

from benchmark.nonlinear.constants import MLE_COV_TYPES, MLE_SOLVERS

X = ["x1", "x2"]
CUTPOINT_NAMES = ["1|2", "2|3", "3|4"]
CODES = ["1", "2", "3", "4"]


def _fit(dataset: pl.DataFrame, **options):
    return OrderedLogit(
        dataset, y="y", x=X, options=OrderedLogitOptions(**options)
    ).fit()


def _with_shifted_codes(dataset: pl.DataFrame, offset: int) -> pl.DataFrame:
    return dataset.with_columns((pl.col("y") + offset).alias("y"))


# ── 成功パス・結果型 ──────────────────────────────────────────────────


def test_fit_succeeds_and_returns_ordered_logit_results(ordered_dataset):
    res = OrderedLogit(ordered_dataset, y="y", x=X).fit()
    assert isinstance(res, OrderedLogitResults)


def test_default_options_use_classical_and_converge(ordered_dataset):
    res = OrderedLogit(ordered_dataset, y="y", x=X).fit()
    assert res.cov_type == "classical"
    assert res.solver == "newton"
    assert res.converged


# ── API構造 ───────────────────────────────────────────────────────────


def test_param_names_list_slopes_then_cutpoints(ordered_dataset):
    """切片は無く、`x`の列の後に閾値が`categories`の順で並ぶ。"""
    res = _fit(ordered_dataset)
    assert res.param_names == [*X, *CUTPOINT_NAMES]
    assert list(res.params) == res.param_names


def test_params_table_structure(ordered_dataset):
    res = _fit(ordered_dataset)
    table = res.params_table()
    assert_params_table_matches_attributes(res)
    assert [row["param_name"] for row in table] == res.param_names
    expected_keys = {
        "param_name",
        "param",
        "std_error",
        "test_stat",
        "p_value",
        "conf_lower",
        "conf_upper",
    }
    for row in table:
        assert set(row) == expected_keys


def test_conf_int_structure(ordered_dataset):
    res = _fit(ordered_dataset)
    assert list(res.conf_int) == res.param_names
    for lower, upper in res.conf_int.values():
        assert lower < upper


def test_params_std_errors_test_stats_p_values_share_keys(ordered_dataset):
    """閾値も係数と同じ表に SE・z・p 値を持つ。"""
    res = _fit(ordered_dataset)
    for field in ("std_errors", "test_stats", "p_values"):
        assert list(getattr(res, field)) == res.param_names, field
    assert list(res.cov_params) == res.param_names
    for row in res.cov_params.values():
        assert list(row) == res.param_names


def test_n_obs_and_dep_var_name(ordered_dataset):
    res = _fit(ordered_dataset)
    assert res.n_obs == ordered_dataset.height
    assert res.dep_var_name == "y"


def test_categories_cutpoints_and_cutpoint_names_correspond(ordered_dataset):
    """`cutpoints[j]`は`categories[j]`と`categories[j+1]`の間の閾値で、`params`の
    同名の値と同じ。閾値は狭義単調増加。"""
    res = _fit(ordered_dataset)
    assert res.categories == [1, 2, 3, 4]
    assert res.cutpoint_names == CUTPOINT_NAMES
    assert res.cutpoints == [res.params[name] for name in CUTPOINT_NAMES]
    assert all(a < b for a, b in pairwise(res.cutpoints))


def test_df_model_and_df_resid_count_cutpoints(ordered_dataset):
    """`df_model`は傾きの数、`df_resid`は`n`から傾きと閾値の総数を引いたもの。"""
    res = _fit(ordered_dataset)
    assert res.df_model == len(X)
    assert res.df_resid == res.n_obs - len(X) - len(CUTPOINT_NAMES)
    assert res.lr_df == len(X)


@pytest.mark.parametrize("offset", [-1, -2, 10])
def test_shifted_codes_rename_cutpoints_and_keep_estimates(
    ordered_dataset, offset
):
    """コードをずらしても推定値は同じで、閾値の名前・`categories`・`predict()`の
    キーだけがコードに合わせて変わる（負のコード・0 を含む）。"""
    base = _fit(ordered_dataset)
    res = _fit(_with_shifted_codes(ordered_dataset, offset))
    codes = [c + offset for c in [1, 2, 3, 4]]
    names = [f"{a}|{b}" for a, b in pairwise(codes)]
    assert res.categories == codes
    assert res.cutpoint_names == names
    assert list(res.params.values()) == list(base.params.values())
    assert list(res.std_errors.values()) == list(base.std_errors.values())
    assert list(res.predict()) == [str(c) for c in codes]


# ── オプションの反映 ──────────────────────────────────────────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", MLE_COV_TYPES)
def test_cov_type_is_case_insensitive(ordered_dataset, cov_type, spelling):
    kwargs = {"cluster": "cluster"} if cov_type == "cluster" else {}
    res = _fit(ordered_dataset, cov_type=respell(cov_type, spelling), **kwargs)
    assert res.cov_type == cov_type
    assert_same_estimates(
        res, _fit(ordered_dataset, cov_type=cov_type, **kwargs)
    )


def test_confidence_level_changes_interval_width(ordered_dataset):
    wide = _fit(ordered_dataset, confidence_level=0.99)
    narrow = _fit(ordered_dataset, confidence_level=0.80)
    for name in wide.param_names:
        wide_width = wide.conf_int[name][1] - wide.conf_int[name][0]
        narrow_width = narrow.conf_int[name][1] - narrow.conf_int[name][0]
        assert narrow_width < wide_width, name


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_solver_option_converges(ordered_dataset, solver):
    res = _fit(ordered_dataset, solver=solver)
    assert res.solver == solver
    assert res.converged


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_solver_is_case_insensitive(ordered_dataset, solver, spelling):
    assert_option_case_insensitive(
        lambda label: _fit(ordered_dataset, solver=label),
        "solver",
        solver,
        spelling,
    )


@pytest.mark.parametrize("cov_type", MLE_COV_TYPES)
def test_raise_on_non_convergence_false_returns_result_without_raising(
    ordered_dataset, cov_type
):
    """`raise_on_non_convergence=False`なら未収束でも`converged=False`の結果を返し、
    打ち切り点での共分散（`cov_type`ごとに経路が違う）が有限値になる。"""
    kwargs = {"cluster": "cluster"} if cov_type == "cluster" else {}
    res = _fit(
        ordered_dataset,
        max_iter=1,
        raise_on_non_convergence=False,
        cov_type=cov_type,
        **kwargs,
    )
    assert res.converged is False
    assert res.n_iter == 1
    for name, se in res.std_errors.items():
        assert math.isfinite(se), f"std_errors[{name}]={se} is not finite"


# ── predict() ─────────────────────────────────────────────────────────


def test_predict_returns_category_probabilities(ordered_dataset):
    """キーはカテゴリのコードの文字列（昇順）で、各行の確率の和は1。"""
    res = _fit(ordered_dataset)
    probs = res.predict()
    assert list(probs) == CODES
    for column in probs.values():
        assert len(column) == res.n_obs
        # 確率の値域の確認
        assert all(0.0 < p < 1.0 for p in column)
    for i, row in enumerate(zip(*probs.values())):
        assert_close(
            sum(row),
            1.0,
            f"predict/row_sum/{i}",
            rtol=0.0,
            atol=TOLERANCES["ordered_logit_api"]["atol_probability_sum"],
        )


def test_predict_new_data_with_training_rows_matches_in_sample(
    ordered_dataset,
):
    """学習データの`x`を`new_data`に渡すと、学習データの予測と同じ値になる。"""
    res = _fit(ordered_dataset)
    assert res.predict(new_data=ordered_dataset.select(X)) == res.predict()


def test_predict_new_data_returns_probabilities_for_new_rows(
    ordered_dataset,
):
    """`new_data`は`y`を持たなくてよく、行数は`new_data`に従う。"""
    res = _fit(ordered_dataset)
    new_data = pl.DataFrame({"x1": [1.0, 2.0], "x2": [0.5, -0.5]})
    probs = res.predict(new_data=new_data)
    assert list(probs) == CODES
    assert all(len(column) == 2 for column in probs.values())


# ── augment() ─────────────────────────────────────────────────────────


def test_augment_none_returns_training_data_with_probability_columns(
    ordered_dataset,
):
    """学習データの全列の後に`predicted_probability_<コード>`を昇順で足し、値は
    `predict()`と同じ。"""
    res = _fit(ordered_dataset)
    augmented = res.augment()
    assert isinstance(augmented, pl.DataFrame)
    new_columns = [f"predicted_probability_{c}" for c in CODES]
    assert augmented.columns == [*ordered_dataset.columns, *new_columns]
    for col in ordered_dataset.columns:
        assert augmented[col].to_list() == ordered_dataset[col].to_list()
    probs = res.predict()
    for code, col in zip(CODES, new_columns):
        assert augmented[col].dtype == pl.Float64
        assert augmented[col].to_list() == probs[code]


def test_augment_new_data_returns_new_data_with_probability_columns(
    ordered_dataset,
):
    res = _fit(ordered_dataset)
    new_data = pl.DataFrame({"x1": [1.0, 2.0], "x2": [0.5, -0.5]})
    augmented = res.augment(new_data=new_data)
    new_columns = [f"predicted_probability_{c}" for c in CODES]
    assert augmented.columns == ["x1", "x2", *new_columns]
    probs = res.predict(new_data=new_data)
    for code, col in zip(CODES, new_columns):
        assert augmented[col].to_list() == probs[code]


def test_augment_column_names_follow_shifted_codes(ordered_dataset):
    res = _fit(_with_shifted_codes(ordered_dataset, -1))
    augmented = res.augment()
    assert augmented.columns[-4:] == [
        f"predicted_probability_{c}" for c in [0, 1, 2, 3]
    ]


# ── pred_table() ──────────────────────────────────────────────────────


def test_pred_table_rows_and_columns_follow_categories(ordered_dataset):
    """`K`行`K`列が必ず揃い（予測されないカテゴリの列も0で残る）、合計は`n_obs`、
    行の合計は実際のカテゴリの観測数。"""
    res = _fit(ordered_dataset)
    table = res.pred_table()
    assert [row["actual"] for row in table] == res.categories
    for row in table:
        assert list(row) == ["actual", *[f"predicted_{c}" for c in CODES]]
    actual_counts = ordered_dataset["y"].value_counts().sort("y")["count"]
    for row, count in zip(table, actual_counts):
        assert sum(v for k, v in row.items() if k != "actual") == count
    assert (
        sum(v for row in table for k, v in row.items() if k != "actual")
        == res.n_obs
    )


def test_pred_table_classifies_by_highest_probability(ordered_dataset):
    """分類は`predict()`の確率が最大のカテゴリ（同点は小さいコード）。"""
    res = _fit(ordered_dataset)
    probs = res.predict()
    predicted = [
        int(max(CODES, key=lambda c, i=i: (probs[c][i], -int(c))))
        for i in range(res.n_obs)
    ]
    expected = {(a, p): 0 for a in res.categories for p in res.categories}
    for actual, pred in zip(ordered_dataset["y"].to_list(), predicted):
        expected[(actual, pred)] += 1
    for row in res.pred_table():
        for code in res.categories:
            assert row[f"predicted_{code}"] == expected[(row["actual"], code)]
