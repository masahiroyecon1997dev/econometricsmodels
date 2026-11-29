"""OrderedLogit の入力・オプションのバリデーション（`ValidationError` パス）と
計算過程の失敗（`ComputationError` パス）の検証。

想定した`code`と`params`で例外が送出されることを確認する（数値比較はしない、
`.claude/rules/testing-policy.md`「テストの3系統」）。成功パスの構造・API・
オプション反映は `test_ordered_logit_api.py`、数値照合は
`test_ordered_logit_reference.py`・`test_ordered_logit_crosscheck.py`。

Logit/Probit と同じ形の検査（列の指定・欠損・dtype・オプションの値・クラスター）は
`_binary_choice_checks.py` の関数を `ordered_dataset`（`y` は 1〜4）に当てて再利用する。
順序モデル固有の検査（`y`の整数性・カテゴリ数・欠番、閾値名との衝突、定数列、
`augment()`の複数列の衝突、順序モデルの分離）はこのファイルに書く。
"""

from __future__ import annotations

import math

import _binary_choice_checks as _checks
import polars as pl
import pytest
from _errors import raises_error, raises_one_of_errors
from _helpers import with_cluster_groups
from econometricsmodels import (
    ComputationError,
    ErrorCode,
    OrderedLogit,
    OrderedLogitOptions,
)

from benchmark.common import BEAUTY_X
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.nonlinear.constants import MLE_SOLVERS
from benchmark.nonlinear.datasets import ORDERED_K_MAX
from benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures import (
    load_scenario,
)

X = ["x1", "x2"]

_SEPARATION_OR_NON_CONVERGENCE = {
    ErrorCode.SEPARATION_DETECTED: {},
    ErrorCode.NOT_CONVERGED: {"iter_option": "max_iter"},
}


def _raises_separation(solver: str):
    """分離データが`solver`で失敗するときの`code`を検査するコンテキスト。

    newton は分離の検出（`SEPARATION_DETECTED`）で失敗する。bfgs/lbfgs は分離の検出か
    最大反復到達（`NOT_CONVERGED`）のどちらか（Logit/Probit と同じ）。
    """
    if solver == "newton":
        return raises_error(ErrorCode.SEPARATION_DETECTED)
    return raises_one_of_errors(_SEPARATION_OR_NON_CONVERGENCE)


def _with_y(dataset: pl.DataFrame, values: list) -> pl.DataFrame:
    return dataset.head(len(values)).with_columns(pl.Series("y", values))


# ── ValidationError（入力データ） ─────────────────────────────────────


def test_y_in_x_raises(ordered_dataset):
    _checks.check_y_in_x_raises(ordered_dataset, OrderedLogit)


def test_y_empty_string_raises(ordered_dataset):
    _checks.check_y_empty_string_raises(ordered_dataset, OrderedLogit)


def test_duplicate_x_column_raises(ordered_dataset):
    _checks.check_duplicate_x_column_raises(ordered_dataset, OrderedLogit)


def test_empty_x_raises(ordered_dataset):
    _checks.check_empty_x_raises(ordered_dataset, OrderedLogit)


def test_missing_column_raises(ordered_dataset):
    _checks.check_missing_column_raises(ordered_dataset, OrderedLogit)


def test_missing_y_column_raises(ordered_dataset):
    _checks.check_missing_y_column_raises(ordered_dataset, OrderedLogit)


def test_data_not_polars_raises(ordered_dataset):
    _checks.check_data_not_polars_raises(ordered_dataset, OrderedLogit)


def test_null_values_raise():
    _checks.check_null_values_raise(OrderedLogit)


def test_non_finite_values_raise():
    _checks.check_non_finite_values_raise(OrderedLogit)


def test_non_numeric_dtype_raises():
    _checks.check_non_numeric_dtype_raises(OrderedLogit)


@pytest.mark.parametrize(("row", "value"), [(0, 1.5), (3, -0.25)])
def test_non_integer_y_raises(ordered_dataset, row, value):
    """`y`の値は整数でなければならず、最初の行と値を報告する。"""
    y = ordered_dataset["y"].cast(pl.Float64).to_list()
    y[row] = value
    df = ordered_dataset.with_columns(pl.Series("y", y))
    with raises_error(
        ErrorCode.OUTCOME_NOT_INTEGER,
        column="y",
        argument="y",
        data_argument="data",
        row=row,
        value=value,
    ):
        OrderedLogit(df, y="y", x=X).fit()


@pytest.mark.parametrize("n_categories", [2, ORDERED_K_MAX + 1])
def test_category_count_out_of_range_raises(ordered_dataset, n_categories):
    """カテゴリ数は3以上30以下（2カテゴリは Logit/Probit へ誘導する）。"""
    n = ordered_dataset.height
    y = [i % n_categories for i in range(n)]
    df = ordered_dataset.with_columns(pl.Series("y", y))
    with raises_error(
        ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
        column="y",
        argument="y",
        data_argument="data",
        n_categories=n_categories,
        min_categories=3,
        max_categories=ORDERED_K_MAX,
    ):
        OrderedLogit(df, y="y", x=X).fit()


def test_category_count_at_bounds_succeeds(ordered_dataset):
    """カテゴリ数の境界ちょうど（3と30）は受け付ける（30は`k_max`シナリオ）。"""
    df_min = ordered_dataset.with_columns(
        pl.Series("y", [i % 3 for i in range(ordered_dataset.height)])
    )
    assert len(OrderedLogit(df_min, y="y", x=X).fit().categories) == 3
    df_max, x_max = load_scenario("k_max")
    res = OrderedLogit(df_max, y="y", x=x_max).fit()
    assert len(res.categories) == ORDERED_K_MAX


def test_non_consecutive_categories_raise(ordered_dataset):
    """欠番は自動で詰めず、欠けた最小のコードと最小・最大を報告する。"""
    df = ordered_dataset.with_columns(
        pl.when(pl.col("y") >= 3)
        .then(pl.col("y") + 2)
        .otherwise(pl.col("y"))
        .alias("y")
    )
    with raises_error(
        ErrorCode.OUTCOME_CATEGORIES_NOT_CONSECUTIVE,
        column="y",
        argument="y",
        data_argument="data",
        missing=3,
        lowest=1,
        highest=6,
    ):
        OrderedLogit(df, y="y", x=X).fit()


def test_constant_y_raises(ordered_dataset):
    """値が1種類の`y`はカテゴリ数ではなく`OUTCOME_CONSTANT`で報告する。"""
    df = ordered_dataset.with_columns(pl.lit(2).alias("y"))
    with raises_error(
        ErrorCode.OUTCOME_CONSTANT,
        column="y",
        argument="y",
        data_argument="data",
    ):
        OrderedLogit(df, y="y", x=X).fit()


def test_constant_regressors_raise_with_all_columns(ordered_dataset):
    """定数列は閾値と区別できないので、`x`の定数列を全て渡した順に報告する。"""
    df = ordered_dataset.with_columns(
        pl.lit(1.0).alias("ones"), pl.lit(-3.0).alias("level")
    )
    with raises_error(
        ErrorCode.REGRESSOR_CONSTANT_WITH_CUTPOINTS,
        argument="x",
        data_argument="data",
        columns=["level", "ones"],
    ):
        OrderedLogit(df, y="y", x=["x1", "level", "x2", "ones"]).fit()


def test_column_named_like_a_cutpoint_raises(ordered_dataset):
    """`x`の列名が閾値の名前（`"1|2"`等）と同じなら`params`のキーが衝突する。"""
    df = ordered_dataset.with_columns(pl.col("x2").alias("2|3"))
    with raises_error(
        ErrorCode.CUTPOINT_NAME_COLLISION,
        column="2|3",
        argument="x",
        data_argument="data",
    ):
        OrderedLogit(df, y="y", x=["x1", "2|3"]).fit()


def test_column_named_like_a_non_existent_cutpoint_succeeds(ordered_dataset):
    """データに無いカテゴリの閾値の名前（`"4|5"`）は衝突しない。"""
    df = ordered_dataset.with_columns(pl.col("x2").alias("4|5"))
    res = OrderedLogit(df, y="y", x=["x1", "4|5"]).fit()
    assert res.param_names == ["x1", "4|5", "1|2", "2|3", "3|4"]


def test_insufficient_observations_raises(ordered_dataset):
    """観測数は傾きと閾値の総数より多くなければならない（`n = k + K - 1`で失敗）。"""
    df = _with_y(ordered_dataset, [1, 2, 3, 2])
    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        n_obs=4,
        n_params=4,
        min_obs=5,
    ):
        OrderedLogit(df, y="y", x=X).fit()


def test_boundary_df1_succeeds():
    """`n = k + K`（`df_resid = 1`）は成功する（参照との照合は reference）。"""
    df, x = load_scenario("boundary_df1")
    res = OrderedLogit(df, y="y", x=x).fit()
    assert res.df_resid == 1
    assert res.converged


# ── ValidationError（predict()のnew_data） ────────────────────────────


def test_predict_missing_column_raises(ordered_dataset):
    _checks.check_predict_missing_column_raises(ordered_dataset, OrderedLogit)


def test_predict_non_numeric_dtype_raises(ordered_dataset):
    _checks.check_predict_non_numeric_dtype_raises(
        ordered_dataset, OrderedLogit
    )


def test_predict_null_or_non_finite_values_raise(ordered_dataset):
    _checks.check_predict_null_or_non_finite_values_raise(
        ordered_dataset, OrderedLogit
    )


# ── ValidationError（augment()） ──────────────────────────────────────


def test_augment_column_collision_raises(ordered_dataset):
    df = ordered_dataset.with_columns(
        pl.lit(0.0).alias("predicted_probability_3")
    )
    res = OrderedLogit(df, y="y", x=X).fit()
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_3"
    ):
        res.augment()


def test_augment_multiple_collisions_report_first_and_add_no_columns(
    ordered_dataset,
):
    """複数の列が同時に衝突するときは、足す順（コードの昇順）で最初に衝突した名前を
    報告し、元のデータにも`new_data`にも列を1つも足さない。"""
    new_data = ordered_dataset.select(X).with_columns(
        pl.lit(0.0).alias("predicted_probability_4"),
        pl.lit(0.0).alias("predicted_probability_2"),
    )
    columns_before = list(new_data.columns)
    res = OrderedLogit(ordered_dataset, y="y", x=X).fit()
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_2"
    ):
        res.augment(new_data=new_data)
    assert new_data.columns == columns_before

    df = ordered_dataset.with_columns(
        pl.lit(0.0).alias("predicted_probability_3"),
        pl.lit(0.0).alias("predicted_probability_1"),
    )
    res_df = OrderedLogit(df, y="y", x=X).fit()
    with raises_error(
        ErrorCode.AUGMENT_COLUMN_EXISTS, column="predicted_probability_1"
    ):
        res_df.augment()
    assert df.columns == [
        *ordered_dataset.columns,
        "predicted_probability_3",
        "predicted_probability_1",
    ]


def test_augment_missing_column_raises(ordered_dataset):
    _checks.check_augment_missing_column_raises(ordered_dataset, OrderedLogit)


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["bogus", ""])
def test_unknown_cov_type_raises(ordered_dataset, cov_type):
    _checks.check_unknown_cov_type_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions, cov_type
    )


@pytest.mark.parametrize("cov_type", ["nonrobust", "NONROBUST"])
def test_nonrobust_is_rejected(ordered_dataset, cov_type):
    _checks.check_nonrobust_is_rejected(
        ordered_dataset, OrderedLogit, OrderedLogitOptions, cov_type
    )


@pytest.mark.parametrize("solver", ["bogus", ""])
def test_unknown_solver_raises(ordered_dataset, solver):
    _checks.check_unknown_method_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions, solver
    )


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.1, 1.5])
def test_invalid_confidence_level_raises(ordered_dataset, confidence_level):
    _checks.check_invalid_confidence_level_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions, confidence_level
    )


@pytest.mark.parametrize("tol", [0.0, -1e-6])
def test_non_positive_tol_raises(ordered_dataset, tol):
    _checks.check_non_positive_tol_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions, tol
    )


@pytest.mark.parametrize("max_iter", [0, -1])
def test_non_positive_max_iter_raises(ordered_dataset, max_iter):
    _checks.check_non_positive_max_iter_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions, max_iter
    )


def test_cluster_cov_type_requires_at_least_two_groups():
    df = pl.DataFrame(
        {
            "y": [1, 2, 3, 1, 2, 3],
            "x1": [1.0, 2.0, 3.0, 2.5, 1.5, 0.5],
            "cluster": ["a"] * 6,
        }
    )
    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        OrderedLogit(
            df,
            y="y",
            x=["x1"],
            options=OrderedLogitOptions(cov_type="cluster", cluster="cluster"),
        ).fit()


@pytest.mark.parametrize("n_groups", [2, 3])
def test_cluster_count_at_most_slopes_raises_validation_error(n_groups):
    """クラスター数`G`は傾きの数`q`（閾値は数えない）より多くなければならない。
    baseline（`q=3`）で`G=2`・`G=3`は`ValidationError`。"""
    df, x = load_scenario("baseline")
    grouped = with_cluster_groups(df, n_groups)
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=n_groups,
        n_slopes=3,
        min_clusters=4,
    ):
        OrderedLogit(
            grouped,
            y="y",
            x=x,
            options=OrderedLogitOptions(
                cov_type="cluster", cluster="cluster_group"
            ),
        ).fit()


def test_cluster_count_just_above_slopes_succeeds():
    """`G = q + 1 = 4`は収束する（閾値の数`K-1=3`を足した総パラメータ数6より少ない
    `G`でも成功する。参照との照合は`cluster_g4`）。"""
    df, x = load_scenario("baseline")
    grouped = with_cluster_groups(df, 4)
    res = OrderedLogit(
        grouped,
        y="y",
        x=x,
        options=OrderedLogitOptions(
            cov_type="cluster", cluster="cluster_group"
        ),
    ).fit()
    assert res.converged


def test_cluster_without_col_raises(ordered_dataset):
    _checks.check_cluster_without_col_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions
    )


def test_cluster_nonexistent_column_raises(ordered_dataset):
    _checks.check_cluster_nonexistent_column_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions
    )


def test_cluster_unused_by_cov_type_raises(ordered_dataset):
    _checks.check_cluster_unused_by_cov_type_raises(
        ordered_dataset, OrderedLogit, OrderedLogitOptions
    )


# ── ComputationError ──────────────────────────────────────────────────


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_perfect_multicollinearity_raises_computation_error(solver):
    """`x3 = x1 + x2`。報告する列は元の`x`の名前（閾値が担う暗黙の切片は含まない）。"""
    df, x = load_scenario("perfect_multicollinearity")
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x2", "x3"]
    ):
        OrderedLogit(
            df, y="y", x=x, options=OrderedLogitOptions(solver=solver)
        ).fit()


@pytest.mark.parametrize("solver", MLE_SOLVERS)
@pytest.mark.parametrize(
    "scenario", ["complete_separation", "quasi_complete_separation"]
)
def test_separation_raises_computation_error(scenario, solver):
    """有限の MLE が無いデータ（カテゴリが`x1`の区間で決まる完全分離、最上位カテゴリ
    にだけ現れるダミーの準完全分離）は、収束したように見えても結果を返さない。"""
    df, x = load_scenario(scenario)
    with _raises_separation(solver):
        OrderedLogit(
            df, y="y", x=x, options=OrderedLogitOptions(solver=solver)
        ).fit()


def test_lowest_category_dummy_separation_raises_computation_error():
    """最下位カテゴリにだけ現れるダミーも準完全分離（係数が-∞へ発散する）。"""
    df, x = load_scenario("quasi_complete_separation")
    flipped = df.with_columns(
        pl.when(pl.col("x3") == 1.0).then(1).otherwise(pl.col("y")).alias("y")
    )
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        OrderedLogit(flipped, y="y", x=x).fit()


def test_dummy_overlapping_by_one_observation_is_not_flagged_as_separation():
    """ダミーが1の観測のうち1つだけを隣のカテゴリに移すと分離ではなくなり、収束する
    （分離の判定が境界の内側を誤って弾かないことの回帰ガード）。"""
    df, x = load_scenario("quasi_complete_separation")
    first_dummy_row = df["x3"].to_list().index(1.0)
    y = df["y"].to_list()
    y[first_dummy_row] = y[first_dummy_row] - 1
    near_miss = df.with_columns(pl.Series("y", y))
    res = OrderedLogit(near_miss, y="y", x=x).fit()
    assert res.converged


def _middle_cutpoint_dummy_data() -> tuple[pl.DataFrame, list[str]]:
    """baseline の`x3`を2値ダミー`d`にし、`d = 1`なら`y ≥ 3`、`d = 0`なら`y ≤ 3`にした
    データ（中間のカテゴリ3を境にダミーで分かれる準完全分離。カテゴリ3だけが両方に現れ、
    最上位・最下位のカテゴリに限らない分離になる）。"""
    df, _ = load_scenario("baseline")
    with_dummy = df.with_columns(
        (pl.col("x3") > 0.5).cast(pl.Float64).alias("d")
    )
    separated = with_dummy.with_columns(
        pl.when(pl.col("d") == 1.0)
        .then(pl.max_horizontal("y", pl.lit(3)))
        .otherwise(pl.min_horizontal("y", pl.lit(3)))
        .alias("y")
    )
    return separated, ["x1", "x2", "d"]


@pytest.mark.parametrize("solver", MLE_SOLVERS)
def test_middle_cutpoint_dummy_separation_raises_computation_error(solver):
    """端のカテゴリではなく中間の閾値で分かれるダミーも準完全分離（順序モデルの分離の
    判定は、どの閾値の上下で分かれるかを問わない）。"""
    df, x = _middle_cutpoint_dummy_data()
    with _raises_separation(solver):
        OrderedLogit(
            df, y="y", x=x, options=OrderedLogitOptions(solver=solver)
        ).fit()


def test_middle_cutpoint_dummy_overlapping_by_one_observation_converges():
    """`d = 0`の行のうちカテゴリ3の1行をカテゴリ4に移すと、ダミーの両側に4が現れて分離
    ではなくなり、収束する（中間の閾値の分離の判定が境界の内側を弾かないことの回帰ガード）。"""
    df, x = _middle_cutpoint_dummy_data()
    y = df["y"].to_list()
    d = df["d"].to_list()
    row = next(
        i for i, (yi, di) in enumerate(zip(y, d)) if di == 0.0 and yi == 3
    )
    y[row] = 4
    res = OrderedLogit(df.with_columns(pl.Series("y", y)), y="y", x=x).fit()
    assert res.converged


@pytest.mark.parametrize("solver", MLE_SOLVERS)
@pytest.mark.parametrize(
    "scenario", ["complete_separation", "quasi_complete_separation"]
)
def test_separation_with_raise_on_non_convergence_false(scenario, solver):
    """`raise_on_non_convergence=False`では分離を検出しても例外を送出せず、
    `converged=False`の結果を返す。収束判定と独立な行列の特異性のエラー（停止点の
    Hessian・共分散がほぼ特異）は`raise_on_non_convergence`によらず出うるので
    （solver ごとの軌道による）、結果を返したときに`converged=False`で標準誤差が有限で
    あることを保証する（Logit/Probit と同じ契約）。"""
    df, x = load_scenario(scenario)
    options = OrderedLogitOptions(
        solver=solver, raise_on_non_convergence=False
    )
    try:
        res = OrderedLogit(df, y="y", x=x, options=options).fit()
    except ComputationError:
        return
    assert res.converged is False
    for name, se in res.std_errors.items():
        assert math.isfinite(se), f"std_errors[{name}]={se} is not finite"


@pytest.mark.parametrize(
    "scenario", ["complete_separation", "quasi_complete_separation"]
)
def test_separation_returns_unconverged_result_for_newton(scenario):
    """newton は分離データで`raise_on_non_convergence=False`なら必ず結果を返し、分離を
    「収束」と報告しない。"""
    df, x = load_scenario(scenario)
    res = OrderedLogit(
        df,
        y="y",
        x=x,
        options=OrderedLogitOptions(
            solver="newton", raise_on_non_convergence=False
        ),
    ).fit()
    assert res.converged is False


def test_beauty_with_derived_dummy_raises_separation():
    """`beauty`の`belavg`（`looks ≤ 2`のダミー）は`y = looks`から作られた列で、
    実データの準完全分離になる。"""
    df = load_wooldridge("beauty").select(
        pl.col("looks").alias("y"), *BEAUTY_X, "belavg"
    )
    with raises_error(ErrorCode.SEPARATION_DETECTED):
        OrderedLogit(df, y="y", x=[*BEAUTY_X, "belavg"]).fit()


def test_non_convergence_raises_computation_error_with_tiny_max_iter(
    ordered_dataset,
):
    _checks.check_non_convergence_raises_computation_error_with_tiny_max_iter(
        ordered_dataset, OrderedLogit, OrderedLogitOptions
    )
