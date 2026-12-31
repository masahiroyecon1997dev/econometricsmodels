"""FE の入力・変数指定・オプションのバリデーション（`ValidationError` パス）と
計算過程の失敗（`ComputationError` パス）の検証。

想定した例外クラスが送出されることのみを確認する（数値比較はしない、
`.claude/rules/testing-policy.md`「テストの3系統」）。

役割分担:
    - 構造・API・`fixed_effects`: `test_fe_api.py`
    - 主リファレンス（linearmodels）との数値照合: `test_fe_reference.py`
    - 独立実装（R: fixest）とのクロスチェック: `test_fe_crosscheck.py`
    - `ValidationError`/`ComputationError` パス: このファイル

`fe_dataset`（baseline、entity/time付きバランスパネル、n_entities=40 x
n_periods=6）は`tests/panel/conftest.py`、`our_fit`ヘルパー（既定
`x=["x1","x2"], effects=["entity"]`）は`tests/support/_fe_helpers.py`。

Note:
    `CLUSTER_REQUIRED`（`cov_type="cluster"`で`cluster`を省略。`effects`の
    列は借用しない）は`tests/cross_method/test_effects_argument.py`が確認する。

    1-way/2-wayは`effects`の要素数（1/2）で直接決まるため、2-wayなのに
    時点列が無い状態はPython APIから作れない。
"""

from __future__ import annotations

import _error_expectations as msgs
import numpy as np
import pandas as pd
import polars as pl
import pytest
from _assertions import assert_close
from _constants import DATA_DIR
from _error_expectations import escaped
from _errors import approx_param, raises_error
from _fe_helpers import our_fit
from _helpers import assert_unit_change_invariant
from _panel_helpers import x_columns
from _tolerances import TOLERANCES
from econometricsmodels import (
    FE,
    ComputationError,
    ErrorCode,
    FEOptions,
    ValidationError,
)

from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)

# `test_scale_variance_is_invariant_to_the_units`用（OLS/WLS/IVの同名テストと
# 同じ全cov_type網羅、hc0はFE非対応のため除く）。
COV_TYPES = [c for c in PANEL_COV_TYPES if c != "dk"]


# ── ValidationError（入力データ: 変数ロールの重複） ───────────────────


#
# `y`・`effects`（1〜2要素）・`x`の列が重ならないことを検証する。`effects`は
# `y`・`x`より前のロールなので、重なったときは`y`/`x`が`argument`、`effects`が
# `other_argument`になる。`effects`内の重複は`ROLE_DUPLICATE_COLUMN`
# （`argument="effects"`）。


def test_y_overlaps_entity_raises(fe_dataset):
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="effects",
    ):
        FE(fe_dataset, y="y", x=["x1", "x2"], effects=["y"]).fit()


def test_y_overlaps_x_raises(fe_dataset):
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="x",
    ):
        FE(fe_dataset, y="y", x=["y", "x2"], effects=["entity"]).fit()


def test_entity_overlaps_x_raises(fe_dataset):
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="entity",
        argument="x",
        other_argument="effects",
    ):
        FE(fe_dataset, y="y", x=["entity", "x2"], effects=["entity"]).fit()


def test_y_overlaps_time_raises(fe_dataset):
    """2-wayの2要素目（時点側）が`y`と同じ列でも拒否する。"""
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="y",
        argument="y",
        other_argument="effects",
    ):
        FE(fe_dataset, y="y", x=["x1", "x2"], effects=["entity", "y"]).fit()


def test_duplicate_within_effects_raises(fe_dataset):
    """`effects`の2要素が同じ列だと`effects`内の重複。"""
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="entity", argument="effects"
    ):
        FE(
            fe_dataset, y="y", x=["x1", "x2"], effects=["entity", "entity"]
        ).fit()


@pytest.mark.parametrize(
    ("column", "earlier_role"), [("y", "y"), ("entity", "effects")]
)
def test_dk_time_overlaps_y_or_entity_raises(fe_dataset, column, earlier_role):
    """`dk_time`が`y`・`effects[0]`と同じ列だと、DKの時点構造が意味を成さない。"""
    options = FEOptions(cov_type="dk", dk_time=column)
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column=column,
        argument="dk_time",
        other_argument=earlier_role,
    ):
        FE(
            fe_dataset,
            y="y",
            x=["x1", "x2"],
            effects=["entity"],
            options=options,
        ).fit()


@pytest.mark.parametrize(
    ("time", "x"),
    [
        # 固定効果と同じ時間粒度のDK（典型的な使い方）
        ("time", ["x1", "x2"]),
        # `x`との重複は許可する（年トレンドを説明変数に入れつつDKの時点にも使う、等）
        (None, ["x1", "x2"]),
    ],
    ids=["dk_time_equals_time", "dk_time_in_x"],
)
def test_dk_time_may_equal_time_or_overlap_x(fe_dataset, time, x):
    dk_time = "time" if time else "x2"
    effects = ["entity", time] if time else ["entity"]
    options = FEOptions(cov_type="dk", dk_time=dk_time)
    FE(fe_dataset, y="y", x=x, effects=effects, options=options).fit()


def test_time_overlaps_x_raises(fe_dataset):
    with raises_error(
        ErrorCode.ROLE_COLUMN_OVERLAP,
        column="time",
        argument="x",
        other_argument="effects",
    ):
        FE(
            fe_dataset,
            y="y",
            x=["time", "x2"],
            effects=["entity", "time"],
        ).fit()


def test_duplicate_within_x_raises(fe_dataset):
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x1", argument="x"
    ):
        FE(fe_dataset, y="y", x=["x1", "x1"], effects=["entity"]).fit()


def test_x_empty_raises(fe_dataset):
    """固定効果のみのモデル（`x=[]`）は許容せず、他手法と同じ
    `validate_role_non_empty`を適用する（`engine_pybind/src/panel/fe.rs`モジュールdoc参照）。
    """
    with raises_error(ErrorCode.ROLE_EMPTY, argument="x"):
        FE(fe_dataset, y="y", x=[], effects=["entity"]).fit()


def test_effects_column_named_effect_raises(fe_dataset):
    """`fixed_effects`の表の値の列名`effect`は、`effects`の列名にできない。"""
    with raises_error(
        ErrorCode.EFFECTS_NAME_COLLISION, argument="effects", column="effect"
    ):
        FE(
            fe_dataset.rename({"time": "effect"}),
            y="y",
            x=["x1", "x2"],
            effects=["entity", "effect"],
        ).fit()


def test_effects_column_named_theta_is_accepted(fe_dataset):
    """`theta`はREだけの予約名。"""
    res = our_fit(fe_dataset.rename({"entity": "theta"}), effects=["theta"])
    assert res.fixed_effects["theta"].columns == ["theta", "effect"]


def test_effects_name_is_reported_before_the_columns_are_read(fe_dataset):
    with raises_error(
        ErrorCode.EFFECTS_NAME_COLLISION, argument="effects", column="effect"
    ):
        FE(fe_dataset, y="missing", x=["x1"], effects=["effect"]).fit()


def test_regressor_named_effect_is_accepted(fe_dataset):
    res = FE(
        fe_dataset.rename({"x1": "effect"}),
        y="y",
        x=["effect", "x2"],
        effects=["entity"],
    ).fit()
    assert res.fixed_effects["entity"].columns == ["entity", "effect"]


# ── ValidationError（入力データ: 列の存在・欠損値） ───────────────────


def test_data_not_polars_raises():
    """`data`にpolars以外のDataFrame（pandas等）を渡すと、内部実装
    （`pyo3-polars`の`get_columns`呼び出し）が漏れた`AttributeError`ではなく
    `TypeError`になること（`test_ols_validation.py`と同じ検証。FEには
    `predict()`/`augment()`が無いため`data`のみ確認する）。
    """
    bad = pd.DataFrame(
        {"y": [1.0, 2.0, 3.0], "x1": [1.0, 2.0, 3.0], "entity": [0, 0, 1]}
    )
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.NOT_A_POLARS_DATAFRAME_PANDAS,
            param_name="data",
        ),
    ):
        FE(bad, y="y", x=["x1"], effects=["entity"]).fit()


def test_missing_y_column_raises(fe_dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="y",
        data_argument="data",
    ):
        FE(
            fe_dataset, y="nonexistent", x=["x1", "x2"], effects=["entity"]
        ).fit()


def test_missing_x_column_raises(fe_dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="x",
        data_argument="data",
    ):
        FE(fe_dataset, y="y", x=["nonexistent"], effects=["entity"]).fit()


def test_missing_entity_column_raises(fe_dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="effects",
        data_argument="data",
    ):
        FE(fe_dataset, y="y", x=["x1", "x2"], effects=["nonexistent"]).fit()


def test_missing_time_column_raises(fe_dataset):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nonexistent",
        argument="effects",
        data_argument="data",
    ):
        FE(
            fe_dataset,
            y="y",
            x=["x1", "x2"],
            effects=["entity", "nonexistent"],
        ).fit()


@pytest.mark.parametrize("bad_col", ["y", "x1"])
def test_numeric_column_null_values_raise(bad_col):
    """`y`/`x`（`extract_f64_column`）の欠損値は`COLUMN_CONTAINS_NULL`。"""
    values: dict[str, list[float | str | None]] = {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x1": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
        "entity": ["e1", "e1", "e2", "e2", "e3", "e3"],
    }
    values[bad_col][1] = None
    df = pl.DataFrame(values)
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column=bad_col,
        count=1,
        argument="y" if bad_col == "y" else "x",
        data_argument="data",
    ):
        FE(df, y="y", x=["x1"], effects=["entity"]).fit()


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf")], ids=["nan", "inf"]
)
@pytest.mark.parametrize("bad_col", ["y", "x1"])
def test_numeric_column_non_finite_values_raise(bad_col, value):
    """NaN・無限大は`column_extraction/`内でnull（`test_numeric_column_
    null_values_raise`）とは別ロジックのため個別に確認する。
    """
    values: dict[str, list[float]] = {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x1": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
    }
    values[bad_col][1] = value
    df = pl.DataFrame(values).with_columns(
        pl.Series("entity", ["e1", "e1", "e2", "e2", "e3", "e3"])
    )
    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column=bad_col,
        value=approx_param(value),
        row=1,
        argument="y" if bad_col == "y" else "x",
        data_argument="data",
    ):
        FE(df, y="y", x=["x1"], effects=["entity"]).fit()


@pytest.mark.parametrize("bad_col", ["entity", "time"])
def test_group_key_column_null_values_raise(bad_col):
    """`effects`の列の欠損値も、`y`/`x`と同じ`COLUMN_CONTAINS_NULL`。"""
    values: dict[str, list[float | str | None]] = {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x1": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
        "entity": ["e1", "e1", "e2", "e2", "e3", "e3"],
        "time": ["t1", "t2", "t1", "t2", "t1", "t2"],
    }
    values[bad_col][1] = None
    df = pl.DataFrame(values)
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column=bad_col,
        count=1,
        argument="effects",
        data_argument="data",
    ):
        FE(df, y="y", x=["x1"], effects=["entity", "time"]).fit()


def test_cluster_null_values_raise():
    """`cluster`の欠損値も`effects`の列と同じ`COLUMN_CONTAINS_NULL`。"""
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x1": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
            "entity": ["e1", "e1", "e2", "e2", "e3", "e3"],
            "state": ["x", None, "y", "y", "x", "y"],
        }
    )
    options = FEOptions(cov_type="cluster", cluster="state")
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="state",
        count=1,
        argument="cluster",
        data_argument="data",
    ):
        FE(df, y="y", x=["x1"], effects=["entity"], options=options).fit()


# ── ValidationError（入力データ: 自由度不足） ─────────────────────────


def test_insufficient_degrees_of_freedom_one_way_raises():
    """1-way: `df_resid = n - n_entities - k`が0以下だと`ValidationError`
    （`PanelError::InsufficientDegreesOfFreedom`）。

    entity 3件×2時点（n=6、singletonなし）・`x=["x1","x2","x3"]`（k=3）で
    `df_model = k + n_entities = 3 + 3 = 6 = n`（`n <= df_model`が成立）。
    この判定はwithin変換直後・設計行列の階数を問う前に行われるため
    （`engine/src/panel/fe/fit.rs`の`fit_fe`のパイプライン順序）、`x`の
    値自体は多重共線性等を気にせず自由に選べる。
    """
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x1": [1.0, 3.0, 2.0, 6.0, 4.0, 10.0],
            "x2": [2.0, 5.0, 1.0, 9.0, 3.0, 7.0],
            "x3": [3.0, 1.0, 4.0, 2.0, 6.0, 5.0],
            "entity": ["e1", "e1", "e2", "e2", "e3", "e3"],
        }
    )
    with raises_error(
        ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
        n_obs=6,
        n_params=3,
        n_effects=3,
        min_obs=7,
    ):
        FE(df, y="y", x=["x1", "x2", "x3"], effects=["entity"]).fit()


def test_insufficient_degrees_of_freedom_two_way_raises():
    """2-way: `df_model = k + n_entities + n_periods - 1`。

    entity 3×time 3のバランスパネル（n=9）・`x`4本（k=4）で
    `df_model = 4 + 3 + 3 - 1 = 9 = n`。
    """
    entities = [e for e in ("e1", "e2", "e3") for _ in range(3)]
    times = ["t1", "t2", "t3"] * 3
    df = pl.DataFrame(
        {
            "y": [float(i) for i in range(9)],
            "x1": [1.0, 3.0, 2.0, 6.0, 4.0, 10.0, 5.0, 8.0, 7.0],
            "x2": [2.0, 5.0, 1.0, 9.0, 3.0, 7.0, 4.0, 6.0, 8.0],
            "x3": [3.0, 1.0, 4.0, 2.0, 6.0, 5.0, 9.0, 7.0, 8.0],
            "x4": [4.0, 2.0, 5.0, 1.0, 7.0, 3.0, 6.0, 9.0, 8.0],
            "entity": entities,
            "time": times,
        }
    )
    with raises_error(
        ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
        n_obs=9,
        n_params=4,
        n_effects=5,
        min_obs=10,
    ):
        FE(
            df,
            y="y",
            x=["x1", "x2", "x3", "x4"],
            effects=["entity", "time"],
        ).fit()


# ── ValidationError（入力データ: singleton group・不均衡パネル・分散ゼロ） ────


def test_singleton_entity_raises():
    """`fe_singleton_entity.csv`（entity "e00"のみ観測数1）は1-way FEで
    `PanelError::SingletonGroup`（entity側）を誘発する。
    """
    df = pl.read_csv(DATA_DIR / "fe_singleton_entity.csv")
    with raises_error(
        ErrorCode.SINGLETON_GROUP,
        argument="effects",
        data_argument="data",
        column="entity",
        group="e00",
    ):
        FE(df, y="y", x=["x1", "x2"], effects=["entity"]).fit()


def test_singleton_time_raises():
    """`fe_singleton_time.csv`（time "t5"のみ観測数1）は、2-way FE要求時に
    限り`PanelError::SingletonGroup`（time側）を誘発する（singleton検出が
    バランスパネル検証より先に走る、`benchmark/panel/datasets.py`の
    `singleton_time`コメント参照）。
    """
    df = pl.read_csv(DATA_DIR / "fe_singleton_time.csv")
    with raises_error(
        ErrorCode.SINGLETON_GROUP,
        argument="effects",
        data_argument="data",
        column="time",
        group="t5",
    ):
        FE(df, y="y", x=["x1", "x2"], effects=["entity", "time"]).fit()


def test_unbalanced_two_way_is_accepted():
    """`fe_unbalanced_two_way.csv`（先頭1行だけ欠落、n_obs=239 for
    40×6=240）は2-way FEで推定できる（組合せが欠ける不均衡パネルは交互射影で
    計算する）。"""
    df = pl.read_csv(DATA_DIR / "fe_unbalanced_two_way.csv")
    res = FE(df, y="y", x=["x1", "x2"], effects=["entity", "time"]).fit()
    assert res.n_obs == 239


def test_repeated_entity_time_pair_is_accepted():
    """同じ`(entity, time)`の組合せが複数の行にあっても、組合せが欠ける不均衡
    パネルとして推定でき、ダミー変数回帰と一致する（`effects`の列は個体・時点に
    限らない）。"""
    df = pl.read_csv(DATA_DIR / "fe_unbalanced_two_way.csv")
    repeated = pl.concat([df, df.slice(10, 1).with_columns(pl.col("y") + 0.5)])
    res = FE(repeated, y="y", x=["x1", "x2"], effects=["entity", "time"]).fit()
    assert res.n_obs == df.height + 1

    entity = repeated["entity"].to_numpy()
    time = repeated["time"].to_numpy()
    x = repeated.select("x1", "x2").to_numpy()
    entity_dummies = (entity[:, None] == np.unique(entity)).astype(float)
    time_dummies = (time[:, None] == np.unique(time)[1:]).astype(float)
    design = np.hstack([x, entity_dummies, time_dummies])
    coefficients = np.linalg.lstsq(
        design, repeated["y"].to_numpy(), rcond=None
    )[0]
    tolerances = TOLERANCES["fe_reference"]
    for j, name in enumerate(["x1", "x2"]):
        assert_close(res.params[name], coefficients[j], name, **tolerances)


def test_absorption_not_converged_raises():
    """不均衡な2-wayで交互射影が`max_iter`までに収束しないと
    `ABSORPTION_NOT_CONVERGED`。"""
    df = pl.read_csv(DATA_DIR / "fe_unbalanced_two_way.csv")
    with raises_error(ErrorCode.ABSORPTION_NOT_CONVERGED, n_sweeps=1):
        FE(
            df,
            y="y",
            x=["x1", "x2"],
            effects=["entity", "time"],
            options=FEOptions(max_iter=1),
        ).fit()


@pytest.mark.parametrize("tol", [0.0, -1e-9, float("inf"), float("nan")])
def test_absorption_tol_must_be_positive_and_finite(fe_dataset, tol):
    with raises_error(
        ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
        option="tol",
    ):
        our_fit(fe_dataset, options=FEOptions(tol=tol))


@pytest.mark.parametrize("max_iter", [0, -1, 10_001])
def test_absorption_max_iter_must_be_in_range(fe_dataset, max_iter):
    with raises_error(
        ErrorCode.MAX_ITER_OUT_OF_RANGE,
        value=max_iter,
        min=1,
        max=10_000,
    ):
        our_fit(fe_dataset, options=FEOptions(max_iter=max_iter))


def test_leverage_covariance_of_an_unbalanced_two_way_model_has_a_size_limit():
    """組合せが欠ける2-wayのHC2/HC3は、最大の次元を除いた水準数（2-wayでは
    水準の少ない方の効果の水準数）の2乗の密な行列を解くので、水準数に上限
    （3000）がある。"""
    n = 3001
    entity = [i for i in range(n) for _ in range(3)]
    time = [(i + k) % n for i in range(n) for k in range(3)]
    values = [((7 * j) % 11) / 11.0 for j in range(3 * n)]
    df = pl.DataFrame(
        {
            "entity": entity,
            "time": time,
            "y": values,
            "x1": values[::-1],
            "x2": [v * v for v in values],
        }
    )
    with raises_error(
        ErrorCode.LEVERAGE_DIMENSION_TOO_LARGE,
        n_levels=n,
        max_levels=3000,
    ):
        FE(
            df,
            y="y",
            x=["x1", "x2"],
            effects=["entity", "time"],
            options=FEOptions(cov_type="hc2"),
        ).fit()


def test_regressor_with_the_same_value_in_every_row_raises(fe_dataset):
    """生の値が全て同じ説明変数は、固定効果を除く前に`REGRESSOR_CONSTANT`
    （固定効果を除いた後の分散ゼロ`REGRESSOR_NO_WITHIN_VARIATION`とは別）。"""
    df = fe_dataset.with_columns(x2=pl.lit(1.5))
    with raises_error(
        ErrorCode.REGRESSOR_CONSTANT,
        argument="x",
        data_argument="data",
        columns=["x2"],
    ):
        our_fit(df)


def test_every_constant_regressor_is_reported_in_the_order_of_x(fe_dataset):
    """定数の説明変数が複数あれば、最初の1列で止めず`x`の並び順（名前順ではない）で全て報告する。"""
    df = fe_dataset.with_columns(x1=pl.lit(1.5), x3=pl.lit(2.5))
    with raises_error(
        ErrorCode.REGRESSOR_CONSTANT,
        argument="x",
        data_argument="data",
        columns=["x3", "x1"],
    ):
        FE(df, y="y", x=["x3", "x2", "x1"], effects=["entity"]).fit()


def test_every_regressor_constant_within_entities_is_reported(fe_dataset):
    """固定効果を除くと一定の説明変数も、`x`の並び順で全て報告する。"""
    level = pl.col("entity").rank("dense").cast(pl.Float64)
    df = fe_dataset.with_columns(x1=level, x3=level**2)
    with raises_error(
        ErrorCode.REGRESSOR_NO_WITHIN_VARIATION,
        argument="x",
        data_argument="data",
        columns=["x3", "x1"],
    ):
        FE(df, y="y", x=["x3", "x2", "x1"], effects=["entity"]).fit()


def test_constant_regressors_exclude_those_that_only_lack_within_variation(
    fe_dataset,
):
    """個体ごとに一定の列は生の値が定数ではないので、`REGRESSOR_CONSTANT`の列に入らない。"""
    level = pl.col("entity").rank("dense").cast(pl.Float64)
    df = fe_dataset.with_columns(x1=level, x3=pl.lit(2.5))
    with raises_error(
        ErrorCode.REGRESSOR_CONSTANT,
        argument="x",
        data_argument="data",
        columns=["x3"],
    ):
        FE(df, y="y", x=["x1", "x2", "x3"], effects=["entity"]).fit()


def test_every_regressor_can_be_reported_at_once(fe_dataset):
    """全ての説明変数が該当するときは、全列を報告する。"""
    df = fe_dataset.with_columns(x1=pl.lit(1.5), x2=pl.lit(2.5))
    with raises_error(
        ErrorCode.REGRESSOR_CONSTANT,
        argument="x",
        data_argument="data",
        columns=["x2", "x1"],
    ):
        FE(df, y="y", x=["x2", "x1"], effects=["entity"]).fit()


def test_singleton_error_reports_how_many_rows_repeated_removal_would_drop():
    """singletonグループを取り除くと新しいsingletonができる連鎖を含めて、落ちる行の総数を
    `n_dropped_rows`に載せる（行は自動では落とさない）。"""
    df = pl.DataFrame(
        {
            "entity": ["a", "a", "b", "b", "c"],
            "time": [1, 2, 2, 3, 3],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x1": [0.5, 1.5, 0.2, 2.2, 1.1],
        }
    )
    with raises_error(
        ErrorCode.SINGLETON_GROUP,
        argument="effects",
        data_argument="data",
        column="entity",
        group="c",
        n_dropped_rows=5,
    ):
        FE(df, y="y", x=["x1"], effects=["entity", "time"]).fit()


def test_zero_variance_after_demeaning_raises():
    """`fe_zero_variance_regressor.csv`の`x_invariant`はエンティティ内で
    時間不変なため、within変換後に分散ゼロになり`PanelError::
    ZeroVarianceAfterDemeaning`。
    """
    df = pl.read_csv(DATA_DIR / "fe_zero_variance_regressor.csv")
    with raises_error(
        ErrorCode.REGRESSOR_NO_WITHIN_VARIATION,
        argument="x",
        data_argument="data",
        columns=["x_invariant"],
    ):
        FE(df, y="y", x=["x1", "x2", "x_invariant"], effects=["entity"]).fit()


# ── ValidationError（オプション） ─────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["invalid", "", "hac"])
def test_unknown_cov_type_raises(fe_dataset, cov_type):
    options = FEOptions(cov_type=cov_type)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value=cov_type,
        allowed=msgs.ALLOWED_COV_TYPES_PANEL,
    ):
        our_fit(fe_dataset, options=options)


def test_hc0_not_supported_raises(fe_dataset):
    """`hc0`はOLS/WLS/IVでは有効な値のため、未知の値（`OPTION_UNKNOWN_VALUE`）
    ではなく「この手法では使えない」（`COV_TYPE_NOT_AVAILABLE_FOR_MODEL`）で
    弾く（`engine_pybind/src/panel/common.rs::parse_panel_cov_kind`）。
    """
    options = FEOptions(cov_type="hc0")
    with raises_error(
        ErrorCode.COV_TYPE_NOT_AVAILABLE_FOR_MODEL,
        value="hc0",
        model="FE",
        allowed=msgs.ALLOWED_COV_TYPES_PANEL,
    ):
        our_fit(fe_dataset, options=options)


@pytest.mark.parametrize("confidence_level", [1.5, 0.0, -0.1])
def test_invalid_confidence_level_raises(fe_dataset, confidence_level):
    options = FEOptions(confidence_level=confidence_level)
    with raises_error(
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=confidence_level
    ):
        our_fit(fe_dataset, options=options)


@pytest.mark.parametrize(
    "effects",
    [["entity"], ["entity", "time"]],
    ids=["one_way", "two_way_time_not_borrowed"],
)
def test_dk_requires_dk_time_raises(fe_dataset, effects):
    """`cov_type="dk"`で`dk_time`が未指定だと`ValidationError`。2-way FEの`effects[1]`が
    あっても、それをDKの時点列として借用しない（どの列が時点かを明示させる）。
    """
    options = FEOptions(cov_type="dk")
    with raises_error(ErrorCode.DK_TIME_REQUIRED):
        our_fit(fe_dataset, effects=effects, options=options)


@pytest.mark.parametrize("dk_bandwidth", [-1, 6])  # t=6（fe_datasetの時点数）
def test_invalid_dk_bandwidth_raises(fe_dataset, dk_bandwidth):
    """`dk_bandwidth`は`[0, t)`の範囲外（`t`=時点数、上限は`>=t`で無効）。"""
    options = FEOptions(
        cov_type="dk", dk_time="time", dk_bandwidth=dk_bandwidth
    )
    with raises_error(
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
        value=dk_bandwidth,
        n_periods=6,
        max=5,
    ):
        our_fit(fe_dataset, options=options)


def test_cluster_nonexistent_column_raises(fe_dataset):
    options = FEOptions(cov_type="cluster", cluster="does_not_exist")
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="does_not_exist",
        argument="cluster",
        data_argument="data",
    ):
        our_fit(fe_dataset, options=options)


def test_insufficient_clusters_raises(fe_dataset):
    """クラスターが1種類しかない場合`CommonError::InsufficientClusters`。"""
    df = fe_dataset.with_columns(pl.lit(0).alias("single_cluster"))
    options = FEOptions(cov_type="cluster", cluster="single_cluster")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        setting="cov_type",
        n_clusters=1,
        min_clusters=2,
    ):
        our_fit(df, options=options)


def test_cluster_count_at_most_slopes_raises_validation_error():
    """クラスター数G(=2)が傾き係数の数q(=k=2)以下は`ValidationError`
    （`CommonError::InsufficientClustersForInference`）。デフォルトの
    entityクラスタリング・明示`cluster`のどちらでも同じ
    `validate_cluster_count_covers_slopes`が働く
    （`engine/src/panel/fe/fit.rs`）ため、明示`cluster`側で確認する。

    engineユニットテスト
    `fe_estimator_fit_cluster_propagates_insufficient_clusters_for_inference_error`
    と同じデータ（entity a/a/b/b/c/c、クラスターを"1"/"2"の2種類に束ねる）を使う。
    """
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x1": [1.0, 3.0, 2.0, 6.0, 4.0, 10.0],
            "x2": [2.0, 5.0, 1.0, 9.0, 3.0, 7.0],
            "entity": ["a", "a", "b", "b", "c", "c"],
            "cluster_group": ["1", "1", "1", "2", "2", "2"],
        }
    )
    options = FEOptions(cov_type="cluster", cluster="cluster_group")
    with raises_error(
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        setting="cov_type",
        n_clusters=2,
        n_slopes=2,
        min_clusters=3,
    ):
        FE(
            df, y="y", x=["x1", "x2"], effects=["entity"], options=options
        ).fit()


def test_dk_single_period_raises_validation_error():
    """`dk_time`が1時点だけだと、傾き係数の数と比べる前にDK共分散が定義できない
    ため`ValidationError`（時点数は2以上が必要）。
    """
    df = pl.DataFrame(
        {
            "y": [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0],
            "x": [1.0, 3.0, 2.0, 5.0, 4.0, 4.5, 0.0, 2.0],
            "entity": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "time": ["1"] * 8,
        }
    )
    options = FEOptions(cov_type="dk", dk_time="time")
    with raises_error(
        ErrorCode.DK_PERIODS_TOO_FEW, n_periods=1, min_periods=2
    ):
        FE(df, y="y", x=["x"], effects=["entity"], options=options).fit()


def test_dk_periods_at_most_slopes_raises_validation_error():
    """時点数t(=3)がF検定の傾き係数の数q(=k=3)以下は`ValidationError`
    （`PanelError::InsufficientDkPeriodsForInference`）。DK共分散のrankは
    `t-1`以下のため検定の部分行列が構造的に特異になる（クラスター版の
    `g <= q`と同じ構造）。`t=2`は1-way FEのwithin変換で時点スコアが
    恒等的にゼロに退化するため使わない（engineユニットテスト
    `fe_estimator_fit_hac_rejects_periods_not_covering_slopes`と同じデータ）。
    """
    df = pl.DataFrame(
        {
            "y": [3.0, 4.5, 7.0, 8.0, 9.2, 6.0, 10.1, 8.0, 5.0, 9.5, 4.0, 7.3],
            "x1": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 0.0, 2.0, 1.0, 3.0, 7.0, 4.0],
            "x2": [2.0, 1.0, 4.0, 0.0, 3.0, 1.0, 5.0, 2.0, 6.0, 1.0, 1.0, 3.0],
            "x3": [4.0, 2.0, 1.0, 3.0, 3.0, 5.0, 2.0, 6.0, 3.0, 0.0, 4.0, 2.0],
            "entity": ["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["d"] * 3,
            "time": ["1", "2", "3"] * 4,
        }
    )
    options = FEOptions(cov_type="dk", dk_time="time", dk_bandwidth=0)
    with raises_error(
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
        n_periods=3,
        n_coefficients=3,
        min_periods=4,
        stage="OVERALL_F_TEST",
    ):
        FE(
            df,
            y="y",
            x=["x1", "x2", "x3"],
            effects=["entity"],
            options=options,
        ).fit()


@pytest.mark.parametrize("two_way", [False, True])
def test_many_regressors_dk_raises_validation_error(two_way):
    """`many_regressors`（k=20、T=6）の`dk`は、時点数が傾き係数の数を
    超えない（`T=6 <= q=20`）ため`ValidationError`。同じ入力で`cluster`
    （G=40 > q=20）は成功するので、`dk`だけが構造的に特異になる。
    `fe_crosscheck.json`がこのシナリオに`dk`を持たない理由の確認でもある。
    """
    df = pl.read_csv(DATA_DIR / "fe_many_regressors.csv")
    x_cols = x_columns(df)
    assert len(x_cols) == 20
    effects = ["entity", "time"] if two_way else ["entity"]
    options = FEOptions(cov_type="dk", dk_time="time")
    with raises_error(
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
        n_periods=6,
        n_coefficients=20,
        min_periods=21,
        stage="OVERALL_F_TEST",
    ):
        FE(df, y="y", x=x_cols, effects=effects, options=options).fit()

    FE(
        df,
        y="y",
        x=x_cols,
        effects=effects,
        options=FEOptions(cov_type="cluster", cluster="entity"),
    ).fit()


_TWO_PERIOD_PANEL = {
    "y": [3.0, 4.5, 7.0, 8.0, 9.2, 6.0, 10.1, 8.0],
    "x": [1.0, 3.0, 2.0, 5.0, 4.0, 4.5, 0.0, 2.0],
    "entity": ["a", "a", "b", "b", "c", "c", "d", "d"],
    "time": ["1", "2"] * 4,
}


@pytest.mark.parametrize(
    ("effects", "options", "code"),
    [
        (
            ["entity"],
            FEOptions(cov_type="dk", dk_time="time", dk_bandwidth=0),
            ErrorCode.DK_TWO_PERIODS_DEGENERATE,
        ),
        (
            ["entity", "time"],
            FEOptions(cov_type="dk", dk_time="time", dk_bandwidth=0),
            ErrorCode.DK_TWO_PERIODS_DEGENERATE,
        ),
        (
            ["entity"],
            FEOptions(cov_type="cluster", cluster="time"),
            ErrorCode.CLUSTER_TWO_GROUPS_DEGENERATE,
        ),
    ],
    ids=["dk-one_way", "dk-two_way", "cluster_by_time"],
)
def test_two_group_split_degeneracy_raises_validation_error(
    effects, options, code
):
    """2時点のパネルで全エンティティが各時点に1観測ずつだと、within変換で
    時点（クラスター）スコアが恒等的にゼロになり、DK・timeクラスターの
    共分散がゼロに退化する（`PanelError::DegenerateDkTwoPeriods`/
    `DegenerateClusterTwoGroups`）。`t > k`・`G > k`の検証は`k=1`で通るため
    別に弾く。
    """
    df = pl.DataFrame(_TWO_PERIOD_PANEL)
    with raises_error(code):
        FE(df, y="y", x=["x"], effects=effects, options=options).fit()


def test_two_way_two_entity_entity_cluster_raises_validation_error():
    """2-way FEのwithin変換は各時点内でも和をゼロにするため、エンティティ
    2つのパネルを個体でクラスタリングして推定すると、全時点が2クラスターに
    1観測ずつになりクラスタースコアが恒等的にゼロになる（time方向の退化）。
    """
    df = pl.DataFrame(
        {
            "y": [3.0, 4.5, 7.0, 8.0, 9.2, 6.0, 10.1, 8.0, 5.0, 9.5],
            "x": [1.0, 3.0, 2.0, 5.0, 4.0, 2.0, 1.0, 4.0, 3.0, 6.0],
            "entity": ["a"] * 5 + ["b"] * 5,
            "time": ["1", "2", "3", "4", "5"] * 2,
        }
    )
    with raises_error(ErrorCode.CLUSTER_TWO_GROUPS_DEGENERATE):
        FE(
            df,
            y="y",
            x=["x"],
            effects=["entity", "time"],
            options=FEOptions(cov_type="cluster", cluster="entity"),
        ).fit()


@pytest.mark.parametrize(
    "options",
    [
        FEOptions(cov_type="dk", dk_time="time", dk_bandwidth=0),
        FEOptions(cov_type="cluster", cluster="time"),
    ],
    ids=["dk", "cluster_by_time"],
)
def test_two_group_split_with_broken_pattern_is_accepted(options):
    """1エンティティでも同じ時点に2観測あれば退化しない（不均衡な1-way）。"""
    df = pl.concat(
        [
            pl.DataFrame(_TWO_PERIOD_PANEL),
            pl.DataFrame(
                {"y": [5.0], "x": [2.5], "entity": ["a"], "time": ["1"]}
            ),
        ]
    )
    res = FE(df, y="y", x=["x"], effects=["entity"], options=options).fit()
    assert res.std_errors["x"] > 1e-8


@pytest.mark.parametrize(
    ("cov_type", "option", "value", "condition"),
    [
        ("classical", "cluster", "entity", 'cov_type="cluster"'),
        ("dk", "cluster", "entity", 'cov_type="cluster"'),
        ("classical", "dk_time", "time", 'cov_type="dk"'),
        ("cluster", "dk_bandwidth", 2, 'cov_type="dk"'),
        ("classical", "dk_kernel", "qs", 'cov_type="dk"'),
        ("cluster", "dk_kernel", "bartlett", 'cov_type="dk"'),
    ],
)
def test_option_unused_by_cov_type_raises(
    fe_dataset, cov_type, option, value, condition
):
    """選んだ`cov_type`で使われない`cluster`/`dk_time`/`dk_bandwidth`/`dk_kernel`が
    指定されたら黙って無視せず`ValidationError`。
    """
    # dkは時点列(`dk_time`)が必須なので、他のオプションの検証だけを見るため添える。
    extra = {"dk_time": "time"} if cov_type == "dk" else {}
    options = FEOptions(cov_type=cov_type, **extra, **{option: value})
    with raises_error(
        ErrorCode.OPTION_UNUSED, option=option, condition=condition
    ):
        our_fit(fe_dataset, options=options)


@pytest.mark.parametrize("cov_type", ["dk", "DK"])
def test_dk_options_used_by_dk_are_accepted(fe_dataset, cov_type):
    options = FEOptions(cov_type=cov_type, dk_time="time", dk_bandwidth=1)
    our_fit(fe_dataset, options=options)


def test_unknown_cov_type_is_reported_before_unused_option(fe_dataset):
    options = FEOptions(cov_type="dkk", dk_bandwidth=1)
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="cov_type",
        value="dkk",
        allowed=msgs.ALLOWED_COV_TYPES_PANEL,
    ):
        our_fit(fe_dataset, options=options)


# ── ComputationError ──────────────────────────────────────────────────


def test_perfect_multicollinearity_raises_computation_error(fe_dataset):
    """`x3 = 2*x1 + 3*x2`はwithin変換後も線形従属のまま残るため、委譲先の
    within回帰（`OlsEstimator`）が特異行列を検出し`ComputationError`
    （`DESIGN_MATRIX_SINGULAR`、`stage="WITHIN_REGRESSION"`）。完全な多重共線性は数値比較の
    対象外（`testing-policy.md`「テストの3系統」）で、想定エラーの送出のみ
    確認する。
    """
    df = fe_dataset.with_columns(
        (2 * pl.col("x1") + 3 * pl.col("x2")).alias("x3")
    )
    with raises_error(
        ErrorCode.DESIGN_MATRIX_SINGULAR, stage="WITHIN_REGRESSION"
    ):
        FE(df, y="y", x=["x1", "x2", "x3"], effects=["entity"]).fit()


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_scale_variance_is_invariant_to_the_units(fe_dataset, cov_type):
    """変数間のスケールが極端に異なる設計行列（x1を`*1e6`、x2を`*1e-3`）でも失敗せず、
    単位を揃えたデータと同じ全体F統計量・p値になり、係数と標準誤差は列の倍率に従う
    （傾き係数の分散の比は1e18を超えるが、全体F検定は相関スケール化した部分行列で
    判定する。OLSの同名テストと同じ原理）。G=40>>q=2のため`test_cluster_count_at_most_slopes_raises_
    validation_error`（G<=q、`ValidationError`）とは別の経路の確認になる。
    """
    df = fe_dataset.with_columns(
        (pl.col("x1") * 1e6).alias("x1"), (pl.col("x2") * 1e-3).alias("x2")
    )
    options = FEOptions(
        cov_type=cov_type, cluster="entity" if cov_type == "cluster" else None
    )
    assert_unit_change_invariant(
        lambda d: FE(
            d, y="y", x=["x1", "x2"], effects=["entity"], options=options
        ).fit(),
        df,
        {"x1": 1e6, "x2": 1e-3},
        stats=("f_statistic", "f_p_value"),
    )


# ── 例外クラスの継承 ──────────────────────────────────────────────────


def test_validation_error_is_value_error():
    assert issubclass(ValidationError, ValueError)


def test_computation_error_is_runtime_error():
    assert issubclass(ComputationError, RuntimeError)
