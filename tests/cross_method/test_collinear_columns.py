"""設計行列が特異なとき、`DESIGN_MATRIX_SINGULAR`の`columns`が共線な列を報告するテスト。

報告するのは**1つの線形従属に関わる列**（設計の並び順で最初に従属になる列と、それを
表す前の列）で、どれを落とすかは決めない。従属が複数あっても最初の1組だけを報告する。
切片（`const`）も設計の列なので、関わる場合は含まれる。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _errors import raises_error
from econometricsmodels import (
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    ErrorCode,
    FEIVOptions,
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    MultinomialLogit,
    OLSOptions,
    OrderedLogit,
    OrderedProbit,
    Probit,
    REOptions,
    Tobit,
    WLSOptions,
)

N_ENTITIES = 12
N_PERIODS = 5
N = N_ENTITIES * N_PERIODS


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=N)
    x2 = rng.normal(size=N)
    x3 = rng.normal(size=N)
    z1 = rng.normal(size=N)
    z2 = rng.normal(size=N)
    endog = 0.8 * z1 + 0.5 * z2 + 0.3 * x1 + rng.normal(size=N)
    entity = np.repeat(np.arange(N_ENTITIES), N_PERIODS)
    # 個体ごとに一定の列（時間不変）。
    level = rng.normal(size=N_ENTITIES)[entity]
    y = 1.0 + x1 - 0.5 * x2 + 0.3 * level + rng.normal(size=N)
    d1 = (rng.uniform(size=N) < 0.5).astype(float)
    return pl.DataFrame(
        {
            "y": y,
            "y01": (y > np.median(y)).astype(float),
            "y_ord": np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75])) + 1,
            "y_pos": np.abs(y),
            "w": rng.uniform(0.5, 2.0, size=N),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x1_copy": x1,
            "x2_copy": x2,
            "combo": 2.0 * x1 - 3.0 * x2,
            "level": level,
            "level_copy": level,
            "const_col": np.ones(N),
            "x1_shift": x1 + 5.0,
            "x1_plus_level": x1 + level,
            "x1_plus_time": x1
            + 0.5 * np.tile(np.arange(N_PERIODS), N_ENTITIES),
            "年齢": x1,
            "年齢コピー": x1,
            "zeros": np.zeros(N),
            "d1": d1,
            "d2": 1.0 - d1,
            "z1": z1,
            "z1_copy": z1,
            "z2": z2,
            "endog": endog,
            "endog_copy": endog,
            "entity": entity,
            "time": np.tile(np.arange(N_PERIODS), N_ENTITIES),
        }
    )


def _ols(df, x, **opts):
    return OLS(df, "y", x, options=OLSOptions(**opts)).fit()


class TestLinearDesign:
    def test_duplicate_column_reports_the_pair(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            _ols(df, ["x1", "x1_copy"])

    def test_a_combination_reports_only_the_columns_it_involves(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x2", "combo"]
        ):
            _ols(df, ["x3", "x1", "x2", "combo"])

    def test_unrelated_columns_after_the_dependency_are_not_reported(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            _ols(df, ["x1", "x1_copy", "x3"])

    def test_only_the_first_of_several_dependencies_is_reported(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            _ols(df, ["x1", "x1_copy", "x2", "x2_copy"])

    def test_constant_column_is_reported_with_the_intercept(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["const", "const_col"]
        ):
            _ols(df, ["x1", "const_col"])

    def test_dummy_variable_trap_includes_the_intercept(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            columns=["const", "d1", "d2"],
        ):
            _ols(df, ["d1", "d2"])

    def test_two_constant_columns_without_an_intercept(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            columns=["const_col", "const_col2"],
        ):
            _ols(
                df.with_columns(pl.lit(3.0).alias("const_col2")),
                ["const_col", "const_col2"],
                include_intercept=False,
            )

    def test_all_zero_column_is_reported_on_its_own(self, df):
        with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["zeros"]):
            _ols(df, ["x1", "zeros"])

    def test_a_dependent_column_at_the_head_is_reported_with_the_columns_after_it(
        self, df
    ):
        # 「前の列で表せる最初の列」は`x2`なので、先頭の`combo`も含まれる。
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["combo", "x1", "x2"]
        ):
            _ols(df, ["combo", "x1", "x2"])

    def test_the_first_dependency_follows_the_design_order(self, df):
        # 先に完結するのは2列目と3列目の組。1列目の複製は最後。
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x2", "x2_copy"]
        ):
            _ols(df, ["x1", "x2", "x2_copy", "x1_copy"])

    def test_columns_are_reported_in_the_design_order(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1_copy", "x1"]
        ):
            _ols(df, ["x1_copy", "x1"])

    def test_an_unrelated_column_between_the_pair_is_not_reported(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            _ols(df, ["x1", "x3", "x1_copy"])

    def test_a_shifted_copy_is_collinear_with_the_intercept(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            columns=["const", "x1", "x1_shift"],
        ):
            _ols(df, ["x1", "x1_shift"])

    def test_non_ascii_column_names(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["年齢", "年齢コピー"]
        ):
            _ols(df, ["年齢", "年齢コピー"])

    def test_wls_reports_the_columns(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            WLS(df, "y", ["x1", "x1_copy"], "w", options=WLSOptions()).fit()

    def test_wls_reports_a_constant_column_with_the_intercept(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["const", "const_col"]
        ):
            WLS(df, "y", ["x1", "const_col"], "w", options=WLSOptions()).fit()


class TestDiagnosticAuxiliaryRegression:
    """事後診断の補助回帰は、補助回帰の定数と先に採用した列の線形結合で表せる列を、
    エラーにせず列順で除いて`dropped_terms`に返す（Rの`lm`のエイリアスと同じ向き）。"""

    def test_breusch_pagan_drops_the_dependent_variable(self, df):
        fitted = _ols(df, ["x3"])
        result = fitted.breusch_pagan_test(variables=["x1", "x2", "combo"])
        assert result.aux_terms == ["const", "x1", "x2"]
        assert result.dropped_terms == ["combo"]

    def test_white_drops_the_dependent_dummy(self, df):
        fitted = _ols(df, ["d1", "d2"], include_intercept=False)
        result = fitted.white_test()
        assert "d2" in result.dropped_terms
        assert result.df == len(result.aux_terms) - 1

    def test_dummy_trap_drops_the_last_dummy(self, df):
        fitted = _ols(df, ["x3"])
        result = fitted.breusch_pagan_test(variables=["d1", "d2"])
        assert result.aux_terms == ["const", "d1"]
        assert result.dropped_terms == ["d2"]


@pytest.mark.parametrize(
    "build",
    [
        lambda d, x: Logit(d, "y01", x),
        lambda d, x: Probit(d, "y01", x),
        lambda d, x: Tobit(d, "y_pos", x),
        lambda d, x: MultinomialLogit(d, "y_ord", x),
    ],
    ids=["Logit", "Probit", "Tobit", "MultinomialLogit"],
)
class TestNonlinearDesign:
    """Logit/Probit/Tobit/多項ロジットは列を標準化（切片ありでは平均も引く）してから最適化するが、
    共線な列の報告は標準化前の設計で行うので、線形の手法と同じ形になる。"""

    def test_duplicate_column_reports_the_pair(self, df, build):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            build(df, ["x1", "x1_copy"]).fit()

    def test_constant_column_is_reported_with_the_intercept(self, df, build):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["const", "const_col"]
        ):
            build(df, ["x1", "const_col"]).fit()

    def test_dummy_variable_trap_includes_the_intercept(self, df, build):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["const", "d1", "d2"]
        ):
            build(df, ["d1", "d2"]).fit()

    def test_all_zero_column_is_reported_on_its_own(self, df, build):
        with raises_error(ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["zeros"]):
            build(df, ["x1", "zeros"]).fit()

    def test_a_combination_reports_only_the_columns_it_involves(
        self, df, build
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x2", "combo"]
        ):
            build(df, ["x3", "x1", "x2", "combo"]).fit()


class TestIvDesign:
    def test_collinear_instruments_are_reported_in_the_first_stage(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            endog_name="endog",
            columns=["z1", "z1_copy"],
        ):
            IV(df, "y", ["x1"], ["endog"], ["z1", "z1_copy", "z2"]).fit()

    def test_duplicated_exogenous_columns_are_reported_in_the_first_stage(
        self, df
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            endog_name="endog",
            columns=["x1", "x1_copy"],
        ):
            IV(df, "y", ["x1", "x1_copy"], ["endog"], ["z1", "z2"]).fit()

    def test_gmm_reports_the_same_first_stage_columns(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            columns=["z1", "z1_copy"],
        ):
            IV(
                df,
                "y",
                ["x1"],
                ["endog"],
                ["z1", "z1_copy", "z2"],
                options=IVOptions(estimator="gmm"),
            ).fit()

    def test_a_constant_exogenous_column_is_reported_with_the_intercept(
        self, df
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            columns=["const", "const_col"],
        ):
            IV(df, "y", ["x1", "const_col"], ["endog"], ["z1", "z2"]).fit()

    def test_without_an_intercept_the_constant_is_not_reported(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            columns=["const_col", "const_col2"],
        ):
            IV(
                df.with_columns(pl.lit(3.0).alias("const_col2")),
                "y",
                ["const_col", "const_col2"],
                ["endog"],
                ["z1", "z2"],
                options=IVOptions(include_intercept=False),
            ).fit()

    def test_collinear_endogenous_variables_are_reported_in_the_second_stage(
        self, df
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="SECOND_STAGE",
            columns=["endog", "endog_copy"],
        ):
            IV(
                df, "y", ["x1"], ["endog", "endog_copy"], ["z1", "z2", "x2"]
            ).fit()


class TestFeIvDesign:
    """FE-2SLS・FE-GMMはIVと同じく、第一段階・第二段階の文脈つきで共線な列を報告する。"""

    @pytest.fixture(params=["2sls", "gmm"])
    def options(self, request):
        return FEIVOptions(estimator=request.param)

    def test_collinear_instruments_are_reported_in_the_first_stage(
        self, df, options
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            endog_name="endog",
            columns=["z1", "z1_copy"],
        ):
            FEIV(
                df,
                "y",
                ["x1"],
                ["endog"],
                ["z1", "z1_copy", "z2"],
                ["entity"],
                options=options,
            ).fit()

    def test_duplicated_exogenous_columns_are_reported_in_the_first_stage(
        self, df, options
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            endog_name="endog",
            columns=["x1", "x1_copy"],
        ):
            FEIV(
                df,
                "y",
                ["x1", "x1_copy"],
                ["endog"],
                ["z1", "z2"],
                ["entity"],
                options=options,
            ).fit()

    def test_collinear_endogenous_variables_are_reported_in_the_second_stage(
        self, df, options
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="SECOND_STAGE",
            columns=["endog", "endog_copy"],
        ):
            FEIV(
                df,
                "y",
                ["x1"],
                ["endog", "endog_copy"],
                ["z1", "z2", "x2"],
                ["entity"],
                options=options,
            ).fit()

    def test_columns_that_are_collinear_only_after_demeaning(
        self, df, options
    ):
        # `x1_plus_level`は`x1`との差が個体ごとに一定なので、個体内変換後に同一になる。
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            endog_name="endog",
            columns=["x1", "x1_plus_level"],
        ):
            FEIV(
                df,
                "y",
                ["x1", "x1_plus_level"],
                ["endog"],
                ["z1", "z2"],
                ["entity"],
                options=options,
            ).fit()

    def test_columns_that_are_collinear_only_after_two_way_demeaning(
        self, df, options
    ):
        # `x1_plus_time`は`x1`との差が時点ごとに一定なので、2-wayの変換後に同一になる。
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="FIRST_STAGE",
            endog_name="endog",
            columns=["x1", "x1_plus_time"],
        ):
            FEIV(
                df,
                "y",
                ["x1", "x1_plus_time"],
                ["endog"],
                ["z1", "z2"],
                ["entity", "time"],
                options=options,
            ).fit()


class TestPanelDesign:
    def test_fe_reports_the_columns_of_the_within_regression(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="WITHIN_REGRESSION",
            columns=["x1", "x1_copy"],
        ):
            FE(df, "y", ["x1", "x1_copy"], ["entity"]).fit()

    def test_re_reports_a_duplicate_in_the_variance_component_regression(
        self, df
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
            columns=["x1", "x1_copy"],
        ):
            RE(df, "y", ["x1", "x1_copy"], ["entity"]).fit()

    def test_re_reports_time_invariant_duplicates_in_the_final_regression(
        self, df
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="QUASI_DEMEANED_REGRESSION",
            columns=["level", "level_copy"],
        ):
            RE(df, "y", ["x1", "level", "level_copy"], ["entity"]).fit()

    def test_re_reports_time_invariant_duplicates_in_the_pooled_regression(
        self, df
    ):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="POOLED_REGRESSION",
            columns=["level", "level_copy"],
        ):
            RE(
                df,
                "y",
                ["x1", "level", "level_copy"],
                ["entity"],
                options=REOptions(variance_method="wallace_hussain"),
            ).fit()

    def test_fe_reports_columns_that_are_collinear_only_after_demeaning(
        self, df
    ):
        # `x1_plus_level`は`x1`との差が個体ごとに一定なので、個体内変換後に同一になる。
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="WITHIN_REGRESSION",
            columns=["x1", "x1_plus_level"],
        ):
            FE(df, "y", ["x1", "x1_plus_level"], ["entity"]).fit()

    def test_re_amemiya_reports_the_variance_component_regression(self, df):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
            columns=["x1", "x1_copy"],
        ):
            RE(
                df,
                "y",
                ["x1", "x1_copy"],
                ["entity"],
                options=REOptions(variance_method="amemiya"),
            ).fit()


@pytest.mark.parametrize(
    "model", [OrderedLogit, OrderedProbit], ids=lambda m: m.__name__
)
class TestOrderedDesign:
    """順序モデルは閾値が切片の役割をするので、共線な列の報告に暗黙の切片（`const`）を
    含めない。定数の列は特異行列ではなく`REGRESSOR_CONSTANT_WITH_CUTPOINTS`で先に弾く。"""

    @pytest.fixture
    def fit(self, df, model):
        return lambda x: model(df, y="y_ord", x=x).fit()

    def test_duplicate_column_reports_the_pair(self, fit):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_copy"]
        ):
            fit(["x1", "x1_copy"])

    def test_constant_column_is_rejected_before_the_rank_check(self, fit):
        with raises_error(
            ErrorCode.REGRESSOR_CONSTANT_WITH_CUTPOINTS,
            argument="x",
            data_argument="data",
            columns=["const_col", "zeros"],
        ):
            fit(["x1", "const_col", "zeros"])

    def test_dummy_variable_trap_reports_the_dummies_only(self, fit):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["d1", "d2"]
        ):
            fit(["d1", "d2"])

    def test_column_shifted_by_a_constant_reports_the_pair(self, fit):
        """平行移動した列は暗黙の切片を介して共線（報告には切片を含めない）。"""
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x1_shift"]
        ):
            fit(["x1", "x1_shift"])

    def test_a_combination_reports_only_the_columns_it_involves(self, fit):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=["x1", "x2", "combo"]
        ):
            fit(["x3", "x1", "x2", "combo"])


@pytest.mark.parametrize("estimator", ["two_step", "mle"])
class TestHeckmanDesign:
    """Heckmanは方程式ごとに設計行列を持つので、共線な列と`stage`（どちらの式か）を報告する。
    調べる順は選択式 → アウトカム式。"""

    @pytest.fixture
    def fit(self, df, estimator):
        data = df.with_columns(
            s=pl.col("y01") == 1,
            # 選択された行でだけ`x1`と同じ列。
            x1_on_selected=pl.when(pl.col("y01") == 1)
            .then(pl.col("x1"))
            .otherwise(pl.col("x2")),
        ).with_columns(y=pl.when(pl.col("s")).then(pl.col("y")))
        return lambda x, x_select: Heckman(
            data,
            "y",
            x,
            "s",
            x_select,
            options=HeckmanOptions(estimator=estimator),
        ).fit()

    @pytest.mark.parametrize(
        ("columns", "reported"),
        [
            (["x1", "x1_copy"], ["x1", "x1_copy"]),
            (["x1", "const_col"], ["const", "const_col"]),
            (["x1", "zeros"], ["zeros"]),
            (["d1", "d2"], ["const", "d1", "d2"]),
            (["x1", "x2", "combo"], ["x1", "x2", "combo"]),
            (["x1", "x1_shift"], ["const", "x1", "x1_shift"]),
        ],
        ids=["duplicate", "constant", "zero", "dummy_trap", "combo", "shift"],
    )
    @pytest.mark.parametrize(
        "stage", ["OUTCOME_EQUATION", "SELECTION_EQUATION"]
    )
    def test_collinear_columns_of_either_equation(
        self, fit, stage, columns, reported
    ):
        # 除外制約（`x_select`に`x`に無い列がある）を保つ。
        x, x_select = (
            (columns, ["z1"])
            if stage == "OUTCOME_EQUATION"
            else (["x3"], columns)
        )
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR, columns=reported, stage=stage
        ):
            fit(x, x_select)

    def test_columns_collinear_only_on_the_selected_rows(self, fit):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            columns=["x1", "x1_on_selected"],
            stage="OUTCOME_EQUATION",
        ):
            fit(["x1", "x1_on_selected"], ["z1"])

    def test_the_selection_equation_is_reported_first(self, fit):
        with raises_error(
            ErrorCode.DESIGN_MATRIX_SINGULAR,
            columns=["z1", "z1_copy"],
            stage="SELECTION_EQUATION",
        ):
            fit(["x1", "x1_copy"], ["z1", "z1_copy"])
