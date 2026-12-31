"""OLS の Breusch-Pagan 検定（`OLSResults.breusch_pagan_test()`）のテスト。

役割分担（`test_ols_{api,validation,reference,crosscheck}.py`の4分割と同じ区分を、
診断検定1つを1ファイルにまとめて持つ）:

- 構造・オプション反映（`statistic`の選択・`variables`の既定と明示・`aux_terms`/
  `dropped_terms`・`include_intercept=False`・`cov_type`非依存・スケール不変・結果型）
- `TypeError`/`ValidationError`/`ComputationError`パス
- 主リファレンス（statsmodels `het_breuschpagan(robust=True)`、`ols_breusch_pagan.json`）
  との数値照合。教科書（Wooldridge 例8.4）の公表値とも照合する
- 独立実装（R `lmtest::bptest`＋同じ補助回帰のlm、`ols_breusch_pagan_crosscheck.json`）との
  クロスチェック

補助回帰の変数`Z`はモデルの説明変数（既定）に限らず、モデルの一部・モデルに入っていない列でもよい。
`Z`に入った定数列・重複列を除いてランクに基づく自由度を使う挙動は、合成データで
statsmodels（除いた後の列を渡す）・R（そのまま渡す）の両方と照合する。
"""

from __future__ import annotations

import dataclasses
import json
from functools import partial

import _error_expectations as msgs
import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import assert_argument_case_insensitive, assert_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _error_expectations import escaped, fully_qualified_type_name
from _errors import approx_param, raises_error
from _helpers import (
    CASE_SPELLINGS,
    ROW_TIME,
    with_cluster_groups,
    with_row_time,
    wooldridge_loader,
)
from _tolerances import TOLERANCES
from econometricsmodels import (
    OLS,
    BreuschPaganTestResult,
    DiagnosticResult,
    ErrorCode,
    OLSOptions,
)
from statsmodels.stats.diagnostic import het_breuschpagan

from benchmark.linear.constants import (
    BP_SYNTHETIC_CASES,
    BP_WOOLDRIDGE_CASES,
)
from benchmark.linear.datasets import resolve_bp_case

REF_RTOL = TOLERANCES["ols_breusch_pagan_reference"]["rtol"]
REF_ATOL = TOLERANCES["ols_breusch_pagan_reference"]["atol"]
REF_ATOL_P = TOLERANCES["ols_breusch_pagan_reference"]["atol_p_value"]
CC_RTOL = TOLERANCES["ols_breusch_pagan_crosscheck"]["rtol_strict"]
CC_ATOL = TOLERANCES["ols_breusch_pagan_crosscheck"]["atol"]
CC_ATOL_P = TOLERANCES["ols_breusch_pagan_crosscheck"]["atol_p_value"]

# 統計量は絶対誤差フロアを併用し、p値は相対誤差のみで比較する（裾のp値を検証するため）。
_ref_close = partial(assert_close, rtol=REF_RTOL, atol=REF_ATOL)
_ref_close_p = partial(assert_close, rtol=REF_RTOL, atol=REF_ATOL_P)
_cc_close = partial(assert_close, rtol=CC_RTOL, atol=CC_ATOL)
_cc_close_p = partial(assert_close, rtol=CC_RTOL, atol=CC_ATOL_P)

# 教科書の公表値（Wooldridge, Introductory Econometrics, 例8.4）。小数2桁の丸めなので
# 絶対誤差（`TOLERANCES["ols_breusch_pagan"]["atol_textbook"]`）で比較する。
TEXTBOOK_HPRICE1 = {
    "hprice1": {"lm": 14.09, "f": 5.34},
    "hprice1_log": {"lm": 4.22, "f": 1.41},
}

# 合成データのケースのうち、補助回帰から除かれる変数が決まっているもの。
SYNTHETIC_EXPECTED_DROPPED = {
    "baseline_constant_and_duplicate": ["one", "x1_copy"],
    "baseline_near_dependent": ["x1_near"],
}


def _synthetic(scenario: str) -> tuple[pl.DataFrame, list[str]]:
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    return df, [c for c in df.columns if c not in ("y", "weight")]


def _parse_formula(formula: str) -> tuple[str, list[str]]:
    lhs, rhs = formula.split("~")
    return lhs.strip(), [t.strip() for t in rhs.split("+")]


def _fit_synthetic_case(name: str):
    """ケース定義どおりに当てはめた結果と、`breusch_pagan_test`に渡す`variables`。"""
    case = BP_SYNTHETIC_CASES[name]
    df, _ = _synthetic(case["scenario"])
    df, x_cols, variables = resolve_bp_case(case, df)
    options = OLSOptions(include_intercept=case.get("include_intercept", True))
    return OLS(df, y="y", x=x_cols, options=options).fit(), variables


def _fit_wooldridge_case(name: str, load_wooldridge):
    case = BP_WOOLDRIDGE_CASES[name]
    y, x_cols = _parse_formula(case["formula"])
    fitted = OLS(load_wooldridge(case["dataset"]), y=y, x=x_cols).fit()
    return fitted, case.get("variables")


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads((BENCHMARKS_DIR / "ols_breusch_pagan.json").read_text())


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return json.loads(
        (BENCHMARKS_DIR / "ols_breusch_pagan_crosscheck.json").read_text()
    )


@pytest.fixture(scope="module")
def load_wooldridge():
    return wooldridge_loader()


@pytest.fixture
def baseline() -> OLS:
    df, x_cols = _synthetic("baseline")
    return OLS(df, y="y", x=x_cols)


# ── 構造・オプション反映 ────────────────────────────────────────────


def test_default_returns_lm_version_with_chi2_distribution(baseline):
    res = baseline.fit().breusch_pagan_test()

    assert isinstance(res, BreuschPaganTestResult)
    assert isinstance(res, DiagnosticResult)
    assert res.distribution == "chi2"
    assert res.df_denom is None
    assert res.df == 3
    assert 0.0 <= res.p_value <= 1.0


def test_f_version_has_f_distribution_and_denominator_degrees_of_freedom(
    baseline,
):
    fitted = baseline.fit()
    res = fitted.breusch_pagan_test(statistic="f")

    assert res.distribution == "f"
    assert res.df == 3
    assert res.df_denom == fitted.n_obs - res.df - 1
    assert 0.0 <= res.p_value <= 1.0


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("statistic", ["lm", "f"])
def test_statistic_argument_is_case_insensitive(baseline, statistic, spelling):
    fitted = baseline.fit()
    assert_argument_case_insensitive(
        lambda label: fitted.breusch_pagan_test(statistic=label),
        statistic,
        spelling,
    )


def test_statistic_can_be_given_as_the_second_positional_argument(baseline):
    fitted = baseline.fit()
    assert fitted.breusch_pagan_test(
        variables=None, statistic="f"
    ) == fitted.breusch_pagan_test(statistic="f")


def test_studentize_defaults_to_true(baseline):
    fitted = baseline.fit()
    assert fitted.breusch_pagan_test() == fitted.breusch_pagan_test(
        studentize=True
    )


def test_studentize_false_changes_only_the_lm_statistic(baseline):
    """元のBreusch-Pagan版（`ESS / 2`）はLM統計量だけが変わる。F版・自由度・補助回帰の項は
    `studentize`に依らない。"""
    fitted = baseline.fit()
    koenker = fitted.breusch_pagan_test()
    original = fitted.breusch_pagan_test(studentize=False)

    assert original.distribution == "chi2"
    assert original.df_denom is None
    assert original.df == koenker.df
    assert original.aux_terms == koenker.aux_terms
    assert original.dropped_terms == koenker.dropped_terms
    assert original.statistic != koenker.statistic
    assert original.p_value != koenker.p_value
    assert 0.0 <= original.p_value <= 1.0

    f_koenker = fitted.breusch_pagan_test(statistic="f")
    f_original = fitted.breusch_pagan_test(statistic="f", studentize=False)
    assert f_original == f_koenker


def test_studentize_false_matches_half_the_explained_sum_of_squares(baseline):
    """`LM = ESS / 2`を、`u^2 / mean(u^2)`の補助回帰から独立に組み立てる
    （statsmodels・Rとの照合とは別の、定義そのものの確認）。"""
    fitted = baseline.fit()
    df, x_cols = _synthetic("baseline")
    resid = fitted.residuals.to_numpy()
    y_aux = resid**2 / np.mean(resid**2)
    exog = sm.add_constant(df.select(x_cols).to_numpy())
    aux = sm.OLS(y_aux, exog).fit()

    res = fitted.breusch_pagan_test(studentize=False)
    _ref_close(res.statistic, aux.ess / 2.0, "ess/2")


@pytest.mark.parametrize("scale", [1e-4, 1e4])
def test_studentize_false_is_invariant_to_the_scale_of_y(scale):
    """`u`を定数倍しても`u^2 / mean(u^2)`は変わらないので、LM統計量も変わらない。"""
    df, x_cols = _synthetic("baseline")
    base = OLS(df, y="y", x=x_cols).fit()
    rescaled = OLS(df.with_columns(pl.col("y") * scale), y="y", x=x_cols).fit()

    _ref_close(
        rescaled.breusch_pagan_test(studentize=False).statistic,
        base.breusch_pagan_test(studentize=False).statistic,
        "scale",
    )


def test_variables_default_to_the_model_independent_variables(baseline):
    fitted = baseline.fit()
    default = fitted.breusch_pagan_test()

    assert default.aux_terms == ["const", "x1", "x2", "x3"]
    assert default.dropped_terms == []
    assert default.df == len(default.aux_terms) - 1
    assert fitted.breusch_pagan_test(variables=["x1", "x2", "x3"]) == default
    assert fitted.breusch_pagan_test(variables=None) == default


def test_explicit_variables_define_the_auxiliary_regression(baseline):
    res = baseline.fit().breusch_pagan_test(variables=["x2", "x1"])

    assert res.aux_terms == ["const", "x2", "x1"]
    assert res.df == 2


def test_variables_may_be_columns_that_are_not_in_the_model():
    df, _ = _synthetic("baseline")
    fitted = OLS(df, y="y", x=["x1"]).fit()
    res = fitted.breusch_pagan_test(variables=["x2", "x3"])

    assert res.aux_terms == ["const", "x2", "x3"]
    assert res.df == 2
    assert res != fitted.breusch_pagan_test()


def test_variables_may_include_the_dependent_variable(baseline):
    """`y`を指定しても拒否しない（`y`に依存する分散は意味のあるケースがある）。"""
    res = baseline.fit().breusch_pagan_test(variables=["y"])
    assert res.aux_terms == ["const", "y"]
    assert res.df == 1


def test_boolean_and_integer_variables_are_accepted():
    df, _ = _synthetic("baseline")
    df = df.with_columns(
        (pl.col("x3") > 0).alias("flag"),
        (pl.col("x3") > 0).cast(pl.Float64).alias("flag_f"),
        (pl.col("x3") > 0).cast(pl.Int64).alias("flag_int"),
    )
    fitted = OLS(df, y="y", x=["x1"]).fit()

    flag = fitted.breusch_pagan_test(variables=["flag"])
    assert flag.aux_terms == ["const", "flag"]
    assert (
        flag.statistic
        == fitted.breusch_pagan_test(variables=["flag_f"]).statistic
    )
    assert (
        fitted.breusch_pagan_test(variables=["flag_int"]).statistic
        == flag.statistic
    )


def test_lm_and_f_versions_report_the_same_terms(baseline):
    fitted = baseline.fit()
    lm, f = (
        fitted.breusch_pagan_test(),
        fitted.breusch_pagan_test(statistic="f"),
    )
    assert lm.aux_terms == f.aux_terms
    assert lm.dropped_terms == f.dropped_terms
    assert lm.df == f.df


def test_aux_regression_has_a_constant_without_an_intercept_in_the_model():
    """`include_intercept=False`でも補助回帰には定数を含める（`aux_terms`の
    先頭は常に`"const"`）。"""
    df, x_cols = _synthetic("baseline")
    options = OLSOptions(include_intercept=False)
    res = OLS(df, y="y", x=x_cols, options=options).fit().breusch_pagan_test()

    assert res.aux_terms == ["const", "x1", "x2", "x3"]
    assert res.df == 3


def test_constant_and_duplicate_variables_are_dropped():
    """定数列と、先に指定した列と同一の列は補助回帰から除き、自由度は残った列数で数える。"""
    fitted, variables = _fit_synthetic_case("baseline_constant_and_duplicate")
    res = fitted.breusch_pagan_test(variables=variables)

    assert res.aux_terms == ["const", "x1", "x2"]
    assert res.dropped_terms == ["one", "x1_copy"]
    assert res.df == 2
    # 除いた後の変数を直接指定した結果と一致する。
    assert res == dataclasses.replace(
        fitted.breusch_pagan_test(variables=["x1", "x2"]),
        dropped_terms=["one", "x1_copy"],
    )


def test_result_does_not_depend_on_cov_type(baseline):
    """Breusch-Pagan検定は古典的な等分散を仮定する補助回帰のLM検定で、
    `cov_type`に依存しない。"""
    df, x_cols = _synthetic("baseline")
    classical = baseline.fit().breusch_pagan_test()
    robust = (
        OLS(df, y="y", x=x_cols, options=OLSOptions(cov_type="hc1"))
        .fit()
        .breusch_pagan_test()
    )
    assert robust == classical


@pytest.mark.parametrize(
    "cov_type", ["hc0", "hc1", "hc2", "hc3", "hac", "cluster"]
)
def test_result_does_not_depend_on_any_cov_type(cov_type):
    """`hac`（時間列）・`cluster`（クラスター列）のように追加の列引数を持つ`cov_type`でも、
    説明変数の再抽出が崩れず結果が変わらない。"""
    df, x_cols = _synthetic("baseline")
    df = with_cluster_groups(with_row_time(df), 10)
    kwargs = {
        "hac": {"hac_bandwidth": 1, "hac_time": ROW_TIME},
        "cluster": {"cluster": "cluster_group"},
    }.get(cov_type, {})

    classical = OLS(df, y="y", x=x_cols).fit().breusch_pagan_test()
    res = (
        OLS(
            df,
            y="y",
            x=x_cols,
            options=OLSOptions(cov_type=cov_type, **kwargs),
        )
        .fit()
        .breusch_pagan_test()
    )
    assert res == classical


def test_result_is_invariant_to_scale_and_location_of_the_variables():
    """補助回帰の`R²`はスケール・平行移動で変わらない。平均が標準偏差より桁違いに
    大きい変数（賃金・人口等）でも失敗せず同じ結果になる。"""
    df, x_cols = _synthetic("baseline")
    base = OLS(df, y="y", x=x_cols).fit().breusch_pagan_test()

    shifted = df.with_columns(
        (pl.col("x1") * 1.0e3 + 5.0e3).alias("x1"),
        (pl.col("x2") * 10.0 + 4.0e4).alias("x2"),
    )
    res = OLS(shifted, y="y", x=x_cols).fit().breusch_pagan_test()

    assert res.df == base.df
    _cc_close(res.statistic, base.statistic, "statistic")
    # 残差自体が丸め誤差の分だけ変わるため、p値は統計量より緩く比較する。
    assert_close(
        res.p_value,
        base.p_value,
        "p_value",
        rtol=TOLERANCES["ols_breusch_pagan"]["rtol_invariance_p_value"],
        atol=0.0,
    )


def test_result_is_invariant_to_variable_order_and_scale_of_y(baseline):
    df, x_cols = _synthetic("baseline")
    fitted = baseline.fit()
    base = fitted.breusch_pagan_test()

    reordered = fitted.breusch_pagan_test(variables=list(reversed(x_cols)))
    assert reordered.df == base.df
    _cc_close(reordered.statistic, base.statistic, "reordered/statistic")
    assert reordered.aux_terms[1:] == list(reversed(x_cols))

    scaled_y = df.with_columns((pl.col("y") * 1.0e4).alias("y"))
    res = OLS(scaled_y, y="y", x=x_cols).fit().breusch_pagan_test()
    _cc_close(res.statistic, base.statistic, "scaled_y/statistic")


def test_to_dict_is_json_ready(baseline):
    res = baseline.fit().breusch_pagan_test(statistic="f")
    as_dict = res.to_dict()

    assert set(as_dict) == {
        "statistic",
        "p_value",
        "df",
        "df_denom",
        "distribution",
        "aux_terms",
        "dropped_terms",
    }
    assert json.loads(json.dumps(as_dict)) == as_dict


def test_result_is_frozen(baseline):
    res = baseline.fit().breusch_pagan_test()
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.p_value = 0.0  # type: ignore[misc]


def test_breusch_pagan_test_is_not_computed_by_fit(baseline):
    """事後診断は`fit()`では計算しない。結果の公開属性に検定の値（プロパティ）は無く、
    `breusch_pagan_test`というメソッドだけがある。"""
    fitted = baseline.fit()
    assert [n for n in dir(fitted) if "pagan" in n] == ["breusch_pagan_test"]
    assert callable(fitted.breusch_pagan_test)


def test_regressor_named_const_gets_an_unambiguous_first_constant():
    """`x`に`"const"`という名前の列（定数ではない）があると`aux_terms`に`"const"`が
    2つ現れるが、先頭が補助回帰の定数である。"""
    df, _ = _synthetic("baseline")
    df = df.rename({"x1": "const"})
    options = OLSOptions(include_intercept=False)
    fitted = OLS(df, y="y", x=["const", "x2"], options=options).fit()
    res = fitted.breusch_pagan_test()

    assert res.aux_terms == ["const", "const", "x2"]


# ── TypeError / ValidationError ─────────────────────────────────────


@pytest.mark.parametrize(
    "variables", ["x1", ("x1", "x2"), {"x1"}, 1, pl.Series(["x1"])]
)
def test_variables_that_is_not_a_list_raises_type_error(baseline, variables):
    """型違いは`ValidationError`ではなく組み込みの`TypeError`
    （`docs/guide/validation.md`の分担）。"""
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.VARIABLES_NOT_A_LIST,
            type_name=fully_qualified_type_name(variables),
        ),
    ):
        baseline.fit().breusch_pagan_test(variables=variables)


def test_variables_element_that_is_not_a_str_raises_type_error(baseline):
    with pytest.raises(
        TypeError,
        match=escaped(
            msgs.VARIABLES_ELEMENT_NOT_STR, index=1, type_name="int"
        ),
    ):
        baseline.fit().breusch_pagan_test(variables=["x1", 2])


def test_non_string_statistic_raises_type_error(baseline):
    with pytest.raises(TypeError):
        baseline.fit().breusch_pagan_test(statistic=1)  # type: ignore[arg-type]


def test_none_statistic_raises_type_error(baseline):
    """`statistic`に`None`は渡せない（既定は`"lm"`。`variables`と違い`None`は無効）。"""
    with pytest.raises(TypeError):
        baseline.fit().breusch_pagan_test(statistic=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("studentize", [1, 0, "yes", None, 1.0])
def test_non_bool_studentize_raises_type_error(baseline, studentize):
    with pytest.raises(TypeError, match="studentize"):
        baseline.fit().breusch_pagan_test(studentize=studentize)  # type: ignore[arg-type]


def test_studentize_cannot_be_given_as_a_positional_argument(baseline):
    with pytest.raises(TypeError):
        baseline.fit().breusch_pagan_test(None, "lm", False)  # type: ignore[misc]


def test_unknown_statistic_raises_validation_error(baseline):
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="statistic",
        value="chi2",
        allowed=msgs.ALLOWED_DIAGNOSTIC_STATISTICS,
    ):
        baseline.fit().breusch_pagan_test(statistic="chi2")


def test_empty_variables_raises_validation_error(baseline):
    with raises_error(ErrorCode.ROLE_EMPTY, argument="variables"):
        baseline.fit().breusch_pagan_test(variables=[])


def test_all_constant_variables_raise_validation_error():
    """全ての`variables`が定数かは列の統計量だけで決まるので`ValidationError`
    （`RuntimeError`ではなく`ValueError`の系統）。空の`variables`と同じ側。"""
    df, _ = _synthetic("baseline")
    df = df.with_columns(pl.lit(3.0).alias("c"))
    fitted = OLS(df, y="y", x=["x1"]).fit()

    with raises_error(
        ErrorCode.DIAGNOSTIC_VARIABLES_CONSTANT, test="BREUSCH_PAGAN"
    ) as info:
        fitted.breusch_pagan_test(variables=["c"])
    assert isinstance(info.value, ValueError)
    assert not isinstance(info.value, RuntimeError)


def test_constant_variables_with_different_values_raise_validation_error():
    """値の異なる定数列が複数あっても、2本目は重複ではなく定数として落ちる。"""
    df, _ = _synthetic("baseline")
    df = df.with_columns(pl.lit(3.0).alias("c1"), pl.lit(5.0).alias("c2"))
    fitted = OLS(df, y="y", x=["x1"]).fit()

    with raises_error(
        ErrorCode.DIAGNOSTIC_VARIABLES_CONSTANT, test="BREUSCH_PAGAN"
    ):
        fitted.breusch_pagan_test(variables=["c1", "c2"])


def test_duplicate_variables_raise_validation_error(baseline):
    with raises_error(
        ErrorCode.ROLE_DUPLICATE_COLUMN, column="x1", argument="variables"
    ):
        baseline.fit().breusch_pagan_test(variables=["x1", "x2", "x1"])


def test_missing_column_raises_validation_error(baseline):
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND,
        column="nope",
        argument="variables",
        data_argument="data",
    ):
        baseline.fit().breusch_pagan_test(variables=["x1", "nope"])


def test_variable_with_an_unsupported_dtype_raises_validation_error():
    df, _ = _synthetic("baseline")
    df = df.with_columns(pl.lit("a").alias("label"))
    fitted = OLS(df, y="y", x=["x1"]).fit()

    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        column="label",
        dtype="String",
        argument="variables",
        data_argument="data",
    ):
        fitted.breusch_pagan_test(variables=["label"])


def test_variable_with_missing_values_raises_validation_error():
    """モデルに入れていない列の欠損値も自動除外せず拒否する（欠損値方針は`fit()`と同じ）。
    当てはめは`z`を使わないので通り、`Z`に使うとき初めて拒否される。"""
    df, _ = _synthetic("baseline")
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(None)
        .otherwise(pl.col("x2"))
        .alias("z")
    )
    fitted = OLS(df, y="y", x=["x1"]).fit()

    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL,
        column="z",
        count=1,
        argument="variables",
        data_argument="data",
    ):
        fitted.breusch_pagan_test(variables=["z"])


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=str)
def test_variable_with_non_finite_values_raises_validation_error(value):
    df, _ = _synthetic("baseline")
    bad = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 2)
        .then(value)
        .otherwise(pl.col("x2"))
        .alias("z")
    )
    # 当てはめは`z`を使わないので通る。`Z`に使うとき初めて拒否される。
    fitted = OLS(bad, y="y", x=["x1"]).fit()

    with raises_error(
        ErrorCode.COLUMN_NON_FINITE,
        column="z",
        value=approx_param(value),
        row=2,
        argument="variables",
        data_argument="data",
    ):
        fitted.breusch_pagan_test(variables=["z"])


def test_too_few_observations_for_the_auxiliary_regression_raises():
    """`n = q + 1`（定数込みの列数と同数）は拒否される。`n = q + 2`は成功する
    （`test_smallest_sample_matches_statsmodels`）。境界の`<=`/`<`の取り違えを
    検出するための組。"""
    rng = np.random.default_rng(11)
    n = 3
    x1, x2 = rng.normal(size=(2, n))
    y = 1.0 + x1 + rng.normal(size=n)
    fitted = OLS(
        pl.DataFrame({"y": y, "x1": x1, "x2": x2}), y="y", x=["x1"]
    ).fit()

    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS_FOR_DIAGNOSTIC,
        test="BREUSCH_PAGAN",
        n_obs=3,
        n_params=3,
        min_obs=4,
    ):
        fitted.breusch_pagan_test(variables=["x1", "x2"])


def test_sample_size_is_checked_against_the_variables_that_remain_after_dropping():
    """名目の補助回帰は定数込み4列（n=4では足りない）だが、定数列を除くと3列でn=4は
    足りる。メッセージの`k`も除外後の列数。"""
    x1 = [0.5, 1.2, -0.3, 2.1]
    y = [1.1, 2.9, 0.4, 5.2]
    df = pl.DataFrame(
        {"y": y, "x1": x1, "x2": [0.3, -1.0, 0.8, 0.1], "one": [1.0] * 4}
    )
    fitted = OLS(df, y="y", x=["x1"]).fit()

    ok = fitted.breusch_pagan_test(
        variables=["one", "x1", "x2"], statistic="f"
    )
    assert ok.df == 2
    assert ok.df_denom == 1

    with raises_error(
        ErrorCode.INSUFFICIENT_OBSERVATIONS_FOR_DIAGNOSTIC,
        test="BREUSCH_PAGAN",
        n_obs=3,
        n_params=3,
        min_obs=4,
    ):
        OLS(df.head(3), y="y", x=["x1"]).fit().breusch_pagan_test(
            variables=["one", "x1", "x2"]
        )


# ── ComputationError ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "scale", [1e200, 1e-200], ids=["too_large", "too_small"]
)
def test_variable_outside_the_magnitude_window_is_rejected(scale):
    """検定に使う列も、`fit()`の列と同じ大きさの窓の外なら、上側も下側も`ValidationError`
    （標準化で分散が溢れる・潰れる前に、列そのものを拒否する）。同じ大きさの定数列も同じ。"""
    rng = np.random.default_rng(1)
    n = 60
    x = rng.normal(size=n)
    df = pl.DataFrame(
        {
            "y": 1.0 + x + rng.normal(size=n),
            "x": x,
            "scaled": x * scale,
            "scaled_const": np.full(n, scale),
        }
    )
    fitted = OLS(df, y="y", x=["x"]).fit()

    for column in ("scaled", "scaled_const"):
        with raises_error(
            ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE,
            column=column,
            argument="variables",
            data_argument="data",
        ):
            fitted.breusch_pagan_test(variables=[column])


def test_auxiliary_regression_that_fits_exactly_raises_computation_error():
    """`variables`に残差の二乗そのものを渡すと補助回帰は完全適合（`R²=1`）になり、
    検定統計量が定義できない。"""
    df, _ = _synthetic("baseline")
    fitted = OLS(df, y="y", x=["x1"]).fit()
    augmented = fitted.augment(new_data=df)
    residual = (augmented["y"] - augmented["predicted"]).to_numpy()
    df = df.with_columns(pl.Series("e2", residual**2))
    fitted = OLS(df, y="y", x=["x1"]).fit()

    with raises_error(
        ErrorCode.DIAGNOSTIC_STATISTIC_UNDEFINED, test="BREUSCH_PAGAN"
    ):
        fitted.breusch_pagan_test(variables=["e2"])


def test_collinear_but_not_identical_variables_are_dropped():
    """定数と完全に同一な列に加え、`2 * x1`のように同一ではない共線列も、列順で後ろの
    ものを除いて続行する（`dropped_terms`に載る。`x1`だけの検定と同じ結果）。"""
    df, _ = _synthetic("baseline")
    df = df.with_columns((pl.col("x1") * 2.0).alias("x1_double"))
    fitted = OLS(df, y="y", x=["x1"]).fit()

    result = fitted.breusch_pagan_test(variables=["x1", "x1_double"])
    only_x1 = fitted.breusch_pagan_test(variables=["x1"])

    assert result.aux_terms == ["const", "x1"]
    assert result.dropped_terms == ["x1_double"]
    assert result.df == 1
    _ref_close(result.statistic, only_x1.statistic, "lm")


def test_columns_just_above_the_tolerance_are_kept_and_can_still_fail():
    """共通の列に相対1.5e-7の変動を足した60列は、どれも先の列の線形結合とみなす許容誤差
    （1e-7）を超えるので除かれない。まとまると列を単位ノルムに揃えた条件数が上限を超え、
    補助回帰の失敗（`ComputationError`）になる。従属列の除外は、条件数の上限を必ず通すものではない。"""
    rng = np.random.default_rng(4)
    n = 400
    base = rng.normal(size=n)
    columns = {f"v{i}": base + 1.5e-7 * rng.normal(size=n) for i in range(60)}
    df = pl.DataFrame(
        {"y": rng.normal(size=n), "x": rng.normal(size=n), **columns}
    )
    fitted = OLS(df, y="y", x=["x"]).fit()

    with raises_error(
        ErrorCode.MATRIX_NEAR_SINGULAR,
        stage="DIAGNOSTIC_AUXILIARY_REGRESSION",
        test="BREUSCH_PAGAN",
    ):
        fitted.breusch_pagan_test(variables=list(columns))


def test_full_set_of_dummies_drops_the_dependent_dummy():
    """全カテゴリのダミー（和が定数列）を`Z`にすると補助回帰の定数と共線になる。
    列順で後ろのダミー（`d3`）を除いて続行する（`white_test()`と同じ扱い）。"""
    rng = np.random.default_rng(5)
    n = 90
    group = np.arange(n) % 3
    df = pl.DataFrame(
        {
            "y": rng.normal(size=n) + group,
            "x1": rng.normal(size=n),
            "d1": (group == 0).astype(float),
            "d2": (group == 1).astype(float),
            "d3": (group == 2).astype(float),
        }
    )
    fitted = OLS(df, y="y", x=["x1"]).fit()

    result = fitted.breusch_pagan_test(variables=["d1", "d2", "d3"])

    assert result.aux_terms == ["const", "d1", "d2"]
    assert result.dropped_terms == ["d3"]
    assert result.df == 2


# ── 主リファレンス（statsmodels `het_breuschpagan`）との数値照合 ───────


def _check_against(fitted, variables, ref: dict, label: str) -> None:
    lm = fitted.breusch_pagan_test(variables=variables, statistic="lm")
    f = fitted.breusch_pagan_test(variables=variables, statistic="f")

    _ref_close(lm.statistic, ref["lm"], f"{label}/lm")
    _ref_close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p_value")
    _ref_close(f.statistic, ref["f"], f"{label}/f")
    _ref_close_p(f.p_value, ref["f_p_value"], f"{label}/f_p_value")
    assert lm.df == ref["df"], f"{label}/df"
    assert fitted.n_obs == ref["n_obs"], f"{label}/n_obs"

    # 元のBreusch-Pagan版（`robust=False`）。F版は`studentize`に依らない。
    original = fitted.breusch_pagan_test(
        variables=variables, statistic="lm", studentize=False
    )
    f_original = fitted.breusch_pagan_test(
        variables=variables, statistic="f", studentize=False
    )
    _ref_close(original.statistic, ref["lm_original"], f"{label}/lm_original")
    _ref_close_p(
        original.p_value,
        ref["lm_original_p_value"],
        f"{label}/lm_original_p_value",
    )
    assert original.df == ref["df"], f"{label}/df_original"
    assert f_original == f, f"{label}/f_original"


@pytest.mark.parametrize("case", list(BP_SYNTHETIC_CASES))
def test_matches_statsmodels(reference, case):
    fitted, variables = _fit_synthetic_case(case)

    _check_against(fitted, variables, reference["synthetic"][case], case)
    res = fitted.breusch_pagan_test(variables=variables)
    assert res.dropped_terms == SYNTHETIC_EXPECTED_DROPPED.get(case, [])


def test_baseline_df1_is_the_smallest_sample_with_one_denominator_degree():
    """`baseline_df1`（n=5、`q=3`）は`n = q + 2`で`df_denom = 1`の成功パス。
    White検定は補助回帰の列数が足りず拒否される（`n = 5`、定数込み10列）ので、この境界は
    BP検定のフィクスチャ（statsmodels・R）でだけ確認できる。"""
    fitted, variables = _fit_synthetic_case("baseline_df1")
    res = fitted.breusch_pagan_test(variables=variables, statistic="f")

    assert fitted.n_obs == 5
    assert res.df == 3
    assert res.df_denom == 1


def test_heteroskedastic_variance_is_rejected_when_z_is_the_driving_variable():
    """`heteroskedastic`の誤差分散は`|x1|`に比例して増える。`Z`をモデルのxにすると
    （`x1`に対して対称なので）棄却されないが、`Z = |x1|`なら強く棄却される
    （裾のp値の経路。フィクスチャでstatsmodels・Rと照合する）。"""
    fitted, variables = _fit_synthetic_case("heteroskedastic_abs_x1")
    assert variables == ["abs_x1"]
    assert fitted.breusch_pagan_test(variables=variables).p_value < 1e-10

    fitted_default, _ = _fit_synthetic_case("heteroskedastic")
    assert fitted_default.breusch_pagan_test().p_value > 0.05


@pytest.mark.parametrize("case", list(BP_WOOLDRIDGE_CASES))
def test_wooldridge_matches_statsmodels(reference, load_wooldridge, case):
    fitted, variables = _fit_wooldridge_case(case, load_wooldridge)
    _check_against(fitted, variables, reference["wooldridge"][case], case)
    # どの実データのケースも`Z`に定数列・重複列を含まないので、除かれる項は無い。
    assert fitted.breusch_pagan_test(variables=variables).dropped_terms == []


@pytest.mark.parametrize("case", list(TEXTBOOK_HPRICE1))
def test_hprice1_matches_the_textbook_values(load_wooldridge, case):
    """教科書（Wooldridge 例8.4）に載っている住宅価格モデルのLM・F統計量。価格の水準では
    不均一分散が強く、対数にすると弱まる。"""
    fitted, variables = _fit_wooldridge_case(case, load_wooldridge)
    expected = TEXTBOOK_HPRICE1[case]

    for statistic in ("lm", "f"):
        assert_close(
            fitted.breusch_pagan_test(
                variables=variables, statistic=statistic
            ).statistic,
            expected[statistic],
            f"{case}/{statistic}",
            rtol=0.0,
            atol=TOLERANCES["ols_breusch_pagan"]["atol_textbook"],
        )


def test_smallest_sample_matches_statsmodels():
    """観測数が補助回帰の列数（定数込み）より1つだけ多い境界（`n = q + 2`、
    `df_denom = 1`）の成功パスを、ライブのstatsmodelsと照合する。"""
    rng = np.random.default_rng(11)
    n = 4  # 2変数の補助回帰は定数込み3列
    x1, x2 = rng.normal(size=(2, n))
    y = 1.0 + x1 - 0.5 * x2 + rng.normal(size=n)
    fitted = OLS(
        pl.DataFrame({"y": y, "x1": x1, "x2": x2}), y="y", x=["x1"]
    ).fit()

    lm = fitted.breusch_pagan_test(variables=["x1", "x2"], statistic="lm")
    f = fitted.breusch_pagan_test(variables=["x1", "x2"], statistic="f")
    assert lm.df == 2
    assert f.df_denom == 1

    resid = sm.OLS(y, sm.add_constant(x1)).fit().resid
    sm_lm, sm_lm_p, sm_f, sm_f_p = het_breuschpagan(
        resid, sm.add_constant(np.column_stack([x1, x2])), robust=True
    )
    _ref_close(lm.statistic, sm_lm, "n=q+2/lm")
    _ref_close_p(lm.p_value, sm_lm_p, "n=q+2/lm_p_value")
    _ref_close(f.statistic, sm_f, "n=q+2/f")
    _ref_close_p(f.p_value, sm_f_p, "n=q+2/f_p_value")


# ── 独立実装（R）とのクロスチェック ─────────────────────────────────


def _check_against_r(fitted, variables, ref: dict, label: str) -> None:
    lm = fitted.breusch_pagan_test(variables=variables, statistic="lm")
    f = fitted.breusch_pagan_test(variables=variables, statistic="f")

    _cc_close(lm.statistic, ref["lm"], f"{label}/lm")
    _cc_close_p(lm.p_value, ref["lm_p_value"], f"{label}/lm_p_value")
    _cc_close(f.statistic, ref["f"], f"{label}/f")
    _cc_close_p(f.p_value, ref["f_p_value"], f"{label}/f_p_value")
    # 自由度: Rのbptestのparameter（ランクに基づく）と補助回帰のlmのF検定の自由度。
    assert lm.df == ref["df"], f"{label}/df"
    assert f.df == ref["f_df_num"], f"{label}/f_df_num"
    assert f.df_denom == ref["f_df_denom"], f"{label}/f_df_denom"
    assert fitted.n_obs == ref["n_obs"], f"{label}/n_obs"

    # `bptest(studentize = FALSE)`（元のBreusch-Pagan版）。
    original = fitted.breusch_pagan_test(
        variables=variables, statistic="lm", studentize=False
    )
    _cc_close(original.statistic, ref["lm_original"], f"{label}/lm_original")
    _cc_close_p(
        original.p_value,
        ref["lm_original_p_value"],
        f"{label}/lm_original_p_value",
    )
    assert original.df == ref["df"], f"{label}/df_original"


@pytest.mark.parametrize("case", list(BP_SYNTHETIC_CASES))
def test_matches_r(crosscheck, case):
    """`baseline_constant_and_duplicate`は`Z`の定数列・重複列をそのままRに渡す。Rは
    エイリアスとしてランクに基づく自由度を使い、本実装が除いて数えた自由度と一致する。"""
    fitted, variables = _fit_synthetic_case(case)
    _check_against_r(fitted, variables, crosscheck["synthetic"][case], case)


@pytest.mark.parametrize("case", list(BP_WOOLDRIDGE_CASES))
def test_wooldridge_matches_r(crosscheck, load_wooldridge, case):
    fitted, variables = _fit_wooldridge_case(case, load_wooldridge)
    _check_against_r(fitted, variables, crosscheck["wooldridge"][case], case)
