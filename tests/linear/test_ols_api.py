"""OLS の成功パスの構造・API・オプション反映・`predict()`/`augment()` の検証。

確定済み設計（`docs/spec/ols-spec.md`）どおりの結果型・辞書キー・ラベルに
なっていること、`OLSOptions` の各フィールドが engine_pybind 経由で反映される
ことを確認する。`ValidationError`/`ComputationError` パスは
`test_ols_validation.py`、主リファレンスとの数値照合は `test_ols_reference.py`、
R クロスチェックは `test_ols_crosscheck.py`。

`predict()`/`augment()` のテストは（statsmodels との照合も含め）このファイルに
集約する（predict/augment は独立した API 面で、その statsmodels 照合は
スモーク級。手法間の predict の意味の違い〔OLS=予測値／Logit=確率〕を1ファイルで
対比できる）。両者の `ValidationError` パスのみ `test_ols_validation.py`。

上記4分類のいずれにも当てはまらない例外として、末尾に「クラスターロバストSEの
健全性チェック」を1本含む。これはリファレンス実装との数値照合ではなく、
真のクラスター内相関があるDGPでクラスターロバストSEが古典的SEより意図通り
大きくなることを確認する、本実装内で完結した統計的健全性の検証
（詳細は当該テストのdocstring参照）。
"""

from __future__ import annotations

from functools import partial

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_hac_time_reorders_rows,
    assert_option_case_insensitive,
    assert_same_estimates,
    indexed,
)
from _constants import DATA_DIR, WIDE_X
from _hac_helpers import (
    HAC_AUTO_LAG_SAMPLE_SIZES,
    ROW_TIME,
    hac_lag_frame,
    hac_time_for,
    reorder_rows,
    with_row_time,
)
from _helpers import CASE_SPELLINGS, load_wooldridge_dataset, respell
from _ols_helpers import (
    HAC_REORDER_ORDER,
    hac_reorder_frame,
    our_fit,
    sm_design,
    sm_fit,
    wide_new_data,
)
from _tolerances import TOLERANCES
from econometricsmodels import OLS, OLSOptions, OLSResults
from scipy import stats

from benchmark.common import hac_auto_lag, two_group_labels
from benchmark.linear.constants import (
    COV_TYPES,
    WIDE_BETA,
    WOOLDRIDGE_CASES,
)

# predict() の statsmodels 照合も凍結フィクスチャ照合と同じ許容誤差
# （`_tolerances_linear.py` の "ols_reference"）で行う。`_assertions.assert_close`
# （`tol = max(rtol*|ref|, atol)`）に統一し、独自の絶対誤差定数は持たない。
_assert_close = partial(
    assert_close,
    rtol=TOLERANCES["ols_reference"]["rtol"],
    atol=TOLERANCES["ols_reference"]["atol"],
)
_assert_dict_close = partial(
    assert_dict_close,
    rtol=TOLERANCES["ols_reference"]["rtol"],
    atol=TOLERANCES["ols_reference"]["atol"],
)


# ── 成功パス・結果型 ──────────────────────────────────────────────────


def test_fit_succeeds_and_returns_ols_results(dataset):
    res = our_fit(dataset)
    assert isinstance(res, OLSResults)


def test_default_options_use_classical():
    """`options`省略時は`OLSOptions()`の既定値（classical）が使われること。"""
    df = pl.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [1.0, 2.0, 3.5]})
    res = OLS(df, y="y", x=["x1"]).fit()
    assert res.cov_type == "classical"


def test_residuals_sum_near_zero(dataset):
    """残差の和が0に近いこと（定数項ありOLSの性質）。"""
    our_res = our_fit(dataset)
    assert_close(
        sum(our_res.residuals.to_list()),
        0.0,
        "sum(residuals)",
        rtol=0.0,
        atol=TOLERANCES["ols_api"]["atol_residual_sum"],
    )


def test_params_follow_the_column_order_of_the_true_coefficients(
    wide_dataset,
):
    """説明変数8列で、各係数の推定値が自分の列の真の係数に近いこと
    （真の係数は全て異なる値に離してあるため、列の取り違え・ずれがあると
    標準誤差の数倍以上外れる。statsmodelsとの数値照合を持たない
    `param_names`の並びの確認を、値の側からも固定する）。
    """
    res = our_fit(wide_dataset, x=WIDE_X)

    assert res.param_names == ["const", *WIDE_X]
    for name, true_value in zip(res.param_names, WIDE_BETA, strict=True):
        assert abs(res.params[name] - true_value) < 5 * res.std_errors[name], (
            name
        )


# ── オプションの反映 ──────────────────────────────────────────────────


#
# cov_type以外のOLSOptionsフィールド（include_intercept・confidence_level・
# hac_bandwidth=None・hac_time）が、engine_pybind側の列抽出・分岐ロジックを経て
# 正しく反映されることを確認する。


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", [*COV_TYPES, "cluster"])
def test_cov_type_is_case_insensitive(dataset, cov_type, spelling):
    """全`cov_type`で、`res.cov_type`が正規形（小文字）で返り、どの大文字小文字の
    綴りでも正規形と同一の推定結果になること（`engine_pybind`側の
    `parse_cov_kind`のRust単体テストと対になる、Python API境界での確認）。
    HACは`hac_bandwidth`省略時の自動計算式で確認する。
    """

    def fit(label: str):
        kwargs = {"cluster": "cluster"} if cov_type == "cluster" else {}
        options = OLSOptions(
            cov_type=label, **kwargs, **hac_time_for(cov_type)
        )
        return OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()

    res = fit(respell(cov_type, spelling))
    assert res.cov_type == cov_type
    assert_same_estimates(res, fit(cov_type))


def test_confidence_level_changes_interval_width(wide_dataset):
    """`confidence_level`を下げると信頼区間が狭くなること

    （既定の0.95以外の値がengine_pybind経由で実際に反映されることの確認）。
    """
    wide = OLS(
        wide_dataset,
        y="y",
        x=WIDE_X,
        options=OLSOptions(confidence_level=0.99),
    ).fit()
    narrow = OLS(
        wide_dataset,
        y="y",
        x=WIDE_X,
        options=OLSOptions(confidence_level=0.80),
    ).fit()

    for name in ["const", *WIDE_X]:
        wide_width = wide.conf_int[name][1] - wide.conf_int[name][0]
        narrow_width = narrow.conf_int[name][1] - narrow.conf_int[name][0]
        assert narrow_width < wide_width, name


def test_include_intercept_false_omits_const(wide_dataset):
    """`include_intercept=False`では`const`が出ず、`df_model`は傾き係数の数（
    切片あり・なしで同じ）になること（数値照合は`test_ols_reference.py`の
    `test_no_intercept_matches_statsmodels`）。
    """
    options = OLSOptions(include_intercept=False)
    res = OLS(wide_dataset, y="y", x=WIDE_X, options=options).fit()
    assert res.param_names == WIDE_X
    assert res.df_model == len(WIDE_X)
    assert our_fit(wide_dataset, x=WIDE_X).df_model == len(WIDE_X)


def test_hac_runs_and_returns_finite_std_errors(dataset):
    """HACが（statsmodelsとの数値照合なしで）エラーなく動作すること。"""
    options = OLSOptions(cov_type="hac", hac_bandwidth=2, hac_time=ROW_TIME)
    res = OLS(
        with_row_time(dataset), y="y", x=["x1", "x2"], options=options
    ).fit()

    assert res.cov_type == "hac"
    for se in res.std_errors.values():
        assert se > 0.0


def test_hac_auto_lags_runs_and_returns_finite_std_errors(dataset):
    """`hac_bandwidth`省略時（`None`、自動計算式）でもエラーなく動作すること
    （`None`がPython→Rustに正しく伝播する経路。`hac_bandwidth`を明示する経路は
    `test_hac_runs_and_returns_finite_std_errors`）。
    """
    # hac_bandwidth省略 = 自動計算
    options = OLSOptions(cov_type="hac", hac_time=ROW_TIME)
    res = OLS(
        with_row_time(dataset), y="y", x=["x1", "x2"], options=options
    ).fit()

    assert res.cov_type == "hac"
    for se in res.std_errors.values():
        assert se > 0.0


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "qs"])
def test_hac_kernel_is_case_insensitive(dataset, kernel, spelling):
    def fit(label: str):
        options = OLSOptions(
            cov_type="hac", hac_time=ROW_TIME, hac_kernel=label
        )
        return OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()

    assert_option_case_insensitive(fit, "hac_kernel_used", kernel, spelling)


def test_hac_kernel_defaults_to_bartlett_and_is_none_unless_hac(dataset):
    def fit(cov_type: str, kernel: str | None = None):
        options = OLSOptions(
            cov_type=cov_type,
            hac_time=ROW_TIME if cov_type == "hac" else None,
            hac_kernel=kernel,
        )
        return OLS(
            with_row_time(dataset), y="y", x=["x1", "x2"], options=options
        ).fit()

    default = fit("hac")
    assert default.hac_kernel_used == "bartlett"
    assert_same_estimates(default, fit("hac", "bartlett"))
    assert fit("hc1").hac_kernel_used is None


def test_hac_time_reorders_rows_before_computing_lags():
    """`hac_time`を指定すると、DataFrameの行順に関わらず時系列順で

    ラグ付き自己共分散を計算すること。データは`engine/src/linear/ols/cov_params/tests/hc_hac.rs`の
    `fit_computes_hac_std_errors_respecting_time_order`と同一（時系列順で
    x=[1..5], y=[2,4,5,4,5]の行を並べ替えて入力し、時系列順の入力と同じ
    結果になること、および行順をそのまま時間順とみなした結果とは異なること
    を確認する）。engine_pybindの`hac_time`列抽出（`extract_time_order_ranks`）を
    Python API境界から検証する。
    """
    ordered_df = hac_reorder_frame()
    shuffled_df = reorder_rows(ordered_df, HAC_REORDER_ORDER)

    def fit_std_errors(df: pl.DataFrame, hac_time: str) -> dict[str, float]:
        options = OLSOptions(
            cov_type="hac", hac_bandwidth=1, hac_time=hac_time
        )
        return OLS(df, y="y", x=["x1"], options=options).fit().std_errors

    assert_hac_time_reorders_rows(
        fit_std_errors(ordered_df, "time"),
        fit_std_errors(shuffled_df, "time"),
        fit_std_errors(with_row_time(shuffled_df), ROW_TIME),
        atol_invariant=TOLERANCES["ols_api"]["atol_hac_time_reorder"],
        min_rel_effect=TOLERANCES["ols_api"][
            "min_rel_hac_time_row_order_effect"
        ],
    )


# ── predict() ─────────────────────────────────────────────────────────


def test_predict_none_matches_statsmodels_fitted_values(wide_dataset):
    """`predict(new_data=None)`が学習データに対するstatsmodelsのfittedvaluesと一致すること。"""
    sm_res = sm_fit(wide_dataset, x=WIDE_X)
    res = our_fit(wide_dataset, x=WIDE_X)

    predicted = res.predict().to_list()

    assert len(predicted) == len(wide_dataset)
    _assert_dict_close(
        indexed(predicted), indexed(sm_res.fittedvalues), "predicted"
    )


def test_predict_new_data_matches_statsmodels(wide_dataset):
    """新規データに対する`predict()`がstatsmodelsの`.predict()`と一致すること。

    列順を学習時（x1..x8）と逆順にして渡し、列名でマッチングされる
    （列順に依存しない）ことも合わせて確認する。
    """
    res = our_fit(wide_dataset, x=WIDE_X)
    sm_res = sm_fit(wide_dataset, x=WIDE_X)

    new_data = wide_new_data()
    predicted = res.predict(
        new_data=new_data.select(reversed(WIDE_X))
    ).to_list()

    expected = sm_res.predict(sm.add_constant(new_data.to_numpy()))

    assert len(predicted) == 3
    _assert_dict_close(indexed(predicted), indexed(expected), "predicted")


def test_predict_new_data_without_intercept_matches_statsmodels():
    """`include_intercept=False`でfitした場合のpredict()もstatsmodelsと一致すること。"""
    rng = np.random.default_rng(7)
    n = 50
    x1 = rng.normal(0.0, 1.0, n)
    y = 2.0 * x1 + rng.normal(0.0, 0.1, n)
    df = pl.DataFrame({"y": y, "x1": x1})

    options = OLSOptions(include_intercept=False)
    res = OLS(df, y="y", x=["x1"], options=options).fit()
    sm_res = sm.OLS(y, x1.reshape(-1, 1)).fit(use_t=True)

    new_x1 = np.array([1.0, 2.0, -3.0])
    new_data = pl.DataFrame({"x1": new_x1})
    predicted = res.predict(new_data=new_data).to_list()
    expected = sm_res.predict(new_x1.reshape(-1, 1))

    _assert_dict_close(indexed(predicted), indexed(expected), "predicted")


def test_predict_with_include_intercept_false_and_x_named_const():
    """`include_intercept=False`かつ`x`に`"const"`という名前の列を含む場合でも
    predict()が正しく動作すること。

    `include_intercept=True`のときのみ`"const"`という列名との衝突チェックが
    働く仕様のため（`ols-spec.md`「API引数」）、`include_intercept=False`なら
    ユーザーが`"const"`という名前の（切片ではない）通常の説明変数を`x`に
    含めることは正当な入力。`predict()`の内部実装が誤って列名から
    「自動追加された切片列かどうか」を推測すると、この場合に値を無視して
    1.0固定にしてしまう回帰バグがあったため、固定用に追加。
    """
    df = pl.DataFrame(
        {
            "y": [3.0, 7.0, 9.0, 19.0, 11.0],
            "const": [2.0, 5.0, 1.0, 8.0, 3.0],
            "x2": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    options = OLSOptions(include_intercept=False)
    res = OLS(df, y="y", x=["const", "x2"], options=options).fit()

    new_data = pl.DataFrame({"const": [100.0, 200.0], "x2": [10.0, 20.0]})
    predicted = res.predict(new_data=new_data).to_list()

    coef_const = res.params["const"]
    coef_x2 = res.params["x2"]
    expected = [
        coef_const * c + coef_x2 * x2
        for c, x2 in [(100.0, 10.0), (200.0, 20.0)]
    ]
    _assert_dict_close(indexed(predicted), indexed(expected), "predicted")


def test_predict_new_data_structure(wide_dataset):
    res = our_fit(wide_dataset, x=WIDE_X)
    new_data = wide_new_data(2)

    predicted = res.predict(new_data=new_data)

    assert isinstance(predicted, pl.Series)
    assert predicted.dtype == pl.Float64
    assert len(predicted) == 2
    assert all(isinstance(value, float) for value in predicted)


# ── augment() ─────────────────────────────────────────────────────────


def test_augment_none_returns_training_data_with_predicted_column(
    wide_dataset,
):
    """`augment(new_data=None)`が、学習データの全列＋`"predicted"`列を持つ
    DataFrameを、`predict()`と同じ予測値・元データと同じ行順で返すこと。
    """
    res = our_fit(wide_dataset, x=WIDE_X)

    augmented = res.augment()

    assert isinstance(augmented, pl.DataFrame)
    assert augmented.height == wide_dataset.height
    assert augmented.columns == [
        *wide_dataset.columns,
        "residuals",
        "predicted",
    ]
    for col in wide_dataset.columns:
        assert augmented[col].to_list() == wide_dataset[col].to_list()

    expected = res.predict().to_list()
    assert augmented["predicted"].to_list() == expected
    assert augmented["residuals"].to_list() == res.residuals.to_list()


def test_augment_new_data_returns_new_data_with_predicted_column(
    wide_dataset,
):
    """`augment(new_data=...)`が、`new_data`の全列＋`"predicted"`列を持つ
    DataFrameを、`predict(new_data=...)`と同じ予測値で返すこと。
    """
    res = our_fit(wide_dataset, x=WIDE_X)
    new_data = wide_new_data(2)

    augmented = res.augment(new_data=new_data)

    assert isinstance(augmented, pl.DataFrame)
    assert augmented.height == 2
    assert augmented.columns == [*WIDE_X, "predicted"]
    for col in WIDE_X:
        assert augmented[col].to_list() == new_data[col].to_list()

    expected = res.predict(new_data=new_data).to_list()
    assert augmented["predicted"].to_list() == expected


def test_augment_new_data_with_extra_column_preserves_it(wide_dataset):
    """`new_data`が`x`列以外の余分な列（予測に使わない識別子列等）を含む場合、
    その列もそのまま`"predicted"`列と一緒に返されること。
    """
    res = our_fit(wide_dataset, x=WIDE_X)
    new_data = wide_new_data(2).insert_column(0, pl.Series("id", ["a", "b"]))

    augmented = res.augment(new_data=new_data)

    assert augmented.columns == ["id", *WIDE_X, "predicted"]
    assert augmented["id"].to_list() == ["a", "b"]


def test_augment_without_intercept_matches_predict():
    """`include_intercept=False`でfitした場合も`augment()`が`predict()`と
    同じ予測値を返すこと（`augment()`はRust側で`predict()`とは別に
    `has_intercept`分岐を実装しているため、個別に確認する）。
    """
    df = pl.DataFrame(
        {"y": [3.0, 7.0, 9.0], "x1": [1.0, 2.0, 3.0]},
    )
    options = OLSOptions(include_intercept=False)
    res = OLS(df, y="y", x=["x1"], options=options).fit()

    augmented_none = res.augment()
    expected_none = res.predict().to_list()
    assert augmented_none["predicted"].to_list() == expected_none

    new_data = pl.DataFrame({"x1": [10.0, 20.0]})
    augmented_new = res.augment(new_data=new_data)
    expected_new = res.predict(new_data=new_data).to_list()
    assert augmented_new["predicted"].to_list() == expected_new


def _sm_mean_and_se(sm_res, design):
    """statsmodelsの`get_prediction`の予測値と、平均の標準誤差（`cov_type`の共分散から）。"""
    frame = sm_res.get_prediction(design).summary_frame()
    return frame["mean"].to_numpy(), frame["mean_se"].to_numpy()


@pytest.mark.parametrize("on_new_data", [True, False])
@pytest.mark.parametrize(
    "cov_type", ["classical", "hc0", "hc1", "hc2", "hc3", "cluster"]
)
@pytest.mark.parametrize("confidence_level", [None, 0.9])
def test_augment_confidence_interval_matches_statsmodels(
    wide_dataset, cov_type, confidence_level, on_new_data
):
    """`interval="confidence"`の区間が、statsmodelsの平均の標準誤差（同じ`cov_type`の
    共分散）に、係数のt検定と同じ自由度（`stat_df`。クラスターは`G-1`）のt分位点を掛けた値と
    一致すること。statsmodelsの`get_prediction`は予測に`df_resid`を使うので、クラスターでは
    区間そのものではなく標準誤差を比べる。
    """
    res = our_fit(wide_dataset, cov_type=cov_type, x=WIDE_X)
    sm_res = sm_fit(wide_dataset, cov_type=cov_type, x=WIDE_X)
    if on_new_data:
        data = wide_new_data()
        design = sm.add_constant(data.to_numpy(), has_constant="add")
        augmented = res.augment(
            new_data=data,
            interval="confidence",
            confidence_level=confidence_level,
        )
    else:
        design = sm_design(wide_dataset, WIDE_X)
        augmented = res.augment(
            interval="confidence", confidence_level=confidence_level
        )
    level = 0.95 if confidence_level is None else confidence_level
    mean, se = _sm_mean_and_se(sm_res, design)
    crit = stats.t.ppf(1.0 - (1.0 - level) / 2.0, df=res.stat_df)

    for i, (lower, upper) in enumerate(
        zip(augmented["lower"], augmented["upper"], strict=True)
    ):
        _assert_close(lower, mean[i] - crit * se[i], f"lower/{i}")
        _assert_close(upper, mean[i] + crit * se[i], f"upper/{i}")


@pytest.mark.parametrize("on_new_data", [True, False])
@pytest.mark.parametrize("confidence_level", [None, 0.9, 0.99])
def test_augment_prediction_interval_matches_statsmodels(
    wide_dataset, confidence_level, on_new_data
):
    """`interval="prediction"`の区間がstatsmodelsの`get_prediction().summary_frame()`の
    `obs_ci_lower`・`obs_ci_upper`と一致すること（`cov_type="classical"`）。
    """
    res = our_fit(wide_dataset, x=WIDE_X)
    sm_res = sm_fit(wide_dataset, x=WIDE_X)
    if on_new_data:
        data = wide_new_data()
        design = sm.add_constant(data.to_numpy(), has_constant="add")
        augmented = res.augment(
            new_data=data,
            interval="prediction",
            confidence_level=confidence_level,
        )
    else:
        design = sm_design(wide_dataset, WIDE_X)
        augmented = res.augment(
            interval="prediction", confidence_level=confidence_level
        )
    level = 0.95 if confidence_level is None else confidence_level
    frame = sm_res.get_prediction(design).summary_frame(alpha=1.0 - level)

    for i, (lower, upper) in enumerate(
        zip(augmented["lower"], augmented["upper"], strict=True)
    ):
        _assert_close(lower, frame["obs_ci_lower"][i], f"lower/{i}")
        _assert_close(upper, frame["obs_ci_upper"][i], f"upper/{i}")


def test_augment_interval_columns_and_order(wide_dataset):
    """区間の列は`"predicted"`の後ろに`"lower"`・`"upper"`の順。学習データでは先頭に
    `"residuals"`。`"predicted"`は区間の有無によらず`predict()`と同じ値で、`interval`を
    指定しなければ区間の列は付かないこと。
    """
    res = our_fit(wide_dataset, x=WIDE_X)
    new_data = wide_new_data()

    assert res.augment().columns == [
        *wide_dataset.columns,
        "residuals",
        "predicted",
    ]
    for kind in ("confidence", "prediction"):
        training = res.augment(interval=kind)
        assert training.columns == [
            *wide_dataset.columns,
            "residuals",
            "predicted",
            "lower",
            "upper",
        ]
        assert training["predicted"].equals(res.predict())
        new = res.augment(new_data=new_data, interval=kind)
        assert new.columns == [
            *new_data.columns,
            "predicted",
            "lower",
            "upper",
        ]
        assert (
            new["predicted"].to_list()
            == res.predict(new_data=new_data).to_list()
        )
        assert (new["lower"] < new["predicted"]).all()
        assert (new["predicted"] < new["upper"]).all()


def test_augment_prediction_interval_is_wider_than_confidence_interval(
    wide_dataset,
):
    """同じ行・同じ水準で、予測区間は信頼区間より（両側とも）広いこと。"""
    res = our_fit(wide_dataset, x=WIDE_X)

    confidence = res.augment(interval="confidence")
    prediction = res.augment(interval="prediction")

    assert (prediction["lower"] < confidence["lower"]).all()
    assert (prediction["upper"] > confidence["upper"]).all()


def test_augment_interval_confidence_level_defaults_to_the_fit_option(
    wide_dataset,
):
    """`confidence_level`を省くと`fit()`のオプションの水準を使い、明示した同じ水準と
    同じ値になること。水準が変わると幅も変わること。
    """
    res = OLS(
        wide_dataset,
        y="y",
        x=WIDE_X,
        options=OLSOptions(confidence_level=0.9),
    ).fit()

    default = res.augment(interval="prediction")
    explicit = res.augment(interval="prediction", confidence_level=0.9)
    wider = res.augment(interval="prediction", confidence_level=0.99)

    assert default.equals(explicit)
    assert (wider["upper"] > default["upper"]).all()


def test_augment_interval_for_a_model_without_intercept_matches_statsmodels():
    """`include_intercept=False`でも区間が statsmodels と一致すること。"""
    rng = np.random.default_rng(7)
    n = 50
    x1 = rng.normal(0.0, 1.0, n)
    y = 2.0 * x1 + rng.normal(0.0, 0.1, n)
    df = pl.DataFrame({"y": y, "x1": x1})
    res = OLS(
        df, y="y", x=["x1"], options=OLSOptions(include_intercept=False)
    ).fit()
    sm_res = sm.OLS(y, x1.reshape(-1, 1)).fit(use_t=True)
    new_x1 = np.array([1.0, 2.0, -3.0])

    augmented = res.augment(
        new_data=pl.DataFrame({"x1": new_x1}), interval="prediction"
    )
    frame = sm_res.get_prediction(new_x1.reshape(-1, 1)).summary_frame()

    for i, (lower, upper) in enumerate(
        zip(augmented["lower"], augmented["upper"], strict=True)
    ):
        _assert_close(lower, frame["obs_ci_lower"][i], f"lower/{i}")
        _assert_close(upper, frame["obs_ci_upper"][i], f"upper/{i}")


INTERVAL_KINDS = ("confidence", "prediction")


def _expected_interval(sm_res, design, kind, level, df):
    """statsmodelsの`get_prediction`から区間の下限・上限を求める。予測区間は`obs_ci_*`
    （classicalだけ）、信頼区間は平均と標準誤差（`cov_type`の共分散から）に自由度`df`のt分位点を
    掛けて組み立てる（statsmodelsは予測に`df_resid`を使うので、クラスターは`G-1`で組み立て直す）。
    """
    frame = sm_res.get_prediction(design).summary_frame(alpha=1.0 - level)
    if kind == "prediction":
        return (
            frame["obs_ci_lower"].to_numpy(),
            frame["obs_ci_upper"].to_numpy(),
        )
    crit = stats.t.ppf(1.0 - (1.0 - level) / 2.0, df=df)
    mean, se = frame["mean"].to_numpy(), frame["mean_se"].to_numpy()
    return mean - crit * se, mean + crit * se


def _assert_interval_matches_statsmodels(
    augmented, sm_res, design, kind, label, *, level=0.95, df
):
    lower, upper = _expected_interval(sm_res, design, kind, level, df)
    assert augmented.height == len(lower)
    for i, (low, up) in enumerate(
        zip(augmented["lower"], augmented["upper"], strict=True)
    ):
        _assert_close(low, lower[i], f"{label}/lower row {i}")
        _assert_close(up, upper[i], f"{label}/upper row {i}")


def test_augment_confidence_interval_hac_matches_statsmodels(wide_dataset):
    """HACの信頼区間が、statsmodelsのHAC共分散（同じラグ）の平均の標準誤差と一致すること。"""
    df = with_row_time(wide_dataset)
    res = OLS(
        df,
        y="y",
        x=WIDE_X,
        options=OLSOptions(cov_type="hac", hac_time=ROW_TIME),
    ).fit()
    sm_res = sm.OLS(df["y"].to_numpy(), sm_design(df, WIDE_X)).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": int(res.hac_bandwidth_used)},
        use_t=True,
    )

    _assert_interval_matches_statsmodels(
        res.augment(interval="confidence"),
        sm_res,
        sm_design(df, WIDE_X),
        "confidence",
        "hac",
        df=res.stat_df,
    )


@pytest.mark.parametrize(
    ("kind", "cov_type"),
    [
        ("confidence", "classical"),
        ("prediction", "classical"),
        ("confidence", "hc3"),
    ],
)
def test_augment_interval_matches_statsmodels_on_real_data(kind, cov_type):
    """実データ（Wooldridge wage1、n=526）で、区間がstatsmodelsと一致すること。"""
    df = load_wooldridge_dataset("wage1")
    y, x = WOOLDRIDGE_CASES["wage1"]
    res = OLS(df, y=y, x=x, options=OLSOptions(cov_type=cov_type)).fit()
    design = sm_design(df, x)
    sm_kwargs = (
        {} if cov_type == "classical" else {"cov_type": cov_type.upper()}
    )
    sm_res = sm.OLS(df[y].to_numpy(), design).fit(use_t=True, **sm_kwargs)

    _assert_interval_matches_statsmodels(
        res.augment(interval=kind),
        sm_res,
        design,
        kind,
        f"wage1/{cov_type}",
        df=res.stat_df,
    )


@pytest.mark.parametrize("kind", INTERVAL_KINDS)
def test_augment_interval_with_one_residual_degree_of_freedom(kind):
    """`n = k + 1`（`df_resid = 1`、`t`分位点が極端に大きい）の境界でも、区間がstatsmodelsと
    一致すること。
    """
    rng = np.random.default_rng(3)
    df = pl.DataFrame(
        {
            "y": rng.normal(size=4),
            "x1": rng.normal(size=4),
            "x2": rng.normal(size=4),
        }
    )
    new_data = pl.DataFrame({"x1": [0.2, -1.0], "x2": [0.7, 0.3]})
    res = OLS(df, y="y", x=["x1", "x2"]).fit()
    sm_res = sm.OLS(df["y"].to_numpy(), sm_design(df, ["x1", "x2"])).fit(
        use_t=True
    )

    assert res.df_resid == 1
    _assert_interval_matches_statsmodels(
        res.augment(new_data=new_data, interval=kind),
        sm_res,
        sm.add_constant(new_data.to_numpy(), has_constant="add"),
        kind,
        f"df_resid=1/{kind}",
        df=res.stat_df,
    )


@pytest.mark.parametrize("kind", INTERVAL_KINDS)
def test_augment_interval_extrapolation_matches_statsmodels(
    wide_dataset, kind
):
    """学習データの範囲から遠い点（高レバレッジ）でも区間がstatsmodelsと一致し、
    中心の点より広いこと。
    """
    res = our_fit(wide_dataset, x=WIDE_X)
    sm_res = sm_fit(wide_dataset, x=WIDE_X)
    center = wide_dataset.select(WIDE_X).mean()
    far = center.with_columns([pl.col(c) * 0 + 100.0 for c in WIDE_X])
    new_data = pl.concat([center, far])

    augmented = res.augment(new_data=new_data, interval=kind)

    _assert_interval_matches_statsmodels(
        augmented,
        sm_res,
        sm.add_constant(new_data.to_numpy(), has_constant="add"),
        kind,
        f"extrapolation/{kind}",
        df=res.stat_df,
    )
    width = augmented["upper"] - augmented["lower"]
    assert width[1] > width[0]


@pytest.mark.parametrize("kind", INTERVAL_KINDS)
def test_augment_interval_with_very_different_column_scales(kind):
    """説明変数の尺度が大きく違う（約1e6と約1e-3）悪条件でも、区間がstatsmodelsと一致すること。"""
    rng = np.random.default_rng(11)
    n = 60
    x1 = rng.normal(size=n) * 1e6
    x2 = rng.normal(size=n) * 1e-3
    y = 1.0 + 2e-6 * x1 + 3e3 * x2 + rng.normal(size=n)
    df = pl.DataFrame({"y": y, "x1": x1, "x2": x2})
    new_data = pl.DataFrame({"x1": [2e5, -3e5], "x2": [1e-3, -2e-3]})
    res = OLS(df, y="y", x=["x1", "x2"]).fit()
    sm_res = sm.OLS(y, sm_design(df, ["x1", "x2"])).fit(use_t=True)

    _assert_interval_matches_statsmodels(
        res.augment(new_data=new_data, interval=kind),
        sm_res,
        sm.add_constant(new_data.to_numpy(), has_constant="add"),
        kind,
        f"scales/{kind}",
        df=res.stat_df,
    )


@pytest.mark.parametrize("kind", INTERVAL_KINDS)
def test_augment_interval_with_empty_and_single_row_new_data(
    wide_dataset, kind
):
    """`new_data`が0行なら区間の列も0行、1行ならstatsmodelsと一致する1行を返すこと。"""
    res = our_fit(wide_dataset, x=WIDE_X)
    sm_res = sm_fit(wide_dataset, x=WIDE_X)
    one_row = wide_new_data(1)
    empty = one_row.clear()

    out_empty = res.augment(new_data=empty, interval=kind)
    assert out_empty.height == 0
    assert out_empty.columns == [*WIDE_X, "predicted", "lower", "upper"]
    _assert_interval_matches_statsmodels(
        res.augment(new_data=one_row, interval=kind),
        sm_res,
        sm.add_constant(one_row.to_numpy(), has_constant="add"),
        kind,
        f"one row/{kind}",
        df=res.stat_df,
    )


def test_augment_confidence_interval_with_two_clusters():
    """クラスター数`G = 2`（傾き1個の最小の成功パス。`stat_df = 1`）でも、信頼区間が
    statsmodelsのクラスター標準誤差に`G-1`の`t`分位点を掛けた値と一致すること。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline_k1.csv")
    labels = two_group_labels(df.height)
    df = df.with_columns(pl.Series("cluster", labels))
    res = OLS(
        df,
        y="y",
        x=["x1"],
        options=OLSOptions(cov_type="cluster", cluster="cluster"),
    ).fit()
    design = sm_design(df, ["x1"])
    sm_res = sm.OLS(df["y"].to_numpy(), design).fit(
        cov_type="cluster",
        cov_kwds={"groups": np.array([int(g) for g in labels])},
        use_t=True,
    )

    assert res.stat_df == 1
    _assert_interval_matches_statsmodels(
        res.augment(interval="confidence"),
        sm_res,
        design,
        "confidence",
        "G=2",
        df=res.stat_df,
    )


# ── 統計的健全性チェック（クラスターSE） ──────────────────────────────


#
# 上記のクラスター系テスト・test_ols_reference.py/test_ols_crosscheck.pyの
# クラスター系テストは、いずれも誤差i.i.d.なデータに疑似グループラベルを
# 後付けしたものであり、リファレンス実装（statsmodels/R）との数値一致を
# 検証する。「クラスターロバストSEが真のクラスター内相関がある状況で意図通り
# 機能するか（通常のSEより適切に大きくなるか）」という別種の健全性は、
# 以下の専用テストで確認する。他のテストと異なりリファレンス実装との
# 数値比較は行わない。


def test_cluster_se_exceeds_classical_under_intra_cluster_correlation():
    """説明変数・誤差の両方にクラスター内相関を持たせたMoulton型DGPで、
    クラスターロバストSEが古典的SEより明確に大きくなることを確認する。

    説明変数x1がクラスターレベルの成分を持たない（個体ごとに独立な）DGPでは、
    誤差だけにクラスター内相関を持たせても、クラスターSEが古典的SEより
    小さくなることさえあることを実測確認済み。クラスターロバストSEの効果を
    検出するには説明変数自体もクラスター内相関を持つ必要がある（古典的な
    Moulton問題の構造）。
    seed=42固定でratio≈3.48（30シードでの実測範囲2.09〜4.49に対し、
    十分なマージンを持たせた閾値1.5を使う）。

    有効性検証について: `engine-testing.md`「property-basedテスト」節の
    本格的なバグ注入要件は`proptest`（engineクレート内）専用のため本テストには
    形式上適用されないが、参考として「assert文の機構自体が正しく機能するか」
    （classical同士の比較でratio=1.0を作りassertが落ちることを確認）のみ
    実施済み。`engine::linear::ols::cluster_cov_params`への実際のバグ注入に
    よる検出力の実証（他手法のproptestが満たす基準）は行っていない。
    """
    rng = np.random.default_rng(42)
    n_groups = 30
    group_size = 20
    n = n_groups * group_size
    group = np.repeat(np.arange(n_groups), group_size)

    # 説明変数x1: クラスターレベルの成分 + 個体ごとの誤差。
    x1_group = rng.normal(scale=1.0, size=n_groups)
    x1 = x1_group[group] + rng.normal(scale=0.5, size=n)

    # 誤差: クラスターレベルのランダム効果 + 個体ごとの誤差。
    u_g = rng.normal(0.0, 2.0, size=n_groups)
    e = u_g[group] + rng.normal(0.0, 1.0, size=n)

    y = 1.0 + 2.0 * x1 + e
    df = pl.DataFrame({"y": y, "x1": x1, "cluster": [str(g) for g in group]})

    classical = OLS(
        df, y="y", x=["x1"], options=OLSOptions(cov_type="classical")
    ).fit()
    cluster = OLS(
        df,
        y="y",
        x=["x1"],
        options=OLSOptions(cov_type="cluster", cluster="cluster"),
    ).fit()

    ratio = cluster.std_errors["x1"] / classical.std_errors["x1"]
    assert ratio > 1.5, f"ratio={ratio}"


# ── クラスターの実使用値（n_clusters, cluster_used） ──────────────────


def _cluster_frame(dataset, n_groups):
    """`dataset`に、`n_groups`個のクラスターに分けた列`g`を足す。"""
    return dataset.with_columns(
        (pl.int_range(pl.len()) % n_groups).cast(pl.String).alias("g")
    )


@pytest.mark.parametrize("n_groups", [5, 12])
def test_n_clusters_and_cluster_used_echo_the_cluster_setting(
    dataset, n_groups
):
    """クラスター数は列のユニーク数、列名は指定値で、`stat_df`は`G-1`。"""
    df = _cluster_frame(dataset, n_groups)
    res = OLS(
        df,
        y="y",
        x=["x1", "x2"],
        options=OLSOptions(cov_type="cluster", cluster="g"),
    ).fit()
    assert res.n_clusters == df["g"].n_unique() == n_groups
    assert res.cluster_used == "g"
    assert res.stat_df == res.n_clusters - 1


@pytest.mark.parametrize("cov_type", ["classical", "hc0", "hc3"])
def test_n_clusters_and_cluster_used_are_none_unless_cluster(
    dataset, cov_type
):
    res = OLS(
        dataset, y="y", x=["x1", "x2"], options=OLSOptions(cov_type=cov_type)
    ).fit()
    assert res.n_clusters is None
    assert res.cluster_used is None


# ── HACの実使用値（hac_bandwidth_used） ────────────────────────────────


@pytest.mark.parametrize("n", HAC_AUTO_LAG_SAMPLE_SIZES)
def test_hac_bandwidth_used_matches_python_auto_lag_formula(n):
    """`hac_bandwidth`省略時の`hac_bandwidth_used`が、Python側の独立実装
    （`benchmark.common.hac_auto_lag`）と複数の標本サイズで一致すること。
    """
    options = OLSOptions(cov_type="hac", hac_time=ROW_TIME)
    res = OLS(hac_lag_frame(n), y="y", x=["x1", "x2"], options=options).fit()
    assert res.hac_bandwidth_used == hac_auto_lag(n)


@pytest.mark.parametrize("hac_bandwidth", [0, 3, 10])
def test_hac_bandwidth_used_echoes_explicit_hac_bandwidth(
    dataset, hac_bandwidth
):
    """`hac_bandwidth`を明示指定したときは、自動計算値ではなく指定値が返ること。"""
    options = OLSOptions(
        cov_type="hac", hac_bandwidth=hac_bandwidth, hac_time=ROW_TIME
    )
    res = OLS(
        with_row_time(dataset), y="y", x=["x1", "x2"], options=options
    ).fit()
    assert res.hac_bandwidth_used == hac_bandwidth


@pytest.mark.parametrize("cov_type", ["classical", "hc0", "hc3"])
def test_hac_bandwidth_used_is_none_unless_hac(dataset, cov_type):
    res = OLS(
        dataset, y="y", x=["x1", "x2"], options=OLSOptions(cov_type=cov_type)
    ).fit()
    assert res.hac_bandwidth_used is None
