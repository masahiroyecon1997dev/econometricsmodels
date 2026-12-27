"""MultinomialLogitの参照値との照合（`test_multinomial_logit_{reference,crosscheck}.py`）の共通部分。

フィクスチャのパラメータの名前は`"<コード>:<列>"`、限界効果の名前は`"<列>[<コード>]"`
（`benchmark/nonlinear/references/multinomial.py`）。本実装の入れ子の結果をその形に平らに
して比べる。
"""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_fields_close,
    assert_inference_close,
)
from econometricsmodels import MultinomialLogit, MultinomialLogitOptions

from benchmark.nonlinear.constants import MARGEFF_AT

# 参照値と比べるときに`tol`を締めるシナリオ。既定の`tol`（勾配ノルム`1e-6`）の`newton`は
# 最尤点の手前で止まり、次の4つは係数・z値・p値の相対差が約6e-9〜5e-8になって1e-8の照合を
# 満たさないか余裕が無い（`tol=1e-8`では満たす。Logitの`near_separation`と同じ扱い）。
TIGHT_TOL_SCENARIOS = {
    "moderate_multicollinearity": 1e-8,
    "high_condition_number": 1e-8,
    "k_max": 1e-8,
    "many_regressors": 1e-8,
}

MARGEFF_FIELDS = (
    "effect",
    "std_error",
    "test_stat",
    "p_value",
    "conf_lower",
    "conf_upper",
)


def fit(
    df: pl.DataFrame,
    x_cols: list[str],
    cov_type: str,
    *,
    groups: list | None = None,
    **options,
):
    """`groups`があれば列にして`cluster`に指定する。"""
    if groups is not None:
        df = df.with_columns(pl.Series("_cluster", groups))
        options["cluster"] = "_cluster"
    return MultinomialLogit(
        df,
        "y",
        x_cols,
        options=MultinomialLogitOptions(cov_type=cov_type, **options),
    ).fit()


def fit_scenario(scenario: str, df: pl.DataFrame, x_cols: list[str], cov_type):
    """合成データのシナリオを、参照値と比べる設定で推定する。"""
    tol = TIGHT_TOL_SCENARIOS.get(scenario)
    return fit(df, x_cols, cov_type, **({} if tol is None else {"tol": tol}))


def _flat(nested: dict) -> dict:
    return {
        f"{code}:{name}": value
        for code, block in nested.items()
        for name, value in block.items()
    }


def flat_result(res) -> SimpleNamespace:
    """係数ごとの結果を`"<コード>:<列>"`のキーに平らにする。"""
    cov = {
        f"{a}:{n}": {
            f"{b}:{m}": value
            for b, row in by_category.items()
            for m, value in row.items()
        }
        for a, block in res.cov_params.items()
        for n, by_category in block.items()
    }
    return SimpleNamespace(
        params=_flat(res.params),
        std_errors=_flat(res.std_errors),
        test_stats=_flat(res.test_stats),
        p_values=_flat(res.p_values),
        conf_int=_flat(res.conf_int),
        cov_params=cov,
    )


def check_result(
    res,
    ref: dict,
    label: str,
    tol: dict[str, float],
    *,
    confidence_level: float = 0.95,
) -> None:
    """推定結果・適合度・的中表・限界効果（と、フィクスチャにあれば予測値）を比べる。

    `tol`のキーは`rtol`（係数の推論と適合度）と、限界効果の`rtol_margeff`（効果）・
    `rtol_margeff_se`（標準誤差とz値）・`rtol_margeff_p`（p値。無ければ`rtol_margeff_se`）。
    絶対誤差の下限は置かない（`scale_variance`の係数は約1e-7、限界効果は約1e-9になる）。
    区間の端は0に近いことがあるので、参照値の標準誤差を尺度にして比べる
    （`|ours - ref| <= rtol_margeff_se · se`）。
    """
    assert_inference_close(
        flat_result(res), ref, label, rtol=tol["rtol"], atol=0.0
    )
    assert_fields_close(
        res,
        ref,
        (
            "log_likelihood",
            "log_likelihood_null",
            "lr_statistic",
            "lr_p_value",
            "pseudo_r_squared",
            "aic",
            "bic",
        ),
        label,
        rtol=tol["rtol"],
        atol=0.0,
    )
    assert (res.n_obs, res.df_model, res.df_resid) == (
        ref["n_obs"],
        ref["df_model"],
        ref["df_resid"],
    ), label
    assert res.converged, label
    assert res.pred_table() == ref["pred_table"], f"{label}/pred_table"

    for at in MARGEFF_AT:
        rows = {
            f"{row['param_name']}[{row['category']}]": row
            for row in res.marginal_effects(
                at=at, confidence_level=confidence_level
            )
        }
        ref_rows = ref["margeff"][at]
        rtol_se = tol["rtol_margeff_se"]
        rtols = {
            "effect": tol["rtol_margeff"],
            "std_error": rtol_se,
            "test_stat": rtol_se,
            "p_value": tol.get("rtol_margeff_p", rtol_se),
        }
        assert list(rows) and set(rows) == set(ref_rows), f"{label}/{at}"
        for field, rtol in rtols.items():
            assert_dict_close(
                {key: row[field] for key, row in rows.items()},
                {key: row[field] for key, row in ref_rows.items()},
                f"{label}/margeff/{at}/{field}",
                rtol=rtol,
                atol=0.0,
            )
        for key, ref_row in ref_rows.items():
            for field in ("conf_lower", "conf_upper"):
                assert_close(
                    rows[key][field],
                    ref_row[field],
                    f"{label}/margeff/{at}/{field}/{key}",
                    rtol=0.0,
                    atol=rtol_se * ref_row["std_error"],
                )


def check_predictions(
    res,
    df: pl.DataFrame,
    ref: dict,
    label: str,
    tol: dict[str, float],
) -> None:
    """学習データと新しいデータの予測確率を比べる（`ref`は`predict_head`等を持つ葉）。"""
    rtol, atol = tol["rtol"], 0.0
    probabilities = res.predict()
    new_data = pl.DataFrame(ref["new_x"])
    predicted = res.predict(new_data=new_data)
    assert list(probabilities) == list(ref["predict_head"]), label
    for code, series in probabilities.items():
        assert_dict_close(
            dict(enumerate(series.head(len(ref["predict_head"][code])))),
            dict(enumerate(ref["predict_head"][code])),
            f"{label}/predict/{code}",
            rtol=rtol,
            atol=atol,
        )
        assert_dict_close(
            {"sum": float(series.sum())},
            {"sum": ref["predict_sum"][code]},
            f"{label}/predict_sum/{code}",
            rtol=rtol,
            atol=atol,
        )
        assert_dict_close(
            dict(enumerate(predicted[code])),
            dict(enumerate(ref["predict_new_data"][code])),
            f"{label}/predict_new_data/{code}",
            rtol=rtol,
            atol=atol,
        )
