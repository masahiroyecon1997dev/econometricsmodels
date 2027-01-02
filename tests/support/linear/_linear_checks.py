"""OLSとWLSの数値照合テストが共有する比較（`test_{ols,wls}_{reference,crosscheck}.py`）。

許容誤差は手法ごとのキーを持つので、呼び出し側が`rtol`/`atol`を束縛する。
"""

from __future__ import annotations

import polars as pl
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_fields_close,
    assert_inference_close,
    assert_p_dict_floored,
)
from _helpers import with_cluster_groups


def check_reference_result(
    res, ref: dict, label: str, *, rtol: float, atol: float
) -> None:
    """主リファレンス（statsmodels）の凍結値と全統計量を比べる。"""
    assert_inference_close(res, ref, label, rtol=rtol, atol=atol)

    assert_fields_close(
        res,
        ref,
        (
            "r_squared",
            "adj_r_squared",
            "f_statistic",
            "f_p_value",
            "aic",
            "bic",
            "log_likelihood",
        ),
        label,
        rtol=rtol,
        atol=atol,
    )
    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    if res.cov_type == "hac":
        # `hac_lag`が無い（フィクスチャ再生成で落ちた）場合はKeyErrorで失敗させる。
        assert res.hac_bandwidth_used == ref["hac_lag"], (
            f"{label}/hac_bandwidth_used"
        )


def assert_fit_stats_close(
    res, ref: dict, label: str, *, rtol: float, atol: float
) -> None:
    """Rのクロスチェック値と、分散共分散行列・適合度統計量・F検定・t値・p値・
    信頼区間を比べる。

    R²・調整済みR²・AIC/BIC・対数尤度は`cov_type`に依存せず、それ以外は共分散行列
    （標準誤差）に依存する。全`cov_type`が同じ許容誤差で足りる。
    """
    # 係数の分散共分散行列（`<手法>_cov_crosscheck.json`）。標準誤差（対角の平方根）の
    # 比較とは別に、非対角成分も検証する。
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=rtol
    )
    assert_fields_close(
        res,
        ref,
        (
            "r_squared",
            "adj_r_squared",
            "aic",
            "bic",
            "log_likelihood",
            "f_statistic",
            "f_p_value",
        ),
        label,
        rtol=rtol,
        atol=atol,
    )
    assert_dict_close(
        res.test_stats,
        ref["test_stats"],
        f"{label}/test_stats",
        rtol=rtol,
        atol=atol,
    )
    assert_p_dict_floored(
        res.p_values,
        ref["p_values"],
        f"{label}/p_values",
        rtol=rtol,
        atol=atol,
    )
    for name, (ref_lower, ref_upper) in ref["conf_int"].items():
        our_lower, our_upper = res.conf_int[name]
        assert_close(
            our_lower,
            ref_lower,
            f"{label}/conf_lower/{name}",
            rtol=rtol,
            atol=atol,
        )
        assert_close(
            our_upper,
            ref_upper,
            f"{label}/conf_upper/{name}",
            rtol=rtol,
            atol=atol,
        )


def assert_interval_close(
    augmented: pl.DataFrame,
    ref: dict,
    label: str,
    *,
    rtol: float,
    atol: float,
) -> None:
    """`augment(interval=...)`の`lower`・`upper`が、Rの`predict.lm(interval=)`の
    `lwr`・`upr`と一致すること。
    """
    assert augmented.height == len(ref["lower"]) == len(ref["upper"])
    for i, (lower, upper) in enumerate(
        zip(augmented["lower"], augmented["upper"], strict=True)
    ):
        assert_close(
            lower,
            ref["lower"][i],
            f"{label}/lower row {i}",
            rtol=rtol,
            atol=atol,
        )
        assert_close(
            upper,
            ref["upper"][i],
            f"{label}/upper row {i}",
            rtol=rtol,
            atol=atol,
        )


def options_kwargs_for_cov_type(df: pl.DataFrame, cov_type: str):
    """`cov_type="cluster"`のときのみ疑似グループ列を付け、
    `cluster`を返す。それ以外は`cluster=None`。
    """
    if cov_type == "cluster":
        return with_cluster_groups(df, 10), {"cluster": "cluster_group"}
    return df, {"cluster": None}
