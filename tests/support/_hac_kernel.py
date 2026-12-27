"""HAC（Parzen・QS）の照合テストで、主リファレンスとクロスチェックが共有する推定の
組み立てと比較。ケースの定義は`benchmark/linear/hac_kernel_cases.py`・
`benchmark/iv/hac_kernel_cases.py`。"""

from __future__ import annotations

from functools import partial

from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_inference_close,
)
from _helpers import ROW_TIME, with_row_time
from _tolerances import TOLERANCES
from econometricsmodels import (
    IV,
    OLS,
    WLS,
    IVOptions,
    OLSOptions,
    WLSOptions,
)

from benchmark.common.hac_kernel_keys import (
    bandwidth_option,
    resolved_bandwidth,
)
from benchmark.iv import hac_kernel_cases as iv_cases
from benchmark.linear import hac_kernel_cases as linear_cases

_LINEAR_TOL = TOLERANCES["linear_hac_kernel"]
_IV_TOL = TOLERANCES["iv_hac_kernel"]

# p値とF統計量が丸め誤差の増幅を受ける唯一のケース（`_tolerances_linear.py`参照）。
_ILL_CONDITIONED = linear_cases.Case("prminwge", "ols", "qs", "bw_max")


def _hac_options(case, n_obs: int) -> dict:
    return {
        "cov_type": "hac",
        "hac_time": ROW_TIME,
        "hac_kernel": case.kernel,
        "hac_bandwidth": bandwidth_option(case.bandwidth_key, n_obs),
    }


def _entry(fixtures: dict, case) -> dict:
    top = "wooldridge" if case.dataset == "prminwge" else "synthetic"
    return fixtures[top][case.dataset][case.model][case.kernel][
        case.bandwidth_key
    ]


def _check_settings(res, ref: dict, case) -> None:
    assert res.cov_type == "hac"
    assert res.hac_kernel_used == case.kernel
    bandwidth = resolved_bandwidth(case.bandwidth_key, res.n_obs)
    assert res.hac_bandwidth_used == ref["bandwidth"] == bandwidth


def check_linear_case(fixtures: dict, case: linear_cases.Case) -> None:
    """OLS・WLSのケースを推定し、フィクスチャの参照値と比べる。"""
    df = linear_cases.frame(case.dataset)
    columns = linear_cases.spec(case.model, case.dataset)
    options = _hac_options(case, df.height)
    data = with_row_time(df)
    if case.model == "ols":
        model = OLS(
            data,
            y=columns.y,
            x=list(columns.x),
            options=OLSOptions(**options),
        )
    else:
        model = WLS(
            data,
            y=columns.y,
            x=list(columns.x),
            weight=columns.weight,
            options=WLSOptions(**options),
        )
    res = model.fit()
    ref = _entry(fixtures, case)
    _check_settings(res, ref, case)

    ill_conditioned = case == _ILL_CONDITIONED
    rtol_p_values = _LINEAR_TOL[
        "rtol_ill_conditioned_p_values" if ill_conditioned else "rtol"
    ]
    assert_inference_close(
        res,
        ref,
        case.label,
        rtol=_LINEAR_TOL["rtol"],
        atol=_LINEAR_TOL["atol"],
        # p値は絶対誤差の下限を置かない（裾のp値が0に潰れる実装を見逃さないため）。
        p_value_check=partial(assert_dict_close, rtol=rtol_p_values, atol=0.0),
    )
    assert_close(
        res.f_statistic,
        ref["f_statistic"],
        rtol=_LINEAR_TOL[
            "rtol_ill_conditioned_f" if ill_conditioned else "rtol"
        ],
        atol=_LINEAR_TOL["atol"],
        label=f"{case.label}/f_statistic",
    )
    assert_close(
        res.f_p_value,
        ref["f_p_value"],
        rtol=_LINEAR_TOL[
            "rtol_ill_conditioned_p" if ill_conditioned else "rtol"
        ],
        atol=0.0,
        label=f"{case.label}/f_p_value",
    )


def fit_iv_case(case: iv_cases.Case):
    """IVのケースを推定する。GMMは2段階で、重みと共分散に同じカーネルを使う。"""
    df = iv_cases.frame(case.dataset)
    options = _hac_options(case, df.height)
    if case.model == "gmm":
        options |= {
            "estimator": "gmm",
            "gmm_type": "two_step",
            "gmm_weight_type": "hac",
        }
    return IV(
        with_row_time(df),
        y=iv_cases.Y,
        x_exog=list(iv_cases.X_EXOG),
        x_endog=list(iv_cases.X_ENDOG),
        instruments=list(iv_cases.INSTRUMENTS),
        options=IVOptions(**options),
    ).fit()


def check_iv_case(fixtures: dict, case: iv_cases.Case) -> None:
    """IVのケースを推定し、フィクスチャの参照値と比べる。

    参照が持たない統計量（`ivreg2r`の検定統計量・p値・信頼区間・Wald）は比べない。
    """
    res = fit_iv_case(case)
    ref = _entry(fixtures, case)
    _check_settings(res, ref, case)
    rtol, atol = _IV_TOL["rtol"], _IV_TOL["atol"]
    p_close = partial(assert_close, rtol=rtol, atol=0.0)

    if "test_stats" in ref:
        assert_inference_close(
            res,
            ref,
            case.label,
            rtol=rtol,
            atol=atol,
            p_value_check=partial(assert_dict_close, rtol=rtol, atol=0.0),
        )
        assert_close(
            res.wald_statistic,
            ref["wald_statistic"],
            rtol=rtol,
            atol=atol,
            label=f"{case.label}/wald_statistic",
        )
        p_close(
            res.wald_p_value,
            ref["wald_p_value"],
            label=f"{case.label}/wald_p_value",
        )
    else:
        assert_dict_close(
            res.params,
            ref["params"],
            f"{case.label}/params",
            rtol=rtol,
            atol=atol,
        )
        # `ivreg2r`のGMMは標準誤差の定義が違うので、係数とHansen Jだけを持つ。
        if case.model == "2sls":
            assert_dict_close(
                res.std_errors,
                ref["std_errors"],
                f"{case.label}/std_errors",
                rtol=rtol,
                atol=atol,
            )
            assert_cov_params_close(
                res.cov_params, ref["cov_params"], case.label, rtol=rtol
            )
    assert_close(
        res.overid_statistic,
        ref["overid_statistic"],
        rtol=rtol,
        atol=atol,
        label=f"{case.label}/overid_statistic",
    )
    p_close(
        res.overid_p_value,
        ref["overid_p_value"],
        label=f"{case.label}/overid_p_value",
    )
