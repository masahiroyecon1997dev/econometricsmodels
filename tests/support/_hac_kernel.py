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


def _check_settings(res, ref: dict, case, cov_type: str = "hac") -> None:
    assert res.cov_type == cov_type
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


def fit_iv_case(case: iv_cases.Case | iv_cases.CStatCase, model: str):
    """IVの`model`（`benchmark/iv/hac_kernel_cases.py`）を、`case`のデータ・カーネル・
    バンド幅で推定する。"""
    df = iv_cases.frame(case.dataset)
    options = _hac_options(case, df.height) | iv_cases.model_options(model)
    return IV(
        with_row_time(df),
        y=iv_cases.Y,
        x_exog=list(iv_cases.X_EXOG),
        x_endog=list(iv_cases.X_ENDOG),
        instruments=list(iv_cases.INSTRUMENTS),
        options=IVOptions(**options),
    ).fit()


def check_iv_case(
    fixtures: dict, case: iv_cases.Case, *, p_values_rtol: str = "rtol"
) -> None:
    """IVのケースを推定し、フィクスチャの参照値と比べる。

    比べるのは参照が持つ統計量だけ（どの参照がどの統計量を持つかは、各テストファイルの
    `test_fixture_holds_the_compared_statistics`が固定する）。`p_values_rtol`は、係数の
    p値とWaldのp値に使う許容誤差のキー（CUEは参照によらず`rtol_cue_p_values`）。
    """
    res = fit_iv_case(case, case.model)
    ref = _entry(fixtures, case)
    _check_settings(
        res, ref, case, iv_cases.model_options(case.model)["cov_type"]
    )
    rtol = _IV_TOL["rtol_cue" if case.model == "cue" else "rtol"]
    atol = _IV_TOL["atol"]
    close = partial(assert_close, rtol=rtol, atol=atol)
    p_close = partial(assert_close, rtol=rtol, atol=0.0)
    rtol_p_values = _IV_TOL[
        "rtol_cue_p_values" if case.model == "cue" else p_values_rtol
    ]

    if "test_stats" in ref:
        assert_inference_close(
            res,
            ref,
            case.label,
            rtol=rtol,
            atol=atol,
            p_value_check=partial(
                assert_dict_close, rtol=rtol_p_values, atol=0.0
            ),
        )
        close(
            res.wald_statistic,
            ref["wald_statistic"],
            label=f"{case.label}/wald_statistic",
        )
        assert_close(
            res.wald_p_value,
            ref["wald_p_value"],
            rtol=rtol_p_values,
            atol=0.0,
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
        if "std_errors" in ref:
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
    for name, attribute in (("nobs", "n_obs"), ("df_resid", "df_resid")):
        if name in ref:
            assert getattr(res, attribute) == ref[name], f"{case.label}/{name}"
    for name in (
        "overid_statistic",
        "wu_hausman_statistic",
        "kappa",
        "r_squared",
        "adj_r_squared",
    ):
        if name in ref:
            close(getattr(res, name), ref[name], label=f"{case.label}/{name}")
    for name in ("overid_p_value", "wu_hausman_p_value"):
        if name in ref:
            p_close(
                getattr(res, name), ref[name], label=f"{case.label}/{name}"
            )


def check_compared_statistics(
    fixtures: dict, cases: list, expected: dict[str, set[str]]
) -> None:
    """各ケースの参照が、比べる統計量のキーを過不足なく持つことを確かめる（`check_iv_case`は
    持つキーだけを比べるので、欠けても比較が黙って減るだけになる）。

    `expected`はモデル名ごとのキーの集合。`cov_params`と`bandwidth`は含めて数える。
    """
    for case in cases:
        assert set(_entry(fixtures, case)) == expected[case.model], case.label


def check_c_stat_case(
    fixtures: dict,
    case: iv_cases.CStatCase,
    tests: dict[str, tuple[list[str], list[str]]],
) -> None:
    """2段階GMMと2SLSの`c_stat()`を、フィクスチャの参照値と比べる。"""
    ref = fixtures["synthetic"][case.dataset]["c_stat"][case.kernel][
        case.bandwidth_key
    ]
    assert set(ref["tests"]) == set(tests)
    rtol = _IV_TOL["rtol"]
    for model in ("gmm", "2sls"):
        res = fit_iv_case(case, model)
        assert res.hac_bandwidth_used == ref["bandwidth"]
        for name, (variables, instruments) in tests.items():
            got = res.c_stat(
                variables=variables or None, instruments=instruments or None
            )
            want = ref["tests"][name]
            where = f"{case.label}/{model}/{name}"
            assert got.df == want["df"], where
            for key in (
                "statistic",
                "p_value",
                "j_with_tested",
                "j_without_tested",
            ):
                # 検定しない側が丁度識別のとき、J_cは本実装でもRでも0。
                assert_close(
                    getattr(got, key),
                    want[key],
                    rtol=rtol,
                    atol=_IV_TOL["atol_just_identified"]
                    if key == "j_without_tested"
                    else 0.0,
                    label=f"{where}/{key}",
                )
