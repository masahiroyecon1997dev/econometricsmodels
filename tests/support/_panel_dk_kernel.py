"""Driscoll-Kraay（Parzen・QS）の照合テストで、主リファレンスとクロスチェックが
共有する推定の組み立て。ケースの定義は`benchmark/panel/dk_kernel_cases.py`。"""

from __future__ import annotations

from functools import partial

import polars as pl
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_inference_close,
)
from _helpers import load_wooldridge_dataset
from _tolerances import TOLERANCES
from econometricsmodels import FE, FEIV, RE, FEIVOptions, FEOptions, REOptions

from benchmark.panel.dk_kernel_cases import (
    WAGEPAN,
    Case,
    bandwidth_option,
    csv_path,
    n_periods,
    resolved_bandwidth,
    spec,
)

_TOL = TOLERANCES["panel_dk_kernel"]

# F統計量とそのp値が丸め誤差の増幅を受ける唯一のケース（`_tolerances_panel.py`参照）。
_ILL_CONDITIONED = Case("wagepan", "re", "qs", "bw_max")

# 参照ごとの、全体の検定の統計量（`F`・`Wald`）とp値・分母の自由度の名前。
# FE-IVのクロスチェックはWald統計量を持たない。
PRIMARY = "linearmodels"
CROSSCHECK = "plm"
_F_TEST = ("f_statistic", "f_p_value", "f_df_denom")
_WALD_TEST = ("wald_statistic", "wald_p_value", "wald_df_denom")
_OVERALL_TEST = {
    (PRIMARY, "fe_one_way"): _F_TEST,
    (PRIMARY, "fe_two_way"): _F_TEST,
    (PRIMARY, "re"): _F_TEST,
    (PRIMARY, "fe_iv"): _WALD_TEST,
    (CROSSCHECK, "fe_one_way"): _F_TEST,
    (CROSSCHECK, "re"): _F_TEST,
    (CROSSCHECK, "fe_iv"): None,
}

_assert_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
# p値は絶対誤差の下限を置かない（裾のp値が0に潰れる実装を見逃さないため）。
_assert_p_close = partial(assert_close, rtol=_TOL["rtol"], atol=0.0)


def fit_case(case: Case):
    """ケースを本パッケージで推定し、`(結果, 時点数)`を返す。

    `hausman`のケースは`re`と同じREの推定（結果のハウスマン検定を比べる）。
    """
    df = (
        load_wooldridge_dataset(WAGEPAN)
        if case.dataset == WAGEPAN
        else pl.read_csv(csv_path(case.model, case.dataset))
    )
    columns = spec(case.model, case.dataset)
    t_periods = n_periods(df, case.model, case.dataset)
    options = {
        "cov_type": "dk",
        "dk_time": columns.time,
        "dk_kernel": case.kernel,
        "dk_bandwidth": bandwidth_option(case.bandwidth_key, t_periods),
    }
    if case.model == "fe_iv":
        model = FEIV(
            df,
            y=columns.y,
            x_exog=list(columns.x),
            x_endog=list(columns.x_endog),
            instruments=list(columns.instruments),
            effects=[columns.entity],
            options=FEIVOptions(**options),
        )
    elif case.model in ("re", "hausman"):
        model = RE(
            df,
            y=columns.y,
            x=list(columns.x),
            effects=[columns.entity],
            options=REOptions(**options),
        )
    else:
        effects = [columns.entity]
        if case.model == "fe_two_way":
            effects.append(columns.time)
        model = FE(
            df,
            y=columns.y,
            x=list(columns.x),
            effects=effects,
            options=FEOptions(**options),
        )
    return model.fit(), t_periods


def fixture_entry(fixtures: dict, case: Case) -> dict:
    top = "wooldridge" if case.dataset == WAGEPAN else "synthetic"
    return fixtures[top][case.dataset][case.model][case.kernel][
        case.bandwidth_key
    ]


def check_case(fixtures: dict, case: Case, reference: str) -> None:
    """ケースを推定し、フィクスチャの参照値と比べる。

    `reference`は`PRIMARY`か`CROSSCHECK`。
    """
    ref = fixture_entry(fixtures, case)
    res, t_periods = fit_case(case)
    assert res.cov_type == "dk"
    assert res.dk_kernel_used == case.kernel
    bandwidth = resolved_bandwidth(case.bandwidth_key, t_periods)
    assert res.dk_bandwidth_used == ref["bandwidth"] == bandwidth

    if case.model == "hausman":
        assert res.hausman_df == ref["hausman_df"]
        _assert_close(
            res.hausman_statistic,
            ref["hausman_statistic"],
            label=f"{case.label}/hausman_statistic",
        )
        _assert_p_close(
            res.hausman_p_value,
            ref["hausman_p_value"],
            label=f"{case.label}/hausman_p_value",
        )
        return

    assert res.stat_df == ref["stat_df"] == t_periods - 1
    assert_inference_close(
        res,
        ref,
        case.label,
        rtol=_TOL["rtol"],
        atol=_TOL["atol"],
        p_value_check=partial(assert_dict_close, rtol=_TOL["rtol"], atol=0.0),
    )

    names = _OVERALL_TEST[reference, case.model]
    if names is None:
        return
    statistic, p_value, df_denom = names
    assert getattr(res, df_denom) == t_periods - 1
    rtol = (
        _TOL["rtol_ill_conditioned"]
        if case == _ILL_CONDITIONED
        else _TOL["rtol"]
    )
    assert_close(
        getattr(res, statistic),
        ref[statistic],
        rtol=rtol,
        atol=_TOL["atol"],
        label=f"{case.label}/{statistic}",
    )
    assert_close(
        getattr(res, p_value),
        ref[p_value],
        rtol=rtol,
        atol=0.0,
        label=f"{case.label}/{p_value}",
    )
