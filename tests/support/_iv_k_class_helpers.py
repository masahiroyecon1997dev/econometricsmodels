"""`test_iv_k_class*.py` 共通の、ケース定義（`benchmark/iv/k_class_cases.py`）からの推定。"""

from __future__ import annotations

from _assertions import assert_p_value_close, assert_same_keys
from econometricsmodels import IV, IVOptions, IVResults

from benchmark.iv.k_class_cases import (
    K_CLASS_ESTIMATORS,
    TIME_COLUMN,
    WEIGHT_COLUMN,
    KClassCase,
    load_case_frame,
)


def k_class_options(
    case: KClassCase, estimator: str, cov_type: str
) -> IVOptions:
    """ケース・推定量の設定名（`K_CLASS_ESTIMATORS`のキー）・`cov_type`の`IVOptions`。"""
    kwargs: dict = {
        **K_CLASS_ESTIMATORS[estimator],
        "cov_type": cov_type,
        "include_intercept": case.include_intercept,
        "confidence_level": case.confidence_level,
    }
    if cov_type == "cluster":
        kwargs["cluster"] = case.cluster
    if cov_type == "hac":
        kwargs["hac_time"] = TIME_COLUMN
    if case.weighted:
        kwargs["weight"] = WEIGHT_COLUMN
    return IVOptions(**kwargs)


def k_class_fit(case: KClassCase, estimator: str, cov_type: str) -> IVResults:
    return IV(
        load_case_frame(case),
        y=case.y,
        x_exog=case.x_exog,
        x_endog=case.x_endog,
        instruments=case.instruments,
        options=k_class_options(case, estimator, cov_type),
    ).fit()


def assert_k_class_p_values_close(
    ours: dict[str, float],
    ref: dict[str, float],
    label: str,
    *,
    rtol: float,
) -> None:
    """係数のp値を裾まで相対誤差で比べる。参照値が0（倍精度の下限を下回る）の係数は、
    こちらも下限付近であることを確かめる。"""
    assert_same_keys(ours, ref, label)
    for name, expected in ref.items():
        if expected == 0.0:
            assert ours[name] < 1e-300, f"{label}/{name}: {ours[name]!r}"
        else:
            assert_p_value_close(
                ours[name], expected, f"{label}/{name}", rtol=rtol
            )
