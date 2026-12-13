"""Windmeijer（2005）補正（`IVOptions(windmeijer=True)`）の構造・API・バリデーション。

数値の正しさ（`V_c`の代数）は`engine`の単体テスト（`gmm_windmeijer.rs`の有限差分のオラクル）と
外部リファレンスとの照合（`test_iv_windmeijer_crosscheck.py`）が担う。ここは、補正が分散だけを
変えること、丁度識別で補正が0になること、使えない組み合わせが`ValidationError`になることを確かめる。
"""

from __future__ import annotations

from functools import partial

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_dict_differs,
)
from _errors import raises_error
from _helpers import ROW_TIME
from _iv_helpers import our_fit
from _tolerances import TOLERANCES
from econometricsmodels import ErrorCode, IVOptions

_TOL = TOLERANCES["iv_windmeijer"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_dict_close = partial(assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

_WINDMEIJER_CONDITION = (
    'estimator="gmm", gmm_type="two_step" and '
    'gmm_weight_type in ("robust", "cluster", "hac")'
)

# 補正が定義される（重み, 重みに対応する`cov_type`）と、その共用のオプション。
MATCHING = [
    ("robust", "hc0", {}),
    ("robust", "hc1", {}),
    ("cluster", "cluster", {"cluster": "cluster_group"}),
    ("hac", "hac", {"hac_time": ROW_TIME, "hac_lags": 3}),
]
MATCHING_IDS = ["robust-hc0", "robust-hc1", "cluster", "hac"]


def _options(weight: str, cov_type: str, extra: dict, **kwargs) -> IVOptions:
    return IVOptions(
        estimator="gmm",
        gmm_type="two_step",
        gmm_weight_type=weight,
        cov_type=cov_type,
        **extra,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_changes_only_the_covariance(
    clustered_dataset, weight, cov_type, extra
):
    plain = our_fit(
        clustered_dataset, options=_options(weight, cov_type, extra)
    )
    corrected = our_fit(
        clustered_dataset,
        options=_options(weight, cov_type, extra, windmeijer=True),
    )

    assert plain.windmeijer is False
    assert corrected.windmeijer is True
    assert corrected.params == plain.params
    assert corrected.overid_statistic == plain.overid_statistic
    assert corrected.overid_p_value == plain.overid_p_value
    assert corrected.wu_hausman_statistic == plain.wu_hausman_statistic
    assert corrected.cov_type == plain.cov_type == cov_type
    assert corrected.n_iter == plain.n_iter == 2
    # 過剰識別（操作変数2つに内生変数1つ）では`V₂`の出どころが変わり、補正で標準誤差が変わる。
    assert_dict_differs(
        corrected.std_errors,
        plain.std_errors,
        f"{weight}/{cov_type}/std_errors",
        min_rel=_TOL["min_rel_windmeijer_effect"],
    )
    # 標準誤差・z統計量・全体Waldは補正済みの分散から作られる。
    for name, se in corrected.std_errors.items():
        _close(
            se**2,
            corrected.cov_params[name][name],
            f"{name}/variance",
        )
        _close(
            corrected.test_stats[name],
            corrected.params[name] / se,
            f"{name}/z",
        )


@pytest.mark.parametrize(
    ("weight", "cov_type", "extra"), MATCHING, ids=MATCHING_IDS
)
def test_windmeijer_equals_the_uncorrected_covariance_when_just_identified(
    clustered_dataset, weight, cov_type, extra
):
    """丁度識別では`β̂₂`が`S`に依らず`D = 0`で、補正済みの分散は補正なしの一般形のサンドイッチと
    同じ値になる（`Ω̂`と`S`が同じ残差・同じ小標本補正の対応で一致する）。"""
    plain = our_fit(
        clustered_dataset,
        instruments=["z1"],
        options=_options(weight, cov_type, extra),
    )
    corrected = our_fit(
        clustered_dataset,
        instruments=["z1"],
        options=_options(weight, cov_type, extra, windmeijer=True),
    )
    label = f"{weight}/{cov_type}"
    assert_cov_params_close(
        corrected.cov_params,
        plain.cov_params,
        f"{label}/cov_params",
        rtol=_TOL["rtol"],
    )
    _dict_close(corrected.std_errors, plain.std_errors, f"{label}/std_errors")
    _close(
        corrected.wald_statistic,
        plain.wald_statistic,
        f"{label}/wald_statistic",
    )


def test_windmeijer_defaults_to_false(iv_dataset):
    assert IVOptions().windmeijer is False
    assert our_fit(iv_dataset).windmeijer is False
    gmm = our_fit(iv_dataset, options=IVOptions(estimator="gmm"))
    assert gmm.windmeijer is False


def test_windmeijer_false_is_accepted_where_it_is_not_used(iv_dataset):
    for options in (
        IVOptions(windmeijer=False),
        IVOptions(estimator="gmm", gmm_type="one_step", windmeijer=False),
    ):
        assert our_fit(iv_dataset, options=options).windmeijer is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"estimator": "gmm", "gmm_type": "one_step"},
        {
            "estimator": "gmm",
            "gmm_type": "iterated",
            "gmm_weight_type": "robust",
            "cov_type": "hc0",
        },
        # 古典的な重み（既定）は`S`がスカラー倍にしか依らず補正が0
        {"estimator": "gmm", "gmm_weight_type": "classical"},
        {"estimator": "gmm"},
    ],
    ids=["2sls", "one_step", "iterated", "classical-weight", "default-weight"],
)
def test_windmeijer_where_it_is_not_defined_is_unused(iv_dataset, kwargs):
    options = IVOptions(**kwargs, windmeijer=True)
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="windmeijer",
        condition=_WINDMEIJER_CONDITION,
    ):
        our_fit(iv_dataset, options=options)


@pytest.mark.parametrize(
    ("weight", "cov_type", "allowed", "extra"),
    [
        ("robust", "classical", ["hc0", "hc1"], {}),
        ("robust", "hc2", ["hc0", "hc1"], {}),
        ("robust", "hc3", ["hc0", "hc1"], {}),
        ("robust", "hac", ["hc0", "hc1"], {"hac_time": ROW_TIME}),
        (
            "robust",
            "cluster",
            ["hc0", "hc1"],
            {"cluster": "cluster_group"},
        ),
        ("cluster", "hc1", ["cluster"], {"cluster": "cluster_group"}),
        ("hac", "hc0", ["hac"], {"hac_time": ROW_TIME}),
    ],
)
def test_windmeijer_needs_cov_type_to_match_the_weight(
    clustered_dataset, weight, cov_type, allowed, extra
):
    options = _options(weight, cov_type, extra, windmeijer=True)
    with raises_error(
        ErrorCode.WINDMEIJER_COV_TYPE_MISMATCH,
        cov_type=cov_type,
        weight_type=weight,
        allowed=allowed,
    ):
        our_fit(clustered_dataset, options=options)
