"""連続更新GMM（`IVOptions(gmm_type="cue")`）の構造・API・バリデーション。

数値の正しさは`engine`の単体テスト（勾配の有限差分・`J`の単調性）と、
リファレンスとの照合が担う。ここは、オプションの反映・丁度識別・使えない組み合わせの
`ValidationError`・`c_stat()`の配線を確かめる。
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close
from _errors import raises_error
from _helpers import ROW_TIME, load_wooldridge_dataset
from _iv_helpers import our_fit
from _tolerances import TOLERANCES
from econometricsmodels import IV, ComputationError, ErrorCode, IVOptions

from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
)

_TOL = TOLERANCES["iv_cue"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_dict_close = partial(assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

# 重みの種類と、その重みが要るオプション。
WEIGHTS = [
    ("classical", {}),
    ("robust", {}),
    ("cluster", {"cluster": "cluster_group"}),
    ("hac", {"hac_time": ROW_TIME}),
]
WEIGHT_IDS = [weight for weight, _ in WEIGHTS]


def _fit_card(options: IVOptions):
    """Wooldridge card（相関の高い列を含む実データ）。3反復では収束しない。"""
    return IV(
        load_wooldridge_dataset("card"),
        y=CARD_Y,
        x_exog=CARD_X_EXOG,
        x_endog=CARD_X_ENDOG,
        instruments=CARD_INSTRUMENTS,
        options=options,
    ).fit()


def _cue(weight: str, extra: dict, **kwargs) -> IVOptions:
    return IVOptions(
        estimator="gmm",
        gmm_type="cue",
        gmm_weight_type=weight,
        **extra,
        **kwargs,
    )


# ── API構造 ──


@pytest.mark.parametrize(("weight", "extra"), WEIGHTS, ids=WEIGHT_IDS)
def test_cue_converges_and_echoes_the_options(
    clustered_dataset: pl.DataFrame, weight: str, extra: dict
) -> None:
    res = our_fit(clustered_dataset, options=_cue(weight, extra))
    assert res.gmm_type == "cue"
    assert res.gmm_weight_type == weight
    assert res.converged
    assert res.n_iter >= 1
    assert res.overid_test == "hansen_j"
    assert res.overid_statistic is not None
    assert res.overid_df == 1


def test_cue_uses_effective_defaults(iv_dataset: pl.DataFrame) -> None:
    """`gmm_max_iter`/`gmm_tol`が`None`でも実効既定値（100 / 1e-6）で収束する。"""
    res = our_fit(iv_dataset, options=_cue("robust", {}))
    assert res.converged
    assert res.n_iter <= 100


def test_cue_equals_2sls_when_just_identified(
    iv_dataset: pl.DataFrame,
) -> None:
    """丁度識別では最適化せず2SLSの推定値を返し、`n_iter == 2`で収束し、Hansen Jは無い。"""
    cue = our_fit(iv_dataset, instruments=["z1"], options=_cue("robust", {}))
    two_sls = our_fit(iv_dataset, instruments=["z1"], options=IVOptions())
    _dict_close(cue.params, two_sls.params, "params")
    assert cue.n_iter == 2
    assert cue.converged
    assert cue.overid_statistic is None


def test_cue_does_not_raise_when_non_convergence_is_allowed() -> None:
    """反復の上限が小さすぎると`converged`が`False`の結果を返す（`raise_on_non_convergence=False`）。
    相関の高い列（`exper`と`expersq`）がある実データ（Wooldridge card）は3反復では収束しない。
    """
    options = _cue(
        "robust", {}, gmm_max_iter=3, raise_on_non_convergence=False
    )
    res = _fit_card(options)
    assert not res.converged
    assert res.n_iter <= 3


def test_cue_c_stat_is_non_negative_and_uses_the_fit_weight(
    iv_dataset: pl.DataFrame,
) -> None:
    res = our_fit(iv_dataset, options=_cue("robust", {}))
    c = res.c_stat(instruments=["z2"])
    assert c.statistic >= 0.0
    assert c.df == 1
    # 除外操作変数だけを検定するとき、`J_e`は`fit()`のHansen Jと同じ最小値。
    _close(c.j_with_tested, res.overid_statistic, "j_with_tested")


# ── ValidationError（オプション） ──


def test_windmeijer_is_not_allowed_with_cue(iv_dataset: pl.DataFrame) -> None:
    options = _cue("robust", {}, cov_type="hc1", windmeijer=True)
    with raises_error(
        ErrorCode.OPTION_UNUSED,
        option="windmeijer",
        condition=(
            'estimator="gmm", gmm_type="two_step" and '
            'gmm_weight_type in ("robust", "cluster", "hac")'
        ),
    ):
        our_fit(iv_dataset, options=options)


@pytest.mark.parametrize("gmm_max_iter", [0, 2, 10_001])
def test_cue_gmm_max_iter_is_validated(
    iv_dataset: pl.DataFrame, gmm_max_iter: int
) -> None:
    options = _cue("robust", {}, gmm_max_iter=gmm_max_iter)
    with raises_error(
        ErrorCode.GMM_MAX_ITER_OUT_OF_RANGE,
        value=gmm_max_iter,
        min=3,
        max=10_000,
    ):
        our_fit(iv_dataset, options=options)


def test_fe_iv_does_not_accept_cue(iv_dataset: pl.DataFrame) -> None:
    """固定効果つきの推定は`cue`に未対応で、未知の値として`ValidationError`になる。"""
    from econometricsmodels import FEIV, FEIVOptions

    df = iv_dataset.with_columns(
        pl.Series("entity", [i % 20 for i in range(iv_dataset.height)]),
        pl.Series("time", [i // 20 for i in range(iv_dataset.height)]),
    )
    options = FEIVOptions(estimator="gmm", gmm_type="cue")
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE,
        option="gmm_type",
        value="cue",
        allowed=["one_step", "two_step", "iterated"],
    ):
        FEIV(
            df,
            y="y",
            x_exog=["x1"],
            x_endog=["endog1"],
            instruments=["z1", "z2"],
            effects=["entity"],
            options=options,
        ).fit()


def test_computation_error_is_the_class_of_non_convergence() -> None:
    """`raise_on_non_convergence`が既定（`True`）なら、未収束は`ComputationError`。"""
    with pytest.raises(ComputationError):
        _fit_card(_cue("robust", {}, gmm_max_iter=3))


# ── 重み別のC統計量・オプションの組み合わせ ──


@pytest.mark.parametrize(("weight", "extra"), WEIGHTS, ids=WEIGHT_IDS)
def test_cue_c_stat_is_wired_for_every_weight(
    clustered_dataset: pl.DataFrame, weight: str, extra: dict
) -> None:
    """全重みでC統計量が非負で、`J_e`が`fit()`のHansen Jと一致し、`J_e ≥ J_c`。"""
    res = our_fit(clustered_dataset, options=_cue(weight, extra))
    c = res.c_stat(instruments=["z2"])
    assert c.statistic >= 0.0
    assert c.j_with_tested + 1e-9 >= c.j_without_tested
    _close(c.j_with_tested, res.overid_statistic, f"{weight}: j_with_tested")


def test_cue_c_stat_is_undefined_when_the_minimization_does_not_converge() -> (
    None
):
    """最小化が収束しないC統計量は未定義（`J`が上に外れ、差が意味を持たない）。"""
    res = _fit_card(
        _cue("robust", {}, gmm_max_iter=3, raise_on_non_convergence=False)
    )
    with pytest.raises(ComputationError):
        res.c_stat(instruments=["nearc2"])


def test_cue_without_intercept(iv_dataset: pl.DataFrame) -> None:
    res = our_fit(
        iv_dataset, options=_cue("robust", {}, include_intercept=False)
    )
    assert "const" not in res.param_names
    assert res.converged


def test_cue_confidence_level_changes_interval_width(
    iv_dataset: pl.DataFrame,
) -> None:
    wide = our_fit(
        iv_dataset, options=_cue("robust", {}, confidence_level=0.99)
    )
    narrow = our_fit(
        iv_dataset, options=_cue("robust", {}, confidence_level=0.80)
    )
    _dict_close(wide.params, narrow.params, "params")
    for name in wide.param_names:
        w_lo, w_hi = wide.conf_int[name]
        n_lo, n_hi = narrow.conf_int[name]
        assert w_hi - w_lo > n_hi - n_lo


@pytest.mark.parametrize("cov_type", ["hc0", "hc1", "hc2", "hc3"])
def test_cue_with_each_robust_cov_type(
    iv_dataset: pl.DataFrame, cov_type: str
) -> None:
    res = our_fit(iv_dataset, options=_cue("robust", {}, cov_type=cov_type))
    assert res.converged
    assert res.cov_type == cov_type


def test_cue_residuals_match_the_fitted_coefficients(
    iv_dataset: pl.DataFrame,
) -> None:
    """`residuals`は`y - Xβ̂`（`β̂`はCUEの係数）。`augment()`の列と同じ。"""
    res = our_fit(iv_dataset, options=_cue("robust", {}))
    p = res.params
    expected = (
        iv_dataset["y"]
        - p["const"]
        - p["x1"] * iv_dataset["x1"]
        - p["endog1"] * iv_dataset["endog1"]
    )
    for got, want in zip(res.residuals.to_list(), expected.to_list()):
        _close(got, want, "residual")
    assert res.augment()["residuals"].to_list() == res.residuals.to_list()
