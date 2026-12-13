"""Windmeijer（2005）補正の独立実装によるクロスチェック（R `plm::pgmm`）。

`tests/fixtures/benchmarks/iv_windmeijer_crosscheck.json`（`benchmark/iv/fixtures/
generate_iv_windmeijer_crosscheck_fixtures.py`で生成）を読み込み、動的パネルの階差GMMを
`pgmm`（`fsm="I"`、個体でクラスター）と本実装（`gmm_type="two_step"`・クラスター重み・
`windmeijer=True`）で推定して比べる。静的な線形IVのWindmeijer補正を持つパッケージは他に無く、
`pgmm`が唯一の独立実装。係数・標準誤差・分散共分散行列・全体のWald統計量・Hansen J（`pgmm`のSargan）を比べる。

- **2段階（`two_step`）**: `pgmm`の2段階はWindmeijer補正済みの分散。補正なしの分散は一致しない
  （`test_uncorrected_covariance_differs_from_pgmm`）ことで、補正が効いていることも確かめる。
- **1段階（`one_step`）**: `pgmm`の1段階は個体でクラスターしたロバストな分散で、本実装の
  `cov_type="cluster"`と同じ。補正と無関係だが、1段階目の重み`(Z'Z)⁻¹`・操作変数の組み立て・
  クラスターの分散が`pgmm`と同じであることの確認になる。
- **小標本補正**: `pgmm`は`c = (G/(G-1))((n-1)/(n-k))`を掛けない。本実装は`cov_type="cluster"`で掛けるので、
  本実装の分散を`c`で割って比べる（`G`は個体数、`n`は階差式の観測数、`k`は係数の数）。

比較しないもの: `robust`・`hac`の重み（`pgmm`はクラスターの重みだけ。エンジンの単体テストの
有限差分のオラクルが検証する）。
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_dict_differs,
)
from _constants import BENCHMARKS_DIR, DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _iv_windmeijer_helpers import arellano_bond_frame, fit_dynamic_panel
from _tolerances import TOLERANCES

from benchmark.iv.datasets import WINDMEIJER_PANEL_SCENARIOS

FIXTURE_PATH = BENCHMARKS_DIR / "iv_windmeijer_crosscheck.json"

_TOL = TOLERANCES["iv_windmeijer_crosscheck"]
_close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
_dict_close = partial(assert_dict_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

SCENARIOS = list(WINDMEIJER_PANEL_SCENARIOS)
K = 2


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)["synthetic"]


def _panel(scenario: str):
    panel = pl.read_csv(DATA_DIR / f"iv_windmeijer_panel_{scenario}.csv")
    return arellano_bond_frame(panel)


def _cluster_factor(frame: pl.DataFrame) -> float:
    """`cov_type="cluster"`の小標本補正`(G/(G-1))((n-1)/(n-k))`。"""
    n = frame.height
    g = frame["id"].n_unique()
    return (g / (g - 1)) * ((n - 1) / (n - K))


def _scaled(cov: dict[str, dict[str, float]], factor: float) -> dict:
    return {
        row: {col: value / factor for col, value in values.items()}
        for row, values in cov.items()
    }


# ── 凍結フィクスチャとの数値照合（合成データ） ──


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_two_step_windmeijer_matches_pgmm(crosscheck, scenario):
    frame, instruments = _panel(scenario)
    ref = crosscheck[scenario]["two_step"]
    res = fit_dynamic_panel(
        frame, instruments, gmm_type="two_step", windmeijer=True
    )
    label = f"{scenario}/two_step"
    factor = _cluster_factor(frame)

    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    _dict_close(res.params, ref["params"], f"{label}/params")
    assert_cov_params_close(
        _scaled(res.cov_params, factor),
        ref["cov_params"],
        f"{label}/cov_params",
        rtol=_TOL["rtol"],
    )
    _dict_close(
        {name: se / factor**0.5 for name, se in res.std_errors.items()},
        ref["std_errors"],
        f"{label}/std_errors",
    )
    # `pgmm`の分散は小標本補正なしなので、本実装の全体Wald（補正した分散から）は`pgmm`の`1/c`倍。
    _close(
        res.wald_statistic * factor,
        ref["wald_statistic"],
        f"{label}/wald_statistic",
    )
    assert ref["wald_df"] == K, f"{label}/wald_df"
    # `pgmm`の2段階のSargan統計量は、1段階目の残差で作った重みで評価したHansen J。
    _close(
        res.overid_statistic, ref["hansen_j_statistic"], f"{label}/hansen_j"
    )
    assert res.overid_df == ref["hansen_j_df"], f"{label}/hansen_j_df"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_one_step_cluster_matches_pgmm(crosscheck, scenario):
    frame, instruments = _panel(scenario)
    ref = crosscheck[scenario]["one_step"]
    res = fit_dynamic_panel(frame, instruments, gmm_type="one_step")
    label = f"{scenario}/one_step"

    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    _dict_close(res.params, ref["params"], f"{label}/params")
    assert_cov_params_close(
        _scaled(res.cov_params, _cluster_factor(frame)),
        ref["cov_params"],
        f"{label}/cov_params",
        rtol=_TOL["rtol"],
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_uncorrected_covariance_differs_from_pgmm(crosscheck, scenario):
    """補正なしの分散は`pgmm`の補正済みの分散と一致しない。補正が効いていること、
    照合が補正の有無に鈍感でないことの確認。"""
    frame, instruments = _panel(scenario)
    ref = crosscheck[scenario]["two_step"]
    plain = fit_dynamic_panel(
        frame, instruments, gmm_type="two_step", windmeijer=False
    )
    factor = _cluster_factor(frame)
    assert_dict_differs(
        {name: se / factor**0.5 for name, se in plain.std_errors.items()},
        ref["std_errors"],
        f"{scenario}/uncorrected_std_errors",
        min_rel=_TOL["min_rel_windmeijer_effect"],
    )
