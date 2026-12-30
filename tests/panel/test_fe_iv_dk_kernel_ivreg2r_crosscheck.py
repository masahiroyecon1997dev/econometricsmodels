"""FE-2SLS（`FEIV`）の`cov_type="dk"`のカーネル（Bartlett・Parzen・QS）の、R `ivreg2r`
（Stataの`ivreg2`の移植）とのクロスチェック。

参照値は`tests/fixtures/benchmarks/fe_iv_dk_kernel_ivreg2r_crosscheck.json`と
`fe_iv_dk_kernel_ivreg2r_cov_crosscheck.json`
（`benchmark/panel/fixtures/generate_fe_iv_dk_kernel_ivreg2r_crosscheck_fixtures.py`で生成）。
係数・標準誤差・共分散行列・全体のWald統計量を比べる。固定効果はダミー変数で表し、`small = TRUE`で
本実装の小標本補正と一致するので、スクリプトに補正を書かない。バンド幅は、Bartlett・Parzenは
`ivreg2r`が本実装の`+ 1`、QSは同じ値を取る。

独立に確かめるのは、カーネルの重み・使うラグ・時点ごとの集計と、FEIVの全体のWald統計量（これまでは
主リファレンスだけ）。比べないもの: p値と自由度（`ivreg2r`は全体のWaldを持つが、`model_f`は
ダミーを含む全係数の検定なので、傾きの係数と共分散行列から作ったF統計量を比べる）、
Kleibergen-Paap・有効F（`ivreg2r`のKP統計量の内部はBartlett固定）、Hansen J（DKでは`None`）。
`ivreg2r`は`bw <= T - 1`を要求するので、Bartlett・Parzenで本実装のバンド幅が`T - 1`のケースは無い。

役割分担（FEIVのDKのカーネル）:
    - 主リファレンス（linearmodels）: `test_panel_dk_kernel_reference.py`
    - 独立実装（R: plm＋sandwich、Parzen・QS）: `test_panel_dk_kernel_crosscheck.py`
    - 独立実装（R: ivreg2r、Bartlett・Parzen・QS）: このファイル
"""

from __future__ import annotations

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
)
from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from _panel_dk_kernel import fit_case
from _tolerances import TOLERANCES

from benchmark.panel.dk_kernel_cases import (
    Case,
    csv_path,
    ivreg2r_bandwidth,
    ivreg2r_cases,
    n_periods,
    resolved_bandwidth,
)

_TOL = TOLERANCES["fe_iv_dk_kernel_ivreg2r_crosscheck"]
CASES = ivreg2r_cases()


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(
        BENCHMARKS_DIR / "fe_iv_dk_kernel_ivreg2r_crosscheck.json"
    )


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.label)
def test_dk_kernel_matches_ivreg2r(fixtures, case) -> None:
    ref = fixtures["synthetic"][case.dataset][case.kernel][case.bandwidth_key]
    res, t_periods = fit_case(case)
    label = case.label

    assert res.cov_type == "dk"
    assert res.dk_kernel_used == case.kernel
    assert res.dk_bandwidth_used == ref["bandwidth"]
    # `ivreg2r`が受け付けるバンド幅（`bw <= T - 1`）の範囲に入っている。
    assert ivreg2r_bandwidth(case.kernel, ref["bandwidth"]) <= t_periods - 1
    assert list(res.params) == list(ref["params"]), label
    assert_dict_close(
        res.params,
        ref["params"],
        f"{label}/params",
        rtol=_TOL["rtol"],
        atol=_TOL["atol"],
    )
    assert_dict_close(
        res.std_errors,
        ref["std_errors"],
        f"{label}/std_errors",
        rtol=_TOL["rtol"],
        atol=_TOL["atol"],
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=_TOL["rtol"]
    )
    assert res.wald_df_num == ref["wald_df_num"], label
    assert_close(
        res.wald_statistic,
        ref["wald_statistic"],
        f"{label}/wald_statistic",
        rtol=_TOL["rtol"],
        atol=0.0,
    )


def test_the_cases_cover_every_kernel_and_dataset(fixtures) -> None:
    # ケースが減っても、どのテストも失敗しない（パラメータ化が一緒に減る）ので、構成を固定する。
    found = {
        (dataset, kernel, key)
        for dataset, kernels in fixtures["synthetic"].items()
        for kernel, keys in kernels.items()
        for key in keys
    }
    assert found == {(c.dataset, c.kernel, c.bandwidth_key) for c in CASES}
    assert {c.kernel for c in CASES} == {"bartlett", "parzen", "qs"}
    assert {c.dataset for c in CASES} == {
        "baseline",
        "unbalanced",
        "long_panel",
    }


def test_the_bw_max_case_is_only_for_qs() -> None:
    # `bw_max`（Bartlett・Parzenは`T - 1`）は、`ivreg2r`が受けないBartlett・Parzenには無く、QSにだけある。
    with_max = {c.kernel for c in CASES if c.bandwidth_key == "bw_max"}
    assert with_max == {"qs"}


@pytest.mark.parametrize("dataset", ["baseline", "unbalanced", "long_panel"])
def test_the_default_bandwidth_differs_from_the_fixed_ones(dataset) -> None:
    # 既定のバンド幅が固定の1・3と同じだと、`default`のケースが重複して照合が減る。
    t_periods = n_periods(
        pl.read_csv(csv_path("fe_iv", dataset)), "fe_iv", dataset
    )
    default = resolved_bandwidth(
        Case(dataset, "fe_iv", "bartlett", "default"), t_periods
    )
    assert default not in {1, 3}
    # Bartlett・Parzenは`+ 1`した値が`ivreg2r`の上限`T - 1`以下。
    assert default + 1 <= t_periods - 1
