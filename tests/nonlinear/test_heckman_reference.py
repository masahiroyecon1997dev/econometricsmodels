"""Heckman の主リファレンス（R `sampleSelection::selection(method = "2step")`）との数値照合。

`classical`の係数・方程式ごとの標準誤差と分散共分散行列・`sigma`・`rho`・予測値を比べる。
`sampleSelection`が返さない量（方程式をまたぐ分散、`rho`の丸め、頑健な共分散、限界効果）は
`test_heckman_crosscheck.py`が独立な R の計算と比べる。`|ρ̂| > 1`のシナリオは、アウトカム式の
標準誤差と`sigma`・`rho`の定義が違うので、フィクスチャに持たない。
"""

from __future__ import annotations

import _heckman_checks as checks
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
)
from _tolerances import TOLERANCES

from benchmark.nonlinear.heckman_cases import REFERENCE_CASES, HeckmanCase

RTOL = TOLERANCES["heckman_reference"]["rtol"]
TARGETS = ["expected_latent", "expected_selected", "prob_selected"]
# フィクスチャが予測値を固定している先頭の行数。
PREDICT_HEAD = 10


def _cases(*groups: str) -> list:
    return [
        pytest.param(c, id=f"{c.group}-{c.key}")
        for c in REFERENCE_CASES
        if c.group in groups
    ]


SYNTHETIC = [
    pytest.param(c, id=c.group)
    for c in REFERENCE_CASES
    if c.group not in ("mroz", "no_intercept")
]


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return checks.load(checks.REFERENCE_PATH)


def _assert_matches(case: HeckmanCase, fixtures: dict) -> None:
    ref = checks.leaf(fixtures, case)
    res = checks.fit(case)
    ours = checks.flat_result(res)
    label = f"{case.group}/{case.key}"
    assert res.n_obs == ref["n_obs"]
    assert res.n_selected == ref["n_selected"]
    # 2つのブロックで本実装の全係数を覆い、予測値は3つの`target`の全行がある。
    names = [n for b in ("outcome", "selection") for n in ref[b]["params"]]
    assert sorted(names) == sorted(ours.params), label
    assert sorted(ref["predictions"]) == sorted(TARGETS), label
    for values in ref["predictions"].values():
        assert len(values) == min(PREDICT_HEAD, res.n_obs), label
    for block in ("outcome", "selection"):
        names = list(ref[block]["params"])
        assert_dict_close(
            {name: ours.params[name] for name in names},
            ref[block]["params"],
            f"{label}/{block}/params",
            rtol=RTOL,
            atol=0.0,
        )
        if "std_errors" not in ref[block]:
            assert res.rho_truncated, f"{label}: {block} has no std_errors"
            continue
        assert_dict_close(
            {name: ours.std_errors[name] for name in names},
            ref[block]["std_errors"],
            f"{label}/{block}/std_errors",
            rtol=RTOL,
            atol=0.0,
        )
        assert_cov_params_close(
            {a: {b: ours.cov_params[a][b] for b in names} for a in names},
            ref[block]["cov_params"],
            f"{label}/{block}",
            rtol=RTOL,
        )
    if res.rho_truncated:
        assert "sigma" not in ref and "rho" not in ref, label
    else:
        for name in ("sigma", "rho"):
            assert_close(
                getattr(res, name),
                ref[name],
                f"{label}/{name}",
                rtol=RTOL,
                atol=0.0,
            )
    for target, expected in ref["predictions"].items():
        predicted = res.predict(target=target).to_list()
        for i, value in enumerate(expected):
            assert_close(
                predicted[i],
                value,
                f"{label}/predict/{target}/[{i}]",
                rtol=RTOL,
                atol=0.0,
            )


# ── 凍結フィクスチャとの数値照合（合成データ） ──────────────────────────


@pytest.mark.parametrize("case", SYNTHETIC)
def test_matches_sample_selection(case, fixtures):
    _assert_matches(case, fixtures)


# ── 凍結フィクスチャとの数値照合（オプション） ──────────────────────────


@pytest.mark.parametrize("case", _cases("no_intercept"))
def test_no_intercept_matches_sample_selection(case, fixtures):
    _assert_matches(case, fixtures)


# ── 凍結フィクスチャとの数値照合（実データ: Wooldridge mroz） ──────────


@pytest.mark.parametrize("case", _cases("mroz"))
def test_mroz_matches_sample_selection(case, fixtures):
    _assert_matches(case, fixtures)
