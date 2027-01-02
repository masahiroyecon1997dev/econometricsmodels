"""参照値との照合に使うp値の比較（`_assertions.assert_p_value_floored`）の判定。

下限（`atol`）より小さいp値が`0`や桁の違う値でも通ってしまうと、参照値の計算の誤りや
本実装の裾の崩れに気づけないため、判定そのものを固定する。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _assertions import assert_fields_close, assert_p_value_floored

# このファイルは比較ヘルパーの挙動を確かめるので、許容誤差は判定の境界を作るための値を直接書く。
_LOOSE = {"rtol": 1e-8, "atol": 1e-10}


@pytest.mark.parametrize(
    ("ours", "ref"),
    [
        (0.0, 1e-40),  # 本実装が0に潰れた
        (1e-20, 0.0),  # 参照値が`1 - cdf`で0に潰れた
        (2e-40, 1e-40),  # 下限より小さい値が2倍ずれた
        (1.0e-30, 6.0e-15),
    ],
)
def test_tail_mismatch_under_the_floor_fails(ours, ref):
    with pytest.raises(AssertionError):
        assert_p_value_floored(ours, ref, "p_value", **_LOOSE)


@pytest.mark.parametrize("rtol", [1e-8, 0.5, 2.0])
def test_zero_never_passes_for_a_representable_reference(rtol):
    with pytest.raises(AssertionError):
        assert_p_value_floored(0.0, 1e-300, "p_value", rtol=rtol, atol=1.0)


@pytest.mark.parametrize("ours", [0.0, 5e-320])
def test_underflowed_reference_accepts_an_underflowed_value(ours):
    assert_p_value_floored(ours, 0.0, "p_value", **_LOOSE)


def test_tail_allows_the_error_amplified_from_the_statistic():
    # 2|ln 1e-100| ≈ 461倍まで。相対誤差1e-6は`rtol=1e-8`の統計量から出うる。
    assert_p_value_floored(1e-100 * (1 + 1e-6), 1e-100, "p_value", **_LOOSE)
    with pytest.raises(AssertionError, match="p-value tail"):
        assert_p_value_floored(
            1e-100 * (1 + 1e-5), 1e-100, "p_value", **_LOOSE
        )


def test_it_is_not_looser_than_the_floored_comparison():
    # 裾の検査（約9e-8まで）は通るが、`max(rtol * ref, atol)`を超える差は失敗する。
    with pytest.raises(AssertionError, match="diff="):
        assert_p_value_floored(
            0.01 * (1 + 5e-8), 0.01, "p_value", rtol=1e-8, atol=1e-12
        )


def test_absolute_only_comparison_skips_the_tail_check():
    assert_p_value_floored(2e-9, 1e-9, "p_value", rtol=0.0, atol=1e-3)


def test_fields_named_p_value_use_the_tail_check():
    result = SimpleNamespace(f_p_value=0.0)
    with pytest.raises(AssertionError):
        assert_fields_close(
            result, {"f_p_value": 1e-40}, ("f_p_value",), "x", **_LOOSE
        )
