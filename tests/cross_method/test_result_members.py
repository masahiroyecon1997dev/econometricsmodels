"""結果クラスの公開メンバーの、プロパティとメソッドの区分を固定する。

規則: `fit()`とそのオプションだけで決まる推定結果はプロパティ。呼び出し側が何かを指定できるもの、
`fit()`が計算しない事後診断（引数が無くても）、別の形への変換はメソッド
（`docs/guide/api-conventions.md`「Properties and methods of results」）。
"""

from __future__ import annotations

import inspect

import econometricsmodels
import pytest

_LINEAR = {
    "params_table",
    "predict",
    "augment",
    "white_test",
    "breusch_pagan_test",
    "breusch_godfrey_test",
    "jarque_bera_test",
    "reset_test",
    "durbin_watson_test",
}
_CHOICE = {
    "params_table",
    "predict",
    "augment",
    "pred_table",
    "marginal_effects",
    "marginal_effects_cov",
}
_IV = {
    "params_table",
    "augment",
    "cragg_donald",
    "kleibergen_paap",
    "effective_f",
    "c_stat",
}
_PANEL = {"params_table", "augment"}

# 結果クラスの全ての公開メソッド。ここに無い公開メンバーはプロパティでなければならない。
METHODS: dict[str, set[str]] = {
    "DIDResults": {"params_table", "pre_trend_test"},
    "OLSResults": _LINEAR,
    "WLSResults": _LINEAR,
    "LogitResults": _CHOICE,
    "ProbitResults": _CHOICE,
    "TobitResults": _CHOICE - {"pred_table"} | {"censoring_fit_check"},
    "HeckmanResults": _CHOICE,
    "MultinomialLogitResults": _CHOICE,
    "OrderedLogitResults": _CHOICE | {"cutpoint_identification_check"},
    "OrderedProbitResults": _CHOICE | {"cutpoint_identification_check"},
    "IVResults": _IV,
    "FEResults": _PANEL,
    "FEIVResults": _IV,
    "REResults": _PANEL,
}


def test_every_result_class_is_listed() -> None:
    exported = {n for n in econometricsmodels.__all__ if n.endswith("Results")}
    assert set(METHODS) == exported


@pytest.mark.parametrize("name", sorted(METHODS))
def test_public_members_are_properties_except_the_listed_methods(
    name: str,
) -> None:
    cls = getattr(econometricsmodels, name)
    members = {
        member: inspect.getattr_static(cls, member)
        for member, _ in inspect.getmembers(cls)
        if not member.startswith("_")
    }
    methods = {m for m, value in members.items() if inspect.isfunction(value)}
    assert methods == METHODS[name]
    others = set(members) - methods
    assert [m for m in others if not isinstance(members[m], property)] == []
