"""全手法共通の、`ValidationError`が報告される順序のテスト。

誤りが2つ同時にある入力で、どちらのエラーが先に出るかを固定する。順序は次の段階で
決まり、先の段階の誤りが常に後の段階の誤りより先に報告される
（`docs/guide/validation.md`「Order in which errors are reported」）。

1. 型の誤り（`TypeError`。ここでは扱わない）
2. オプションの値: `estimator` → `cov_type` → `gmm_type` → `gmm_weight_type` →
   `solver` → `variance_method`。使われないオプションの未知の値も報告する
3. オプションの組合せ: 使われないオプション → 必須オプションの欠落
   （`cov_type`の`hac`/`dk`が先、`gmm_weight_type`の`hac`が後） →
   整数値だけを受けるカーネルへの非整数の`dk_bandwidth`（FE/RE/FEIV）
4. ロールの構造: `x`が空 → ロール間の重複（`y`・`weight`・`effects`・`x`） → `x`内の重複 →
   `dk_time`のロール → `"const"`などの名前の衝突
   （FE/REの`effects`の列数の検査は、これより前に行われる）
5. `y`・`x`などモデルの列（存在・dtype・欠損値）。順序は`y` → `x` → `effects`
   （Heckmanは`y` → `x` → `selected` → `x_select`）
6. オプションの列（`cluster`・`hac_time`・`dk_time`・GMMの重み行列の列）
7. エンジンの検査。設定値 → データの大きさに依る検査の順:
   `confidence_level` → `max_iter` → `tol` → `gmm_max_iter` → `gmm_tol` →
   `y`の値・打ち切り境界（Logit/Probit/Tobit）。順序モデルは`y`の値を
   整数 → カテゴリ数 → 欠番の順に調べ、閾値の名前との衝突 → 定数の`y` → 定数の列が続く。
   観測数の不足は、故障が入力の行を
   変えられないので、`test_confidence_level_is_reported_before_the_observation_count`が
   別に確かめる

故障を1つずつ`FAULTS`に定義し、手法ごとに「その手法に当てはまる故障」を総当たりで
2つ組み合わせる。順位（段階と段階内の順）が違う組について、順位が早い故障のエラーが
出ることを確かめる。2つの故障が互いの成立を打ち消す組（片方が`cov_type`を書き換えて、
もう片方の故障が「使われている」状態になる等）と、同じキーに別の値を入れる組は、
組合せから除く（`compose`）。

同じ順位の組は、手法ごとの`SAME_RANK_ORDER`に書いた順序で確かめる（未使用のオプション
同士、`y`と`weight`の重複、`x_exog`・`x_endog`・`instruments`の列の探索順等）。この順序は
実装が今決めているもので、公開の契約ではない。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import pytest
from _dtype_helpers import make_frame
from _errors import raises_error
from econometricsmodels import (
    DID,
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    ComputationError,
    DIDOptions,
    ErrorCode,
    FEIVOptions,
    FEOptions,
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    REOptions,
    Tobit,
    TobitOptions,
    ValidationError,
    WLSOptions,
)

Changes = tuple[dict[str, Any], dict[str, Any]]

# ── 手法 ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Method:
    """手法ごとの呼び出し方と、当てはまる故障の違い。"""

    name: str
    # `(data, args, options_kwargs)`から`fit()`を呼ぶ。
    run: Callable[[pl.DataFrame, dict[str, Any], dict[str, Any]], object]
    base_args: dict[str, Any]
    # この手法に当てはまる故障の`id`。
    faults: tuple[str, ...]
    # 故障を混ぜる前から指定しているオプション（IVのGMMの`estimator`等）。
    base_opts: dict[str, Any] = field(default_factory=dict)
    # 時間順の列を取る`cov_type`（OLS/WLS/IVは`hac`、FE/REは`dk`）とそのオプション名。
    time_cov_type: str | None = None
    time_option: str | None = None
    # `x`にあたるロール名（IVは外生変数の`x_exog`）。
    x_role: str = "x"


def _simple(model_cls, options_cls):
    def run(df, args, opts):
        return model_cls(df, options=options_cls(**opts), **args).fit()

    return run


_X = ["x1", "x2"]
_LINEAR_FAULTS = (
    "uint128_y",
    "uint128_x",
    "uint128_cluster",
    "unknown_cov_type",
    "unknown_hac_kernel",
    "unused_cluster",
    "unused_hac_bandwidth",
    "unused_hac_kernel",
    "unused_hac_time",
    "fractional_hac_bandwidth",
    "missing_time_option",
    "missing_cluster_option",
    "duplicate_x",
    "y_in_x",
    "const_in_x",
    "empty_x",
    "missing_y",
    "missing_x",
    "missing_cluster_column",
    "missing_time_column",
    "bad_confidence_level",
)
_NONLINEAR_FAULTS = (
    "uint128_y",
    "uint128_x",
    "uint128_cluster",
    "unknown_cov_type",
    "unknown_solver",
    "unused_cluster",
    "missing_cluster_option",
    "duplicate_x",
    "y_in_x",
    "const_in_x",
    "empty_x",
    "missing_y",
    "missing_x",
    "missing_cluster_column",
    "bad_confidence_level",
    "bad_max_iter",
    "bad_tol",
)
# 順序モデルは切片を持たない（閾値が切片の役割をする）ので、`"const"`との衝突は当てはめない。
_ORDERED_FAULTS = (
    *(f for f in _NONLINEAR_FAULTS if f != "const_in_x"),
    "non_integer_y",
    "two_category_y",
    "gap_in_categories",
    "cutpoint_in_x",
    "constant_ordered_y",
    "constant_x_with_cutpoints",
)
# 多項ロジットは順序モデルと同じ`y`のカテゴリの検査（上限は10）に、基準カテゴリの検査が加わる。
_MULTINOMIAL_FAULTS = (
    *_NONLINEAR_FAULTS,
    "non_integer_y",
    "two_category_y_multinomial",
    "gap_in_categories",
    "base_category_not_in_outcome",
    "constant_ordered_y",
)
# Heckmanは非線形モデルの故障に、`estimator`と、選択式の引数（`selected`・`x_select`）の故障が加わる。
_HECKMAN_FAULTS = (
    *_NONLINEAR_FAULTS,
    "unknown_estimator",
    "empty_x_select",
    "duplicate_x_select",
    "missing_selected",
    "missing_x_select",
    "no_exclusion_restriction",
    "non_binary_selection",
)
_IV_FAULTS = (
    "uint128_y",
    "uint128_x",
    "uint128_cluster",
    "unknown_estimator",
    "unknown_cov_type",
    "unknown_gmm_type",
    "unknown_gmm_weight_type",
    "unknown_hac_kernel",
    "unused_cluster",
    "unused_hac_bandwidth",
    "unused_hac_kernel",
    "unused_hac_time",
    "fractional_hac_bandwidth",
    "unused_gmm_max_iter",
    "unused_gmm_tol",
    "unused_raise_on_non_convergence",
    "missing_time_option",
    "missing_cluster_option",
    "duplicate_x",
    "duplicate_endog",
    "duplicate_instrument",
    "y_in_x",
    "shared_endog_exog",
    "shared_instrument_endog",
    "const_in_x",
    "const_in_endog",
    "const_in_instrument",
    "empty_x",
    "missing_y",
    "missing_x",
    "missing_endog",
    "missing_instrument",
    "missing_cluster_column",
    "missing_time_column",
    "bad_confidence_level",
)
_IV_LIML_FAULTS = (*_IV_FAULTS, "unused_kappa", "bad_fuller_alpha")
_IV_KCLASS_FAULTS = (
    *_IV_FAULTS,
    "unused_fuller_alpha",
    "missing_kappa",
    "bad_kappa",
)
_PANEL_FAULTS = (
    "uint128_y",
    "uint128_x",
    "uint128_cluster",
    "unknown_cov_type",
    "unused_cluster",
    "unused_dk_bandwidth",
    "unused_dk_time",
    "unused_dk_kernel",
    "unknown_dk_kernel",
    "missing_time_option",
    "missing_cluster_option",
    "fractional_dk_bandwidth",
    "duplicate_x",
    "duplicate_effects",
    "y_in_x",
    "empty_x",
    "effects_empty",
    "effects_too_many",
    "effects_second_is_y",
    "dk_time_is_y",
    "missing_y",
    "missing_x",
    "missing_effects_first",
    "missing_effects_second",
    "missing_cluster_column",
    "missing_time_column",
    "bad_confidence_level",
)
# DIDの列の引数は`y`・`treated`・`time`・`treatment_time`・`entity`の順に読み、その後に
# オプションの`covariates`・`cluster`の列を読む。
_DID_FAULTS = (
    "unknown_cov_type",
    "unknown_control_group",
    "unknown_relative_time",
    "negative_anticipation",
    "unused_repeated_cross_section",
    "unused_cluster",
    "missing_repeated_cross_section",
    "missing_cluster_option",
    "treated_is_y",
    "duplicate_covariates",
    "uint128_y",
    "uint128_cluster",
    "missing_y",
    "missing_treated",
    "missing_time",
    "missing_treatment_time",
    "missing_entity",
    "missing_covariate",
    "missing_cluster_column",
    "bad_confidence_level",
    "non_binary_treated",
)
_DID_ARGS = {
    "y": "y",
    "treated": "d",
    "treatment_time": "start",
    "entity": "entity",
    "time": "t",
}
_IV_ARGS = {
    "y": "y",
    "x_exog": ["x2"],
    "x_endog": ["x1"],
    "instruments": ["z", "z2"],
}
_PANEL_ARGS = {"y": "y", "x": _X, "effects": ["entity"]}
_FE_IV_ARGS = {**_IV_ARGS, "effects": ["entity"]}
# FEIVの`x_endog`・`instruments`の空の検査は`effects`の列数の次。FEIVは固定効果が切片を
# 吸収して切片を足さないので、`const_in_x`は当てはめない。
_FE_IV_FAULTS = (
    *_PANEL_FAULTS,
    "duplicate_endog",
    "duplicate_instrument",
    "shared_endog_exog",
    "shared_instrument_endog",
    "missing_endog",
    "missing_instrument",
)
_FE_GMM_FAULTS = (
    *_FE_IV_FAULTS,
    "unknown_gmm_type",
    "unknown_gmm_weight_type",
    "unused_gmm_max_iter",
    "unused_gmm_tol",
    "unused_raise_on_non_convergence",
    "unused_gmm_weight_type",
    "missing_weight_cluster_option",
)

METHODS = [
    Method(
        "ols",
        _simple(OLS, OLSOptions),
        {"y": "y", "x": _X},
        _LINEAR_FAULTS,
        time_cov_type="hac",
        time_option="hac_time",
    ),
    Method(
        "wls",
        _simple(WLS, WLSOptions),
        {"y": "y", "x": _X, "weight": "w"},
        (*_LINEAR_FAULTS, "weight_is_y", "missing_weight"),
        time_cov_type="hac",
        time_option="hac_time",
    ),
    Method(
        "logit",
        _simple(Logit, LogitOptions),
        {"y": "y01", "x": _X},
        (*_NONLINEAR_FAULTS, "non_binary_y"),
    ),
    Method(
        "probit",
        _simple(Probit, ProbitOptions),
        {"y": "y01", "x": _X},
        (*_NONLINEAR_FAULTS, "non_binary_y"),
    ),
    Method(
        "tobit",
        _simple(Tobit, TobitOptions),
        {"y": "yc", "x": _X},
        (*_NONLINEAR_FAULTS, "sigma_in_x", "bad_censoring_bounds"),
    ),
    Method(
        "heckman",
        _simple(Heckman, HeckmanOptions),
        {"y": "ys", "x": _X, "selected": "s", "x_select": ["x1", "z"]},
        _HECKMAN_FAULTS,
    ),
    Method(
        "heckman_mle",
        _simple(Heckman, HeckmanOptions),
        {"y": "ys", "x": _X, "selected": "s", "x_select": ["x1", "z"]},
        _HECKMAN_FAULTS,
        base_opts={"estimator": "mle"},
    ),
    Method(
        "multinomial_logit",
        _simple(MultinomialLogit, MultinomialLogitOptions),
        {"y": "yo", "x": _X},
        _MULTINOMIAL_FAULTS,
    ),
    Method(
        "ordered_logit",
        _simple(OrderedLogit, OrderedLogitOptions),
        {"y": "yo", "x": _X},
        _ORDERED_FAULTS,
    ),
    Method(
        "ordered_probit",
        _simple(OrderedProbit, OrderedProbitOptions),
        {"y": "yo", "x": _X},
        _ORDERED_FAULTS,
    ),
    Method(
        "iv",
        _simple(IV, IVOptions),
        _IV_ARGS,
        (*_IV_FAULTS, "unused_kappa", "unused_fuller_alpha"),
        time_cov_type="hac",
        time_option="hac_time",
        x_role="x_exog",
    ),
    Method(
        "iv_gmm",
        _simple(IV, IVOptions),
        _IV_ARGS,
        (
            *_IV_FAULTS,
            "unused_kappa",
            "unused_fuller_alpha",
            "unused_gmm_weight_type",
            "missing_weight_time_option",
            "missing_weight_cluster_column",
            "missing_weight_cluster_option",
            "bad_gmm_max_iter",
            "bad_gmm_tol",
        ),
        base_opts={"estimator": "gmm"},
        time_cov_type="hac",
        time_option="hac_time",
        x_role="x_exog",
    ),
    Method(
        "iv_liml",
        _simple(IV, IVOptions),
        _IV_ARGS,
        _IV_LIML_FAULTS,
        base_opts={"estimator": "liml"},
        time_cov_type="hac",
        time_option="hac_time",
        x_role="x_exog",
    ),
    Method(
        "iv_kclass",
        _simple(IV, IVOptions),
        _IV_ARGS,
        _IV_KCLASS_FAULTS,
        base_opts={"estimator": "kclass", "kappa": 0.5},
        time_cov_type="hac",
        time_option="hac_time",
        x_role="x_exog",
    ),
    Method(
        "fe",
        _simple(FE, FEOptions),
        _PANEL_ARGS,
        (*_PANEL_FAULTS, "bad_max_iter", "bad_tol"),
        time_cov_type="dk",
        time_option="dk_time",
    ),
    Method(
        "feiv",
        _simple(FEIV, FEIVOptions),
        _FE_IV_ARGS,
        (*_FE_IV_FAULTS, "bad_max_iter", "bad_tol"),
        time_cov_type="dk",
        time_option="dk_time",
        x_role="x_exog",
    ),
    Method(
        "feiv_gmm",
        _simple(FEIV, FEIVOptions),
        _FE_IV_ARGS,
        (
            *_FE_GMM_FAULTS,
            "bad_max_iter",
            "bad_tol",
            "bad_gmm_max_iter",
            "bad_gmm_tol",
        ),
        base_opts={"estimator": "gmm"},
        time_cov_type="dk",
        time_option="dk_time",
        x_role="x_exog",
    ),
    Method(
        "re",
        _simple(RE, REOptions),
        _PANEL_ARGS,
        (*_PANEL_FAULTS, "unknown_variance_method", "unused_null_model"),
        time_cov_type="dk",
        time_option="dk_time",
    ),
    Method("did", _simple(DID, DIDOptions), _DID_ARGS, _DID_FAULTS),
]

# ── 故障 ─────────────────────────────────────────────────────────────


def _arg_role(method: Method) -> str:
    """`empty_x`が指摘する、空のリストを渡した引数（IVは`x_endog`）。"""
    return "x_endog" if "x_endog" in method.base_args else "x"


def _dup_x(method: Method) -> dict[str, Any]:
    return {
        "column": method.base_args[method.x_role][0],
        "argument": method.x_role,
    }


def _y_in_x(method: Method) -> dict[str, Any]:
    return {
        "column": method.base_args["y"],
        "argument": "y",
        "other_argument": method.x_role,
    }


def _time_cov_code(method: Method) -> ErrorCode:
    """`hac`は`HAC_TIME_REQUIRED`、`dk`は`DK_TIME_REQUIRED`。"""
    if method.time_cov_type == "dk":
        return ErrorCode.DK_TIME_REQUIRED
    return ErrorCode.HAC_TIME_REQUIRED


def _time_cov_params(method: Method) -> dict[str, Any]:
    if method.time_cov_type == "dk":
        return {}
    return {"setting": "cov_type"}


def _unknown(option: str) -> dict[str, Any]:
    # 入力は常に`bogus`。受け付ける値の一覧（`allowed`）は手法ごとに違い、
    # 各手法の`*_validation.py`が確かめる。
    return {"option": option, "value": "bogus"}


@dataclass(frozen=True)
class Fault:
    """入力に混ぜる誤り1つ。`rank`が小さいほど先に報告される。

    エラーは次のいずれかで照合する。

    - `code`と`params`（構造化されたエラー。`code`は手法によって変わるなら
      `Method`から`ErrorCode`を返す関数、`params`は`Method`から`dict`を返す
      関数でもよい。渡したキーだけ比較する）
    - `column`（と`argument`）: `COLUMN_NOT_FOUND`
    - `marker`: まだ構造化していないエラーの文面（正規表現）
    """

    id: str
    rank: tuple[int, int]
    marker: str = ""
    # 列が存在しない故障は、文面ではなく`COLUMN_NOT_FOUND`の`column`（と、その列を
    # 渡した引数`argument`。手法によって引数名が変わる故障は`None`）で照合する。
    column: str | None = None
    argument: str | None = None
    code: ErrorCode | Callable[[Method], ErrorCode] | None = None
    params: dict[str, Any] | Callable[[Method], dict[str, Any]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        # 文面も列もコードも指定しない故障は、`match=""`で何にでも一致して検査が空になる。
        if not self.marker and self.column is None and self.code is None:
            raise ValueError(
                f"fault {self.id!r} needs a marker, a column or a code"
            )


# 順位の第1要素が段階、第2要素が段階内の順。段階2の第2要素は仕様の報告順
# （estimator → cov_type → gmm_type → gmm_weight_type → solver → variance_method → hac_kernel / dk_kernel。HACとDKは同じ手法に無い）。
# 段階3は使われないオプション(0) → `kappa`の欠落と`cov_type`の必須オプションの欠落(1) →
# `gmm_weight_type`の必須オプションの欠落(2) → 非整数の`hac_bandwidth`・`dk_bandwidth`(3)。段階6は`cov_type`の列(0, 1)が先、
# GMMの重み行列の列(2)が後。段階7は`confidence_level`(0) → `max_iter`・`kappa`・`fuller_alpha`(1) → `tol`(2) →
# `gmm_max_iter`(3) → `gmm_tol`(4) → `y`の値・打ち切り境界(5)。順序モデルは`y`の値を
# 整数(5) → カテゴリ数(6) → 欠番(7)の順に調べ、閾値の名前との衝突(8) → 定数の`y`(9) →
# 定数の列(10)が続く。
# 同じ順位の故障は`rank`では組にせず、`SAME_RANK_ORDER`が手法ごとの順序を持つ。
FAULTS = {
    f.id: f
    for f in [
        Fault(
            "unknown_estimator",
            (2, 0),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("estimator"),
        ),
        Fault(
            "unknown_cov_type",
            (2, 1),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("cov_type"),
        ),
        Fault(
            "unknown_gmm_type",
            (2, 2),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("gmm_type"),
        ),
        Fault(
            "unknown_gmm_weight_type",
            (2, 3),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("gmm_weight_type"),
        ),
        Fault(
            "unknown_solver",
            (2, 4),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("solver"),
        ),
        Fault(
            "unknown_variance_method",
            (2, 5),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("variance_method"),
        ),
        Fault(
            "unknown_dk_kernel",
            (2, 6),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("dk_kernel"),
        ),
        Fault(
            "unknown_hac_kernel",
            (2, 6),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("hac_kernel"),
        ),
        Fault(
            "unused_hac_kernel",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "hac_kernel"},
        ),
        Fault(
            "fractional_hac_bandwidth",
            (3, 3),
            code=ErrorCode.HAC_BANDWIDTH_NOT_INTEGER,
            params={"value": 2.5},
        ),
        Fault(
            "unused_kappa",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "kappa"},
        ),
        Fault(
            "unused_fuller_alpha",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "fuller_alpha"},
        ),
        Fault("missing_kappa", (3, 1), code=ErrorCode.KAPPA_REQUIRED),
        Fault(
            "bad_kappa",
            (7, 1),
            code=ErrorCode.KAPPA_OUT_OF_RANGE,
            params={"value": -1.0},
        ),
        Fault(
            "bad_fuller_alpha",
            (7, 1),
            code=ErrorCode.FULLER_ALPHA_NOT_POSITIVE_FINITE,
            params={"value": 0.0},
        ),
        Fault(
            "unused_cluster",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "cluster"},
        ),
        Fault(
            "unused_hac_bandwidth",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "hac_bandwidth"},
        ),
        Fault(
            "unused_dk_bandwidth",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "dk_bandwidth"},
        ),
        Fault(
            "unused_dk_kernel",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "dk_kernel"},
        ),
        Fault(
            "unused_dk_time",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "dk_time"},
        ),
        Fault(
            "unused_gmm_max_iter",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "gmm_max_iter"},
        ),
        Fault(
            "unused_gmm_tol",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "gmm_tol"},
        ),
        Fault(
            "unused_hac_time",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "hac_time"},
        ),
        Fault(
            "unused_raise_on_non_convergence",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "raise_on_non_convergence"},
        ),
        Fault(
            "unused_null_model",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "null_model"},
        ),
        Fault(
            "unused_gmm_weight_type",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "gmm_weight_type"},
        ),
        Fault(
            "missing_time_option",
            (3, 1),
            code=_time_cov_code,
            params=_time_cov_params,
        ),
        Fault(
            "missing_cluster_option",
            (3, 1),
            code=ErrorCode.CLUSTER_REQUIRED,
            params={"setting": "cov_type"},
        ),
        Fault(
            "missing_weight_cluster_option",
            (3, 2),
            code=ErrorCode.CLUSTER_REQUIRED,
            params={"setting": "gmm_weight_type"},
        ),
        Fault(
            "missing_weight_time_option",
            (3, 2),
            code=ErrorCode.HAC_TIME_REQUIRED,
            params={"setting": "gmm_weight_type"},
        ),
        Fault(
            "fractional_dk_bandwidth",
            (3, 3),
            code=ErrorCode.DK_BANDWIDTH_NOT_INTEGER,
            params={"value": 2.5},
        ),
        Fault(
            "duplicate_x",
            (4, 3),
            code=ErrorCode.ROLE_DUPLICATE_COLUMN,
            params=_dup_x,
        ),
        Fault(
            "duplicate_endog",
            (4, 3),
            code=ErrorCode.ROLE_DUPLICATE_COLUMN,
            params={"column": "x1", "argument": "x_endog"},
        ),
        Fault(
            "duplicate_instrument",
            (4, 3),
            code=ErrorCode.ROLE_DUPLICATE_COLUMN,
            params={"column": "z", "argument": "instruments"},
        ),
        Fault(
            "duplicate_effects",
            (4, 3),
            code=ErrorCode.ROLE_DUPLICATE_COLUMN,
            params={"column": "entity", "argument": "effects"},
        ),
        Fault(
            "shared_endog_exog",
            (4, 2),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params={
                "column": "x2",
                "argument": "x_endog",
                "other_argument": "x_exog",
            },
        ),
        Fault(
            "shared_instrument_endog",
            (4, 2),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params={
                "column": "x1",
                "argument": "instruments",
                "other_argument": "x_endog",
            },
        ),
        Fault(
            "y_in_x",
            (4, 2),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params=_y_in_x,
        ),
        Fault(
            "const_in_x",
            (4, 6),
            code=ErrorCode.INTERCEPT_NAME_COLLISION,
            params=lambda m: {"argument": m.x_role},
        ),
        Fault(
            "const_in_endog",
            (4, 6),
            code=ErrorCode.INTERCEPT_NAME_COLLISION,
            params={"argument": "x_endog"},
        ),
        Fault(
            "const_in_instrument",
            (4, 6),
            code=ErrorCode.INTERCEPT_NAME_COLLISION,
            params={"argument": "instruments"},
        ),
        Fault(
            "empty_x",
            (4, 1),
            # REは説明変数の無いモデルの指定を案内する専用の`code`。
            code=lambda m: (
                ErrorCode.NULL_MODEL_REQUIRED
                if m.name == "re"
                else ErrorCode.ROLE_EMPTY
            ),
            params=lambda m: (
                {} if m.name == "re" else {"argument": _arg_role(m)}
            ),
        ),
        Fault(
            "empty_x_select",
            (4, 1),
            code=ErrorCode.ROLE_EMPTY,
            params={"argument": "x_select"},
        ),
        Fault(
            "duplicate_x_select",
            (4, 3),
            code=ErrorCode.ROLE_DUPLICATE_COLUMN,
            params={"column": "x1", "argument": "x_select"},
        ),
        Fault(
            "weight_is_y",
            (4, 2),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params={
                "column": "y",
                "argument": "weight",
                "other_argument": "y",
            },
        ),
        Fault("sigma_in_x", (4, 6), code=ErrorCode.TOBIT_SIGMA_NAME_COLLISION),
        # FE/REの`effects`の列数の検査は、空の`x`の検査より前。
        Fault(
            "effects_empty",
            (4, 0),
            code=ErrorCode.ROLE_EMPTY,
            params={"argument": "effects"},
        ),
        Fault(
            "effects_too_many",
            (4, 0),
            code=ErrorCode.EFFECTS_TOO_MANY,
            params=lambda m: {
                "model": m.name.removesuffix("_gmm").upper(),
                "n_columns": 6,
                "max_columns": 2 if m.name == "re" else 5,
            },
        ),
        Fault(
            "effects_second_is_y",
            (4, 2),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params={
                "column": "y",
                "argument": "y",
                "other_argument": "effects",
            },
        ),
        Fault(
            "dk_time_is_y",
            (4, 5),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params={
                "column": "y",
                "argument": "dk_time",
                "other_argument": "y",
            },
        ),
        Fault(
            "uint128_y",
            (5, 0),
            code=ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
            params={"column": "u128", "dtype": "UInt128", "argument": "y"},
        ),
        Fault(
            "uint128_x",
            (5, 1),
            code=ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
            params=lambda m: {
                "column": "u128_x",
                "dtype": "UInt128",
                "argument": m.x_role,
            },
        ),
        Fault("missing_y", (5, 0), column="no_such_y", argument="y"),
        # DIDだけの故障。オプションの値は`cov_type`の後に`control_group` → `relative_time` →
        # `anticipation`、列は`y`の後に`treated` → `time` → `treatment_time` → `entity`。
        Fault(
            "unknown_control_group",
            (2, 2),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("control_group"),
        ),
        Fault(
            "unknown_relative_time",
            (2, 3),
            code=ErrorCode.OPTION_UNKNOWN_VALUE,
            params=_unknown("relative_time"),
        ),
        Fault(
            "negative_anticipation",
            (2, 4),
            code=ErrorCode.ANTICIPATION_NEGATIVE,
            params={"value": -1},
        ),
        Fault(
            "unused_repeated_cross_section",
            (3, 0),
            code=ErrorCode.OPTION_UNUSED,
            params={"option": "repeated_cross_section"},
        ),
        Fault(
            "missing_repeated_cross_section",
            (3, 1),
            code=ErrorCode.REPEATED_CROSS_SECTION_REQUIRED,
        ),
        Fault(
            "treated_is_y",
            (4, 2),
            code=ErrorCode.ROLE_COLUMN_OVERLAP,
            params={
                "column": "y",
                "argument": "treated",
                "other_argument": "y",
            },
        ),
        Fault(
            "missing_treated",
            (5, 1),
            column="no_such_treated",
            argument="treated",
        ),
        Fault("missing_time", (5, 2), column="no_such_time", argument="time"),
        Fault(
            "missing_treatment_time",
            (5, 3),
            column="no_such_start",
            argument="treatment_time",
        ),
        Fault(
            "missing_entity",
            (5, 4),
            column="no_such_entity",
            argument="entity",
        ),
        Fault(
            "duplicate_covariates",
            (4, 3),
            code=ErrorCode.ROLE_DUPLICATE_COLUMN,
            params={"column": "x2", "argument": "covariates"},
        ),
        Fault(
            "missing_covariate",
            (5, 5),
            column="no_such_covariate",
            argument="covariates",
        ),
        Fault(
            "non_binary_treated",
            (7, 5),
            code=ErrorCode.TREATMENT_INDICATOR_NOT_BINARY,
            params={"column": "x1", "argument": "treated"},
        ),
        Fault("missing_x", (5, 1), column="no_such_x"),
        Fault(
            "missing_weight",
            (5, 1),
            column="no_such_weight",
            argument="weight",
        ),
        Fault(
            "missing_endog",
            (5, 1),
            column="no_such_endog",
            argument="x_endog",
        ),
        Fault(
            "missing_instrument",
            (5, 1),
            column="no_such_z",
            argument="instruments",
        ),
        Fault(
            "missing_effects_first",
            (5, 2),
            column="no_such_e",
            argument="effects",
        ),
        Fault(
            "missing_effects_second",
            (5, 2),
            column="no_such_t",
            argument="effects",
        ),
        Fault(
            "missing_selected", (5, 2), column="no_such_s", argument="selected"
        ),
        Fault(
            "missing_x_select",
            (5, 3),
            column="no_such_z",
            argument="x_select",
        ),
        Fault(
            "missing_cluster_column",
            (6, 0),
            column="no_such_cluster",
            argument="cluster",
        ),
        Fault(
            "uint128_cluster",
            (6, 0),
            code=ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
            params={
                "column": "u128",
                "dtype": "UInt128",
                "argument": "cluster",
            },
        ),
        Fault("missing_time_column", (6, 1), column="no_such_time"),
        Fault(
            "missing_weight_cluster_column",
            (6, 2),
            column="no_such_cluster",
            argument="cluster",
        ),
        Fault(
            "bad_confidence_level",
            (7, 0),
            code=ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE,
            params={"value": 2.0},
        ),
        Fault(
            "bad_max_iter",
            (7, 1),
            code=ErrorCode.MAX_ITER_OUT_OF_RANGE,
            params={"value": 0, "min": 1, "max": 10_000},
        ),
        Fault(
            "bad_tol",
            (7, 2),
            code=ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
            params={"option": "tol"},
        ),
        Fault(
            "bad_gmm_max_iter",
            (7, 3),
            code=ErrorCode.GMM_MAX_ITER_OUT_OF_RANGE,
            params={"value": 1, "min": 3, "max": 10_000},
        ),
        Fault(
            "bad_gmm_tol",
            (7, 4),
            code=ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
            params={"option": "gmm_tol"},
        ),
        Fault(
            "non_binary_y",
            (7, 5),
            code=ErrorCode.OUTCOME_NOT_BINARY,
            params={
                "column": "yc",
                "argument": "y",
                "data_argument": "data",
            },
        ),
        Fault(
            "no_exclusion_restriction",
            (7, 5),
            code=ErrorCode.EXCLUSION_RESTRICTION_MISSING,
            params={"argument": "x_select", "other_argument": "x"},
        ),
        Fault(
            "non_binary_selection",
            (7, 6),
            code=ErrorCode.OUTCOME_NOT_BINARY,
            params={"column": "s_two", "value": 2.0},
        ),
        Fault(
            "non_integer_y",
            (7, 5),
            code=ErrorCode.OUTCOME_NOT_INTEGER,
            params={
                "column": "yo_frac",
                "argument": "y",
                "data_argument": "data",
                "row": 3,
                "value": 2.5,
            },
        ),
        Fault(
            "two_category_y",
            (7, 6),
            code=ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
            params={
                "column": "y01",
                "argument": "y",
                "data_argument": "data",
                "n_categories": 2,
                "min_categories": 3,
                "max_categories": 30,
            },
        ),
        Fault(
            "two_category_y_multinomial",
            (7, 6),
            code=ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
            params={
                "column": "y01",
                "argument": "y",
                "data_argument": "data",
                "n_categories": 2,
                "min_categories": 3,
                "max_categories": 10,
            },
        ),
        Fault(
            "base_category_not_in_outcome",
            (7, 8),
            code=ErrorCode.BASE_CATEGORY_NOT_IN_OUTCOME,
            params={
                "column": "yo",
                "argument": "y",
                "data_argument": "data",
                "base_category": 99,
                "lowest": 1,
                "highest": 4,
            },
        ),
        Fault(
            "gap_in_categories",
            (7, 7),
            code=ErrorCode.OUTCOME_CATEGORIES_NOT_CONSECUTIVE,
            params={
                "column": "yo_gap",
                "argument": "y",
                "data_argument": "data",
                "missing": 4,
                "lowest": 1,
                "highest": 5,
            },
        ),
        Fault(
            "cutpoint_in_x",
            (7, 8),
            code=ErrorCode.CUTPOINT_NAME_COLLISION,
            params={"column": "1|2", "argument": "x", "data_argument": "data"},
        ),
        Fault(
            "constant_ordered_y",
            (7, 9),
            code=ErrorCode.OUTCOME_CONSTANT,
            params={
                "column": "yo_const",
                "argument": "y",
                "data_argument": "data",
            },
        ),
        Fault(
            "constant_x_with_cutpoints",
            (7, 10),
            code=ErrorCode.REGRESSOR_CONSTANT_WITH_CUTPOINTS,
            params={
                "argument": "x",
                "data_argument": "data",
                "columns": ["one"],
            },
        ),
        Fault(
            "bad_censoring_bounds",
            (7, 5),
            code=ErrorCode.CENSORING_BOUNDS_NOT_ORDERED,
            params={"lower": 1.0, "upper": 0.0},
        ),
    ]
}

# `y`の列名・値を使う故障。`y`を別の列に変える故障と混ぜると、成立しなくなる
# （閾値の名前は`y`のコードで決まるので、`cutpoint_in_x`は定数の`y`では成立しない）。
_Y_FAULTS = frozenset(
    {
        "y_in_x",
        "weight_is_y",
        "effects_second_is_y",
        "dk_time_is_y",
        "cutpoint_in_x",
        "base_category_not_in_outcome",
        "treated_is_y",
    }
)
_Y_CHANGERS = frozenset(
    {
        "missing_y",
        "non_binary_y",
        "uint128_y",
        "non_integer_y",
        "two_category_y",
        "two_category_y_multinomial",
        "gap_in_categories",
        "constant_ordered_y",
    }
)
# `gmm_type="iterated"`を選ぶと使われてしまう、`gmm_max_iter`/`gmm_tol`の未使用の故障。
_UNUSED_WITHOUT_ITERATED = frozenset(
    {
        "unused_gmm_max_iter",
        "unused_gmm_tol",
        "unused_raise_on_non_convergence",
    }
)
# `hac`/`dk`を選ぶと使われてしまう、`hac_bandwidth`/`dk_*`の未使用の故障。
_UNUSED_WITHOUT_TIME_COV = frozenset(
    {
        "unused_hac_bandwidth",
        "unused_hac_kernel",
        "unused_hac_time",
        "unused_dk_bandwidth",
        "unused_dk_time",
        "unused_dk_kernel",
    }
)
# `"const"`を別々のロールに入れる故障。同時に混ぜると`"const"`がロール間の重複
# （段階4の前の順位のエラー）になり、`"const"`の衝突が成立しない。
_CONST_FAULTS = frozenset(
    {"const_in_x", "const_in_endog", "const_in_instrument"}
)
# `cluster`を指定していないことが故障になるもの。
_MISSING_CLUSTER = frozenset(
    {"missing_cluster_option", "missing_weight_cluster_option"}
)


def changes(method: Method, fault_id: str) -> Changes:
    """故障を入力に混ぜるための、`(引数の差分, オプションの差分)`。"""
    x_role = method.x_role
    # DIDには`x`が無い（`x`を使う故障も当てはめない）。
    base_x = method.base_args.get(x_role, [])
    match fault_id:
        case "unknown_control_group":
            return {}, {"control_group": "bogus"}
        case "unknown_relative_time":
            return {}, {"relative_time": "bogus"}
        case "negative_anticipation":
            return {}, {"anticipation": -1}
        case "unused_repeated_cross_section":
            return {}, {"repeated_cross_section": True}
        case "missing_repeated_cross_section":
            return {"entity": None}, {}
        case "treated_is_y":
            return {"treated": method.base_args["y"]}, {}
        case "missing_treated":
            return {"treated": "no_such_treated"}, {}
        case "missing_time":
            return {"time": "no_such_time"}, {}
        case "missing_treatment_time":
            return {"treatment_time": "no_such_start"}, {}
        case "missing_entity":
            return {"entity": "no_such_entity"}, {}
        case "non_binary_treated":
            return {"treated": "x1"}, {}
        case "duplicate_covariates":
            return {}, {"covariates": ["x2", "x2"]}
        case "missing_covariate":
            return {}, {"covariates": ["no_such_covariate"]}
        case "unused_kappa":
            return {}, {"kappa": 1.0}
        case "unused_fuller_alpha":
            return {}, {"fuller_alpha": 1.0}
        case "missing_kappa":
            return {}, {"kappa": None}
        case "bad_kappa":
            return {}, {"kappa": -1.0}
        case "bad_fuller_alpha":
            return {}, {"fuller_alpha": 0.0}
        case "unknown_estimator":
            return {}, {"estimator": "bogus"}
        case "unknown_cov_type":
            return {}, {"cov_type": "bogus"}
        case "unknown_gmm_type":
            return {}, {"gmm_type": "bogus"}
        case "unknown_gmm_weight_type":
            return {}, {"gmm_weight_type": "bogus"}
        case "unknown_solver":
            return {}, {"solver": "bogus"}
        case "unknown_variance_method":
            return {}, {"variance_method": "bogus"}
        case "unused_null_model":
            # `x`が空でないので`null_model`は使われない。
            return {}, {"null_model": True}
        case "unused_cluster":
            # どの手法も既定は`cluster`列を使わない。
            return {}, {"cluster": "cluster"}
        case "unused_hac_bandwidth":
            return {}, {"hac_bandwidth": 2}
        case "unused_hac_kernel":
            return {}, {"hac_kernel": "qs"}
        case "unknown_hac_kernel":
            return {}, {"hac_kernel": "bogus"}
        case "fractional_hac_bandwidth":
            return {}, {
                "cov_type": "hac",
                "hac_time": "t",
                "hac_bandwidth": 2.5,
            }
        case "unused_hac_time":
            return {}, {"hac_time": "t"}
        case "unused_raise_on_non_convergence":
            return {}, {"raise_on_non_convergence": False}
        case "unused_dk_bandwidth":
            return {}, {"dk_bandwidth": 2}
        case "unused_dk_time":
            return {}, {"dk_time": "t"}
        case "unused_dk_kernel":
            return {}, {"dk_kernel": "qs"}
        case "unknown_dk_kernel":
            return {}, {"dk_kernel": "bogus"}
        case "fractional_dk_bandwidth":
            return {}, {"cov_type": "dk", "dk_time": "t", "dk_bandwidth": 2.5}
        case "unused_gmm_max_iter":
            return {}, {"gmm_max_iter": 10}
        case "unused_gmm_tol":
            return {}, {"gmm_tol": 1e-3}
        case "unused_gmm_weight_type":
            return {}, {"gmm_type": "one_step", "gmm_weight_type": "robust"}
        case "missing_time_option":
            return {}, {"cov_type": method.time_cov_type}
        case "missing_weight_time_option":
            return {}, {"gmm_weight_type": "hac"}
        case "missing_cluster_option":
            return {}, {"cov_type": "cluster"}
        case "missing_weight_cluster_option":
            return {}, {"gmm_weight_type": "cluster"}
        case "duplicate_x":
            return {x_role: [base_x[0], base_x[0]]}, {}
        case "duplicate_endog":
            return {"x_endog": [*method.base_args["x_endog"]] * 2}, {}
        case "duplicate_instrument":
            return {
                "instruments": [method.base_args["instruments"][0]] * 2
            }, {}
        case "duplicate_effects":
            return {"effects": ["entity", "entity"]}, {}
        case "shared_endog_exog":
            # `x_endog`に、`x_exog`と同じ列を足す。
            return {"x_endog": [*method.base_args["x_endog"], "x2"]}, {}
        case "shared_instrument_endog":
            # `instruments`に、`x_endog`と同じ列を足す。
            return {
                "instruments": [*method.base_args["instruments"], "x1"]
            }, {}
        case "const_in_endog":
            return {"x_endog": ["const", *method.base_args["x_endog"]]}, {}
        case "const_in_instrument":
            return {
                "instruments": ["const", *method.base_args["instruments"]]
            }, {}
        case "missing_endog":
            return {
                "x_endog": [*method.base_args["x_endog"], "no_such_endog"]
            }, {}
        case "y_in_x":
            return {x_role: [method.base_args["y"], *base_x]}, {}
        case "const_in_x":
            return {x_role: ["const", *base_x]}, {}
        case "empty_x":
            if "x_endog" in method.base_args:
                return {"x_endog": []}, {}
            return {x_role: []}, {}
        case "empty_x_select":
            return {"x_select": []}, {}
        case "duplicate_x_select":
            return {"x_select": ["x1", "x1", "z"]}, {}
        case "missing_selected":
            return {"selected": "no_such_s"}, {}
        case "missing_x_select":
            return {
                "x_select": [*method.base_args["x_select"], "no_such_z"]
            }, {}
        case "no_exclusion_restriction":
            return {"x_select": ["x1"]}, {}
        case "non_binary_selection":
            # `s`の選択された1行だけを2にした列（欠損の検査には掛からない）。
            return {"selected": "s_two"}, {}
        case "weight_is_y":
            return {"weight": method.base_args["y"]}, {}
        case "sigma_in_x":
            return {x_role: [*base_x, "sigma"]}, {}
        case "effects_empty":
            return {"effects": []}, {}
        case "effects_too_many":
            return {
                "effects": ["entity", "time", "cluster", "a", "b", "c"]
            }, {}
        case "effects_second_is_y":
            return {"effects": ["entity", method.base_args["y"]]}, {}
        case "dk_time_is_y":
            return {}, {"cov_type": "dk", "dk_time": method.base_args["y"]}
        case "uint128_y":
            return {"y": "u128"}, {}
        case "uint128_x":
            return {x_role: [*base_x, "u128_x"]}, {}
        case "uint128_cluster":
            return {}, {"cov_type": "cluster", "cluster": "u128"}
        case "missing_y":
            return {"y": "no_such_y"}, {}
        case "missing_x":
            return {x_role: [*base_x, "no_such_x"]}, {}
        case "missing_weight":
            return {"weight": "no_such_weight"}, {}
        case "missing_instrument":
            instruments = method.base_args["instruments"]
            return {"instruments": [*instruments, "no_such_z"]}, {}
        case "missing_effects_first":
            return {"effects": ["no_such_e"]}, {}
        case "missing_effects_second":
            return {"effects": ["entity", "no_such_t"]}, {}
        case "missing_cluster_column":
            return {}, {"cov_type": "cluster", "cluster": "no_such_cluster"}
        case "missing_time_column":
            return {}, {
                "cov_type": method.time_cov_type,
                method.time_option: "no_such_time",
            }
        case "missing_weight_cluster_column":
            return {}, {
                "gmm_weight_type": "cluster",
                "cluster": "no_such_cluster",
            }
        case "bad_confidence_level":
            return {}, {"confidence_level": 2.0}
        case "bad_max_iter":
            return {}, {"max_iter": 0}
        case "bad_tol":
            return {}, {"tol": -1.0}
        case "bad_gmm_max_iter":
            return {}, {"gmm_type": "iterated", "gmm_max_iter": 1}
        case "bad_gmm_tol":
            return {}, {"gmm_type": "iterated", "gmm_tol": -1.0}
        case "non_binary_y":
            # 連続の`yc`を二値の被説明変数として渡す（列名が引数名`y`と違うので、
            # `column`と`argument`の取り違えも見つかる）。
            return {"y": "yc"}, {}
        case "bad_censoring_bounds":
            return {}, {"lower": 1.0, "upper": 0.0}
        case "non_integer_y":
            return {"y": "yo_frac"}, {}
        case "two_category_y" | "two_category_y_multinomial":
            return {"y": "y01"}, {}
        case "base_category_not_in_outcome":
            return {}, {"base_category": 99}
        case "gap_in_categories":
            return {"y": "yo_gap"}, {}
        case "cutpoint_in_x":
            return {x_role: [*base_x, "1|2"]}, {}
        case "constant_ordered_y":
            return {"y": "yo_const"}, {}
        case "constant_x_with_cutpoints":
            return {x_role: [*base_x, "one"]}, {}
    raise AssertionError(fault_id)


def compose(
    method: Method, early: str, late: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """2つの故障を混ぜた`(args, options)`。混ぜられない組は`None`。

    混ぜられないのは、次の組。どれも、混ぜると片方の故障が成立しなくなる。

    - 同じキーに別の値を入れる故障同士
    - 「時間順の列が無い」故障と、その列を指定する故障
    - `hac_bandwidth`/`dk_*`の未使用の故障と、`hac`/`dk`を選ぶ故障
      （選ぶと`hac_bandwidth`/`dk_*`は使われる）
    - `y`の列名を使う故障と、`y`を別の列に変える故障
    - `gmm_max_iter`/`gmm_tol`の未使用の故障と、`gmm_type="iterated"`を選ぶ故障
      （選ぶと`gmm_max_iter`/`gmm_tol`は使われる）
    - 「`cluster`が無い」故障と、`cluster`を指定する故障
    - `null_model`の未使用の故障と、`x`を空にする故障（空にすると`null_model`は使われる）
    - DIDの`repeated_cross_section`の未使用の故障と欠落の故障（両方で反復クロスセクションの
      正しい指定になる）
    - `"const"`を別々のロールに入れる故障同士（`"const"`がロール間の重複になる）
    """
    if early in _CONST_FAULTS and late in _CONST_FAULTS:
        return None
    if {early, late} == {
        "unused_repeated_cross_section",
        "missing_repeated_cross_section",
    }:
        return None
    e_args, e_opts = changes(method, early)
    l_args, l_opts = changes(method, late)
    # `cluster`を指定する故障と混ぜると、`cluster`の欠落が成立しない。
    for fault_id, other_opts in ((early, l_opts), (late, e_opts)):
        if fault_id in _MISSING_CLUSTER and "cluster" in other_opts:
            return None
    conflicts = {k for k in e_args if k in l_args and e_args[k] != l_args[k]}
    conflicts |= {k for k in e_opts if k in l_opts and e_opts[k] != l_opts[k]}
    if conflicts:
        return None
    if (
        early in ("missing_time_option", "missing_weight_time_option")
        and method.time_option in l_opts
    ):
        return None
    if early in _UNUSED_WITHOUT_TIME_COV and (
        l_opts.get("cov_type") == method.time_cov_type
        or l_opts.get("gmm_weight_type") == "hac"
    ):
        return None
    if early in _Y_FAULTS and late in _Y_CHANGERS:
        return None
    if (
        early in _UNUSED_WITHOUT_ITERATED
        and l_opts.get("gmm_type") == "iterated"
    ):
        return None
    if (
        "unused_null_model" in (early, late)
        and {**e_args, **l_args}.get("x") == []
    ):
        return None
    args = {**method.base_args, **l_args, **e_args}
    opts = {**method.base_opts, **l_opts, **e_opts}
    return args, opts


# ── 組合せの列挙 ─────────────────────────────────────────────────────

BOUNDARIES = [(2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]

# 同じ順位の故障の報告順。手法ごとに、段階ごとの順序つきの組を並べる。順序が手法で違う
# （例: 未使用のオプションは、FE/REが`cluster` → `dk_*`、OLS/WLSが`cluster` → `hac_*`）ので、
# 順位ではなく手法ごとの表で固定する。これらの順序は実装が今決めているもので、公開の
# 契約ではない（`docs/guide/validation.md`には載せない）。段階7（推定の検査）の同順位は、
# `y`を書き換える故障同士かTobitだけの故障なので、混ぜられる組が無く、表に載せない。
#
# 組の中で`compose`が混ぜられない対（同じ引数に別の値を入れる`uint128_x`と`missing_x`等）は、
# 検査から外れる。`"const"`を別々のロールに入れる故障（`const_in_x`・`const_in_endog`・
# `const_in_instrument`）は、同時に入れると`"const"`がロール間の重複になるので、表に載せない。
_UNUSED_HAC = (
    "unused_cluster",
    "unused_hac_bandwidth",
    "unused_hac_kernel",
    "unused_hac_time",
)
_UNUSED_DK = (
    "unused_cluster",
    "unused_dk_time",
    "unused_dk_bandwidth",
    "unused_dk_kernel",
)
_UNUSED_GMM_ITER = (
    "unused_gmm_max_iter",
    "unused_gmm_tol",
    "unused_raise_on_non_convergence",
)
# IVの`kappa`・`fuller_alpha`は、他の使われないオプションより先に調べる。
_UNUSED_K_CLASS = ("unused_kappa", "unused_fuller_alpha")
# `kappa`の欠落は、`cov_type`が要求するオプションの欠落より先に報告する。
_MISSING_KAPPA = (
    "missing_kappa",
    "missing_time_option",
    "missing_cluster_option",
)
_IV_ROLE_ORDER = (
    ("y_in_x", "shared_endog_exog", "shared_instrument_endog"),
    ("duplicate_x", "duplicate_endog", "duplicate_instrument"),
    ("uint128_x", "missing_x", "missing_endog", "missing_instrument"),
)
_FE_IV_ROLE_ORDER = (
    (
        "effects_second_is_y",
        "y_in_x",
        "shared_endog_exog",
        "shared_instrument_endog",
    ),
    (
        "duplicate_x",
        "duplicate_endog",
        "duplicate_instrument",
        "duplicate_effects",
    ),
    ("uint128_x", "missing_x", "missing_endog", "missing_instrument"),
    ("missing_effects_first", "missing_effects_second"),
)
_PANEL_ROLE_ORDER = (
    ("effects_second_is_y", "y_in_x"),
    ("duplicate_x", "duplicate_effects"),
    ("missing_effects_first", "missing_effects_second"),
)
SAME_RANK_ORDER: dict[str, tuple[tuple[str, ...], ...]] = {
    "ols": (_UNUSED_HAC,),
    "wls": (
        _UNUSED_HAC,
        ("y_in_x", "weight_is_y"),
        ("uint128_x", "missing_x", "missing_weight"),
    ),
    "tobit": (("const_in_x", "sigma_in_x"),),
    "heckman": (
        ("empty_x", "empty_x_select"),
        ("duplicate_x", "duplicate_x_select"),
    ),
    "heckman_mle": (
        ("empty_x", "empty_x_select"),
        ("duplicate_x", "duplicate_x_select"),
    ),
    "iv": (
        (*_UNUSED_K_CLASS, *_UNUSED_GMM_ITER, *_UNUSED_HAC),
        *_IV_ROLE_ORDER,
    ),
    "iv_gmm": (
        (
            *_UNUSED_K_CLASS,
            "unused_gmm_weight_type",
            *_UNUSED_GMM_ITER,
            *_UNUSED_HAC,
        ),
        *_IV_ROLE_ORDER,
    ),
    "iv_liml": (
        ("unused_kappa", *_UNUSED_GMM_ITER, *_UNUSED_HAC),
        *_IV_ROLE_ORDER,
    ),
    "iv_kclass": (
        ("unused_fuller_alpha", *_UNUSED_GMM_ITER, *_UNUSED_HAC),
        _MISSING_KAPPA,
        *_IV_ROLE_ORDER,
    ),
    "fe": (_UNUSED_DK, *_PANEL_ROLE_ORDER),
    "re": (("unused_null_model", *_UNUSED_DK), *_PANEL_ROLE_ORDER),
    "did": (
        ("unused_repeated_cross_section", "unused_cluster"),
        ("missing_repeated_cross_section", "missing_cluster_option"),
    ),
    "feiv": (_UNUSED_DK, *_FE_IV_ROLE_ORDER),
    "feiv_gmm": (
        ("unused_gmm_weight_type", *_UNUSED_GMM_ITER, *_UNUSED_DK),
        *_FE_IV_ROLE_ORDER,
    ),
}

# 同じ引数に別の値を入れる同順位の組は`compose`で混ぜられないので、両方を1つの入力に
# 入れた形を書く。`(早い方, 遅い方)`をキーにして`(args, options)`の差分を持つ。
_COMBINED_SAME_RANK: dict[tuple[str, str], Callable[[Method], Changes]] = {
    ("const_in_x", "sigma_in_x"): lambda m: (
        {"x": ["const", *m.base_args["x"], "sigma"]},
        {},
    ),
    ("missing_effects_first", "missing_effects_second"): lambda m: (
        {"effects": ["no_such_e", "no_such_t"]},
        {},
    ),
}


def _compose_same_rank(
    method: Method, early: str, late: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """同順位の2つの故障を混ぜた`(args, options)`。混ぜられない組は`None`。"""
    combined = _COMBINED_SAME_RANK.get((early, late))
    if combined is None:
        return compose(method, early, late)
    args_changes, opts = combined(method)
    return (
        {**method.base_args, **args_changes},
        {**method.base_opts, **opts},
    )


def _same_rank_pairs(method: Method) -> list[tuple[str, str]]:
    """`SAME_RANK_ORDER`の各組の中の、混ぜられる故障の組（早い方, 遅い方）。"""
    pairs = []
    for group in SAME_RANK_ORDER.get(method.name, ()):
        for early, late in itertools.combinations(group, 2):
            if _compose_same_rank(method, early, late) is not None:
                pairs.append((early, late))
    return pairs


def _pairs(method: Method) -> list[tuple[str, str]]:
    """`method`で混ぜられる、順位の異なる故障の組（早い方, 遅い方）。"""
    return [
        (a, b)
        for a, b in itertools.permutations(method.faults, 2)
        if FAULTS[a].rank < FAULTS[b].rank and compose(method, a, b)
    ]


def _method_params():
    return [pytest.param(m, id=m.name) for m in METHODS]


def _pair_params():
    return [
        pytest.param(m, a, b, id=f"{m.name}-{a}-before-{b}")
        for m in METHODS
        for a, b in _pairs(m)
    ]


def _same_rank_params():
    return [
        pytest.param(m, a, b, id=f"{m.name}-{a}-before-{b}")
        for m in METHODS
        for a, b in _same_rank_pairs(m)
    ]


def _single_params():
    return [
        pytest.param(m, f, id=f"{m.name}-{f}")
        for m in METHODS
        for f in m.faults
    ]


def raises_fault(fault: Fault, method: Method) -> Any:
    """`fault`のエラーが`method`で送出されることを検査するコンテキストマネージャ。"""
    if fault.code is not None:
        code = fault.code(method) if callable(fault.code) else fault.code
        params = (
            fault.params(method) if callable(fault.params) else fault.params
        )
        return raises_error(code, **params)
    if fault.column is None:
        return pytest.raises(ValidationError, match=fault.marker)
    params = {"column": fault.column, "data_argument": "data"}
    if fault.argument is not None:
        params["argument"] = fault.argument
    return raises_error(ErrorCode.COLUMN_NOT_FOUND, **params)


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    frame = make_frame(11)
    # 取り込めないdtypeの列。指名されたときの報告順を確かめるための故障が使う。
    # `y`と`x`に別々に混ぜても、ロールの重複にならないよう2列用意する。
    u128 = pl.Series("u128", range(frame.height), dtype=pl.Int64).cast(
        pl.UInt128
    )
    # Heckmanは指示が定数かを観測数より先に調べるので、先頭の2行（観測数の不足の確認に使う）の
    # 一方を非選択にする。
    unselected = pl.int_range(pl.len()) == 1
    frame = frame.with_columns(
        s=pl.col("s") & ~unselected,
        ys=pl.when(~unselected).then(pl.col("ys")),
    )
    # 順序モデルの`y`の故障の列（4行目だけ整数でない・コード4を欠く・定数）と、
    # 閾値の名前`"1|2"`と同名の列・定数の列。
    row = pl.int_range(pl.len())
    ordered = frame.with_columns(
        yo_frac=pl.when(row == 3).then(2.5).otherwise(pl.col("yo")),
        yo_gap=pl.when(pl.col("yo") == 4).then(5).otherwise(pl.col("yo")),
        yo_const=pl.lit(2),
        one=pl.lit(1.0),
        # Heckmanの指示の故障の列（選択された最初の行だけ2）。
        s_two=pl.when(row == frame["s"].arg_max())
        .then(2)
        .otherwise(pl.col("s").cast(pl.Int64)),
    ).with_columns((pl.col("x1") * 0.5 + pl.col("x2")).alias("1|2"))
    return ordered.with_columns(u128, u128.alias("u128_x"))


# ── 前提（故障の定義と単独の故障）────────────────────────────────────


@pytest.mark.parametrize("method", _method_params())
def test_baseline_input_is_valid(df, method):
    """故障を混ぜる前の入力は、そのまま推定できる（以降のテストの前提）。"""
    result = method.run(df, dict(method.base_args), dict(method.base_opts))
    assert result is not None


@pytest.mark.parametrize("method", _method_params())
def test_every_fault_of_a_method_is_defined(method):
    """手法に当てはめた故障は、すべて`FAULTS`にあり、混ぜ方を持つ。"""
    for fault in method.faults:
        assert fault in FAULTS, fault
        changes(method, fault)


@pytest.mark.parametrize(("method", "fault"), _single_params())
def test_each_fault_alone_raises_its_own_error(df, method, fault):
    """故障を1つだけ混ぜると、その故障のエラーが出る（組合せテストの前提）。"""
    args_changes, opts = changes(method, fault)
    args = {**method.base_args, **args_changes}
    with raises_fault(FAULTS[fault], method):
        method.run(df, args, {**method.base_opts, **opts})


# ── 組合せ（順位の早い故障が先に報告される）──────────────────────────


@pytest.mark.parametrize(("method", "early", "late"), _pair_params())
def test_earlier_error_is_reported_first(df, method, early, late):
    """誤りが2つあると、仕様上先に来るエラーが報告される。"""
    composed = compose(method, early, late)
    assert composed is not None
    args, opts = composed
    with raises_fault(FAULTS[early], method):
        method.run(df, args, opts)


@pytest.mark.parametrize(("method", "early", "late"), _same_rank_params())
def test_same_rank_earlier_error_is_reported_first(df, method, early, late):
    """同じ順位の誤りが2つあると、`SAME_RANK_ORDER`で先の方が報告される。"""
    composed = _compose_same_rank(method, early, late)
    assert composed is not None
    args, opts = composed
    with raises_fault(FAULTS[early], method):
        method.run(df, args, opts)


@pytest.mark.parametrize("method", _method_params())
def test_same_rank_order_names_only_faults_of_the_method(method):
    """`SAME_RANK_ORDER`の組の故障は、その手法に当てはまり、順位が同じ。"""
    for group in SAME_RANK_ORDER.get(method.name, ()):
        for fault in group:
            assert fault in method.faults, fault
        assert len({FAULTS[f].rank for f in group}) == 1, group


@pytest.mark.parametrize("method", _method_params())
def test_same_rank_order_lists_every_mixable_pair(method):
    """同順位で混ぜられる故障の組は、すべて`SAME_RANK_ORDER`の同じ組に入っている。

    新しい故障を足したとき、同順位の故障との順序を決め忘れないための検査。
    `compose`が混ぜられない組は`_COMBINED_SAME_RANK`の組を含めて対象外なので、
    それらは表に手で書く。段階7は混ぜられる同順位の組が無いので対象外。
    """
    listed = {
        frozenset(pair)
        for group in SAME_RANK_ORDER.get(method.name, ())
        for pair in itertools.combinations(group, 2)
    }
    missing = [
        (a, b)
        for a, b in itertools.combinations(method.faults, 2)
        if FAULTS[a].rank == FAULTS[b].rank
        and FAULTS[a].rank[0] < 7
        and frozenset((a, b)) not in listed
        and compose(method, a, b) is not None
        and compose(method, b, a) is not None
    ]
    assert not missing


@pytest.mark.parametrize("method", _method_params())
def test_every_method_covers_every_stage_boundary(method):
    """どの手法も、段階2〜7の隣り合う境界のすべてを組合せで確かめている。

    故障の定義を変えて、ある手法の境界の組がすべて消えたときに気づくための検査。
    """
    covered = {
        (FAULTS[a].rank[0], FAULTS[b].rank[0]) for a, b in _pairs(method)
    }
    for boundary in BOUNDARIES:
        assert boundary in covered, boundary


# ── 観測数が足りない入力での設定値 ───────────────────────────────────

# 先頭の2行だけの入力で、`confidence_level`が正しいときに出る、観測数・自由度の不足のエラー。
_TOO_FEW_ROWS_CODE = {
    "ols": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "wls": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "logit": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "probit": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "tobit": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "heckman": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "heckman_mle": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "multinomial_logit": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "ordered_logit": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "ordered_probit": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "iv": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "iv_gmm": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "iv_liml": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "iv_kclass": ErrorCode.INSUFFICIENT_OBSERVATIONS,
    "fe": ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
    "feiv": ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
    "feiv_gmm": ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
    "re": ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
    # DIDは観測数の下限を持たない。先頭の2行は処置されない1個体なので、処置群が無い。
    "did": ErrorCode.TREATED_GROUP_EMPTY,
}
# 観測数より先に報告される設定値の故障（`confidence_level`は別に確かめる）。
_SETTING_FAULTS = (
    "bad_max_iter",
    "bad_tol",
    "bad_gmm_max_iter",
    "bad_gmm_tol",
    "bad_kappa",
    "bad_fuller_alpha",
)


def test_every_method_has_a_too_few_rows_code():
    assert set(_TOO_FEW_ROWS_CODE) == {m.name for m in METHODS}


@pytest.mark.parametrize("method", _method_params())
def test_confidence_level_is_reported_before_the_observation_count(df, method):
    """行数が足りない入力でも、範囲外の`confidence_level`が先に報告される。

    故障は入力の行を変えられないので、組合せには入れず、ここで別に確かめる。
    先頭の2行は同じ個体の2行で、どの手法も観測数（FE/FEIVは自由度）が足りない。REは個体が
    1つだと水準数の不足を先に報告するので、2個体×2行で自由度を足りなくする。
    """
    small = df.head(2)
    if method.name == "re":
        small = pl.concat(
            [df.filter(pl.col("entity") == e).head(2) for e in (0, 1)]
        )
    args = dict(method.base_args)
    opts = dict(method.base_opts)
    # 前提: 行数が足りない入力は、それだけで観測数・自由度の不足になる。
    with raises_error(_TOO_FEW_ROWS_CODE[method.name]):
        method.run(small, args, opts)
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=2.0):
        method.run(small, args, {**opts, "confidence_level": 2.0})


def _setting_params():
    return [
        pytest.param(m, f, id=f"{m.name}-{f}")
        for m in METHODS
        for f in _SETTING_FAULTS
        if f in m.faults
    ]


@pytest.mark.parametrize(("method", "fault"), _setting_params())
def test_setting_is_reported_before_the_observation_count(df, method, fault):
    """行数が足りない入力でも、範囲外の`max_iter`・`tol`・`gmm_max_iter`・`gmm_tol`が先に報告される。"""
    args_changes, opts = changes(method, fault)
    args = {**method.base_args, **args_changes}
    with raises_fault(FAULTS[fault], method):
        method.run(df.head(2), args, {**method.base_opts, **opts})


# ── パネルの`cov_type`の要件と、特異行列・完全適合の順序 ──────────────
#
# クラスター数・時点数・`dk_bandwidth`の範囲・2グループの退化は、特異行列・完全適合より先に
# 報告する。定数の`y`・singleton・自由度の不足は、それより先のまま。定数の`x`の列は、FE・FEIV
# では要件より先、RE（時間不変の列として扱う）では要件より後。

_PANEL_METHODS = ("fe", "re", "feiv", "feiv_gmm")
# 要件の違反。値は`(オプション, 期待するcode)`。`x`は3列なので`three`は`G <= q`。
_COV_FAULTS = {
    "one_cluster": (
        {"cov_type": "cluster", "cluster": "one"},
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
    ),
    "clusters_not_above_slopes": (
        {"cov_type": "cluster", "cluster": "three"},
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
    ),
    "periods_not_above_slopes": (
        {"cov_type": "dk", "dk_time": "three"},
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
    ),
    "one_period": (
        {"cov_type": "dk", "dk_time": "one"},
        ErrorCode.DK_PERIODS_TOO_FEW,
    ),
    "bandwidth_out_of_range": (
        {"cov_type": "dk", "dk_time": "t", "dk_bandwidth": 99},
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
    ),
}
# 回帰が失敗する入力。値は`(y, x, それだけのときのcode)`。
_SINGULAR_INPUTS = {
    "collinear_x": (
        "y",
        ["x1", "x2", "x1_doubled"],
        {ErrorCode.DESIGN_MATRIX_SINGULAR, ErrorCode.MATRIX_NEAR_SINGULAR},
    ),
    "perfect_fit": ("y_exact", ["x1", "x2", "x3"], {ErrorCode.PERFECT_FIT}),
}


@pytest.fixture(scope="module")
def panel_order_df() -> pl.DataFrame:
    """10個体×6期。`one`はクラスター・時点が1つ、`three`はクラスターが3つの列。"""
    n = 60
    wave = [
        pl.Series([math.sin(k * i + k) for i in range(n)]) for k in range(1, 8)
    ]
    return pl.DataFrame(
        {
            "x1": wave[0],
            "x2": wave[1],
            "x3": wave[2],
            "z1": wave[3],
            "z2": wave[4],
            "e": wave[0] + wave[3] + wave[4] + wave[5],
            "noise": wave[6],
            "id": [i // 6 for i in range(n)],
            "t": [i % 6 for i in range(n)],
            "one": [0] * n,
            "three": [i // 20 for i in range(n)],
        }
    ).with_columns(
        (pl.col("x1") + pl.col("x2") + pl.col("noise")).alias("y"),
        (pl.col("x1") + pl.col("x2")).alias("y_exact"),
        (2 * pl.col("x1")).alias("x1_doubled"),
        pl.lit(1.0).alias("y_constant"),
        pl.lit(1.0).alias("x_constant"),
        pl.col("x1").alias("x1_copy"),
        pl.col("e").alias("e_copy"),
    )


# 回帰の経路が分かれる指定。値は`(手法, effects, オプション)`。REは分散成分の推定方式ごとに
# 内部の回帰が違う。
_PANEL_VARIANTS = {
    **{
        f"{method}-{len(effects)}way": (method, effects, {})
        for method in ("fe", "feiv", "feiv_gmm")
        for effects in (["id"], ["id", "t"])
    },
    **{
        f"re-{variance}-{len(effects)}way": (
            "re",
            effects,
            {"variance_method": variance},
        )
        for variance in ("swamy_arora", "wallace_hussain", "amemiya")
        for effects in (["id"], ["id", "t"])
    },
}


def _fit_panel(
    df: pl.DataFrame,
    method: str,
    y: str,
    x: list[str],
    options: dict,
    effects: list[str] | None = None,
):
    effects = ["id"] if effects is None else effects
    if method.startswith("feiv"):
        if method == "feiv_gmm":
            options = {"estimator": "gmm", **options}
        # 内生変数1つを加え、完全適合の`y`はそのまま説明できる形にする。
        return FEIV(
            df,
            y=y,
            x_exog=x,
            x_endog=["e"],
            instruments=["z1", "z2"],
            effects=effects,
            options=FEIVOptions(**options),
        ).fit()
    estimator, options_class = {
        "fe": (FE, FEOptions),
        "re": (RE, REOptions),
    }[method]
    return estimator(
        df, y=y, x=x, effects=effects, options=options_class(**options)
    ).fit()


@pytest.mark.parametrize("singular", _SINGULAR_INPUTS)
@pytest.mark.parametrize("fault", _COV_FAULTS)
@pytest.mark.parametrize("variant", _PANEL_VARIANTS)
def test_cov_requirements_are_reported_before_a_failed_regression(
    panel_order_df, variant, fault, singular
):
    method, effects, base = _PANEL_VARIANTS[variant]
    y, x, alone_codes = _SINGULAR_INPUTS[singular]
    options, code = _COV_FAULTS[fault]
    # 前提: 回帰の入力は、それだけで特異行列か完全適合の一方になる。
    with pytest.raises(ComputationError) as alone:
        _fit_panel(panel_order_df, method, y, x, base, effects)
    assert alone.value.code in alone_codes
    with raises_error(code):
        _fit_panel(panel_order_df, method, y, x, {**base, **options}, effects)


@pytest.mark.parametrize("fault", _COV_FAULTS)
@pytest.mark.parametrize("method", _PANEL_METHODS)
def test_degrees_of_freedom_are_reported_before_cov_requirements(
    panel_order_df, method, fault
):
    """2個体×2期の4行は、傾き3個以上には自由度が足りない。"""
    small = panel_order_df.filter((pl.col("id") < 2) & (pl.col("t") < 2))
    options, _ = _COV_FAULTS[fault]
    with raises_error(ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM):
        _fit_panel(small, method, "y", ["x1", "x2", "x3"], options)


@pytest.mark.parametrize("fault", _COV_FAULTS)
@pytest.mark.parametrize("method", _PANEL_METHODS)
def test_order_of_a_constant_x_column_and_cov_requirements(
    panel_order_df, method, fault
):
    options, requirement_code = _COV_FAULTS[fault]
    x = ["x1", "x2", "x_constant"]
    # 前提: 定数の列は、それだけでエラーになる（REでは特異行列）。
    alone_code = (
        ErrorCode.DESIGN_MATRIX_SINGULAR
        if method == "re"
        else ErrorCode.REGRESSOR_CONSTANT
    )
    with raises_error(alone_code):
        _fit_panel(panel_order_df, method, "y", x, {})
    with raises_error(requirement_code if method == "re" else alone_code):
        _fit_panel(panel_order_df, method, "y", x, options)


# 2グループの退化。傾きが1個で、全個体が2グループに1観測ずつ（`t`が2期のデータ）。
_DEGENERATE_FAULTS = {
    "dk_two_periods": (
        {"cov_type": "dk", "dk_time": "t"},
        ErrorCode.DK_TWO_PERIODS_DEGENERATE,
    ),
    "cluster_two_groups": (
        {"cov_type": "cluster", "cluster": "t"},
        ErrorCode.CLUSTER_TWO_GROUPS_DEGENERATE,
    ),
}


@pytest.mark.parametrize("effects", [["id"], ["id", "t"]], ids=len)
@pytest.mark.parametrize("fault", _DEGENERATE_FAULTS)
@pytest.mark.parametrize("method", ["fe", "feiv", "feiv_gmm"])
def test_two_group_degeneracy_is_reported_before_a_perfect_fit(
    panel_order_df, method, fault, effects
):
    """REは2グループの退化の対象外。"""
    two_periods = panel_order_df.filter(pl.col("t") < 2)
    # 傾きを1個にする（FEは`x1`、FEIVは内生変数だけ）。
    y, x = ("x1_copy", ["x1"]) if method == "fe" else ("e_copy", [])
    options, code = _DEGENERATE_FAULTS[fault]
    with raises_error(ErrorCode.PERFECT_FIT):
        _fit_panel(two_periods, method, y, x, {}, effects)
    with raises_error(code):
        _fit_panel(two_periods, method, y, x, options, effects)


@pytest.mark.parametrize("fault", _COV_FAULTS)
@pytest.mark.parametrize("method", _PANEL_METHODS)
def test_constant_y_is_reported_before_cov_requirements(
    panel_order_df, method, fault
):
    options, _ = _COV_FAULTS[fault]
    with raises_error(ErrorCode.OUTCOME_CONSTANT):
        _fit_panel(
            panel_order_df, method, "y_constant", ["x1", "x2", "x3"], options
        )


@pytest.mark.parametrize("fault", _COV_FAULTS)
@pytest.mark.parametrize("method", _PANEL_METHODS)
def test_singleton_is_reported_before_cov_requirements(
    panel_order_df, method, fault
):
    """末尾の1行だけを別の個体にする。回帰が特異でも、singletonが先。"""
    df = panel_order_df.with_columns(
        pl.when(pl.int_range(pl.len()) == pl.len() - 1)
        .then(99)
        .otherwise(pl.col("id"))
        .alias("id")
    )
    options, _ = _COV_FAULTS[fault]
    with raises_error(ErrorCode.SINGLETON_GROUP):
        _fit_panel(df, method, "y", ["x1", "x2", "x1_doubled"], options)
