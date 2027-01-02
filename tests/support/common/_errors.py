"""構造化例外（`ValidationError`/`ComputationError`）を`code`と`params`で検査するヘルパー。

新規・更新するテストは、文面ではなく`code`と`params`で照合する（`message`/`hint`の
言い回しを直してもテストが壊れないようにするため）。文面そのものはRust側の単体テストと
`tests/cross_method/test_error_catalog.py`が固定する。

`raises_error`は検査した`code`を記録し、`--check-error-coverage`を付けた全体実行の終了時に
`MIGRATED_CODES`の全`code`が1度は送出されたことを`conftest.py`が検査する
（一度も送出されない`code`は、死んだ定義かテストの抜け）。
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest
from econometricsmodels import (
    ComputationError,
    ErrorCode,
    ValidationError,
    _lib,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_CATALOG = {c["code"]: c for c in _lib.error_catalog()["codes"]}
_STAGES = {s["name"]: s for s in _lib.error_catalog()["stages"]}
_CLASSES = {
    "ValidationError": ValidationError,
    "ComputationError": ComputationError,
}

# `raises_error`が検査して通った`code`（セッション中に積み上がる）。
RAISED_CODES: set[str] = set()

# 実際のエラー経路から送出されることをテストで保証済みの`code`。エラーの移行が進んだ
# 段階で、その`code`をここに足す（全体実行の終了時に、足した全`code`が1度は
# `raises_error`で検査されたかを調べる）。全`code`の移行が終わったら、カタログの
# 全`code`を対象にする。
MIGRATED_CODES: frozenset[str] = frozenset(
    {
        ErrorCode.ANTICIPATION_NEGATIVE,
        ErrorCode.COLUMN_VARIES_WITHIN_ENTITY,
        ErrorCode.NEVER_TREATED_GROUP_EMPTY,
        ErrorCode.POST_TREATMENT_EFFECTS_NOT_ESTIMABLE,
        ErrorCode.PRE_TREND_COEFFICIENTS_ALL_EXCLUDED,
        ErrorCode.PRE_TREND_COVARIANCE_SINGULAR,
        ErrorCode.PRE_TREND_PERIODS_EMPTY,
        ErrorCode.PROPENSITY_SCORE_CONTROLS_ALL_TRIMMED,
        ErrorCode.RELATIVE_TIME_VALUES_UNSUPPORTED,
        ErrorCode.REPEATED_CROSS_SECTION_REQUIRED,
        ErrorCode.TIME_DUPLICATED_WITHIN_ENTITY,
        ErrorCode.TREATED_GROUP_EMPTY,
        ErrorCode.TREATED_OBSERVATIONS_WITHOUT_BASE_PERIOD,
        ErrorCode.TREATMENT_INDICATOR_NOT_BINARY,
        ErrorCode.TREATMENT_TIME_AFTER_LAST_PERIOD,
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS,
        ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS,
        ErrorCode.EXCLUSION_RESTRICTION_MISSING,
        ErrorCode.SELECTION_CORRELATION_AT_BOUND,
        ErrorCode.LINE_SEARCH_FAILED,
        ErrorCode.SELECTION_INDICATOR_CONSTANT,
        ErrorCode.ALPHA_OUT_OF_RANGE,
        ErrorCode.EFFECTIVE_F_ENDOGENOUS_COUNT,
        ErrorCode.WEAK_INSTRUMENT_STATISTIC_UNDEFINED,
        ErrorCode.C_STATISTIC_NOTHING_TO_TEST,
        ErrorCode.C_STATISTIC_TOO_MANY_TESTED_INSTRUMENTS,
        ErrorCode.C_STATISTIC_UNKNOWN_VARIABLE,
        ErrorCode.C_STATISTIC_UNDEFINED,
        ErrorCode.C_STATISTIC_COV_TYPE_NOT_SUPPORTED,
        ErrorCode.C_STATISTIC_WEIGHT_NOT_SUPPORTED,
        ErrorCode.PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL,
        ErrorCode.WINDMEIJER_COV_TYPE_MISMATCH,
        ErrorCode.COLUMN_NOT_FOUND,
        ErrorCode.COLUMN_CONTAINS_NULL,
        ErrorCode.COLUMN_NON_FINITE,
        ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE,
        ErrorCode.COLUMN_BLANK_LABEL,
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE,
        ErrorCode.COLUMN_TIMEZONE_NOT_SUPPORTED,
        ErrorCode.COLUMN_VALUES_TIED,
        ErrorCode.ROLE_EMPTY,
        ErrorCode.ROLE_DUPLICATE_COLUMN,
        ErrorCode.ROLE_COLUMN_OVERLAP,
        ErrorCode.INTERCEPT_NAME_COLLISION,
        ErrorCode.TOBIT_SIGMA_NAME_COLLISION,
        ErrorCode.EFFECTS_NAME_COLLISION,
        ErrorCode.AUGMENT_COLUMN_EXISTS,
        ErrorCode.OPTION_UNKNOWN_VALUE,
        ErrorCode.OPTION_UNUSED,
        ErrorCode.KAPPA_REQUIRED,
        ErrorCode.KAPPA_OUT_OF_RANGE,
        ErrorCode.FULLER_ALPHA_NOT_POSITIVE_FINITE,
        ErrorCode.FULLER_ALPHA_TOO_LARGE_FOR_DATA,
        ErrorCode.KAPPA_TOO_LARGE_FOR_DATA,
        ErrorCode.HAC_TIME_REQUIRED,
        ErrorCode.DK_TIME_REQUIRED,
        ErrorCode.COV_TYPE_NOT_AVAILABLE_FOR_MODEL,
        ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE,
        ErrorCode.HAC_BANDWIDTH_OUT_OF_RANGE,
        ErrorCode.HAC_BANDWIDTH_NOT_INTEGER,
        ErrorCode.HAC_QS_BANDWIDTH_TOO_LARGE,
        ErrorCode.TOLERANCE_NOT_POSITIVE_FINITE,
        ErrorCode.MAX_ITER_OUT_OF_RANGE,
        ErrorCode.GMM_MAX_ITER_OUT_OF_RANGE,
        ErrorCode.NLAGS_NOT_POSITIVE,
        ErrorCode.RESET_POWERS_INVALID,
        ErrorCode.DK_BANDWIDTH_OUT_OF_RANGE,
        ErrorCode.DK_BANDWIDTH_NOT_INTEGER,
        ErrorCode.DK_QS_BANDWIDTH_TOO_LARGE,
        ErrorCode.INSUFFICIENT_OBSERVATIONS,
        ErrorCode.CLUSTER_REQUIRED,
        ErrorCode.CLUSTER_COUNT_TOO_SMALL,
        ErrorCode.CLUSTER_COUNT_NOT_ABOVE_SLOPES,
        ErrorCode.DESIGN_MATRIX_SINGULAR,
        ErrorCode.MATRIX_NEAR_SINGULAR,
        ErrorCode.NOT_CONVERGED,
        ErrorCode.SEPARATION_DETECTED,
        ErrorCode.CENSORING_SEPARATION_DETECTED,
        ErrorCode.LIKELIHOOD_UNBOUNDED,
        ErrorCode.UNCENSORED_INTERVAL_TOO_NARROW,
        ErrorCode.WEIGHT_NOT_POSITIVE,
        ErrorCode.INSUFFICIENT_OBSERVATIONS_FOR_DIAGNOSTIC,
        ErrorCode.DIAGNOSTIC_VARIABLES_CONSTANT,
        ErrorCode.DIAGNOSTIC_STATISTIC_UNDEFINED,
        ErrorCode.OUTCOME_NOT_BINARY,
        ErrorCode.CENSORING_BOUNDS_MISSING,
        ErrorCode.CENSORING_BOUNDS_NOT_ORDERED,
        ErrorCode.CENSORING_BOUND_NOT_FINITE,
        ErrorCode.OUTCOME_OUTSIDE_CENSORING_BOUNDS,
        ErrorCode.NO_UNCENSORED_OBSERVATIONS,
        ErrorCode.INSUFFICIENT_INSTRUMENTS,
        ErrorCode.INSUFFICIENT_OBSERVATIONS_FOR_FIRST_STAGE,
        ErrorCode.GMM_WEIGHT_CLUSTER_COUNT_TOO_SMALL,
        ErrorCode.INSUFFICIENT_DEGREES_OF_FREEDOM,
        ErrorCode.SINGLETON_GROUP,
        ErrorCode.EFFECT_GROUPS_TOO_FEW,
        ErrorCode.EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS,
        ErrorCode.NULL_MODEL_REQUIRED,
        ErrorCode.TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE,
        ErrorCode.TWO_WAY_TRANSFORM_SINGULAR,
        ErrorCode.VARIANCE_COMPONENTS_MOMENTS_SINGULAR,
        ErrorCode.ABSORPTION_NOT_CONVERGED,
        ErrorCode.LEVERAGE_DIMENSION_TOO_LARGE,
        ErrorCode.EFFECTS_TOO_MANY,
        ErrorCode.REGRESSOR_CONSTANT,
        ErrorCode.REGRESSOR_NO_WITHIN_VARIATION,
        ErrorCode.DK_PERIODS_TOO_FEW,
        ErrorCode.DK_PERIODS_NOT_ABOVE_COEFFICIENTS,
        ErrorCode.DK_TWO_PERIODS_DEGENERATE,
        ErrorCode.CLUSTER_TWO_GROUPS_DEGENERATE,
        ErrorCode.AMEMIYA_REQUIRES_WITHIN_VARIATION,
        ErrorCode.NON_POSITIVE_IDIOSYNCRATIC_VARIANCE,
        ErrorCode.OUTCOME_CONSTANT,
        ErrorCode.OUTCOME_NOT_INTEGER,
        ErrorCode.OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE,
        ErrorCode.OUTCOME_CATEGORIES_NOT_CONSECUTIVE,
        ErrorCode.BASE_CATEGORY_NOT_IN_OUTCOME,
        ErrorCode.CUTPOINT_NAME_COLLISION,
        ErrorCode.REGRESSOR_CONSTANT_WITH_CUTPOINTS,
        ErrorCode.OUTCOME_CONSTANT_WITHIN_ENTITY,
        ErrorCode.PERFECT_FIT,
        ErrorCode.UNIT_LEVERAGE_OBSERVATION,
        ErrorCode.UNIT_LEVERAGE_SLOPE_COVARIANCE,
        ErrorCode.PICKLE_FORMAT_MISMATCH,
        ErrorCode.INTERNAL_ERROR,
    }
)


# 実際のエラー経路から構成できない`code`と、その理由。カタログの`code`は
# `MIGRATED_CODES`（送出をテストで保証）か、ここ（構成できない理由を添えて許可）の
# どちらかに入っていなければならない（`tests/cross_method/test_error_catalog.py`が検査する）。
# 文面・形式はカタログ全体の検査（`_lib.raise_error_for_test`）とRustの単体テストが固定する。
# `MATRIX_NEAR_SINGULAR`の`matrix`のうち、Pythonから構成できているのは
# `COEFFICIENT_COVARIANCE`と`DESIGN_GRAM`（列を揃えた条件数が上限を超える設計。
# `tests/cross_method/test_collinearity_boundary.py`）。`GMM_BREAD`（`Ĝ`の条件数超過）と
# `GMM_WEIGHT`（操作変数・重みの因子の条件数超過。FEIVのGMMは第一段階が無く`Z`で止まる）も、
# 同じファイルで構成できている。`HESSIAN`・`OPG`は、前段の検査や分解が先に失敗するため、極端な
# スケール差のデータでも構成できていない。
# 共分散が実際に特異なときの契約（FEの`FTestFailed`・REの`HausmanTestFailed`・FE-IVの
# Wu-Hausmanが`None`）は、特異性の判定が丸め誤差の大きさで決まり、データから堅牢に構成できない
# ため、手組みの特異な`M̃`でRustの単体テストが固定する（`panel/common/overall_wald.rs`・
# `panel/fe_iv/wu_hausman.rs`・`panel/re/hausman/tests/undefined.rs`）。
UNREACHABLE_CODES: dict[str, str] = {
    ErrorCode.FIRST_STAGE_JUMP_ZERO: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.BANDWIDTH_SELECTION_TREATMENT_VARIATION_INSUFFICIENT: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.BANDWIDTH_SELECTION_FAILED: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.WINDOW_CLUSTER_COUNT_TOO_SMALL: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.BANDWIDTH_SELECTION_CLUSTER_COUNT_TOO_SMALL: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.WINDOW_VALUES_NEARLY_TIED: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.BANDWIDTH_NOT_POSITIVE_FINITE: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.BANDWIDTH_PAIR_INCOMPLETE: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.CUTOFF_NOT_FINITE: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.CUTOFF_SIDE_EMPTY: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.WINDOW_OBSERVATIONS_INSUFFICIENT: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.WINDOW_DISTINCT_VALUES_INSUFFICIENT: (
        "RDDは`engine`だけの実装で、Pythonから呼ぶ経路がまだ無い（バインディングを足すときに外す）"
    ),
    ErrorCode.BREUSCH_GODFREY_MATRIX_TOO_LARGE: (
        "補助回帰の行列を確保できない大きさのときだけ。`n <= k_aux`の検査が先に"
        "働き、確保の失敗を起こせる入力はテストでは作れない"
    ),
    ErrorCode.DURBIN_WATSON_MATRIX_TOO_LARGE: (
        "厳密法の`n × n`の行列を確保できない大きさのときだけ。確保できない`n`は"
        "`O(n^3)`の固有分解より先にメモリが尽きる大きさで、テストでは作れない"
    ),
    ErrorCode.DIAGNOSTIC_VARIABLE_DEGENERATE: (
        "診断の補助回帰の二乗・標準化が溢れる、または分散が0に潰れるときだけ。数値列の大きさの窓"
        "（`COLUMN_MAGNITUDE_OUT_OF_RANGE`）の内側では、二乗が1e140程度までで溢れず、1 ulp以上の"
        "変動がある列の分散は0にならないので、Pythonからは起こせない（窓のない`engine`の単体テストが"
        "検査する）"
    ),
    ErrorCode.SEPARATION_CHECK_FAILED: (
        "分離の判定の線形計画が数値的に完了しないときだけ。病的なデータでないと"
        "起きず、再現できる入力が作れない"
    ),
    ErrorCode.PROPENSITY_SCORE_NOT_CONVERGED: (
        "DIDの傾向スコアのロジットは凹で、分離（別の`code`になる）以外で収束しない入力は"
        "作れない"
    ),
}


def unraised_migrated_codes() -> list[str]:
    """`MIGRATED_CODES`のうち、まだ`raises_error`で検査されていない`code`。"""
    return sorted(MIGRATED_CODES - RAISED_CODES)


def _expected_param_names(code: str, params: dict[str, object]) -> set[str]:
    """`params`のキーとして期待される集合（`stage`があればその補助値も）。"""
    entry = _CATALOG[code]
    names = {p["name"] for p in entry["params"]}
    if "stage" in params:
        assert entry["stage_allowed"], f"{code} cannot carry a stage"
        stage = _STAGES.get(params["stage"])
        assert stage is not None, f"unknown stage {params['stage']!r}"
        names |= {"stage", *stage["params"]}
    return names


# 非有限の`float`の`params`での表記。`params`はJSONにできる契約なので、`NaN`・無限大は
# `float`ではなくこの文字列で返る。
NON_FINITE_LABELS = ("nan", "inf", "-inf")


def _is_float_param(value: object) -> bool:
    """有限の`float`、または非有限を表す文字列（`"nan"`・`"inf"`・`"-inf"`）。"""
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, str) and value in NON_FINITE_LABELS


def approx_param(value: float) -> object:
    """`float`の`params`の期待値。非有限は`"nan"`・`"inf"`・`"-inf"`、有限は`pytest.approx`。"""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    # エラーの`params`との照合（数値比較のアサーションではない）。
    return pytest.approx(value)  # noqa: TID251


def _type_matches(type_name: str, value: object) -> bool:
    match type_name:
        case "int":
            return isinstance(value, int) and not isinstance(value, bool)
        case "float":
            return _is_float_param(value)
        case "float_or_none":
            return value is None or _is_float_param(value)
        case "str":
            return isinstance(value, str)
        case "str_list" | "column_list":
            return isinstance(value, list) and all(
                isinstance(v, str) for v in value
            )
        case "bool":
            return isinstance(value, bool)
    return False


def _check_error(
    err: ValidationError | ComputationError,
    expected: ErrorCode,
    params: dict[str, object],
) -> None:
    """`err`が`expected`の`code`で、`params`・形式がカタログと一致することを検査する。"""
    assert err.code == expected, (
        f"expected code {expected}, got {err.code}: {err}"
    )
    expected_class = _CLASSES[_CATALOG[expected]["class"]]
    assert type(err) is expected_class, (
        f"{expected} should be {expected_class.__name__}, "
        f"got {type(err).__name__}"
    )
    names = _expected_param_names(expected, err.params)
    assert set(err.params) == names, (
        f"{expected}: params keys {sorted(err.params)} do not match the "
        f"catalog (expected {sorted(names)})"
    )
    for spec in _CATALOG[expected]["params"]:
        value = err.params[spec["name"]]
        assert _type_matches(spec["type"], value), (
            f"{expected}: param {spec['name']!r} should be {spec['type']}, "
            f"got {value!r}"
        )
    # `params`はJSONにできる（`NaN`・無限大は文字列で返る）。
    try:
        json.dumps(err.params, allow_nan=False)
    except ValueError as exc:
        raise AssertionError(
            f"{expected}: params are not JSON-serializable: {err.params!r}"
        ) from exc
    for name, value in params.items():
        assert name in err.params, f"{expected}: no param {name!r}"
        assert err.params[name] == value, (
            f"{expected}: param {name!r} is {err.params[name]!r}, "
            f"expected {value!r}"
        )
    full = err.message + (f" {err.hint}" if err.hint else "")
    assert str(err) == full
    assert err.args == (full,)
    RAISED_CODES.add(str(expected))


@contextmanager
def raises_error(
    code: ErrorCode | str, **params: object
) -> Iterator[pytest.ExceptionInfo[ValidationError | ComputationError]]:
    """ブロック内で`code`の例外が送出され、`params`が一致することを検査する。

    `code`のカタログ上のクラス（`ValidationError`/`ComputationError`）で
    あること、`params`のキー集合（`stage`があればその補助値も）と各値の型がカタログと
    一致すること、`str(e)`が
    `message`と`hint`の連結で`args`が`(str(e),)`であることも毎回検査する。
    `params`に渡したキーだけ値を比較する（`pytest.approx`も渡せる）。

    Args:
        code: 期待する`code`。
        **params: 期待する`params`の値（一部のキーだけでよい）。

    Yields:
        送出された例外の`pytest.ExceptionInfo`。
    """
    expected = ErrorCode(code)
    with pytest.raises((ValidationError, ComputationError)) as info:
        yield info
    _check_error(info.value, expected, params)


@contextmanager
def raises_one_of_errors(
    expected: Mapping[ErrorCode | str, Mapping[str, object]],
) -> Iterator[pytest.ExceptionInfo[ValidationError | ComputationError]]:
    """ブロック内で`expected`のいずれかの`code`の例外が送出されることを検査する。

    solverの軌道によって、同じ入力でも別の`code`で失敗しうる場合（分離データを
    bfgs/lbfgsに渡すと、分離の検出か最大反復到達のどちらかになる等）に使う。
    送出された`code`について、`raises_error`と同じ検査（`params`の一致を含む）を行う。

    Args:
        expected: 許容する`code`から、その`code`で期待する`params`への対応。

    Yields:
        送出された例外の`pytest.ExceptionInfo`。
    """
    allowed = {ErrorCode(code): dict(p) for code, p in expected.items()}
    with pytest.raises((ValidationError, ComputationError)) as info:
        yield info
    err = info.value
    assert err.code in allowed, (
        f"expected one of {sorted(map(str, allowed))}, got {err.code}: {err}"
    )
    _check_error(err, err.code, allowed[err.code])
