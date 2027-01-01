"""Shared helpers for the `*Results` wrappers.

Every result class turns the parallel arrays of its `_lib` result object
(`param_names`, `params`, `std_errors`, ...) into name-keyed dicts or
row-oriented tables. Keeping that zip in one place means a fix (such as
guarding against duplicate coefficient names) applies to every method at
once. Property docstrings stay on each result class, since they differ
per method. The same goes for wrapping the weak-instrument diagnostics of
`IV` and `FEIV`, the C statistic of `IV` and `FEIV`, and the
post-estimation tests of `OLS` and `WLS`, into their `dataclass` results.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from .diagnostics import (
    BreuschGodfreyTestResult,
    BreuschPaganTestResult,
    CraggDonaldResult,
    CStatisticResult,
    CutpointIdentificationResult,
    DurbinWatsonTestResult,
    EffectiveFResult,
    JarqueBeraTestResult,
    KleibergenPaapResult,
    PreTrendTestResult,
    ResetTestResult,
    WhiteTestResult,
)

__all__ = [
    "breusch_godfrey_test_result",
    "breusch_pagan_test_result",
    "by_category_param",
    "by_equation_param",
    "by_param",
    "c_statistic_result",
    "category_params_table_rows",
    "classification_table_rows",
    "conf_int_by_param",
    "cov_params_by_category_param",
    "cov_params_by_equation_param",
    "cov_params_by_param",
    "cragg_donald_result",
    "cutpoint_identification_result",
    "durbin_watson_test_result",
    "effective_f_result",
    "equation_params_table_rows",
    "equation_results_repr",
    "jarque_bera_test_result",
    "kleibergen_paap_result",
    "marginal_effect_rows",
    "params_table_rows",
    "pre_trend_test_result",
    "reset_test_result",
    "results_repr",
    "white_test_result",
    "without_keys",
]

# Most coefficient rows `results_repr` shows; with more coefficients, the
# first `_REPR_MAX_ROWS - 1` and the last one are shown.
_REPR_MAX_ROWS = 10
# Longest coefficient name `results_repr` shows before cutting it short.
_REPR_MAX_NAME = 30


class _ConfIntColumns(Protocol):
    @property
    def param_names(self) -> Sequence[str]: ...
    @property
    def conf_lower(self) -> Sequence[float]: ...
    @property
    def conf_upper(self) -> Sequence[float]: ...


class _CoefficientColumns(Protocol):
    @property
    def params(self) -> Sequence[float]: ...
    @property
    def std_errors(self) -> Sequence[float]: ...
    @property
    def test_stats(self) -> Sequence[float]: ...
    @property
    def p_values(self) -> Sequence[float]: ...
    @property
    def conf_lower(self) -> Sequence[float]: ...
    @property
    def conf_upper(self) -> Sequence[float]: ...


class _ParamsTableColumns(_CoefficientColumns, _ConfIntColumns, Protocol):
    pass


class _ReprValues(Protocol):
    @property
    def dep_var_name(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def cov_type(self) -> str: ...
    @property
    def params(self) -> Sequence[float]: ...
    @property
    def std_errors(self) -> Sequence[float | None]: ...
    @property
    def _cov_rank_bound(self) -> tuple[int, int] | None: ...


class _ReprColumns(_ReprValues, Protocol):
    @property
    def param_names(self) -> Sequence[str]: ...


class _MarginalEffectColumns(_ConfIntColumns, Protocol):
    @property
    def effect(self) -> Sequence[float]: ...
    @property
    def std_errors(self) -> Sequence[float]: ...
    @property
    def test_stats(self) -> Sequence[float]: ...
    @property
    def p_values(self) -> Sequence[float]: ...


class _CategoryMarginalEffectColumns(_MarginalEffectColumns, Protocol):
    @property
    def categories(self) -> Sequence[int]: ...


def by_param[T](
    param_names: Sequence[str], values: Sequence[T]
) -> dict[str, T]:
    """Pair each coefficient name with its value.

    Args:
        param_names: Coefficient names, in estimation order.
        values: One value per coefficient, in the same order.

    Returns:
        A dictionary from coefficient name to value.
    """
    return dict(zip(param_names, values))


def conf_int_by_param(
    raw: _ConfIntColumns,
) -> dict[str, tuple[float, float]]:
    """Pair each coefficient name with its `(lower, upper)` interval.

    Args:
        raw: A `_lib` result object exposing `param_names`,
            `conf_lower` and `conf_upper`.

    Returns:
        A dictionary from coefficient name to `(lower, upper)`.
    """
    return {
        name: (lower, upper)
        for name, lower, upper in zip(
            raw.param_names, raw.conf_lower, raw.conf_upper
        )
    }


def cov_params_by_param[T](
    param_names: Sequence[str], rows: Sequence[Sequence[T]]
) -> dict[str, dict[str, T]]:
    """Pair each coefficient name with its row of the covariance matrix.

    Args:
        param_names: Coefficient names, in estimation order.
        rows: The covariance matrix as one row per coefficient, in the
            same order on both axes.

    Returns:
        A dictionary of dictionaries, so the covariance of `a` and `b`
        is `result["a"]["b"]`.
    """
    return {
        row_name: dict(zip(param_names, row))
        for row_name, row in zip(param_names, rows)
    }


def params_table_rows(
    raw: _ParamsTableColumns,
) -> list[dict[str, float | str]]:
    """Build the row-oriented parameter table.

    Args:
        raw: A `_lib` result object exposing the coefficient columns.

    Returns:
        One dictionary per parameter with keys `param_name`, `param`,
        `std_error`, `test_stat`, `p_value`, `conf_lower`, `conf_upper`.
    """
    return [
        {
            "param_name": name,
            "param": param,
            "std_error": se,
            "test_stat": test_stat,
            "p_value": p,
            "conf_lower": lower,
            "conf_upper": upper,
        }
        for name, param, se, test_stat, p, lower, upper in zip(
            raw.param_names,
            raw.params,
            raw.std_errors,
            raw.test_stats,
            raw.p_values,
            raw.conf_lower,
            raw.conf_upper,
        )
    ]


def classification_table_rows(
    categories: Sequence[int], counts: Sequence[Sequence[float]]
) -> list[dict[str, float]]:
    """Build the classification table of a multi-category model.

    Args:
        categories: Outcome codes, in the order of both axes of `counts`.
        counts: One row per actual category, holding the number of
            observations predicted as each category.

    Returns:
        One dictionary per actual category with keys `actual` and
        `predicted_<code>` for every category.
    """
    return [
        {
            "actual": actual,
            **{
                f"predicted_{code}": count
                for code, count in zip(categories, row)
            },
        }
        for actual, row in zip(categories, counts)
    ]


def marginal_effect_rows(
    raw: _MarginalEffectColumns,
) -> list[dict[str, float | str]]:
    """Build the row-oriented marginal effects table.

    Same layout as `params_table_rows`, with `effect` in place of `param`.

    Args:
        raw: A `_lib` marginal effects object.

    Returns:
        One dictionary per regressor with keys `param_name`, `effect`,
        `std_error`, `test_stat`, `p_value`, `conf_lower`, `conf_upper`.
    """
    return [
        {
            "param_name": name,
            "effect": effect,
            "std_error": se,
            "test_stat": test_stat,
            "p_value": p,
            "conf_lower": lower,
            "conf_upper": upper,
        }
        for name, effect, se, test_stat, p, lower, upper in zip(
            raw.param_names,
            raw.effect,
            raw.std_errors,
            raw.test_stats,
            raw.p_values,
            raw.conf_lower,
            raw.conf_upper,
        )
    ]


def category_marginal_effects_cov_by_key(
    param_names: Sequence[str],
    categories: Sequence[int],
    rows: Sequence[Sequence[float]],
) -> dict[str, dict[str, float]]:
    """Key the covariance of per-category marginal effects by `name[code]`.

    Args:
        param_names: The column of `x` of each row (repeated once per
            category).
        categories: The outcome code of each row.
        rows: The covariance matrix as one row per (column, category),
            in the same order on both axes.

    Returns:
        A dictionary of dictionaries, so the covariance of the effects
        of `a` on category `2` and of `b` on category `3` is
        `result["a[2]"]["b[3]"]`.
    """
    keys = [
        f"{name}[{code}]"
        for name, code in zip(param_names, categories, strict=True)
    ]
    return cov_params_by_param(keys, rows)


def category_marginal_effect_rows(
    raw: _CategoryMarginalEffectColumns,
) -> list[dict[str, float | int | str]]:
    """Build the row-oriented table of per-category marginal effects.

    Same layout as `marginal_effect_rows`, with the category code of
    each row under `category`, right after `param_name`.

    Args:
        raw: A `_lib` per-category marginal effects object.

    Returns:
        One dictionary per (regressor, category) with keys
        `param_name`, `category`, `effect`, `std_error`, `test_stat`,
        `p_value`, `conf_lower`, `conf_upper`.
    """
    return [
        {"param_name": row["param_name"], "category": category}
        | {key: value for key, value in row.items() if key != "param_name"}
        for row, category in zip(
            marginal_effect_rows(raw), raw.categories, strict=True
        )
    ]


def _repr_name(name: str) -> str:
    """Escape a coefficient name for one line and cut it to a fixed length."""
    shown = repr(name)[1:-1]
    if len(shown) > _REPR_MAX_NAME:
        return shown[: _REPR_MAX_NAME - 1] + "\u2026"
    return shown


def by_category_param[T](
    codes: Sequence[int],
    param_names: Sequence[str],
    values: Sequence[T],
) -> dict[str, dict[str, T]]:
    """Nest the flat coefficient values of a multinomial model.

    Args:
        codes: Outcome codes of the categories that have coefficients
            (all but the base category), in order.
        param_names: Coefficient names of one category.
        values: One value per coefficient, one block of
            `len(param_names)` values per code.

    Returns:
        A dictionary keyed by `str(code)`, then by coefficient name.
    """
    k = len(param_names)
    return {
        str(code): dict(zip(param_names, values[i * k : (i + 1) * k]))
        for i, code in enumerate(codes)
    }


def cov_params_by_category_param(
    codes: Sequence[int],
    param_names: Sequence[str],
    rows: Sequence[Sequence[float]],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Nest the covariance matrix of a multinomial model.

    Args:
        codes: Outcome codes of the categories that have coefficients.
        param_names: Coefficient names of one category.
        rows: The covariance matrix as one row per coefficient, in the
            order of `by_category_param` on both axes.

    Returns:
        `result[a][name_a][b][name_b]` for the covariance of the
        coefficient `name_a` of category `a` and `name_b` of `b`.
    """
    nested_rows = [by_category_param(codes, param_names, row) for row in rows]
    return by_category_param(codes, param_names, nested_rows)


def _labeled_params_table_rows[L](
    raw: _CoefficientColumns,
    label_key: str,
    labels: Sequence[tuple[L, str]],
) -> list[dict[str, float | L | str]]:
    """Build a parameter table with one extra key per row.

    Args:
        raw: A `_lib` result object exposing the coefficient columns.
        label_key: The key that tells the rows of one block from
            those of another, placed right after `param_name`.
        labels: `(label, coefficient name)` of each row, in order.

    Returns:
        One dictionary per row, with the keys of `params_table_rows` and
        `label_key`.
    """
    rows = zip(
        labels,
        raw.params,
        raw.std_errors,
        raw.test_stats,
        raw.p_values,
        raw.conf_lower,
        raw.conf_upper,
        strict=True,
    )
    return [
        {
            "param_name": name,
            label_key: label,
            "param": param,
            "std_error": se,
            "test_stat": test_stat,
            "p_value": p,
            "conf_lower": lower,
            "conf_upper": upper,
        }
        for (label, name), param, se, test_stat, p, lower, upper in rows
    ]


def category_params_table_rows(
    raw: _ParamsTableColumns, codes: Sequence[int]
) -> list[dict[str, float | int | str]]:
    """Build the parameter table of a multinomial model.

    Args:
        raw: A `_lib` result object whose `param_names` are the names of
            one category and whose other columns hold one block of
            those per code.
        codes: Outcome codes of the categories that have coefficients.

    Returns:
        One dictionary per (category, coefficient), with the keys of
        `params_table_rows` and `category` right after `param_name`.
    """
    return _labeled_params_table_rows(
        raw,
        "category",
        [(code, name) for code in codes for name in raw.param_names],
    )


def by_equation_param[T](
    equation_names: Mapping[str, Sequence[str]],
    values: Sequence[T],
) -> dict[str, dict[str, T]]:
    """Nest the flat coefficient values of a model with several equations.

    Unlike `by_category_param`, every equation has its own coefficient
    names.

    Args:
        equation_names: Equation to its coefficient names, in the order
            of `values`.
        values: One value per coefficient, one block per equation.

    Returns:
        A dictionary keyed by equation, then by coefficient name.
    """
    nested: dict[str, dict[str, T]] = {}
    start = 0
    for equation, names in equation_names.items():
        stop = start + len(names)
        nested[equation] = dict(zip(names, values[start:stop], strict=True))
        start = stop
    if start != len(values):
        raise ValueError(f"{len(values)} values for {start} coefficient names")
    return nested


def cov_params_by_equation_param(
    equation_names: Mapping[str, Sequence[str]],
    rows: Sequence[Sequence[float]],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Nest the covariance matrix of a model with several equations.

    Args:
        equation_names: Equation to its coefficient names.
        rows: The covariance matrix as one row per coefficient, in the
            order of `by_equation_param` on both axes.

    Returns:
        `result[a][name_a][b][name_b]` for the covariance of the
        coefficient `name_a` of equation `a` and `name_b` of `b`.
    """
    nested_rows = [by_equation_param(equation_names, row) for row in rows]
    return by_equation_param(equation_names, nested_rows)


def equation_params_table_rows(
    raw: _CoefficientColumns,
    equation_names: Mapping[str, Sequence[str]],
) -> list[dict[str, float | str]]:
    """Build the parameter table of a model with several equations.

    Args:
        raw: A `_lib` result object whose columns hold one block of
            coefficients per equation.
        equation_names: Equation to its coefficient names.

    Returns:
        One dictionary per coefficient, with the keys of
        `params_table_rows` and `equation` right after `param_name`.
    """
    return _labeled_params_table_rows(
        raw,
        "equation",
        [
            (equation, name)
            for equation, names in equation_names.items()
            for name in names
        ],
    )


def results_repr(
    class_name: str,
    raw: _ReprColumns,
    *,
    category_codes: Sequence[int] | None = None,
) -> str:
    """Build the short text shown by `repr()` of a `*Results` object.

    The first line names the class, the dependent variable, the number
    of observations and the covariance type. Below it comes one row per
    coefficient with its estimate and standard error. With more than a
    fixed small number of coefficients, the first rows are followed by
    a line counting the omitted ones and then the last row, so a final
    parameter such as the `sigma` of Tobit is always shown. Names are
    escaped to one line and cut when long; widths are counted in
    characters, so wide (for example Japanese) names may misalign the
    columns. A last line is added when `cov_params` is rank-deficient
    because of too few clusters or periods. The layout is for reading
    in a terminal or notebook and may change between versions; use
    `params_table()` for machine-readable output.

    Args:
        class_name: Name of the result class, for the first line.
        raw: A `_lib` result object exposing the coefficient columns and
            `dep_var_name`, `n_obs` and `cov_type`.
        category_codes: For a model with one block of coefficients per
            category, the codes of those categories. `raw.param_names`
            then holds the names of one block, and every row shows its
            category.

    Returns:
        The text, without a trailing newline.
    """
    all_names = list(raw.param_names)
    row_categories: list[str] = []
    if category_codes is not None:
        row_categories = [str(c) for c in category_codes for _ in all_names]
        all_names = all_names * len(category_codes)
    return _repr_table(class_name, raw, all_names, "category", row_categories)


def equation_results_repr(
    class_name: str,
    raw: _ReprValues,
    equation_names: Mapping[str, Sequence[str]],
) -> str:
    """Build the `repr()` text of a model with several equations.

    Same layout as `results_repr`, with an `equation` column.

    Args:
        class_name: Name of the result class, for the first line.
        raw: A `_lib` result object exposing `dep_var_name`, `n_obs`,
            `cov_type`, `params` and `std_errors`.
        equation_names: Equation to its coefficient names.

    Returns:
        The text, without a trailing newline.
    """
    return _repr_table(
        class_name,
        raw,
        [name for names in equation_names.values() for name in names],
        "equation",
        [
            equation
            for equation, names in equation_names.items()
            for _ in names
        ],
    )


def _repr_table(
    class_name: str,
    raw: _ReprValues,
    all_names: Sequence[str],
    label_header: str,
    row_labels: Sequence[str],
) -> str:
    """Lay out the header line and coefficient rows of a `repr()`.

    Args:
        class_name: Name of the result class, for the first line.
        raw: A `_lib` result object.
        all_names: Coefficient name of every row.
        label_header: Header of the label column.
        row_labels: Label of every row, or empty for no label column.

    Returns:
        The text, without a trailing newline.
    """
    head = (
        f"{class_name}(dep_var={raw.dep_var_name!r}, "
        f"n_obs={raw.n_obs}, cov_type={raw.cov_type!r})"
    )
    all_params = raw.params
    all_std_errors = raw.std_errors
    count = len(all_names)
    if count > _REPR_MAX_ROWS:
        shown = [*range(_REPR_MAX_ROWS - 1), count - 1]
        omitted = count - _REPR_MAX_ROWS
    else:
        shown = list(range(count))
        omitted = 0
    names = [_repr_name(all_names[i]) for i in shown]
    params = [f"{all_params[i]:.6g}" for i in shown]
    # `None` is a standard error that is zero up to rounding (DID).
    std_errors = [
        "None" if (se := all_std_errors[i]) is None else f"{se:.6g}"
        for i in shown
    ]
    name_width = max(map(len, names), default=0)
    param_width = max([len("param"), *map(len, params)])
    se_width = max([len("std_error"), *map(len, std_errors)])
    rows = [
        f"{name:<{name_width}}  {param:>{param_width}}  {se:>{se_width}}"
        for name, param, se in zip(names, params, std_errors)
    ]
    if omitted:
        rows.insert(len(rows) - 1, f"... ({omitted} more)")
    column_header = (
        f"{'':<{name_width}}  {'param':>{param_width}}  "
        f"{'std_error':>{se_width}}"
    )
    if row_labels:
        width = max([len(label_header), *map(len, row_labels)])
        shown_labels = [row_labels[i] for i in shown]
        if omitted:
            shown_labels.insert(len(shown_labels) - 1, "")
        rows = [
            f"{label:<{width}}  {row}" if label else row
            for label, row in zip(shown_labels, rows)
        ]
        column_header = f"{label_header:<{width}}  {column_header}"
    lines = [head, column_header, *rows]
    rank = raw._cov_rank_bound
    if rank is not None:
        bound, groups = rank
        unit = "periods" if raw.cov_type == "dk" else "clusters"
        lines.append(
            f"cov_params is rank-deficient: rank at most {bound} for "
            f"{count} parameters ({groups} {unit})"
        )
    return "\n".join(lines)


def _as_dict(
    pairs: list[tuple[float, float]] | None,
) -> dict[float, float] | None:
    """Turn a list of `(level, value)` pairs into a dict (`None` stays)."""
    return None if pairs is None else dict(pairs)


def cragg_donald_result(raw: Any) -> CraggDonaldResult:
    """Wrap the `_lib` Cragg-Donald output of `IV` or `FEIV`."""
    return CraggDonaldResult(
        statistic=raw.statistic,
        n_endog=raw.n_endog,
        n_excluded=raw.n_excluded,
        tsls_bias_critical_values=_as_dict(raw.tsls_bias),
        tsls_size_critical_values=_as_dict(raw.tsls_size),
    )


CUTPOINT_SE_RATIO_THRESHOLD = 1.0


def cutpoint_identification_result(
    cutpoint_names: Sequence[str],
    std_errors: dict[str, float],
    index_range: tuple[float, float],
) -> CutpointIdentificationResult:
    """Build the cutpoint identification check of an ordered model.

    Args:
        cutpoint_names: Names of the cutpoints.
        std_errors: Standard errors keyed by parameter name.
        index_range: Smallest and largest linear index of the sample.

    Returns:
        The ratio of each cutpoint's standard error to the index range,
        and the cutpoints at or above `CUTPOINT_SE_RATIO_THRESHOLD`.
    """
    spread = index_range[1] - index_range[0]
    ratios = {
        name: std_errors[name] / spread if spread > 0 else math.inf
        for name in cutpoint_names
    }
    flagged = [
        name
        for name, ratio in ratios.items()
        if ratio >= CUTPOINT_SE_RATIO_THRESHOLD
    ]
    return CutpointIdentificationResult(
        se_ratio=ratios,
        max_se_ratio=max(ratios.values()),
        threshold=CUTPOINT_SE_RATIO_THRESHOLD,
        flagged=flagged,
        is_flagged=bool(flagged),
    )


def kleibergen_paap_result(raw: Any) -> KleibergenPaapResult:
    """Wrap the `_lib` Kleibergen-Paap output of `IV` or `FEIV`."""
    return KleibergenPaapResult(
        rk_lm_statistic=raw.rk_lm_statistic,
        rk_lm_df=raw.rk_lm_df,
        rk_lm_p_value=raw.rk_lm_p_value,
        rk_wald_f=raw.rk_wald_f,
        n_endog=raw.n_endog,
        n_excluded=raw.n_excluded,
    )


def effective_f_result(raw: Any) -> EffectiveFResult:
    """Wrap the `_lib` effective F output of `IV` or `FEIV`."""
    return EffectiveFResult(
        statistic=raw.statistic,
        n_excluded=raw.n_excluded,
        alpha=raw.alpha,
        simplified_critical_values=_as_dict(raw.simplified_critical_values),
        critical_values=_as_dict(raw.critical_values),
        bias_bound=raw.bias_bound,
    )


def c_statistic_result(raw: Any) -> CStatisticResult:
    """Wrap the `_lib` C statistic output of `IV` or `FEIV`."""
    return CStatisticResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=None,
        distribution="chi2",
        variables=list(raw.variables),
        instruments=list(raw.instruments),
        j_with_tested=raw.j_with_tested,
        j_without_tested=raw.j_without_tested,
    )


def white_test_result(raw: Any) -> WhiteTestResult:
    """Wrap the `_lib` White output of `OLS` or `WLS`."""
    return WhiteTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=raw.df_denom,
        distribution=raw.distribution,
        aux_terms=raw.aux_terms,
        dropped_terms=raw.dropped_terms,
    )


def breusch_pagan_test_result(raw: Any) -> BreuschPaganTestResult:
    """Wrap the `_lib` Breusch-Pagan output of `OLS` or `WLS`."""
    return BreuschPaganTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=raw.df_denom,
        distribution=raw.distribution,
        aux_terms=raw.aux_terms,
        dropped_terms=raw.dropped_terms,
    )


def breusch_godfrey_test_result(raw: Any) -> BreuschGodfreyTestResult:
    """Wrap the `_lib` Breusch-Godfrey output of `OLS` or `WLS`."""
    return BreuschGodfreyTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=raw.df_denom,
        distribution=raw.distribution,
        nlags=raw.nlags,
    )


def jarque_bera_test_result(raw: Any) -> JarqueBeraTestResult:
    """Wrap the `_lib` Jarque-Bera output of `OLS` or `WLS`."""
    return JarqueBeraTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=raw.df_denom,
        distribution=raw.distribution,
        skewness=raw.skewness,
        kurtosis=raw.kurtosis,
    )


def reset_test_result(raw: Any) -> ResetTestResult:
    """Wrap the `_lib` RESET output of `OLS` or `WLS`."""
    return ResetTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=raw.df_denom,
        distribution=raw.distribution,
        powers=raw.powers,
        dropped_powers=raw.dropped_powers,
    )


def pre_trend_test_result(raw: Any) -> PreTrendTestResult:
    """Wrap the `_lib` pre-trend test output of `DID`."""
    return PreTrendTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        df=raw.df,
        df_denom=raw.df_denom,
        distribution=raw.distribution,
        relative_times=raw.relative_times,
        excluded=raw.excluded,
    )


def durbin_watson_test_result(raw: Any) -> DurbinWatsonTestResult:
    """Wrap the `_lib` Durbin-Watson output of `OLS` or `WLS`."""
    return DurbinWatsonTestResult(
        statistic=raw.statistic,
        p_value=raw.p_value,
        distribution=raw.distribution,
        nobs=raw.nobs,
        method=raw.method,
        alternative=raw.alternative,
    )


def without_keys(
    state: Mapping[str, object], keys: tuple[str, ...]
) -> dict[str, object]:
    """A copy of a result's instance `state` without the entries in `keys`.

    Used by `__getstate__` and `__setstate__` so that values built on
    first access are neither pickled nor restored.
    """
    return {name: value for name, value in state.items() if name not in keys}
