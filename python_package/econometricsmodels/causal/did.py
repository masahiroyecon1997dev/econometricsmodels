"""Python wrapper for DID (difference-in-differences).

A thin wrapper around `econometricsmodels._lib.fit_did` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
the columns that define the design as arguments, and an options object
for the estimation settings.

`DIDOptions` is re-exported as-is from `_lib`. There is no `summary()`:
results are returned as structured data.
"""

from __future__ import annotations

from typing import Any, Literal

import polars as pl

from .. import _lib
from .._lib import DIDOptions
from .._results_utils import (
    by_param,
    conf_int_by_param,
    cov_params_by_param,
    params_table_rows,
    pre_trend_test_result,
    results_repr,
)
from ..diagnostics import PreTrendTestResult

__all__ = ["DID", "DIDOptions", "DIDResults"]


class DID:
    """Difference-in-differences estimator (Callaway and Sant'Anna, 2021).

    Units are grouped into cohorts by the period in which their treatment
    starts. For every cohort `g` and period `t`, the effect ATT(g,t) is
    the change in the mean outcome of the cohort between a base period
    and `t`, minus the same change for the control units. The ATT(g,t)
    are then averaged into an overall effect, an event study, and effects
    by cohort and by calendar period. The same inputs and outputs are
    used when all treated units start in the same period and when they
    start at different times (staggered adoption).

    The base period is the last period before the treatment of the cohort
    (moved earlier by `DIDOptions.anticipation` periods), for the periods
    before the treatment as well as after it.

    The data are a panel, which may be unbalanced, or repeated cross
    sections. In an unbalanced panel each (g,t) uses the units observed
    in both the base period and `t`; in repeated cross sections it uses
    the means of the cohort and of the
    controls in the base period and in `t`.

    With `DIDOptions.covariates`, every ATT(g,t) is estimated with the
    doubly robust estimator of Sant'Anna and Zhao (2020). It combines a
    logit model of belonging to the cohort, fitted to all units of that
    comparison, with linear regressions on the covariates. In a panel,
    the change in the outcome is regressed on the covariates of the
    earlier of the two compared periods, over the control units. In
    repeated cross sections, the outcome is regressed separately for the
    cohort and for the controls in each of the two periods. Parallel
    trends then need to hold only conditional on the covariates.

    The treatment is described by two columns, `treated` and
    `treatment_time`, and is assumed to continue once it has started. If
    it can be withdrawn, drop the rows from the withdrawal onwards: this cannot
    be detected from these columns. If there are several reforms, give
    the period of the first one; the effects then include what follows.

    Args:
        data: A polars DataFrame with one row per unit and period (or one
            row per observation for repeated cross sections), containing
            the columns named below and, if specified, the `covariates`
            and `cluster` columns of the options.
        y: Column name of the outcome.
        treated: Column name of the treatment group indicator: 1 for a
            unit that is treated at some point and 0 for a control unit.
            It must be constant within each entity of a panel.
        treatment_time: Column name of the period in which the treatment
            starts, given as a value of `time` (for example `2015`) on
            every row of a treated unit. It must have the dtype of
            `time`, and be null on the rows of control units. A value
            between two periods of the data means treated from the later
            one, and the units are grouped with that period's cohort. A
            value after the last period is an error (for units not treated
            by the end of the data, set `treated` to 0 and this column to
            null), and so is a cohort that starts within the first
            `1 + anticipation` periods of the data.
        entity: Column name of the unit identifier of a panel, or `None`
            for repeated cross sections, which also need
            `DIDOptions(repeated_cross_section=True)`.
        time: Column name of the time period. Integers, floats, `Date`,
            `Datetime` without a time zone, strings, `Categorical` and
            `Enum` are accepted; strings and `Categorical` are ordered by
            their text. A `Datetime` with nanosecond precision is
            estimated at full precision, but the `cohort` and `time`
            values of the results are truncated to microseconds.
        options: Estimation options. Defaults to `DIDOptions()`
            (`cov_type="robust"`, `control_group="never_treated"`,
            `confidence_level=0.95`) when omitted. When the treatment is
            assigned to groups of units (such as states), use
            `cov_type="cluster"` with `cluster`.

    Examples:
        Units `a` and `b` are never treated, `c` and `d` are treated from
        period 3, and `e` and `f` from period 4:

        >>> import polars as pl
        >>> from econometricsmodels import DID
        >>> df = pl.DataFrame(
        ...     {
        ...         "id": [u for u in "abcdef" for _ in range(4)],
        ...         "t": [1, 2, 3, 4] * 6,
        ...         "y": [1.0, 1.4, 2.1, 2.4, 2.0, 2.7, 3.0, 3.6]
        ...         + [1.5, 2.0, 4.6, 5.3, 0.5, 1.1, 3.4, 3.9]
        ...         + [2.5, 3.0, 3.4, 5.6, 1.0, 1.3, 2.2, 4.4],
        ...         "d": [0] * 8 + [1] * 16,
        ...         "start": [None] * 8 + [3] * 8 + [4] * 8,
        ...     }
        ... )
        >>> result = DID(
        ...     df,
        ...     y="y",
        ...     treated="d",
        ...     treatment_time="start",
        ...     entity="id",
        ...     time="t",
        ... ).fit()
        >>> round(result.params["att"], 2)
        1.89
        >>> [row["cohort"] for row in result.cohort_effects]
        [3, 4]
        >>> [row["relative_time"] for row in result.event_study]
        [-3, -2, -1, 0, 1]
        >>> result.pre_trend_test().relative_times
        [-3, -2]

        Repeated cross sections, where every row is a different unit,
        take `entity=None` and `repeated_cross_section=True`:

        >>> from econometricsmodels import DIDOptions
        >>> pooled = DID(
        ...     df,
        ...     y="y",
        ...     treated="d",
        ...     treatment_time="start",
        ...     entity=None,
        ...     time="t",
        ...     options=DIDOptions(repeated_cross_section=True),
        ... ).fit()
        >>> pooled.n_obs, pooled.n_entities
        (24, None)
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        treated: str,
        treatment_time: str,
        entity: str | None,
        time: str,
        *,
        options: DIDOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._treated = treated
        self._treatment_time = treatment_time
        self._entity = entity
        self._time = time
        self._options = options if options is not None else DIDOptions()

    def fit(self) -> DIDResults:
        """Estimate the group-time effects and their aggregations.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example a
                column name is not a string). A builtin exception, not a
                `ValidationError`.
            ValidationError: The input or options are invalid. A
                subclass of `ValueError`. For example:

                - `entity=None` without `repeated_cross_section=True`, or
                  `repeated_cross_section=True` with an `entity` column.
                - `cov_type="cluster"` without `cluster`, or `cluster`
                  with `cov_type="robust"`.
                - `cov_type`, `control_group` or `relative_time` is
                  unknown, `anticipation` is negative, or
                  `confidence_level` is out of range.
                - A column is missing, or a column other than
                  `treatment_time` contains missing values, NaN or
                  infinity.
                - A column is named twice in `covariates`, or a covariate
                  is not numeric.
                - The same column is given to two arguments.
                - `treated` has a value other than 0 and 1, or no unit is
                  treated.
                - `treated`, `treatment_time` or `cluster` varies within
                  an entity, or an entity has two rows for one period.
                - `treatment_time` is missing on a treated row, is not
                  null on a control row, is after the last period, or has
                  a dtype other than that of `time`.
                - `relative_time="values"` with a `time` column that is
                  not an integer column.
                - A cohort starts its treatment within the first
                  `1 + anticipation` periods of the data.
                - `control_group="never_treated"` and no unit is never
                  treated.
                - No effect after the treatment can be estimated.
                - With covariates, a regression of some (g,t) does not
                  have more rows than coefficients (the covariates plus
                  the intercept).
                - There are fewer than two clusters.
            ComputationError: A problem was detected during
                computation. A subclass of `RuntimeError`. With
                covariates, for a (g,t) that cannot be estimated: the
                covariates separate the cohort from the controls, they
                are collinear among the rows that one of the models uses,
                the logit model does not converge, or every control unit
                (in repeated cross sections, of either period) is
                trimmed. The error names the cohort and the period.
        """
        raw = _lib.fit_did(
            self._data,
            self._y,
            self._treated,
            self._treatment_time,
            self._entity,
            self._time,
            self._options,
        )
        return DIDResults(raw)


class DIDResults:
    """DID estimation results.

    `params` holds one coefficient, the overall average treatment effect
    on the treated, under the name `"att"`; `std_errors`, `p_values` and
    the other coefficient-level properties are dictionaries with the same
    key. The disaggregated effects are tables (lists of dicts).

    Every table row has `effect`, `std_error`, `test_stat`, `p_value`,
    `conf_lower` and `conf_upper`. The inference values are `None`, and
    not 0 or NaN, when the standard error is zero up to rounding (for
    example when one cluster holds the treated units and another the
    controls); this also applies to the overall effect. Standard errors
    are analytical, with no small-sample correction, and are too small
    when a cohort or the control group consists of one unit or one
    cluster. `n_treated` and `n_control` count units, so check the
    clusters in your data as well. Confidence intervals are pointwise.

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and the overall effect with its standard
    error. Its layout may change between versions, so read the fields
    listed below rather than parsing it.

    Fields by purpose:

    - Overall effect: `params`, `std_errors`, `test_stats`, `p_values`,
      `conf_int`, `cov_params`; the name: `param_names`.
    - Effects by cohort and period: `group_time_effects`.
    - Event study: `event_study` and its covariance `event_study_cov`.
    - Effects by cohort: `cohort_effects`.
    - Effects by calendar period: `calendar_effects`.
    - Which distribution the tests use: `stat_dist`, `stat_df`.
    - Sample size: `n_obs`, `n_entities`, `n_clusters`, `dep_var_name`.
    - Settings echoed back: `cov_type`, `cluster_used`,
      `confidence_level`, `control_group`, `anticipation`,
      `relative_time`, `covariates`.
    - Methods: `pre_trend_test()`, `params_table()`.

    There are no residuals, predicted values or R².

    Note:
        Users normally do not construct this directly; it is returned
        by `DID.fit()`.
    """

    def __init__(self, raw: _lib.DIDResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """Always `["att"]`."""
        return self._raw.param_names

    @property
    def params(self) -> dict[str, float]:
        """The overall average treatment effect on the treated, under
        `"att"`.

        The post-treatment effects are averaged within each cohort and the
        cohorts are weighted by their size (see `cohort_effects`).
        Periods of anticipation are not included.
        """
        return by_param(self._raw.param_names, self._raw.params)

    @property
    def std_errors(self) -> dict[str, float | None]:
        """Standard error of `"att"`, or `None` when it is zero up to
        rounding."""
        return by_param(self._raw.param_names, self._raw.std_errors)

    @property
    def test_stats(self) -> dict[str, float | None]:
        """z-statistic of `"att"` (see `stat_dist`), or `None`."""
        return by_param(self._raw.param_names, self._raw.test_stats)

    @property
    def p_values(self) -> dict[str, float | None]:
        """Two-sided p-value of `"att"`, or `None`."""
        return by_param(self._raw.param_names, self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, tuple[float | None, float | None]]:
        """Confidence interval `(lower, upper)` of `"att"`, or
        `(None, None)`."""
        return conf_int_by_param(self._raw)

    @property
    def cov_params(self) -> dict[str, dict[str, float | None]]:
        """Variance of `"att"`, as `cov_params["att"]["att"]`, or `None`."""
        return cov_params_by_param(self._raw.param_names, self._raw.cov_params)

    @property
    def stat_dist(self) -> Literal["normal"]:
        """Always `"normal"`: the inference is asymptotic, also with
        clustered standard errors."""
        return self._raw.stat_dist

    @property
    def stat_df(self) -> None:
        """Always `None` (the normal distribution has no degrees of
        freedom)."""
        return self._raw.stat_df

    @property
    def group_time_effects(self) -> list[dict[str, Any]]:
        """ATT(g,t) for every cohort and period.

        One dict per row, ordered by cohort and then period, with the keys
        `cohort` (the first treated period, a value of the `time` column),
        `time`, `relative_time`, `n_treated`, `n_control`, `n_trimmed`,
        `effect`, `std_error`, `test_stat`, `p_value`, `conf_lower` and
        `conf_upper`. `n_treated` and `n_control` are the numbers of units
        that enter the comparison: those observed in both the base period
        and `time` in a panel, and the observations of `time` in repeated
        cross sections.

        `n_trimmed` counts the control units whose estimated propensity
        score is 0.995 or more. They get no weight in the average over
        the control units, but still enter the logit model and the
        regressions. In a panel they are included in `n_control`. In
        repeated cross sections `n_trimmed` counts the trimmed rows of
        both the base period and `time`, so it is not a subset of
        `n_control`, which counts the rows of `time` only. It is 0
        without covariates, and in the rows of base periods and of
        effects that cannot be estimated.

        The row of the base period has `effect` 0 and no inference.
        Any other (g,t) has `effect` `None`, and is left out of the
        aggregations, when it has no control units, when no unit of the
        cohort is observed in both periods or, in repeated cross
        sections, when the cohort or the controls have no rows in one of
        the two periods. With `control_group="not_yet_treated"` and no
        never-treated unit, there are no controls in any period from the
        start of the last cohort (less `anticipation`), nor in any period
        for the last cohort itself.
        """
        return self._raw.group_time_effects

    @property
    def event_study(self) -> list[dict[str, Any]]:
        """Effects by time relative to the start of the treatment.

        One dict per relative time, in ascending order, with the keys
        `relative_time`, `n_cohorts` (the number of cohorts averaged),
        `effect`, `std_error`, `test_stat`, `p_value`, `conf_lower` and
        `conf_upper`. Each row averages the ATT(g,t) of the cohorts that
        have an estimate at that time, weighted by cohort size, so the
        set of cohorts differs between rows. Negative times are before the
        treatment.

        `relative_time` is counted as `DIDOptions.relative_time` says.
        The row of the base period has `effect` 0 and no inference. With
        `relative_time="values"` and unequally spaced periods, the base
        period of one cohort and an estimate of another can fall on the
        same relative time; that row averages the estimates only.
        """
        return self._raw.event_study

    @property
    def event_study_cov(self) -> dict[str, dict[str, float]]:
        """Covariance matrix of the event study effects, as a dict of
        dicts keyed by `str(relative_time)`.

        A relative time that holds only base periods is not included (see
        `event_study`). An effect whose standard error is
        zero up to rounding has zeros in its row and column. The matrix
        is singular when there are no more independent units (clusters
        with `cov_type="cluster"`, otherwise entities, or rows of
        repeated cross sections) than event study effects, so check this
        before building your own joint test from it.
        """
        return self._raw.event_study_cov

    @property
    def cohort_effects(self) -> list[dict[str, Any]]:
        """Average effect of each cohort after its treatment.

        One dict per cohort, with the keys `cohort`, `n_treated`,
        `weight`, `n_periods`, `effect`, `std_error`, `test_stat`,
        `p_value`, `conf_lower` and `conf_upper`. `effect` is the mean of
        the cohort's estimable ATT(g,t) from the start of its treatment,
        `n_periods` is how many are averaged, and `weight` is the cohort's
        weight in `params["att"]`. Cohorts with no estimable effect after
        the treatment are not listed.

        `n_treated` here is the size of the cohort (all its units in a
        panel, all its rows in repeated cross sections), which is what
        `weight` is based on. It is not the `n_treated` of
        `group_time_effects`, the number of units in one comparison.
        """
        return self._raw.cohort_effects

    @property
    def calendar_effects(self) -> list[dict[str, Any]]:
        """Average effect in each period.

        One dict per period with an estimate for at least one cohort that
        is treated by then, with the keys `time`, `n_cohorts`, `effect`,
        `std_error`, `test_stat`, `p_value`, `conf_lower` and
        `conf_upper`. Each row averages the ATT(g,t) of those cohorts,
        weighted by cohort size.
        """
        return self._raw.calendar_effects

    @property
    def dep_var_name(self) -> str:
        """Name of the outcome column."""
        return self._raw.dep_var_name

    @property
    def n_obs(self) -> int:
        """Number of rows of the data."""
        return self._raw.n_obs

    @property
    def n_entities(self) -> int | None:
        """Number of entities, or `None` for repeated cross sections."""
        return self._raw.n_entities

    @property
    def n_clusters(self) -> int | None:
        """Number of clusters, or `None` unless `cov_type="cluster"`."""
        return self._raw.n_clusters

    @property
    def cluster_used(self) -> str | None:
        """The `cluster` column, or `None` unless `cov_type="cluster"`."""
        return self._raw.cluster_used

    @property
    def cov_type(self) -> str:
        """Standard error type used: `"robust"` or `"cluster"`."""
        return self._raw.cov_type

    @property
    def confidence_level(self) -> float:
        """Confidence level of the confidence intervals."""
        return self._raw.confidence_level

    @property
    def covariates(self) -> list[str]:
        """The covariate columns, `[]` without covariate adjustment."""
        return self._raw.covariates

    @property
    def control_group(self) -> str:
        """Control units used: `"never_treated"` or
        `"not_yet_treated"`."""
        return self._raw.control_group

    @property
    def anticipation(self) -> int:
        """Number of periods of anticipation."""
        return self._raw.anticipation

    @property
    def relative_time(self) -> str:
        """How relative time is counted: `"periods"` or `"values"`."""
        return self._raw.relative_time

    def pre_trend_test(self) -> PreTrendTestResult:
        """Wald test that the event study effects before the treatment
        are all zero.

        A test of the parallel trends assumption before the treatment,
        chi-squared with one degree of freedom per tested coefficient.
        It uses the averages over cohorts of `event_study`, so differences
        between cohorts that offset each other go unnoticed: look at
        `group_time_effects` as well. A large p-value does not show that
        the trends are parallel.

        Periods of anticipation are not tested. Two kinds of coefficients
        are left out and listed in `excluded`: those that also average
        periods of anticipation (possible with `relative_time="values"`,
        unequally spaced periods and `anticipation > 0`), and those whose
        standard error is zero up to rounding. A (g,t) that cannot be
        estimated does not enter the averages, so a relative time with no
        estimable (g,t) is neither tested nor listed in `excluded`.

        Returns:
            The test result.

        Raises:
            ValidationError: There is no coefficient before the treatment
                to test.
            ComputationError: Every coefficient before the treatment is
                left out, or the covariance matrix of the tested
                coefficients is singular. It always is when there are no
                more independent units (clusters with
                `cov_type="cluster"`, otherwise entities, or rows of
                repeated cross sections) than coefficients.
        """
        return pre_trend_test_result(self._raw.pre_trend_test())

    def params_table(self) -> list[dict[str, float | str | None]]:
        """Row-oriented table of the overall effect.

        Returns:
            A list with one dict, with the keys `param_name`, `param`,
            `std_error`, `test_stat`, `p_value`, `conf_lower` and
            `conf_upper`.
        """
        return params_table_rows(self._raw)
