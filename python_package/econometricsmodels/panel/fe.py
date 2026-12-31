"""Python wrapper for FE (fixed effects panel regression).

A thin wrapper around `econometricsmodels._lib.fit_fe` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
`effects` and `x` as lists of column names, and an options object for
the estimation settings.

`FEOptions` is re-exported as-is from `_lib`. The fixed effects
themselves (`α_i`, `γ_t` and the effects of further columns) come from
the separate property `FEResults.fixed_effects`. There is no
`summary()`: results are returned as structured data.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import FEOptions
from .._results_utils import (
    by_param,
    conf_int_by_param,
    cov_params_by_param,
    params_table_rows,
    results_repr,
    without_keys,
)

__all__ = ["FE", "FEOptions", "FEResults"]


class FE:
    """Fixed effects (within) panel regression estimator.

    Supports one-way, two-way and higher-dimensional fixed effects,
    selected by the number of columns in `effects`: one column (the
    entity identifier) for one-way effects, two columns (the entity
    identifier, then the time identifier) for two-way effects, and three
    to five columns for higher-dimensional effects (for example firm,
    year and industry).

    Args:
        data: A polars DataFrame containing the dependent variable,
            independent variables, the `effects` columns, and (if
            specified) the `cluster` and `dk_time` columns of the
            options.
        y: Column name of the dependent variable.
        x: List of column names of the independent variables. Must
            contain at least one column name.
        effects: List of one to five column names that define the fixed
            effects. The first is the entity (individual/panel unit)
            identifier; the optional second is the time period, which
            makes the model two-way; the optional third to fifth are
            further grouping columns of the same kind as the first. The
            same combination of values may repeat in several rows.
            A column cannot be named `"effect"`, the name of the value
            column of `FEResults.fixed_effects`.
            Two-way effects on an unbalanced panel, and three or more
            columns, are estimated by alternating projections. The order
            matters: the first period of the second column (in time
            order) is the reference period of `fixed_effects`.
            Swapping the columns leaves the coefficients unchanged.
        options: Estimation options. Defaults to `FEOptions()`
            (`cov_type="classical"`, `confidence_level=0.95`) when
            omitted. For panel data consider `cov_type="cluster"` with
            `cluster`.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import FE
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ...         "x1": [2.0, 4.0, 1.0, 5.0, 3.0, 6.0],
        ...         "id": ["a", "a", "b", "b", "c", "c"],
        ...     }
        ... )
        >>> result = FE(df, y="y", x=["x1"], effects=["id"]).fit()
        >>> round(result.params["x1"], 3)
        0.31

        Two-way effects take a second column, the time period:

        >>> panel = pl.DataFrame(
        ...     {
        ...         "y": [1.2, 2.1, 2.9, 2.0, 3.2, 3.9]
        ...         + [0.5, 1.7, 2.2, 3.1, 3.8, 5.2],
        ...         "x1": [1.0, 2.0, 3.0, 1.5, 2.5, 3.0]
        ...         + [0.5, 1.0, 2.0, 2.0, 3.0, 4.0],
        ...         "id": ["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["d"] * 3,
        ...         "t": [1, 2, 3] * 4,
        ...     }
        ... )
        >>> two_way = FE(
        ...     panel, y="y", x=["x1"], effects=["id", "t"]
        ... ).fit()
        >>> two_way.n_groups
        {'id': 4, 't': 3}
        >>> list(two_way.fixed_effects)
        ['id', 't']

        Three to five columns add further sets of effects, here an
        industry:

        >>> panel = panel.with_columns(industry=pl.Series(["p", "q"] * 6))
        >>> three_way = FE(
        ...     panel, y="y", x=["x1"], effects=["id", "t", "industry"]
        ... ).fit()
        >>> three_way.n_groups
        {'id': 4, 't': 3, 'industry': 2}
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        effects: list[str],
        *,
        options: FEOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._effects = effects
        self._options = options if options is not None else FEOptions()

    def fit(self) -> FEResults:
        """Estimate the FE model.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` or `effects` is a string instead of a list of
                column names). A builtin exception, not a
                `ValidationError`.
            ValidationError: The input or options are invalid. A
                subclass of `ValueError`. For example:

                - `x` is empty, a column is missing, or a column
                  contains missing values, NaN or infinity.
                - `effects` contains a column named `"effect"`.
                - `effects` is empty or has more than five columns, or
                  `y`, `x` and `effects` overlap, or `dk_time` equals
                  `y` or the first column of `effects`.
                - There are insufficient observations, or
                  `confidence_level` is out of range.
                - `cov_type` is unknown or `"hc0"` (not supported for
                  FE).
                - `dk_kernel` is unknown.
                - `dk_bandwidth` is outside 0 to `T - 1` (`T` unique
                  `dk_time` periods), or is not a whole number with the
                  `"bartlett"` or `"parzen"` kernel.
                - `dk_kernel="qs"` with a bandwidth (given or automatic) of
                  `1.2 * T` divided by the number of slope coefficients, or
                  more (`T` unique `dk_time` periods).
                - `cluster`, `dk_time`, `dk_bandwidth` or `dk_kernel`
                  is given with a `cov_type` that does not use it, or
                  `cov_type="dk"` is requested without `dk_time` (the
                  time periods are never taken from `effects`).
                - `cov_type="cluster"` is requested without `cluster`
                  (the columns of `effects` are not used instead).
                - A group of a column in `effects` has a single
                  observation.
                - An explanatory variable has zero variance after the
                  within transformation, or the outcome has no variation
                  left after the fixed effects are removed.
                - `cov_type="dk"` with no more unique `dk_time` periods
                  than regressors: the Driscoll-Kraay covariance has
                  rank at most `T - 1` (`T` periods), so the covariance
                  of the slopes is singular.
                - `cov_type="dk"` with 2 `dk_time` periods, or
                  `cov_type="cluster"` with 2 clusters, where every
                  group of at least one column in `effects` is
                  observed exactly once in each: the covariance is then
                  identically zero.
                - `cov_type="hc2"` or `"hc3"` when the groups of all the
                  columns in `effects` except the one with the most
                  groups total more than 3000 (unless the effects form
                  a balanced two-way grid).

            ComputationError: A problem was detected during
                computation (e.g. a singular within-transformed design
                matrix, a perfect fit of the within regression:
                residuals zero up to rounding, or alternating
                projections that did not converge within `max_iter`).
                A subclass of `RuntimeError`.
        """
        raw = _lib.fit_fe(
            self._data, self._y, self._x, self._effects, self._options
        )
        return FEResults(raw)


class FEResults:
    """FE estimation results.

    Coefficient-level properties (`params`, `std_errors`, etc.) are
    dictionaries keyed by coefficient name, so one coefficient is
    `result.params["x1"]`. Use `params_table()` for a row-oriented
    listing (a list of dicts), for example for a JSON response.

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and a short table of the coefficients and
    their standard errors. Its layout may change between versions, so
    read the fields listed below or use `params_table()` rather than
    parsing it.

    Fields by purpose:

    - Coefficients (no intercept): `params`, `std_errors`,
      `test_stats`, `p_values`, `conf_int`; the names in order:
      `param_names`.
    - Covariance of the coefficients: `cov_params`,
      `cov_params_rank_deficient`.
    - Which distribution the tests use: `stat_dist`, `stat_df`.
    - Overall F test: `f_statistic`, `f_p_value`, `f_df_num`,
      `f_df_denom`.
    - Fit: `r_squared_within`, `r_squared_between`,
      `r_squared_overall`, `log_likelihood`, `aic`, `bic`.
    - Panel size: `n_obs`, `n_groups`.
    - Model size: `df_model`, `df_resid`, `dep_var_name`.
    - Settings echoed back: `cov_type`, `dk_bandwidth_used`,
      `dk_kernel_used`, `n_clusters`, `cluster_used`.
    - Residuals: `residuals` (within-transformed).
    - Fixed effects: `fixed_effects` (the estimated effect of every
      group, one table per effects column of the model).
    - Methods: `augment()` (the data plus a `"residuals"` column),
      `params_table()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `FE.fit()`.
    """

    # 最初の参照で作る固定効果の表（pickle・copyには含めない）。
    _fixed_effects: dict[str, pl.DataFrame] | None = None

    def __init__(self, raw: _lib.FEResult) -> None:
        self._raw = raw

    def __getstate__(self) -> dict[str, object]:
        # 参照のキャッシュはpickle・copyに含めない（`_raw`から作り直せる）。
        return without_keys(self.__dict__, ("_fixed_effects",))

    def __setstate__(self, state: dict[str, object]) -> None:
        # キャッシュを状態に含む版（`theta_*`が`dict`）のpickleは、ここで捨てて作り直す。
        self.__dict__.update(without_keys(state, ("_fixed_effects",)))

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of coefficient names (no intercept: within-transformed
        variables have no constant term)."""
        return self._raw.param_names

    @property
    def params(self) -> dict[str, float]:
        """Coefficient name to coefficient value."""
        return by_param(self._raw.param_names, self._raw.params)

    @property
    def std_errors(self) -> dict[str, float]:
        """Coefficient name to standard error."""
        return by_param(self._raw.param_names, self._raw.std_errors)

    @property
    def cov_params(self) -> dict[str, dict[str, float]]:
        """Covariance matrix of the coefficients, as a dict of dicts by name.

        Computed with the `cov_type` of the options, so `std_errors[a]` is
        the square root of `cov_params[a][a]`. The covariance of `a` and `b`
        is `cov_params["a"]["b"]`, and the keys are in `param_names` order.

        The matrix is symmetric up to rounding error (a relative difference
        of 1e-16 to 1e-15 between `cov_params["a"]["b"]` and
        `cov_params["b"]["a"]`), so compare entries with a tolerance rather
        than with `==`.
        """
        return cov_params_by_param(self._raw.param_names, self._raw.cov_params)

    @property
    def cov_params_rank_deficient(self) -> bool:
        """Whether too few clusters or periods make `cov_params` singular.

        `True` when `cov_type="cluster"` has at most as many clusters `G`,
        or `cov_type="dk"` at most as many periods `T`, as there are
        coefficients `p`: the rank of `cov_params` is then at most `G - 1`
        or `T - 1`. `FE.fit()` requires more clusters and periods than
        coefficients, so this is only `True` for a first stage returned by
        `FEIVResults.first_stage`. `repr()` adds a line that states the
        bound.

        `False` does not guarantee full rank: a dummy that is non-zero in
        one cluster only, for example, also loses rank. Standard errors are
        unreliable with few clusters or periods even when this is `False`.
        """
        return self._raw.cov_params_rank_deficient

    @property
    def test_stats(self) -> dict[str, float]:
        """Coefficient name to test statistic (t-statistic; see
        `stat_dist`)."""
        return by_param(self._raw.param_names, self._raw.test_stats)

    @property
    def stat_dist(self) -> Literal["t"]:
        """Distribution of `test_stats`. Always `"t"`: t-statistics are
        used for every `cov_type`."""
        return self._raw.stat_dist

    @property
    def stat_df(self) -> int:
        """Degrees of freedom of the t distribution behind `test_stats`.
        May differ from `df_resid` (cluster-robust inference uses
        `G - 1`, where `G` is the number of clusters, and
        Driscoll-Kraay the number of `dk_time` periods minus 1), so use
        this to recompute p-values from `test_stats`."""
        return self._raw.stat_df

    @property
    def p_values(self) -> dict[str, float]:
        """Coefficient name to two-sided p-value."""
        return by_param(self._raw.param_names, self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, tuple[float, float]]:
        """Coefficient name to confidence interval `(lower, upper)`."""
        return conf_int_by_param(self._raw)

    @property
    def residuals(self) -> pl.Series:
        """Residuals with the fixed effects removed (in observation
        order): `y - Xβ̂ - α̂`, where `α̂` is the sum of the estimated
        effects of the observation (`fixed_effects`). They are the
        residuals of the within regression, on the scale of `y`, and
        equal `resid` of fixest and `resids` of linearmodels'
        `PanelOLS`. Because the effects are removed, `y - Xβ̂` is not
        equal to them.

        A `polars.Series` named `residuals`.
        """
        return self._raw.residuals

    def augment(self) -> pl.DataFrame:
        """Source data with the residuals appended as a column.

        Returns the data passed to `fit()` plus a new `"residuals"`
        column (the values of `residuals`), in the same row order as
        the data. The method has no `new_data` and adds no predicted
        values, because the residuals of this model are not
        `y` minus a prediction.

        Returns:
            A polars DataFrame: the source data's columns plus
            `"residuals"`.

        Raises:
            ValidationError: The data already has a column named
                `"residuals"` (which would otherwise be silently
                overwritten).
        """
        return self._raw.augment()

    @property
    def dep_var_name(self) -> str:
        """Column name of the dependent variable."""
        return self._raw.dep_var_name

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self._raw.n_obs

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom: `n - df_model`, where `df_model`
        is the model degrees of freedom below (`n - G1 - k` for
        one-way, `n - G1 - G2 + 1 - k` for two-way, and in general
        `n - k - sum(G) + (number of columns - 1)`, where the `G` are
        the group counts in `n_groups`)."""
        return self._raw.df_resid

    @property
    def df_model(self) -> int:
        """Model degrees of freedom: the `k` slope coefficients plus the
        absorbed fixed effects (`k + G1` for one-way, `k + G1 + G2 - 1`
        for two-way, and in general `k + sum(G) - (number of columns -
        1)`, where the `G` are the group counts in `n_groups`). It is
        used for the degrees of freedom of the inference (`df_resid = n
        - df_model`) and for the information criteria; the number of
        slope coefficients is `len(param_names)`."""
        return self._raw.df_model

    @property
    def n_groups(self) -> dict[str, int]:
        """Number of groups (unique values) of each column in
        `effects`, keyed by column name in the order given: one entry
        for a one-way model, two for a two-way model, and so on. For
        example `{"id": 3, "t": 2}`."""
        return self._raw.n_groups

    @property
    def cov_type(self) -> str:
        """Standard error type actually used (normalized to lowercase)."""
        return self._raw.cov_type

    @property
    def dk_bandwidth_used(self) -> float | None:
        """Driscoll-Kraay bandwidth actually used: the explicit
        `dk_bandwidth` if given, otherwise the value chosen automatically,
        `floor(4 * (t / 100) ** (2 / 9))` where `t` is the number of
        unique time periods in `FEOptions.dk_time`. With
        `dk_kernel="qs"` it is not the last lag used: it scales the
        weights of all `t - 1` lags (0 uses lag 0 only). It is a
        `float` even when the value is a whole number, whatever the
        kernel. `None` unless `cov_type="dk"`."""
        return self._raw.dk_bandwidth_used

    @property
    def dk_kernel_used(self) -> str | None:
        """Driscoll-Kraay kernel actually used: `"bartlett"` (also when
        `dk_kernel` was not given), `"parzen"` or `"qs"` (quadratic
        spectral). `None` unless `cov_type="dk"`."""
        return self._raw.dk_kernel_used

    @property
    def n_clusters(self) -> int | None:
        """Number of clusters `G` behind the cluster-robust covariance;
        `stat_df` is `G - 1`. `None` unless `cov_type="cluster"`."""
        return self._raw.n_clusters

    @property
    def cluster_used(self) -> str | None:
        """Name of the cluster column actually used (the `cluster`
        option). `None` unless `cov_type="cluster"`."""
        return self._raw.cluster_used

    @property
    def f_statistic(self) -> float | None:
        """F-statistic for the joint significance of the slope
        coefficients (classical F-test when `cov_type="classical"`, a
        robust Wald test otherwise). `None` when there are no slope
        coefficients."""
        return self._raw.f_statistic

    @property
    def f_p_value(self) -> float | None:
        """P-value of the F-statistic (`None` when `f_statistic` is
        `None`)."""
        return self._raw.f_p_value

    @property
    def f_df_num(self) -> int | None:
        """Numerator degrees of freedom of `f_statistic` (`None` when
        `f_statistic` is `None`)."""
        return self._raw.f_df_num

    @property
    def f_df_denom(self) -> int | None:
        """Denominator degrees of freedom of `f_statistic` (`None` when
        `f_statistic` is `None`). Follows `cov_type` like the t-tests, so
        it equals `stat_df` whenever `f_statistic` is not `None`: the
        number of clusters minus 1 for `cov_type="cluster"`, the number
        of `dk_time` periods minus 1 for `"dk"`, and `df_resid`
        otherwise. Use this to recompute the p-value from
        `f_statistic`."""
        return self._raw.f_df_denom

    @property
    def log_likelihood(self) -> float:
        """Log-likelihood."""
        return self._raw.log_likelihood

    @property
    def aic(self) -> float:
        """Akaike Information Criterion (AIC)."""
        return self._raw.aic

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion (BIC)."""
        return self._raw.bic

    @property
    def r_squared_within(self) -> float:
        """Within R² (based on the within-transformed variables)."""
        return self._raw.r_squared_within

    @property
    def r_squared_between(self) -> float:
        """Between R² (based on entity-mean variables)."""
        return self._raw.r_squared_between

    @property
    def r_squared_overall(self) -> float:
        """Overall R² (based on the untransformed variables)."""
        return self._raw.r_squared_overall

    def params_table(self) -> list[dict[str, float | str]]:
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response (same
        policy as `OLSResults.params_table()`). Returned as `list[dict]`
        rather than a polars DataFrame.

        Returns:
            A list of dictionaries, one per coefficient. Keys are
            `param_name`, `param`, `std_error`, `test_stat`, `p_value`,
            `conf_lower`, `conf_upper`.
        """
        return params_table_rows(self._raw)

    @property
    def fixed_effects(self) -> dict[str, pl.DataFrame]:
        """The fixed effects themselves (`α_i` for the first column of
        `effects`, `γ_t` for the second, and one effect per group of
        each further column), recovered post-hoc from the fitted
        coefficients.

        A dictionary with one `polars.DataFrame` per column of
        `effects`, keyed by the column name. Each table has two columns:
        the column of `effects`, with its name and dtype, and `"effect"`
        (`Float64`). It has one row per group, in ascending order of the
        values (numeric for numbers, chronological for `Date` and
        `Datetime`, the category order for `Enum`, alphabetical for
        strings and `Categorical`), so it can be joined back to the data
        on that column.

        The effects of the different columns are not individually
        identified, so the first column absorbs the overall level and
        one reference group of every other column is fixed to 0:

        - the second column: its first period in time order (the first
          row of its table);
        - any further column: its first group in the order of the
          values written as text (so `10` comes before `2`, and it need
          not be the first row of the table).

        On an unbalanced panel whose groups form several disconnected
        sets, the reference is chosen in each connected set. If the
        groups of one column lie inside those of another, only the sum
        of the effects of a row is identified. `fixest::fixef()` chooses
        its own reference levels, so its values can differ from these by
        a constant in each column after the first.

        The tables are built on first access and the same objects are
        returned afterwards, in a new dictionary each time: do not
        modify them in place.
        """
        if self._fixed_effects is None:
            self._fixed_effects = self._raw.fixed_effects
        return dict(self._fixed_effects)
