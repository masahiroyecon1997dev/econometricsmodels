"""Python wrapper for RE (random effects panel regression).

A thin wrapper around `econometricsmodels._lib.fit_re` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
`effects` and `x` as lists of column names, and an options object for
the estimation settings.

`REOptions` is re-exported as-is from `_lib`. Unlike FE, the Hausman
test against the equivalent FE specification is computed by `fit()` and
exposed as properties of `REResults`. There is no `summary()`: results
are returned as structured data.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import REOptions
from .._results_utils import (
    by_param,
    conf_int_by_param,
    cov_params_by_param,
    params_table_rows,
    results_repr,
    without_keys,
)

__all__ = ["RE", "REOptions", "REResults"]


class RE:
    """Random effects (GLS) panel regression estimator.

    The variance components are estimated by Swamy-Arora by default;
    `REOptions.variance_method` selects Wallace-Hussain or Amemiya
    instead.

    Unlike FE, RE has an intercept. `effects` with one column
    estimates one-way (entity) random effects; with two columns, the
    entity and then the time period, it estimates two-way random
    effects. Panels may be unbalanced; an unbalanced two-way model is
    estimated by exact GLS and needs the effect with fewer levels to
    have at most 3,000 of them. More than two columns are not
    supported. The order of
    the two columns matters: the first is the entity dimension
    (`sigma2_u`, `theta_entity`) and the second the time dimension
    (`sigma2_lambda`, `theta_time`). The Hausman test and the panel R²
    (within / between / overall) are available for both one-way and
    two-way effects; see `REResults`. A model without regressors has no
    F test or Hausman test (`None`) and its three R² are 0.

    Args:
        data: A polars DataFrame containing the dependent variable,
            independent variables, the `effects` columns, and (if
            specified) the `cluster` and `dk_time` columns of the
            options.
        y: Column name of the dependent variable.
        x: List of column names of the independent variables. Must
            contain at least one column name, except for the model
            without regressors (`REOptions.null_model`), which takes
            `x=[]`. A time-invariant regressor (constant over time
            within every entity) is allowed, unlike in FE.
        effects: List of one or two column names that define the random
            effects. The first is the entity (individual/panel unit)
            identifier; the optional second is the time period,
            which makes the model two-way. The
            order matters: the first column gives `sigma2_u` and
            `theta_entity`, the second `sigma2_lambda` and `theta_time`
            (see above). A column cannot be named `"theta"`, the name of
            the value column of `theta_entity` and `theta_time`.
        options: Estimation options. Defaults to `REOptions()`
            (`cov_type="classical"`, confidence_level=0.95) when
            omitted. For panel data consider `cov_type="cluster"` with
            `cluster`.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import RE
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ...         "x1": [2.0, 4.0, 1.0, 5.0, 3.0, 6.0],
        ...         "id": ["a", "a", "b", "b", "c", "c"],
        ...     }
        ... )
        >>> result = RE(df, y="y", x=["x1"], effects=["id"]).fit()
        >>> round(result.params["x1"], 3)
        0.315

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
        >>> two_way = RE(
        ...     panel, y="y", x=["x1"], effects=["id", "t"]
        ... ).fit()
        >>> two_way.n_groups
        {'id': 4, 't': 3}

        Without regressors, with `null_model=True` and `x=[]`, the
        variance of `y` is split into the parts between and within
        entities:

        >>> from econometricsmodels import REOptions
        >>> null = RE(
        ...     panel,
        ...     y="y",
        ...     x=[],
        ...     effects=["id"],
        ...     options=REOptions(null_model=True),
        ... ).fit()
        >>> null.param_names
        ['const']
        >>> round(null.icc, 3)
        0.522
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        effects: list[str],
        *,
        options: REOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._effects = effects
        self._options = options if options is not None else REOptions()

    def fit(self) -> REResults:
        """Estimate the RE model.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` or `effects` is a string instead of a list of
                column names). A builtin exception, not a
                `ValidationError`.
            ValidationError: The input or options are invalid. A
                subclass of `ValueError`. For example:

                - `x` is empty without `null_model=True`, or
                  `null_model=True` is given with a non-empty `x`.
                - With `variance_method="swamy_arora"`, not more
                  entities (or periods) than the between regression on
                  their means has coefficients.
                - A column is missing, or a column contains missing
                  values, NaN or infinity.
                - `effects` contains a column named `"theta"`.
                - `effects` is empty or has more than two columns, or
                  `y`, `x` and `effects` overlap, or `dk_time` equals
                  `y` or the first column of `effects`.
                - There are insufficient observations, or
                  `confidence_level` is out of range.
                - There is only one entity or, with two-way effects,
                  only one period (the variance of that effect is not
                  identified).
                - `cov_type` is unknown or `"hc0"` (not supported for
                  RE), or `variance_method` is unknown.
                - `dk_kernel` is unknown.
                - `dk_bandwidth` is outside 0 to `T - 1` (`T` unique
                  `dk_time` periods), or is not a whole number with the
                  `"bartlett"` or `"parzen"` kernel.
                - `dk_kernel="qs"` with a bandwidth (given or automatic) of
                  `1.2 * T` divided by the number of slope coefficients of
                  the Hausman auxiliary regression (of the model itself when
                  there is no Hausman test), or more (`T` unique `dk_time`
                  periods).
                - `cluster`, `dk_time`, `dk_bandwidth` or `dk_kernel`
                  is given with a `cov_type` that does not use it, or
                  `cov_type="dk"` is requested without `dk_time`.
                - `cov_type="cluster"` is requested without `cluster`
                  (the columns of `effects` are not used instead).
                - A two-way model on an unbalanced panel whose effect
                  with fewer levels has more than 3,000 of them.
                - `max_iter` or `tol` is out of range.
                - A group of a column in `effects` has a single
                  observation (an entity or, in a two-way model, a
                  time period).
                - `cov_type="dk"` with no more unique `dk_time` periods
                  than regressors: the Driscoll-Kraay covariance has
                  rank at most `T - 1` (`T` periods), so the covariance
                  of the slopes is singular.
                - `cov_type="cluster"` with no more clusters than the
                  slope coefficients of the RE model or of the Hausman
                  auxiliary regression (which has up to twice as many).
                - The outcome is constant within every entity.
                - `variance_method="amemiya"` with a regressor that has
                  no within variation (time-invariant; for two-way
                  effects, varying in at most one dimension).
            ComputationError: A problem was detected during
                computation. A subclass of `RuntimeError`. For example:

                - The transformed design matrix is singular: a
                  time-invariant regressor that is constant across
                  entities or collinear with another time-invariant
                  regressor, or a regressor together with a multiple of
                  itself or of its entity mean.
                - `variance_method="wallace_hussain"` with a singular
                  pooled regression.
                - `variance_method="wallace_hussain"` or `"amemiya"`
                  gives a non-positive estimate of σ_ε².
                - On an unbalanced panel, the moment equations for the
                  variance components are singular (for a two-way model,
                  for example, when the two `effects` columns define the
                  same groups).
                - The within regression that estimates σ_ε² fits
                  perfectly (residuals zero up to rounding).
                - On an unbalanced two-way panel, removing the effects
                  does not converge within `max_iter` passes, or an
                  effect variance is too large relative to σ_ε² for the
                  GLS transformation to be computed.
        """
        raw = _lib.fit_re(
            self._data, self._y, self._x, self._effects, self._options
        )
        return REResults(raw)


class REResults:
    """RE estimation results.

    Coefficient-level properties (`params`, `std_errors`, etc.) are
    dictionaries keyed by coefficient name, so one coefficient is
    `result.params["x1"]`. Use `params_table()` for a row-oriented
    listing (a list of dicts), for example for a JSON response.
    `param_names[0]` is always `"const"` (unlike FE, RE has an
    intercept).

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and a short table of the coefficients and
    their standard errors. Its layout may change between versions, so
    read the fields listed below or use `params_table()` rather than
    parsing it.

    Fields by purpose:

    - Coefficients: `params`, `std_errors`, `test_stats`, `p_values`,
      `conf_int`; the names in order: `param_names`.
    - Covariance of the coefficients: `cov_params`,
      `cov_params_rank_deficient`.
    - Which distribution the tests use: `stat_dist`, `stat_df`.
    - Overall F test: `f_statistic`, `f_p_value`, `f_df_num`,
      `f_df_denom`.
    - Hausman test against FE (computed by `fit()`):
      `hausman_statistic`, `hausman_p_value`, `hausman_df`.
    - Variance components: `sigma2_eps`, `sigma2_u`, `sigma2_lambda`
      (two-way only), and `variance_method`.
    - Intraclass correlation: `icc` (one-way model without regressors
      only).
    - Quasi-demeaning weights: `theta_entity`, and `theta_time`
      (two-way only; `None` for one-way).
    - Fit: `r_squared_within`, `r_squared_between`,
      `r_squared_overall`, `log_likelihood`, `aic`, `bic`.
    - Panel size: `n_obs`, `n_groups`.
    - Model size: `df_model`, `df_resid`, `dep_var_name`.
    - Settings echoed back: `cov_type`, `dk_bandwidth_used`,
      `dk_kernel_used`, `n_clusters`, `cluster_used`.
    - Residuals: `residuals` (of the GLS-transformed regression).
    - Methods: `augment()` (the data plus a `"residuals"` column),
      `params_table()`.

    The Hausman test is the regression-based (auxiliary regression)
    version; see the docstring of `hausman_statistic` and the
    definitions in the documentation.

    Note:
        Users normally do not construct this directly; it is returned
        by `RE.fit()`.
    """

    # 最初の参照で作る重みの表（pickle・copyには含めない）。
    _theta_entity: pl.DataFrame | None = None
    _theta_time: pl.DataFrame | None = None

    def __init__(self, raw: _lib.REResult) -> None:
        self._raw = raw

    def __getstate__(self) -> dict[str, object]:
        # 参照のキャッシュはpickle・copyに含めない（`_raw`から作り直せる）。
        return without_keys(self.__dict__, ("_theta_entity", "_theta_time"))

    def __setstate__(self, state: dict[str, object]) -> None:
        # キャッシュを状態に含む版（`theta_*`が`dict`）のpickleは、ここで捨てて作り直す。
        self.__dict__.update(
            without_keys(state, ("_theta_entity", "_theta_time"))
        )

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of coefficient names (`param_names[0]` is always
        `"const"`)."""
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
        coefficients `p` (including `const`): the rank of `cov_params` is
        then at most `G - 1` or `T - 1`. The standard errors can all be
        positive while some linear combinations of the coefficients have an
        estimated variance of zero. `repr()` adds a line that states the
        bound. With `cov_type="cluster"` this happens only when the Hausman
        test has no coefficient to compare, because the test otherwise
        requires more clusters.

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
        """Residuals of the GLS-transformed regression (in observation
        order): the quasi-demeaned residuals `y* - X*β̂`, which are
        `σ_ε·Ω^(-1/2)` times `y - Xβ̂`, where `Ω` is the covariance
        matrix of the errors (it contains `σ_ε²`, so `σ_ε·Ω^(-1/2)`
        does not depend on the scale of `Ω`'s units). The estimated
        random effect is removed, so `y - Xβ̂` is not equal to them. For one-way and
        balanced two-way effects they equal `residuals` of R's `plm`
        (and, one-way, `resids` of linearmodels' `RandomEffects`).
        For two-way effects on an unbalanced panel the same quantity
        is returned, whereas `plm` returns `y - Xβ̂` there.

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
        counts the intercept.

        FE subtracts the number of groups as well: `n - G1 - k` for
        one-way and `n - G1 - G2 + 1 - k` for two-way effects, with `G1`
        and `G2` the group counts of the first and second `effects`
        column and `k` the number of slope coefficients. RE does not,
        because its GLS transformation uses no degrees of freedom for
        the entities.
        """
        return self._raw.df_resid

    @property
    def df_model(self) -> int:
        """Number of estimated coefficients, including the intercept (the
        number of slope coefficients plus 1). Unlike OLS's `df_model`,
        it does not exclude the intercept."""
        return self._raw.df_model

    @property
    def n_groups(self) -> dict[str, int]:
        """Number of groups (unique values) of each column in
        `effects`, keyed by column name in the order given: one entry
        for a one-way model, two for a two-way model. For example
        `{"id": 3, "t": 2}`."""
        return self._raw.n_groups

    @property
    def variance_method(self) -> str:
        """Estimator of the variance components actually used (the
        normalized value of `REOptions.variance_method`):
        `"swamy_arora"`, `"wallace_hussain"` or `"amemiya"`. `sigma2_eps`,
        `sigma2_u`, `sigma2_lambda` and the weights `theta_entity` and
        `theta_time` are the values of this estimator."""
        return self._raw.variance_method

    @property
    def sigma2_eps(self) -> float:
        """Estimated variance of the idiosyncratic error, σ_ε².

        - Swamy-Arora: the residual variance of the within (fixed
          effects) regression with the same effects as the model (entity
          for one-way, entity and time for two-way). Its degrees of
          freedom do not count the regressors without within variation
          (time-invariant ones), as in `plm` and in `linearmodels`'
          `RandomEffects`.
        - Wallace-Hussain and Amemiya, balanced panel: the within sum of
          squares of the first-stage residuals divided by `n - N`
          (`n - N - T + 1` for two-way effects); the number of
          regressors is not subtracted.
        - Wallace-Hussain and Amemiya, unbalanced panel: the trace-term
          form of `plm`.

        A one-way panel is balanced here when every entity has the same
        number of observations, and a two-way panel when every
        combination of the two effects appears exactly once. The
        balanced and trace-term forms give different values even on the
        same balanced panel, so the values are not continuous when a row
        is dropped.
        """
        return self._raw.sigma2_eps

    @property
    def sigma2_u(self) -> float:
        """Estimated variance of the effect of the first column of
        `effects` (the entity), σ_u² (a negative
        estimate is raised to 0). The three `variance_method` estimators
        follow `plm`, with one exception for Wallace-Hussain and Amemiya
        described under `REOptions.variance_method`. On an unbalanced
        one-way panel, Swamy-Arora weights the between regression by the
        number of observations per entity, as `plm` does and as
        `linearmodels` does with `small_sample=True`. The default of
        `linearmodels` (`small_sample=False`) instead uses the unweighted
        between regression and the harmonic mean of the entity sizes. On
        a balanced panel, Swamy-Arora gives the same σ_u² as `plm` and as
        `linearmodels` with either setting."""
        return self._raw.sigma2_u

    @property
    def sigma2_lambda(self) -> float | None:
        """Estimated variance of the time effect, σ_λ² (two-way effects
        only; a negative estimate is raised to 0). `None` for one-way."""
        return self._raw.sigma2_lambda

    @property
    def icc(self) -> float | None:
        """Intraclass correlation, `σ_u² / (σ_u² + σ_ε²)`: the share
        of the variance of `y` that is between entities.

        Defined only for a one-way model without regressors
        (`REOptions.null_model` with one column in `effects`), from the
        `variance_method` estimates `sigma2_u` and `sigma2_eps`; it is
        0 when σ_u² is 0. `None` for two-way effects and for models
        with regressors.
        """
        return self._raw.icc

    @property
    def theta_entity(self) -> pl.DataFrame:
        """Quasi-demeaning weight of each entity (each level of the first
        column of `effects`),
        `θ_i = 1 - sqrt(σ_ε² / (T_i·σ_u² + σ_ε²))`, where `T_i` is the
        number of observations of entity `i`. θ_i is 0 when σ_u² is 0,
        and it differs across entities only on an unbalanced panel.

        In a one-way model the data are transformed as
        `x - θ_i · mean_i(x)`. In a two-way model on a balanced panel
        every entity has the same weight θ₁, and the transformation is
        `x - θ₁·x̄ᵢ - θ₂·x̄ₜ + θ₃·x̄`, where θ₂ is the value of
        `theta_time` and θ₃, which follows from the variance components,
        is not returned. In a two-way model on an unbalanced panel the
        weights only describe how strongly each group is shrunk: the
        GLS transformation cannot be rebuilt from them.

        A `polars.DataFrame` with two columns: the first column of
        `effects`, with its name and dtype, and `"theta"` (`Float64`).
        It has one row per entity, in ascending order of the values. The
        table is built on first access and the same object is returned
        afterwards: do not modify it in place.
        """
        if self._theta_entity is None:
            self._theta_entity = self._raw.theta_entity
        return self._theta_entity

    @property
    def theta_time(self) -> pl.DataFrame | None:
        """Weight of each time period (each level of the second column of
        `effects`), `1 - sqrt(σ_ε² / (N_t·σ_λ² + σ_ε²))`, where `N_t` is
        the number of observations of period `t`. It is 0 when σ_λ² is
        0. In a two-way model on a balanced panel every period has the
        same weight θ₂. On an unbalanced panel the values only
        describe the size of each period's effect: the transformation
        is not a set of weights and cannot be rebuilt from them.
        `None` for one-way effects.

        A `polars.DataFrame` shaped like `theta_entity`: the second
        column of `effects` and `"theta"`, one row per period in time
        order. The same object is returned on every access: do not
        modify it in place.
        """
        if self._theta_time is None:
            self._theta_time = self._raw.theta_time
        return self._theta_time

    @property
    def cov_type(self) -> str:
        """Standard error type actually used (normalized to lowercase)."""
        return self._raw.cov_type

    @property
    def dk_bandwidth_used(self) -> float | None:
        """Driscoll-Kraay bandwidth actually used: the explicit
        `dk_bandwidth` if given, otherwise the value chosen automatically,
        `floor(4 * (t / 100) ** (2 / 9))` where `t` is the number of
        unique time periods in `REOptions.dk_time`. With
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
        coefficients, excluding the intercept (classical F-test when
        `cov_type="classical"`, a robust Wald test otherwise; the
        degrees of freedom follow `cov_type`, see `f_df_denom`). `None`
        when there are no slope coefficients (`df_model == 1`)."""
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
        """Within R²: the R² that the RE coefficients give on the
        within-transformed data. Every
        variable is demeaned by entity, and for two-way effects by
        entity and time, in full: the partial weights θ of the RE
        estimator are not used. Only the coefficients of regressors that still vary after
        demeaning enter the fitted values, so it is `0.0` when none
        does (for example every regressor is time-invariant, or there
        are no regressors)."""
        return self._raw.r_squared_within

    @property
    def r_squared_between(self) -> float:
        """Between R² (based on entity-mean variables, with the
        intercept; the same definition for one-way and two-way
        effects). Each entity is weighted by its number of
        observations, and the total sum of squares is taken around the
        mean of all observations. On an unbalanced panel this weighting
        differs from `linearmodels`, which weights every entity equally.
        `FEResults.r_squared_between` is a different statistic (no
        intercept, uncentered total sum of squares, unweighted). `0.0`
        in a model without regressors."""
        return self._raw.r_squared_between

    @property
    def r_squared_overall(self) -> float:
        """Overall R² (based on the untransformed variables, with the
        intercept; the same definition for one-way and two-way
        effects). `0.0` in a model without regressors."""
        return self._raw.r_squared_overall

    @property
    def hausman_statistic(self) -> float | None:
        """Regression-based Hausman test statistic (chi-squared
        version, `hausman_df × F` of the Wald test that the
        `hausman_df` within-transformed slope regressors are jointly
        zero in the auxiliary regression of the transformed `y` on
        the transformed regressors and the within-transformed
        regressors; on an unbalanced two-way panel the transformation
        is multiplication by the inverse square root of the covariance
        matrix of the errors, not quasi-demeaning). Always non-negative. The comparison is against FE
        with the same structure as RE (entity, or entity and time for
        two-way effects). The Wald test's covariance follows
        `cov_type` (`"cluster"` gives the cluster-robust
        Hausman test; `"classical"` gives the classical version). The
        auxiliary regression uses the same small-sample corrections as
        the RE standard errors. The auxiliary
        regression's constant is not quasi-demeaned, as in `plm::phtest`
        (on a balanced panel a quasi-demeaned constant would only be
        rescaled, so the statistic is the same). `None` when no coefficient can be tested: there
        are no regressors; no regressor varies after the within
        transformation; or the remaining ones are aliased (for example
        because the entity mean, and for two-way effects also the time
        mean, of every time-varying regressor is also a regressor). If
        the auxiliary regression cannot be computed, `fit()` raises
        instead. With `dk_kernel="qs"`, `fit()` also raises when the
        bandwidth is `1.2 * T / q` or more, where `T` is the number of
        periods and `q` the number of slope coefficients of the
        auxiliary regression (up to twice the number of
        regressors).

        With `cov_type="dk"` the test can reject a true null far too
        often: on panels with few periods, and also on long ones when the
        variance of the entity effects depends on the regressors. See
        "Hausman test with Driscoll-Kraay" in the definitions of RE."""
        return self._raw.hausman_statistic

    @property
    def hausman_p_value(self) -> float | None:
        """P-value of `hausman_statistic` (upper-tail chi-squared
        probability). `None` under the same conditions as
        `hausman_statistic`."""
        return self._raw.hausman_p_value

    @property
    def hausman_df(self) -> int | None:
        """Degrees of freedom of the Hausman test (number of compared
        slope coefficients: the regressors that still vary after the
        within transformation and can be identified, which is
        `df_model - 1` when every regressor does). A
        within-transformed copy is not counted when it is aliased: its
        quasi-demeaned counterpart differs from it by a constant, or
        the regressor's entity mean (for two-way effects, both its
        entity mean and its time mean) is also a regressor (correlated
        random effects), so `hausman_df` is then smaller than the
        number of time-varying regressors.
        `None` under the same conditions as `hausman_statistic`."""
        return self._raw.hausman_df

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
