"""Python wrapper for WLS (Weighted Least Squares).

A thin wrapper around `econometricsmodels._lib.fit_wls` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
a list of column names for `x` and an options object for the estimation
settings.

`weight`, like `y`, is a top-level argument naming a column of `data`.
`WLSOptions` is re-exported as-is from `_lib`.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import WLSOptions
from .._results_utils import (
    by_param,
    conf_int_by_param,
    cov_params_by_param,
    params_table_rows,
    results_repr,
)

__all__ = ["WLS", "WLSOptions", "WLSResults"]


class WLS:
    """Weighted Least Squares regression estimator.

    Args:
        data: A polars DataFrame containing the dependent variable,
            independent variables, and weight column.
        y: Column name of the dependent variable.
        x: List of column names of the independent variables.
        weight: Column name of the weight column. Treated as an
            analytic weight (proportional to the inverse of the
            variance; no normalization required). Every weight must be
            finite and strictly positive; a zero, negative, missing, NaN
            or infinite weight raises `ValidationError`.
        options: Estimation options. Defaults to `WLSOptions()`
            (classical, with intercept, confidence_level=0.95) when
            omitted.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import WLS
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [1.2, 1.9, 3.1, 3.8, 5.2],
        ...         "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
        ...         "w": [1.0, 2.0, 1.0, 2.0, 1.0],
        ...     }
        ... )
        >>> result = WLS(df, y="y", x=["x1"], weight="w").fit()
        >>> round(result.params["x1"], 3)
        0.983
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        weight: str,
        *,
        options: WLSOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._weight = weight
        self._options = options if options is not None else WLSOptions()

    def fit(self) -> WLSResults:
        """Estimate the WLS model.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` is a string instead of a list of column names). A
                builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid (a
                column is missing, contains missing values or
                NaN/infinity, a weight is non-positive, `weight`
                duplicates `y`/`x`, insufficient observations,
                `confidence_level` out of range, `y` constant with an
                intercept, etc.). A subclass of `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. a singular design matrix, or a
                perfect fit: residuals zero up to rounding, so the
                standard errors are undefined). A subclass of
                `RuntimeError`.
        """
        raw = _lib.fit_wls(
            self._data, self._y, self._x, self._weight, self._options
        )
        return WLSResults(raw)


class WLSResults:
    """WLS estimation results.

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

    - Coefficients: `params`, `std_errors`, `test_stats`, `p_values`,
      `conf_int`; the names in order: `param_names`.
    - Covariance of the coefficients: `cov_params`.
    - Which distribution the tests use: `stat_dist`, `stat_df`.
    - Overall F test: `f_statistic`, `f_p_value`, `f_df_num`,
      `f_df_denom`.
    - Fit (weighted): `r_squared`, `adj_r_squared`, `log_likelihood`,
      `aic`, `bic`.
    - Sample and model size: `n_obs`, `df_model`, `df_resid`,
      `dep_var_name`.
    - Settings echoed back: `cov_type`, `hac_lags_used`,
      `n_clusters`, `cluster_used`.
    - Residuals: `residuals`.
    - Methods: `predict()`, `augment()` (the data plus `"predicted"`,
      and `"residuals"` for the training data), `params_table()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `WLS.fit()`. `residuals` are on the original (unweighted)
        scale, `y_i - x_i'β̂`, which differs from the weighted
        residuals used in the standard error computation.
    """

    def __init__(self, raw: _lib.WLSResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of coefficient names (`"const"` first when `include_intercept=True`)."""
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
        May differ from `df_resid` (e.g. cluster-robust inference uses
        `G - 1`, where `G` is the number of clusters), so use this to
        recompute p-values from `test_stats`."""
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
        """Residuals on the original (unweighted) scale.

        In observation order, `y - Xβ̂`. A `polars.Series` named
        `residuals`.
        """
        return self._raw.residuals

    @property
    def dep_var_name(self) -> str:
        """Column name of the dependent variable."""
        return self._raw.dep_var_name

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self._raw.n_obs

    @property
    def cov_type(self) -> str:
        """Standard error type actually used (normalized to lowercase)."""
        return self._raw.cov_type

    @property
    def hac_lags_used(self) -> int | None:
        """Number of HAC (Newey-West) lags actually used: the explicit
        `hac_lags` if given, otherwise the value chosen automatically,
        `floor(4 * (n / 100) ** (2 / 9))`. `None` unless
        `cov_type="hac"`."""
        return self._raw.hac_lags_used

    @property
    def n_clusters(self) -> int | None:
        """Number of clusters `G` behind the cluster-robust covariance;
        `stat_df` is `G - 1`. `None` unless `cov_type="cluster"`."""
        return self._raw.n_clusters

    @property
    def cluster_used(self) -> str | None:
        """Name of the cluster column actually used (the `cluster` option).
        `None` unless `cov_type="cluster"`."""
        return self._raw.cluster_used

    @property
    def r_squared(self) -> float:
        """Weighted coefficient of determination (R² of the weighted
        regression)."""
        return self._raw.r_squared

    @property
    def adj_r_squared(self) -> float:
        """Degrees-of-freedom-adjusted weighted R²."""
        return self._raw.adj_r_squared

    @property
    def f_statistic(self) -> float | None:
        """F-statistic of the overall test that all slope coefficients are
        zero (`None` when there are no slope coefficients)."""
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
        number of clusters minus 1 for `cov_type="cluster"` and
        `df_resid` otherwise. Use this to recompute the p-value from
        `f_statistic`."""
        return self._raw.f_df_denom

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom (`n - k`)."""
        return self._raw.df_resid

    @property
    def df_model(self) -> int:
        """Model degrees of freedom (number of slope coefficients,
        excluding the intercept)."""
        return self._raw.df_model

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

    def params_table(self) -> list[dict[str, float | str]]:
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response.
        Returned as `list[dict]` rather than a polars DataFrame.

        Returns:
            A list of dictionaries, one per coefficient. Keys are
            `param_name`, `param`, `std_error`, `test_stat`, `p_value`,
            `conf_lower`, `conf_upper`.
        """
        return params_table_rows(self._raw)

    def predict(self, *, new_data: pl.DataFrame | None = None) -> pl.Series:
        """Predicted values.

        Weights play no role: the predicted value is `x_i'β̂` on the
        original (unweighted) scale regardless of `new_data`, and
        out-of-sample observations have no weight to apply.

        Args:
            new_data: New data to predict on. Must contain columns with
                the same names as the `x` columns passed at fit time
                (matched by name; column order does not matter). If
                `include_intercept=True` was used at fit time, the
                constant column is added automatically and must not be
                included here. If `None` (default), returns the fitted
                values for the training data used in `fit()`, on the
                same original (unweighted) scale as `residuals`.

        Returns:
            A `polars.Series` named `"predicted"` of the predicted
            values, one per observation, in row order (like
            `residuals`).

        Raises:
            ValidationError: `new_data` is missing a required `x`
                column, or a column contains missing/NaN/infinite
                values.
        """
        return self._raw.predict(new_data)

    def augment(self, *, new_data: pl.DataFrame | None = None) -> pl.DataFrame:
        """Source data with the predicted values appended as a column.

        Same design as `OLSResults.augment()`: weights play no role in
        either case, matching `predict()`. For the training data
        (`new_data=None`) it also appends a `"residuals"` column (on the
        original scale, like `residuals`) after `"predicted"`; with
        `new_data` there is no `"residuals"` column, even if `new_data`
        contains `y`, and there is no option to turn the column on or
        off (use `DataFrame.drop` to remove it).

        Args:
            new_data: Same as `predict()`. If `None` (default), returns
                the training data used in `fit()` with the predicted
                values appended.

        Returns:
            A polars DataFrame: the source data's columns plus
            `"predicted"` (and `"residuals"` for the training data), in
            the same row order as the source.

        Raises:
            ValidationError: Same as `predict()`, or the source data
                already has a column named `"predicted"` or, for the
                training data, `"residuals"` (which would otherwise be
                silently overwritten).
        """
        return self._raw.augment(new_data)
