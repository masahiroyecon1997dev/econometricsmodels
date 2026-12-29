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
from ..diagnostics import (
    BreuschGodfreyTestResult,
    BreuschPaganTestResult,
    DurbinWatsonTestResult,
    JarqueBeraTestResult,
    ResetTestResult,
    WhiteTestResult,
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
    - Covariance of the coefficients: `cov_params`,
      `cov_params_rank_deficient`.
    - Which distribution the tests use: `stat_dist`, `stat_df`.
    - Overall F test: `f_statistic`, `f_p_value`, `f_df_num`,
      `f_df_denom`.
    - Fit (weighted): `r_squared`, `adj_r_squared`, `log_likelihood`,
      `aic`, `bic`.
    - Sample and model size: `n_obs`, `df_model`, `df_resid`,
      `dep_var_name`.
    - Settings echoed back: `cov_type`, `hac_bandwidth_used`,
      `hac_kernel_used`, `n_clusters`, `cluster_used`.
    - Residuals: `residuals`.
    - Methods: `predict()`, `augment()` (the data plus `"predicted"`,
      `"residuals"` before `"predicted"` for the training data, and
      the columns `"lower"` and `"upper"` after it when you ask for an
      interval), `params_table()`.
    - Post-estimation tests (never run by `fit()`; the weighted
      residuals are tested): `white_test()`, `breusch_pagan_test()`,
      `breusch_godfrey_test()`, `jarque_bera_test()`, `reset_test()`,
      `durbin_watson_test()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `WLS.fit()`. `residuals` are on the original (unweighted)
        scale, `y_i - x_i'β̂`, which differs from the weighted
        residuals `sqrt(w_i) * (y_i - x_i'β̂)` used in the standard error
        computation and in the post-estimation tests. The weighted
        residuals are not a property of the result, so a test run by
        hand on `residuals` gives a different value from the methods
        here.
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
    def cov_params_rank_deficient(self) -> bool:
        """Whether `cov_params` is rank-deficient because of too few clusters.

        `True` with `cov_type="cluster"` when the number of clusters `G` is
        at most the number of coefficients `p`: the rank of `cov_params` is
        then at most `G - 1`. The standard errors can all be positive while
        some linear combinations of the coefficients have an estimated
        variance of zero, so a Wald test or delta method built from
        `cov_params` can silently use one of them. `repr()` adds a line that
        states the bound.

        `False` does not guarantee full rank: a dummy that is non-zero in
        one cluster only, for example, also loses rank. Standard errors are
        unreliable with few clusters even when this is `False`.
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
    def hac_bandwidth_used(self) -> float | None:
        """Bandwidth of the HAC kernel actually used: the explicit
        `hac_bandwidth` if given, otherwise the value chosen
        automatically, `floor(4 * (n / 100) ** (2 / 9))`. It is a
        `float` even when the value is a whole number. `None` unless
        `cov_type="hac"`."""
        return self._raw.hac_bandwidth_used

    @property
    def hac_kernel_used(self) -> str | None:
        """HAC kernel actually used: `"bartlett"` (also when
        `hac_kernel` was not given), `"parzen"` or `"qs"` (quadratic
        spectral). `None` unless `cov_type="hac"`."""
        return self._raw.hac_kernel_used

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

    def augment(
        self,
        *,
        new_data: pl.DataFrame | None = None,
        interval: Literal["confidence", "prediction"] | None = None,
        confidence_level: float | None = None,
    ) -> pl.DataFrame:
        """Source data with predictions (and optionally an interval) added.

        Same design as `OLSResults.augment()` (see there for the
        formulas of the intervals): the same `new_data` semantics as
        `predict()`, and the same added columns. For the
        training data (`new_data=None`) it adds a `"residuals"` column
        (on the original scale, like `residuals`) before `"predicted"`;
        with `new_data` there is no `"residuals"` column, even if
        `new_data` contains `y`. With `interval` it also adds
        `"lower"` and `"upper"` after `"predicted"`.

        The predicted values and the confidence interval do not use the
        weights. The prediction interval adds the error variance of a
        new observation, which is inversely proportional to its weight
        `w0`: `s2 / w0` with `s2 = sum(w * residuals**2) / df_resid`.
        With `new_data` it therefore needs the weight column (under the
        name used in `fit()`) in `new_data`; the column is only read,
        not added to the output. Without `new_data` the weights of
        `fit()` are used. Like the prediction interval of `OLSResults`,
        it needs `cov_type="classical"`.

        Args:
            new_data: Same as `predict()`; for `interval="prediction"`
                it must also contain the weight column. If `None`
                (default), returns the training data used in `fit()`
                with the predicted values appended.
            interval: `"confidence"`, `"prediction"` or `None` (default,
                no interval columns).
            confidence_level: Confidence level of the interval, strictly
                between 0 and 1. If `None` (default), the
                `confidence_level` of the options used in `fit()`. It is
                only used, and only checked, when `interval` is given.

        Returns:
            A polars DataFrame: the source data's columns plus
            `"residuals"` (training data only), `"predicted"` and, with
            `interval`, `"lower"` and `"upper"`, in the same row order
            as the source.

        Raises:
            ValidationError: Same as `predict()`; the source data already
                has a column named `"predicted"`, `"lower"` or `"upper"`
                (with `interval`) or, for the training data,
                `"residuals"` (which would otherwise be silently
                overwritten); `interval` is not one of the allowed
                values; `confidence_level` is not strictly between 0 and
                1 (checked only with `interval`);
                `interval="prediction"` with a `cov_type` other than
                `"classical"`; or `interval="prediction"` with
                `new_data` that lacks the weight column or has a weight
                that is missing, non-finite or not positive.
            TypeError: `confidence_level` is not a real number (a `bool`
                is rejected).
        """
        return self._raw.augment(
            new_data, interval=interval, confidence_level=confidence_level
        )

    def white_test(
        self, *, statistic: Literal["lm", "f"] = "lm"
    ) -> WhiteTestResult:
        """White test for heteroskedasticity.

        On a WLS result the test is applied to the weighted residuals
        `sqrt(w_i) * û_i`, and its auxiliary regression uses the original
        independent variables, not the weighted ones; see the section "Post-estimation diagnostics" on the WLS "Definitions"
        page of the documentation.

        Regresses the squared residuals on the independent variables,
        their squares and their pairwise products, and tests that all
        slopes are zero. The auxiliary regression always includes a
        constant, even when the model was fitted with
        `include_intercept=False`. Terms that are constant or numerically
        identical to an earlier term (for example the square of a 0/1
        dummy) are dropped, as is a term that is nearly a linear
        combination of the constant and earlier terms (checked in term
        order, so the later term is the one dropped, with R's `lm`
        tolerance on standardized columns). The degrees of freedom
        count the terms that remain; `WhiteTestResult.aux_terms` and
        `dropped_terms` report them. The test assumes homoskedastic
        errors under the null and does not depend on `cov_type`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the independent variables and the weight
        column from the copy of the data kept at `fit()`.
        It uses the residuals stored by `fit()` and does not
        estimate the model again.

        Args:
            statistic: `"lm"` (default) for the LM version
                `n * R²` (chi-squared distribution), or `"f"` for the
                F version of the same auxiliary regression.

        Returns:
            The test result, a `WhiteTestResult`: `distribution` is
            `"chi2"` and `df_denom` is `None` for the LM version, `"f"`
            and an integer for the F version. It also lists the terms of
            the auxiliary regression (`aux_terms`, always starting with
            the constant) and the dropped ones (`dropped_terms`).

        Raises:
            ValidationError: `statistic` is not `"lm"` or `"f"`; every
                regressor is constant; or there are too few observations for
                the auxiliary regression.
            ComputationError: The auxiliary design matrix is still
                singular after dropping terms; values in the auxiliary
                regression are too large or too small to scale
                (`DIAGNOSTIC_VARIABLE_DEGENERATE`); or the
                statistic is undefined (`DIAGNOSTIC_STATISTIC_UNDEFINED`,
                for example because the squared residuals are constant).
        """
        raw = self._raw.white_test(statistic)
        return WhiteTestResult(
            statistic=raw.statistic,
            p_value=raw.p_value,
            df=raw.df,
            df_denom=raw.df_denom,
            distribution=raw.distribution,
            aux_terms=raw.aux_terms,
            dropped_terms=raw.dropped_terms,
        )

    def breusch_pagan_test(
        self,
        *,
        variables: list[str] | None = None,
        statistic: Literal["lm", "f"] = "lm",
        studentize: bool = True,
    ) -> BreuschPaganTestResult:
        """Breusch-Pagan test for heteroskedasticity.

        On a WLS result the test is applied to the weighted residuals
        `sqrt(w_i) * û_i`, and its auxiliary regression uses the original
        columns (`variables`), not the weighted ones; see the section "Post-estimation diagnostics" on the WLS "Definitions"
        page of the documentation.

        Regresses the squared residuals on a constant and the columns
        named in `variables`, and tests that all slopes are zero. By
        default (`studentize=True`) the LM statistic is Koenker's
        studentized version (`n * R²` of the auxiliary regression), which
        does not assume normal errors; it is the version of R's
        `lmtest::bptest()` (default) and of statsmodels'
        `het_breuschpagan()` (`robust=True`, default). With
        `studentize=False` it is the original Breusch-Pagan statistic,
        half the explained sum of squares of the auxiliary regression of
        `u² / mean(u²)`, which assumes normal errors (R's
        `bptest(studentize=FALSE)`, statsmodels' `robust=False`). The F
        version is the same either way. The auxiliary regression always
        includes a constant, even when the model was fitted with
        `include_intercept=False`. Variables that are constant or
        numerically identical to an earlier one (for example a copy of a
        dummy) are dropped, as is a variable that is nearly a linear
        combination of the constant and earlier variables (the later
        one is the one dropped, as for the White test). The degrees of
        freedom count the variables that remain;
        `BreuschPaganTestResult.aux_terms` and `dropped_terms` report
        them. The test does not depend on `cov_type`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the variables and the weight column from
        the copy of the data kept at `fit()`.
        It uses the residuals stored by `fit()` and does not
        estimate the model again.

        Args:
            variables: List of column names of the data passed to `fit()`
                that may drive the error variance. They need not be the
                model's independent variables: any numeric column can be
                used, including one that is not in the model. Defaults to
                the model's independent variables.
            statistic: `"lm"` (default) for the LM version (chi-squared
                distribution; Koenker's `n * R²` unless
                `studentize=False`), or `"f"` for the F version
                of the same auxiliary regression (case-insensitive).
            studentize: `True` (default) for Koenker's studentized LM
                statistic, `False` for the original Breusch-Pagan LM
                statistic, which assumes normal errors. It does not
                change the F version.

        Returns:
            The test result, a `BreuschPaganTestResult`: `distribution`
            is `"chi2"` and `df_denom` is `None` for the LM version, `"f"`
            and an integer for the F version. It also lists the terms of
            the auxiliary regression (`aux_terms`, always starting with
            the constant) and the dropped ones (`dropped_terms`).

        Raises:
            TypeError: `variables` is not a `list` of `str`,
                `statistic` is not a `str`, or `studentize` is not a
                `bool`. A builtin exception, not a `ValidationError`.
            ValidationError: `statistic` is not `"lm"` or `"f"`;
                `variables` is empty or names a column more than once; a
                column does not exist, has an unsupported dtype or
                contains missing values, NaN or infinity; every variable
                is constant; or there are too few observations for the
                auxiliary regression.
            ComputationError: The auxiliary design matrix is still
                singular after dropping variables; values in the auxiliary
                regression are too large or too small to scale
                (`DIAGNOSTIC_VARIABLE_DEGENERATE`); or the
                statistic is undefined (`DIAGNOSTIC_STATISTIC_UNDEFINED`,
                for example because the squared residuals are constant).
        """
        raw = self._raw.breusch_pagan_test(variables, statistic, studentize)
        return BreuschPaganTestResult(
            statistic=raw.statistic,
            p_value=raw.p_value,
            df=raw.df,
            df_denom=raw.df_denom,
            distribution=raw.distribution,
            aux_terms=raw.aux_terms,
            dropped_terms=raw.dropped_terms,
        )

    def breusch_godfrey_test(
        self,
        time: str,
        nlags: int,
        *,
        statistic: Literal["lm", "f"] = "lm",
    ) -> BreuschGodfreyTestResult:
        """Breusch-Godfrey test for serial correlation of the errors.

        On a WLS result the test is applied to the weighted model, in
        which the independent variables are scaled by `sqrt(w_i)` and the
        constant becomes the column `sqrt(w_i)`; see the section "Post-estimation diagnostics" on the WLS "Definitions"
        page of the documentation.

        Regresses the residuals on the model's independent variables and
        on their own lags 1 to `nlags`, and tests that the lag
        coefficients are all zero. The lags are taken in the order of the
        `time` column, and the lags before the first observation are
        filled with zero (the convention of R's `lmtest::bgtest` and
        statsmodels). The auxiliary regression uses the model's
        regressors as they are: no constant is added to a model fitted
        with `include_intercept=False` (the definition of R's
        `lmtest::bgtest`; statsmodels adds one in that case, so its value
        differs). The test
        does not depend on `cov_type`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the independent variables, the weight column
        and the `time` column from the copy of the data kept at `fit()`.
        It uses the residuals stored by `fit()` and does not
        estimate the model again.

        The row order is never assumed to be the time order, so there is
        no default for `time`. Only the order of the `time` values is
        used: gaps between periods are not checked, and the lags follow
        the sorted order. A cross-sectional data set has no meaningful
        order, and the test is not meaningful for it.

        Args:
            time: Name of a column of the data passed to `fit()` that
                gives the time order (integers, floats, `Decimal`,
                `Date` or `Datetime`; the values must be distinct, as for
                `OLSOptions.hac_time`).
            nlags: Number of lags of the residuals, at least 1. There is
                no default: pick the order that suits your data.
            statistic: `"lm"` (default) for the LM version `n * R^2`
                (chi-squared distribution), or `"f"` for the F version
                (case-insensitive).

        Returns:
            The test result, a `BreuschGodfreyTestResult`: `distribution`
            is `"chi2"` and `df_denom` is `None` for the LM version, `"f"`
            and an integer for the F version.

        Raises:
            TypeError: `time` or `statistic` is not a `str`, or `nlags`
                is not an `int` (a `bool` or `float` is rejected). A
                builtin exception, not a `ValidationError`.
            ValidationError: `statistic` is not `"lm"` or `"f"`;
                `nlags < 1`; there are too few observations for the
                auxiliary regression (`n <= k + nlags`); or `time` does
                not exist, has an unsupported dtype, or contains missing,
                non-finite or duplicate values.
            ComputationError: The auxiliary design matrix is singular; a
                column of the auxiliary matrix has a non-finite norm
                (`DIAGNOSTIC_VARIABLE_DEGENERATE`); the statistic is
                undefined, because the residuals are all zero or fitted
                exactly by the auxiliary regression
                (`DIAGNOSTIC_STATISTIC_UNDEFINED`); or the auxiliary
                matrix is too large to allocate
                (`BREUSCH_GODFREY_MATRIX_TOO_LARGE`).
        """
        raw = self._raw.breusch_godfrey_test(time, nlags, statistic)
        return BreuschGodfreyTestResult(
            statistic=raw.statistic,
            p_value=raw.p_value,
            df=raw.df,
            df_denom=raw.df_denom,
            distribution=raw.distribution,
            nlags=raw.nlags,
        )

    def jarque_bera_test(self) -> JarqueBeraTestResult:
        """Jarque-Bera test for normality of the residuals.

        On a WLS result the test is applied to the weighted residuals
        `sqrt(w_i) * û_i`; see the section "Post-estimation diagnostics" on the WLS "Definitions"
        page of the documentation.

        The statistic is `n / 6 * (S² + (K - 3)² / 4)`, where `n` is the
        number of observations and `S` and `K` are the skewness and the
        kurtosis of the residuals, centered at their mean (`K` is 3 for a
        normal distribution). Under the null hypothesis of normal errors
        it is asymptotically chi-squared with 2 degrees of freedom; it
        does not adjust for the number of estimated coefficients, so in
        small samples the p-value is only approximate. This follows the
        definition of statsmodels' `jarque_bera()` and R's
        `tseries::jarque.bera.test()`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It uses only the weighted residuals, so it does not
        depend on `cov_type` or on the regressors; only the weight
        column is read again from the copy of the data kept at
        `fit()`. It does not estimate the model again.

        Returns:
            The test result, a `JarqueBeraTestResult`: `distribution` is
            `"chi2"`, `df` is 2 and `df_denom` is `None`. It also holds
            the `skewness` and the `kurtosis` (not the excess kurtosis)
            of the residuals.

        Raises:
            ComputationError: The statistic is undefined, because the
                residuals are (numerically) constant, for example all
                zero, or not finite (`DIAGNOSTIC_STATISTIC_UNDEFINED`).
        """
        raw = self._raw.jarque_bera_test()
        return JarqueBeraTestResult(
            statistic=raw.statistic,
            p_value=raw.p_value,
            df=raw.df,
            df_denom=raw.df_denom,
            distribution=raw.distribution,
            skewness=raw.skewness,
            kurtosis=raw.kurtosis,
        )

    def reset_test(
        self,
        *,
        powers: tuple[int, ...] | list[int] = (2, 3),
        statistic: Literal["lm", "f"] = "lm",
    ) -> ResetTestResult:
        """RESET test (Ramsey) for functional form misspecification.

        On a WLS result the test is applied to the weighted model, in
        which the independent variables and the fitted values are scaled
        by `sqrt(w_i)` and the constant becomes the column `sqrt(w_i)`;
        see the section "Post-estimation diagnostics" on the WLS "Definitions"
        page of the documentation.

        Adds the powers `powers` of the fitted values to the model's
        independent variables and tests that their coefficients are all
        zero. A rejection means that the model misses a nonlinearity
        that the fitted values can pick up. The LM version is
        `n * (SSR_r - SSR_u) / SSR_r` (chi-squared), where `SSR_r` and
        `SSR_u` are the residual sums of squares of the model and of the
        model with the added columns; the F version is the usual F test
        of the added columns. The model's own regressors are used as
        they are, so the test also applies to a model fitted with
        `include_intercept=False`. It does not depend on `cov_type`.

        The degrees of freedom are the rank of the added columns. A
        power whose column is a linear combination of the model's
        columns or of an earlier power (for example when the fitted
        values take only a few distinct values, as in a model of 0/1
        dummies) is dropped and listed in
        `ResetTestResult.dropped_powers`. R's `lmtest::resettest()` and
        statsmodels' `linear_reset()` count the added columns instead,
        so they differ from this method only in such degenerate cases.
        With `powers=(2, 3)`, the default of both, the F version equals
        theirs. `resettest()` centers the fitted values of a model with
        an intercept, which changes its statistic only when `powers` is
        not the consecutive integers from 2 (for example `(3,)` or
        `(2, 4)`); `linear_reset()` does not center.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the model's independent variables and the
        weight column from the copy of the data kept at `fit()`.
        It uses the residuals stored by `fit()` and does not
        estimate the model again.

        Args:
            powers: The powers of the fitted values to add: a tuple or
                list of distinct integers, each 2 or more (a power of 1
                is already in the model). The default `(2, 3)` is the
                default of R and statsmodels.
            statistic: `"lm"` (default) for the LM version (chi-squared
                distribution), or `"f"` for the F version
                (case-insensitive).

        Returns:
            The test result, a `ResetTestResult`: `distribution` is
            `"chi2"` and `df_denom` is `None` for the LM version, `"f"`
            and an integer for the F version. It also holds the
            requested `powers` and the `dropped_powers`.

        Raises:
            TypeError: `powers` is not a tuple or list of `int` (a
                `bool` or `float` element too), or `statistic` is not a
                `str`. A builtin exception, not a `ValidationError`.
            ValidationError: `powers` is empty, repeats a value or has a
                value below 2 (`RESET_POWERS_INVALID`); `statistic` is not
                `"lm"` or `"f"`; or there are not more observations than
                the model's columns plus `len(powers)`.
            ComputationError: The statistic is undefined, because no
                added column adds rank, the residuals are all zero or not
                finite, or the added columns fit the residuals exactly (so
                the F statistic has a zero denominator)
                (`DIAGNOSTIC_STATISTIC_UNDEFINED`); or the design matrix
                with the added columns is still singular or its values
                are too large to scale.
        """
        raw = self._raw.reset_test(powers, statistic)
        return ResetTestResult(
            statistic=raw.statistic,
            p_value=raw.p_value,
            df=raw.df,
            df_denom=raw.df_denom,
            distribution=raw.distribution,
            powers=raw.powers,
            dropped_powers=raw.dropped_powers,
        )

    def durbin_watson_test(
        self,
        time: str,
        *,
        alternative: Literal["greater", "less", "two-sided"] = "greater",
        method: Literal["exact", "normal"] = "exact",
    ) -> DurbinWatsonTestResult:
        """Durbin-Watson test for first-order serial correlation.

        On a WLS result the test is applied to the weighted model, in
        which the independent variables are scaled by `sqrt(w_i)` and the
        constant becomes the column `sqrt(w_i)`; see the section "Post-estimation diagnostics" on the WLS "Definitions"
        page of the documentation.

        The statistic is `d = sum((u_t - u_(t-1))^2) / sum(u_t^2)`, with
        the residuals `u` taken in the order of the `time` column. It is
        near 2 without serial correlation, and small for positive
        autocorrelation. It is valid for a model whose regressors are
        fixed (not lagged dependent variables) with normal errors.

        The p-value is computed under normal errors, given the regressors:

        * `method="exact"` (default): the exact distribution of `d`, the
          ratio of quadratic forms in the errors, from the eigenvalues
          of `M A M` (`M` the residual maker, `A` the first-difference
          matrix) and a numerical inversion of its characteristic
          function. It needs an `n x n` eigendecomposition: `O(n^3)` time
          and `O(n^2)` memory, so it is slow for a large `n`. There is
          no automatic switch by sample size.
        * `method="normal"`: a normal approximation from the mean and
          variance of `d`, `O(n k^2)`. Use it for a large `n`.

        With `method="exact"`, p-values below about 1e-15 are not
        resolved (they come out as 0 or as rounding noise).

        This follows R's `lmtest::dwtest()` (`exact=TRUE` / `FALSE`),
        which computes the exact p-value only for `n < 100` by default.
        Unlike `dwtest()`, which discards eigenvalues not larger than
        its `tol` (1e-10), the exact method keeps all `n - k`
        eigenvalues, and it never falls back to the normal
        approximation. statsmodels' `durbin_watson()` returns only the
        statistic.
        The test does not depend on `cov_type`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the independent variables, the weight column
        and the `time` column from the copy of the data kept at `fit()`.
        It uses the residuals stored by `fit()` and does not
        estimate the model again.
        The row order is never assumed to be the time order, so `time`
        is required; only the order of its values is used. A
        cross-sectional data set has no meaningful order.

        Args:
            time: Name of a column of the data passed to `fit()` that
                gives the time order (integers, floats, `Decimal`,
                `Date` or `Datetime`; the values must be distinct).
            alternative: `"greater"` (default) for positive
                autocorrelation (the p-value is `P(d <= d_obs)`),
                `"less"` for negative autocorrelation, or `"two-sided"`
                (twice the smaller tail). Case-insensitive.
            method: `"exact"` (default) or `"normal"`, as above
                (case-insensitive).

        Returns:
            The test result, a `DurbinWatsonTestResult`: it has no `df`
            or `df_denom`, and `distribution` is `"dw_exact"` or
            `"normal"`.

        Raises:
            TypeError: `time`, `alternative` or `method` is not a `str`.
                A builtin exception, not a `ValidationError`.
            ValidationError: `alternative` or `method` is not an allowed
                value; or `time` does not exist, has an unsupported dtype,
                or contains missing, non-finite or duplicate values.
            ComputationError: The statistic is undefined, because the
                residuals are all zero or not finite, or its distribution
                has no valid moments
                (`DIAGNOSTIC_STATISTIC_UNDEFINED`); the design matrix is
                singular; or, with `method="exact"`, the `n x n` matrices
                are too large to allocate
                (`DURBIN_WATSON_MATRIX_TOO_LARGE`).
        """
        raw = self._raw.durbin_watson_test(time, alternative, method)
        return DurbinWatsonTestResult(
            statistic=raw.statistic,
            p_value=raw.p_value,
            distribution=raw.distribution,
            nobs=raw.nobs,
            method=raw.method,
            alternative=raw.alternative,
        )
