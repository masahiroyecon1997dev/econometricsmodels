"""Python wrapper for OrderedProbit (ordered probit regression).

A thin wrapper around `econometricsmodels._lib.fit_ordered_probit` (the
Rust implementation). Validation and estimation happen on the Rust side;
this module only provides the Python-facing API shape for polars
DataFrames: a list of column names for `x` and an options object for
the estimation settings.

`OrderedProbitOptions` is re-exported as-is from `_lib`. There is no
`summary()`: results are returned as structured data.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import OrderedProbitOptions
from .._results_utils import (
    by_param,
    category_marginal_effect_rows,
    category_marginal_effects_cov_by_key,
    conf_int_by_param,
    cov_params_by_param,
    cutpoint_identification_result,
    params_table_rows,
    results_repr,
)
from ..diagnostics import CutpointIdentificationResult

__all__ = ["OrderedProbit", "OrderedProbitOptions", "OrderedProbitResults"]


class OrderedProbit:
    """Ordered probit regression estimator.

    The model has a latent outcome `y* = x'β + ε` with a standard
    normal `ε`. With `K` categories, the observed outcome is the
    `j`-th category (in increasing order of the codes) when `y*`
    falls between the cutpoints `τ_{j-1}` and `τ_j`, where
    `τ_0 = -∞` and `τ_K = +∞`. The cutpoints take the place of an
    intercept, so there is no `include_intercept` option.

    Args:
        data: A polars DataFrame containing the dependent and
            independent variables.
        y: Column name of the dependent variable. Its values must be
            whole numbers that code the ordered categories as
            consecutive integers (for example 1, 2, 3, 4), from 3 to
            30 categories. Any starting value is allowed, including
            0 and negative codes.
        x: List of column names of the independent variables.
        options: Estimation options. Defaults to
            `OrderedProbitOptions()` (classical, Newton-Raphson,
            confidence_level=0.95) when omitted.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import OrderedProbit
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [1, 1, 2, 1, 2, 3, 2, 3, 3, 2],
        ...         "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 3.5],
        ...     }
        ... )
        >>> result = OrderedProbit(df, y="y", x=["x1"]).fit()
        >>> result.param_names
        ['x1', '1|2', '2|3']
        >>> round(result.params["x1"], 3)
        0.779
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        *,
        options: OrderedProbitOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._options = (
            options if options is not None else OrderedProbitOptions()
        )

    def fit(self) -> OrderedProbitResults:
        """Estimate the ordered probit model by maximum likelihood.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` is a string instead of a list of column names). A
                builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid: a
                column is missing or contains missing values or
                NaN/infinity; `y` has a value that is not a whole
                number, fewer than 3 or more than 30 categories, a gap
                between its codes, or the same value in every row
                (`OUTCOME_CONSTANT`); a column of `x` has the same name
                as a cutpoint or the same value in every row; there
                are too few observations; `confidence_level` is out of
                range; or a `cov_type`/`solver` string is unknown. A
                subclass of `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. a singular design, non-convergence,
                a singular Hessian/OPG matrix, or complete or
                quasi-complete separation of the outcome, for which
                no finite maximum likelihood estimate exists). A
                subclass of `RuntimeError`.
        """
        raw = _lib.fit_ordered_probit(
            self._data, self._y, self._x, self._options
        )
        return OrderedProbitResults(raw)


class OrderedProbitResults:
    """OrderedProbit estimation results.

    Parameter-level properties (`params`, `std_errors`, etc.) are
    dictionaries keyed by parameter name: the slope coefficients (one
    per column of `x`) followed by the cutpoints. A cutpoint is named
    after the two adjacent outcome codes joined by `|`, so with codes
    1 to 4 the cutpoints are `"1|2"`, `"2|3"` and `"3|4"`. A slope
    coefficient is read as `result.params["x1"]`. Use `categories`,
    `cutpoints` and `cutpoint_names` to work with the cutpoints
    without parsing these names. Use `params_table()` for a
    row-oriented listing (a list of dicts), for example for a JSON
    response.

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and a short table of the parameters and
    their standard errors. Its layout may change between versions, so
    read the fields listed below or use `params_table()` rather than
    parsing it.

    Fields by purpose:

    - Parameters: `params`, `std_errors`, `test_stats`, `p_values`,
      `conf_int`; the names in order: `param_names`.
    - Outcome categories and cutpoints: `categories`, `cutpoints`,
      `cutpoint_names`.
    - Covariance of the parameters: `cov_params`,
      `cov_params_rank_deficient`.
    - Which distribution the tests use: `stat_dist` (always
      `"normal"`), `stat_df`.
    - Overall likelihood-ratio test: `lr_statistic`, `lr_p_value`,
      `lr_df`.
    - Fit: `pseudo_r_squared`, `log_likelihood`,
      `log_likelihood_null`, `aic`, `bic`.
    - Optimizer: `solver`, `converged`, `n_iter`.
    - Sample and model size: `n_obs`, `df_model`, `df_resid`,
      `dep_var_name`.
    - Settings echoed back: `cov_type`, `n_clusters`.
    - Methods: `predict()` (probabilities of every category),
      `augment()`, `pred_table()`, `marginal_effects()`,
      `marginal_effects_cov()`,
      `params_table()`, `cutpoint_identification_check()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `OrderedProbit.fit()`.
    """

    def __init__(self, raw: _lib.OrderedProbitResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of parameter names: the columns of `x` in the order
        given, then the cutpoints (`cutpoint_names`)."""
        return self._raw.param_names

    @property
    def categories(self) -> list[int]:
        """The outcome codes, in increasing order (consecutive
        integers)."""
        return self._raw.categories

    @property
    def cutpoints(self) -> list[float]:
        """The estimated cutpoints, in increasing order.

        `cutpoints[j]` lies between `categories[j]` and
        `categories[j + 1]`, and has the name `cutpoint_names[j]`, so
        it is also `params[cutpoint_names[j]]`.
        """
        return self._raw.cutpoints

    @property
    def cutpoint_names(self) -> list[str]:
        """Names of the cutpoints in `param_names`, in the order of
        `cutpoints`: the two adjacent outcome codes joined by `|`
        (such as `"1|2"`)."""
        return self._raw.cutpoint_names

    @property
    def dep_var_name(self) -> str:
        """Column name of the dependent variable."""
        return self._raw.dep_var_name

    @property
    def params(self) -> dict[str, float]:
        """Parameter name to estimate (slope coefficients, then
        cutpoints)."""
        return by_param(self._raw.param_names, self._raw.params)

    @property
    def std_errors(self) -> dict[str, float]:
        """Parameter name to standard error."""
        return by_param(self._raw.param_names, self._raw.std_errors)

    @property
    def cov_params(self) -> dict[str, dict[str, float]]:
        """Covariance matrix of the parameters, as a dict of dicts by name.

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

        `True` with `cov_type="cluster"` when the upper bound on the rank of
        `cov_params` is below the number of parameters `p` (including the
        cutpoints). With `G` clusters the bound is `G - 1` when `converged` is
        `True` and `G` otherwise. The standard errors can all be positive while
        some linear combinations of the parameters have an estimated variance
        of zero, so a Wald test or delta method built from `cov_params` can
        silently use one of them. `repr()` adds a line that states the bound.

        `converged` is judged by `tol`: with a `tol` much looser than the
        default, `cov_params` can have full rank although this is `True`.

        `False` does not guarantee full rank: a dummy that is non-zero in
        one cluster only, for example, also loses rank. Standard errors are
        unreliable with few clusters even when this is `False`.
        """
        return self._raw.cov_params_rank_deficient

    @property
    def test_stats(self) -> dict[str, float]:
        """Parameter name to z-statistic.

        OrderedProbit uses a z-test (standard normal), not a t-test.
        """
        return by_param(self._raw.param_names, self._raw.test_stats)

    @property
    def stat_dist(self) -> Literal["normal"]:
        """Distribution of `test_stats`. Always `"normal"`:
        z-statistics are used for every `cov_type`."""
        return self._raw.stat_dist

    @property
    def stat_df(self) -> None:
        """Always `None`: the z-statistics in `test_stats` follow a
        standard normal distribution, which has no degrees of freedom."""
        return self._raw.stat_df

    @property
    def p_values(self) -> dict[str, float]:
        """Parameter name to two-sided p-value."""
        return by_param(self._raw.param_names, self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, tuple[float, float]]:
        """Parameter name to confidence interval `(lower, upper)`."""
        return conf_int_by_param(self._raw)

    @property
    def log_likelihood(self) -> float:
        """Log-likelihood at the fitted parameters."""
        return self._raw.log_likelihood

    @property
    def log_likelihood_null(self) -> float:
        """Log-likelihood of the cutpoints-only model (no slope
        coefficients), which predicts every category with its share
        in the sample."""
        return self._raw.log_likelihood_null

    @property
    def lr_statistic(self) -> float:
        """Likelihood-ratio test statistic (overall significance of the
        slope coefficients), comparing the fitted model with the
        cutpoints-only model."""
        return self._raw.lr_statistic

    @property
    def lr_p_value(self) -> float:
        """P-value of the likelihood-ratio test (chi-squared
        distribution with `lr_df` degrees of freedom)."""
        return self._raw.lr_p_value

    @property
    def lr_df(self) -> int | None:
        """Degrees of freedom of the chi-squared likelihood-ratio test
        (`lr_statistic`): the number of slope coefficients. Never
        `None`, since `x` must contain at least one column."""
        return self._raw.lr_df

    @property
    def pseudo_r_squared(self) -> float:
        """McFadden pseudo R-squared, relative to the cutpoints-only
        model."""
        return self._raw.pseudo_r_squared

    @property
    def aic(self) -> float:
        """Akaike Information Criterion (AIC), counting the slope
        coefficients and the cutpoints."""
        return self._raw.aic

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion (BIC), counting the slope
        coefficients and the cutpoints."""
        return self._raw.bic

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self._raw.n_obs

    @property
    def df_model(self) -> int:
        """Model degrees of freedom: the number of slope coefficients
        (the cutpoints are not counted, since the cutpoints-only model
        has them too)."""
        return self._raw.df_model

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom (`n - k - (K - 1)`, where `k` is
        the number of slope coefficients and `K` the number of
        categories)."""
        return self._raw.df_resid

    @property
    def converged(self) -> bool:
        """Whether the fit converged. Always `True` when
        `raise_on_non_convergence` is `True`, because a failure raises
        an error instead. With `False`, it is `False` when the solver
        did not converge within `max_iter` iterations, and also when
        separation was detected or the separation check could not be
        completed."""
        return self._raw.converged

    @property
    def n_iter(self) -> int:
        """Actual number of solver iterations."""
        return self._raw.n_iter

    @property
    def cov_type(self) -> str:
        """Standard error type actually used (normalized to lowercase)."""
        return self._raw.cov_type

    @property
    def n_clusters(self) -> int | None:
        """Number of clusters `G` behind the cluster-robust covariance.
        `None` unless `cov_type="cluster"`.
        """
        return self._raw.n_clusters

    @property
    def solver(self) -> str:
        """Optimization solver actually used (normalized to lowercase)."""
        return self._raw.solver

    def params_table(self) -> list[dict[str, float | str]]:
        """Row-oriented summary table of the parameters.

        Shaped to be usable almost as-is in a REST API response. Same
        shape as `OLSResults.params_table()`, with one row per slope
        coefficient followed by one row per cutpoint; `test_stat` is a
        z-statistic here (see `stat_dist`).

        Returns:
            A list of dictionaries, one per parameter. Keys are
            `param_name`, `param`, `std_error`, `test_stat`, `p_value`,
            `conf_lower`, `conf_upper`.
        """
        return params_table_rows(self._raw)

    def predict(
        self, *, new_data: pl.DataFrame | None = None
    ) -> dict[str, pl.Series]:
        """Predicted probability of every category.

        Note:
            Returns probabilities, not a predicted category. For each
            observation the probabilities of the categories sum to 1.
            To get a classification, take the category with the
            highest probability yourself, or use `pred_table()`
            (training data only). `pl.DataFrame(result.predict())`
            gives one column per category, named by the keys. Each
            `Series` is named `"predicted_probability_<code>"`, as the
            columns of `augment()` are.

        Args:
            new_data: New data to predict on. Must contain columns with
                the same names as the `x` columns passed at fit time
                (matched by name; column order does not matter). The
                outcome column is not needed. If `None` (default),
                returns the predicted probabilities for the training
                data used in `fit()`.

        Returns:
            A dictionary with one entry per category, in the order of
            `categories`. The key is the outcome code as a string
            (`str(code)`, such as `"1"`) and the value is a
            `polars.Series` named `"predicted_probability_<code>"` of
            the probability of that category for each observation, in
            row order.

        Raises:
            ValidationError: `new_data` is missing a required `x`
                column, or a column contains missing/NaN/infinite
                values.
        """
        columns = self._raw.predict(new_data)
        return {
            str(code): column
            for code, column in zip(self._raw.categories, columns)
        }

    def augment(self, *, new_data: pl.DataFrame | None = None) -> pl.DataFrame:
        """Source data with the predicted probabilities appended as
        columns.

        Same `new_data` semantics as `predict()`, but returns a polars
        DataFrame (the training data, or `new_data` when given, plus
        one `"predicted_probability_<code>"` column per category)
        instead of a dictionary of `polars.Series`. It exists to attach
        predictions back to their source rows. The column for a
        category is `"predicted_probability_"` followed by its key in
        `predict()`.

        Args:
            new_data: Same as `predict()`. If `None` (default), returns
                the training data used in `fit()` with the predicted
                probabilities appended.

        Returns:
            A polars DataFrame: the source data's columns plus the
            `"predicted_probability_<code>"` columns in the order of
            `categories`, in the same row order as the source.

        Raises:
            ValidationError: Same as `predict()`, or the source data
                already has a column with one of those names (which
                would otherwise be silently overwritten).
        """
        return self._raw.augment(new_data)

    def cutpoint_identification_check(self) -> CutpointIdentificationResult:
        """Check whether the data pin down each cutpoint.

        A post-estimation diagnostic: `fit()` does not compute it. When
        the categories at the two ends are far from the others in the
        linear index, the likelihood is almost flat in the cutpoint next
        to them. The solver then stops long before the maximum, with
        `converged=True`, and that cutpoint and its standard error change
        with `tol` and with `solver`; the slopes and the log-likelihood
        barely do. The check divides the standard error of each cutpoint
        by the range of the fitted linear index `x'b` over the
        estimation sample, and flags the cutpoints for which the ratio
        is at least 1: the confidence interval is then wider than the
        whole spread of the index, so read neither the cutpoint nor its
        test as informative. Slopes and the other cutpoints are not
        affected by this flag.

        Returns:
            A `CutpointIdentificationResult` (see its attributes):
            `se_ratio` per cutpoint, `max_se_ratio`, `threshold`,
            `flagged` and `is_flagged`.
        """
        return cutpoint_identification_result(
            self.cutpoint_names,
            self.std_errors,
            self._raw.linear_index_range(),
        )

    def pred_table(self) -> list[dict[str, float]]:
        """Classification (confusion) table.

        Counts the training observations by actual category and
        predicted category. The predicted category is the one with the
        highest predicted probability (ties go to the lower code).
        The counts match statsmodels' (0.15.0)
        `OrderedResults.pred_table()`, which labels the categories by
        their 0-based position instead of the outcome code and adds
        `All` totals. Unlike `predict()`, it has no `new_data`
        argument: it describes the training data only.

        Note:
            Classifying by the highest probability rarely predicts
            small categories (those with a small share of the sample or
            a narrow interval between their cutpoints), so some columns
            can be all zeros even when the model fits well.

        Returns:
            A list of dictionaries, one per actual category in the
            order of `categories`. Keys are `actual` (the outcome
            code) and `predicted_<code>` for every category
            (observation counts).
        """
        categories = self._raw.categories
        raw = self._raw.pred_table()
        return [
            {
                "actual": actual,
                **{
                    f"predicted_{code}": count
                    for code, count in zip(categories, row)
                },
            }
            for actual, row in zip(categories, raw)
        ]

    def marginal_effects(
        self, *, at: str = "overall", confidence_level: float = 0.95
    ) -> list[dict[str, float | int | str]]:
        """Marginal effects on the probability of each category.

        The effect of a column `x_m` on the probability of category
        `j` is `dP(y = j)/dx_m`, with delta-method standard errors
        over both the slope coefficients and the cutpoints. For each
        column, the effects sum to zero over the categories.
        `confidence_level` is an argument of its own: it need not equal
        the `confidence_level` of the options used to fit the model.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects over the training data), `"mean"`, or
                `"median"` (the column means or medians of `x`).
                Case-insensitive.
            confidence_level: Confidence level for the confidence
                interval, in the range (0, 1). Defaults to 0.95.

        Returns:
            A list of dictionaries, one per (column of `x`, category),
            ordered by the columns of `x` and, within a column, by
            increasing category. Keys are `param_name`, `category`
            (the outcome code), `effect`, `std_error`, `test_stat`,
            `p_value`, `conf_lower`, `conf_upper`. `test_stat` is
            always a z-statistic (normal distribution). Every column is
            treated as continuous (no discrete change for 0/1
            columns).

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`, or `confidence_level` is out of range. A
                subclass of `ValueError`.
        """
        raw = self._raw.marginal_effects(at, confidence_level)
        return category_marginal_effect_rows(raw)

    def marginal_effects_cov(
        self, *, at: str = "overall"
    ) -> dict[str, dict[str, float]]:
        """Covariance matrix of the marginal effects.

        The delta-method covariance `J Sigma J'` of the effects returned
        by `marginal_effects()` for the same `at`, where `Sigma` is
        `cov_params` (slopes and cutpoints, so it follows the
        `cov_type` of the fit). It includes the covariance between
        effects on different categories and on different columns of
        `x`. Use it to test a combination of effects, such as the
        difference between the effects of one column on two categories.
        It does not depend on a confidence level.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`.
                Case-insensitive.

        Returns:
            A dictionary of dictionaries, like `cov_params`, with one
            key per (column of `x`, category) written `"name[code]"`:
            `"x1[2]"` is the effect of `x1` on the probability of
            category `2`, and the covariance of `"a[2]"` and `"b[3]"` is
            `result["a[2]"]["b[3]"]`. The keys follow the row order of
            `marginal_effects()`, and the square roots of the diagonal
            are its `std_error` column. Floating-point rounding can make
            the matrix asymmetric at the 1e-16 level, so compare entries
            with a tolerance.

        Note:
            The matrix is singular, so do not invert it, for example to
            build a joint test of all effects. With `k` columns in `x`
            and `K` categories, the effects of a column sum to zero
            over the categories. The effects also have the form
            `beta_m * w_j`, so multiplying every `beta_m` by `a` and
            every `w_j` by `1 / a` changes no effect, and the rank is at
            most `k + K - 2`, one less than the `k + K - 1` parameters.
            Variances of contrasts, such as `"x1[2]"` minus `"x1[3]"`,
            are valid.

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`. A subclass of `ValueError`.
        """
        names, categories, rows = self._raw.marginal_effects_cov(at)
        return category_marginal_effects_cov_by_key(names, categories, rows)
