"""Python wrapper for Probit (binary probit regression).

A thin wrapper around `econometricsmodels._lib.fit_probit` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
a list of column names for `x` and an options object for the estimation
settings.

`ProbitOptions` is re-exported as-is from `_lib`. There is no
`summary()`: results are returned as structured data.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import ProbitOptions
from .._results_utils import (
    by_param,
    conf_int_by_param,
    cov_params_by_param,
    marginal_effect_rows,
    params_table_rows,
    results_repr,
)

__all__ = ["Probit", "ProbitOptions", "ProbitResults"]


class Probit:
    """Binary probit regression estimator.

    Args:
        data: A polars DataFrame containing the dependent and
            independent variables.
        y: Column name of the dependent variable (coded 0/1).
        x: List of column names of the independent variables.
        options: Estimation options. Defaults to `ProbitOptions()`
            (classical, with intercept, Newton-Raphson,
            confidence_level=0.95) when omitted.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import Probit
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        ...         "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ...     }
        ... )
        >>> result = Probit(df, y="y", x=["x1"]).fit()
        >>> round(result.params["x1"], 3)
        0.76
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        *,
        options: ProbitOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._options = options if options is not None else ProbitOptions()

    def fit(self) -> ProbitResults:
        """Estimate the Probit model by maximum likelihood.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` is a string instead of a list of column names). A
                builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid (a
                column is missing, contains missing values or
                NaN/infinity, `y` contains a value other than 0.0/1.0, `y`
                has the same value in every row while
                `include_intercept=True` (`OUTCOME_CONSTANT`),
                insufficient observations, `confidence_level` out of
                range, an unknown `cov_type`/`solver` string, etc.).
                A subclass of `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. non-convergence, a singular
                design, Hessian or OPG matrix, or complete or quasi-complete
                separation of the outcome, for which no finite
                maximum likelihood estimate exists). A subclass of
                `RuntimeError`.
        """
        raw = _lib.fit_probit(self._data, self._y, self._x, self._options)
        return ProbitResults(raw)


class ProbitResults:
    """Probit estimation results.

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
    - Methods: `predict()` (probabilities), `augment()`,
      `marginal_effects()`, `marginal_effects_cov()`, `pred_table()`,
      `params_table()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `Probit.fit()`.
    """

    def __init__(self, raw: _lib.ProbitResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of coefficient names (`"const"` first when
        `include_intercept=True`)."""
        return self._raw.param_names

    @property
    def dep_var_name(self) -> str:
        """Column name of the dependent variable."""
        return self._raw.dep_var_name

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

        `True` with `cov_type="cluster"` when the upper bound on the rank of
        `cov_params` is below the number of parameters `p`. With `G`
        clusters the bound is `G - 1` when `converged` is `True` and `G`
        otherwise. The standard errors can all be positive while some linear
        combinations of the parameters have an estimated variance of zero,
        so a Wald test or delta method built from `cov_params` can silently
        use one of them. `repr()` adds a line that states the bound.

        A converged fit is close to the maximum but not exactly there: with
        a `tol` looser than the default, `cov_params` can have full rank
        although this is `True`.

        `False` does not guarantee full rank: a dummy that is non-zero in
        one cluster only, for example, also loses rank. Standard errors are
        unreliable with few clusters even when this is `False`.
        """
        return self._raw.cov_params_rank_deficient

    @property
    def test_stats(self) -> dict[str, float]:
        """Coefficient name to z-statistic.

        Probit uses a z-test (standard normal), not a t-test.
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
        """Coefficient name to two-sided p-value."""
        return by_param(self._raw.param_names, self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, tuple[float, float]]:
        """Coefficient name to confidence interval `(lower, upper)`."""
        return conf_int_by_param(self._raw)

    @property
    def log_likelihood(self) -> float:
        """Log-likelihood at the fitted parameters."""
        return self._raw.log_likelihood

    @property
    def log_likelihood_null(self) -> float:
        """Log-likelihood of the intercept-only model."""
        return self._raw.log_likelihood_null

    @property
    def lr_statistic(self) -> float:
        """Likelihood-ratio test statistic (overall significance; the
        Probit analogue of OLS's F-statistic).

        It compares the fitted model with the intercept-only model, even
        when the model was fitted with `include_intercept=False`. In that
        case the intercept-only model is nested in the fitted model only
        if the columns of `x` can form a constant (such as a full set of
        dummies). Otherwise the statistic can be negative and the test is
        not meaningful.
        """
        return self._raw.lr_statistic

    @property
    def lr_p_value(self) -> float:
        """P-value of the likelihood-ratio test (chi-squared distribution).

        `NaN` when `lr_df` is `None`. See `lr_statistic` for the case
        `include_intercept=False`.
        """
        return self._raw.lr_p_value

    @property
    def lr_df(self) -> int | None:
        """Degrees of freedom of the chi-squared likelihood-ratio test
        (`lr_statistic`): `k - 1`, where `k` is the number of
        coefficients. `None` when that is 0 (a model with only an
        intercept, or without one and with a single regressor)."""
        return self._raw.lr_df

    @property
    def pseudo_r_squared(self) -> float:
        """McFadden pseudo R-squared."""
        return self._raw.pseudo_r_squared

    @property
    def aic(self) -> float:
        """Akaike Information Criterion (AIC)."""
        return self._raw.aic

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion (BIC)."""
        return self._raw.bic

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self._raw.n_obs

    @property
    def df_model(self) -> int:
        """Model degrees of freedom (`k - 1`, where `k` is the number
        of estimated coefficients). It is `k - 1` also with
        `include_intercept=False`, the degrees of freedom of the
        likelihood-ratio test against the intercept-only model."""
        return self._raw.df_model

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom (`n - k`, where `k` is the number
        of estimated coefficients, including the intercept if any)."""
        return self._raw.df_resid

    @property
    def converged(self) -> bool:
        """Whether the fit converged. Always `True` when
        `raise_on_non_convergence` is `True`, because a failure raises
        an error instead. With `False`, it is `False` when the solver
        did not converge within `max_iter` iterations or stopped more
        than 0.01 standard errors from the maximum (see `tol` in the
        options), and also when separation was detected or the
        separation check could not be completed."""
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
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response. Same
        shape as `OLSResults.params_table()`; `test_stat` is a z-statistic
        here (see `stat_dist`).

        Returns:
            A list of dictionaries, one per coefficient. Keys are
            `param_name`, `param`, `std_error`, `test_stat`, `p_value`,
            `conf_lower`, `conf_upper`.
        """
        return params_table_rows(self._raw)

    def predict(self, *, new_data: pl.DataFrame | None = None) -> pl.Series:
        """Predicted probabilities `p_i = Φ(x_i'β̂)`.

        Note:
            Returns a probability in `[0, 1]`, not a 0/1 class
            prediction — unlike `OLSResults.predict()`, which
            returns a point prediction of `y` itself.
            This is the standard statsmodels convention. To get a
            classification, apply a threshold to this output
            yourself, or use `pred_table()` (training data only).

        Args:
            new_data: New data to predict on. Must contain columns with
                the same names as the `x` columns passed at fit time
                (matched by name; column order does not matter). If
                `include_intercept=True` was used at fit time, the
                constant column is added automatically and must not be
                included here. If `None` (default), returns the
                predicted probabilities for the training data used in
                `fit()`.

        Returns:
            A `polars.Series` named `"predicted_probability"` of the
            predicted probabilities, one per observation, in row
            order.

        Raises:
            ValidationError: `new_data` is missing a required `x`
                column, or a column contains missing/NaN/infinite
                values.
        """
        return self._raw.predict(new_data)

    def augment(self, *, new_data: pl.DataFrame | None = None) -> pl.DataFrame:
        """Source data with the predicted probabilities appended as a
        column.

        Same `new_data` semantics as `predict()`, but returns a polars
        DataFrame (the training data, or `new_data` when given, plus a
        new `"predicted_probability"` column) instead of a `polars.Series`.
        It exists to attach predictions back to their source rows.

        Args:
            new_data: Same as `predict()`. If `None` (default), returns
                the training data used in `fit()` with the predicted
                probabilities appended.

        Returns:
            A polars DataFrame: the source data's columns plus
            `"predicted_probability"`, in the same row order as the source.

        Raises:
            ValidationError: Same as `predict()`, or the source data
                already has a column named `"predicted_probability"` (which
                would otherwise be silently overwritten).
        """
        return self._raw.augment(new_data)

    def pred_table(self, *, threshold: float = 0.5) -> list[dict[str, float]]:
        """Classification (confusion) table.

        Counts the training observations by actual class (`y` is 0 or
        1) and predicted class. The predicted class is 1 when the
        predicted probability exceeds `threshold`. This matches
        statsmodels' `BinaryResults.pred_table(threshold)`. Unlike
        `predict()`, it has no `new_data` argument: it describes the
        training data only.

        Args:
            threshold: Probability threshold above which an
                observation is classified as the positive class.
                Defaults to 0.5.

        Returns:
            A list of two dictionaries, one per actual class (0 then
            1). Keys are `actual`, `predicted_0`, `predicted_1`
            (observation counts).
        """
        raw = self._raw.pred_table(threshold)
        return [
            {"actual": actual, "predicted_0": row[0], "predicted_1": row[1]}
            for actual, row in enumerate(raw)
        ]

    def marginal_effects(
        self, *, at: str = "overall", confidence_level: float = 0.95
    ) -> list[dict[str, float | str]]:
        """Marginal effects (`dy/dx`) with delta-method standard errors.

        The constant term (intercept) is excluded from the output.
        `confidence_level` is an argument of its own: it need not equal the
        `confidence_level` of the options used to fit the model.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`.
                Case-insensitive.
            confidence_level: Confidence level for the confidence
                interval, in the range (0, 1). Defaults to 0.95.

        Returns:
            A list of dictionaries, one per explanatory variable
            (excluding the intercept). Keys are `param_name`, `effect`,
            `std_error`, `test_stat`, `p_value`, `conf_lower`,
            `conf_upper`. `test_stat` is
            always a z-statistic (normal distribution). `effect` is
            the marginal effect estimate, the derivative of the
            predicted probability (the same as `get_margeff(method=
            "dydx")` in statsmodels for the same `at`).

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`, or `confidence_level` is out of range. A
                subclass of `ValueError`.
        """
        raw = self._raw.marginal_effects(at, confidence_level)
        return marginal_effect_rows(raw)

    def marginal_effects_cov(
        self,
        *,
        at: str = "overall",
    ) -> dict[str, dict[str, float]]:
        """Covariance matrix of the marginal effects.

        The delta-method covariance `J Sigma J'` of the effects returned
        by `marginal_effects()` for the same `at`, where `Sigma` is
        `cov_params` (so it follows the `cov_type` of the fit). Use it
        to test a combination of effects, such as the difference
        between two of them. It does not depend on a confidence level.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`.
                Case-insensitive.

        Returns:
            A dictionary of dictionaries, like `cov_params`: the
            covariance of the effects of `a` and `b` is
            `result["a"]["b"]`. The keys are the explanatory variables
            in the `param_name` order of `marginal_effects()` (the
            intercept is not included), and the square roots of the
            diagonal are the `std_error` column of
            `marginal_effects()`. Floating-point rounding can make the
            matrix asymmetric at the 1e-16 level, so compare entries
            with a tolerance.

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`. A subclass of `ValueError`.
        """
        names, rows = self._raw.marginal_effects_cov(at)
        return cov_params_by_param(names, rows)
