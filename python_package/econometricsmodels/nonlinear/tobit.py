"""Python wrapper for Tobit (censored regression).

A thin wrapper around `econometricsmodels._lib.fit_tobit` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
a list of column names for `x` and an options object for the estimation
settings.

`TobitOptions` is re-exported as-is from `_lib`. There is no
`summary()`: results are returned as structured data.

Unlike Logit and Probit, Tobit has no `log_likelihood_null`,
`lr_statistic`, `lr_p_value` or `pseudo_r_squared` (the intercept-only
model has no closed form under censoring); `wald_statistic` and
`wald_p_value` give the overall significance test instead. There is no
`pred_table()`; `censoring_fit_check()` takes its place (`y` is
continuous, so a classification table is not meaningful).
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import TobitOptions
from .._results_utils import (
    by_param,
    conf_int_by_param,
    cov_params_by_param,
    marginal_effect_rows,
    params_table_rows,
    results_repr,
)

__all__ = ["Tobit", "TobitOptions", "TobitResults"]


class Tobit:
    """Censored regression (Tobit) estimator.

    Args:
        data: A polars DataFrame containing the dependent and
            independent variables.
        y: Column name of the dependent variable. May be censored at
            `options.lower`/`options.upper`.
        x: List of column names of the independent variables.
        options: Estimation options. Defaults to `TobitOptions()`
            (classical, with intercept, Newton-Raphson,
            confidence_level=0.95, left-censored at 0.0) when omitted.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import Tobit
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [0.0, 0.0, 1.0, 0.5, 2.0, 3.5],
        ...         "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ...     }
        ... )
        >>> result = Tobit(df, y="y", x=["x1"]).fit()
        >>> round(result.params["x1"], 3)
        0.956
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        *,
        options: TobitOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._options = options if options is not None else TobitOptions()

    def fit(self) -> TobitResults:
        """Estimate the Tobit model by maximum likelihood.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` is a string instead of a list of column names). A
                builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid (a
                column is missing, contains missing values or
                NaN/infinity, `y` is outside the censoring bounds, `y` has
                the same value in every row while `include_intercept=True`
                (`OUTCOME_CONSTANT`),
                the censoring bounds themselves are invalid,
                insufficient observations, no uncensored observations,
                `confidence_level` out of range, an unknown
                `cov_type`/`solver` string, an `x` column named
                `"const"`/`"sigma"`, etc.). A subclass of `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. non-convergence, a singular
                Hessian/OPG/design matrix). A subclass of
                `RuntimeError`.
        """
        raw = _lib.fit_tobit(self._data, self._y, self._x, self._options)
        return TobitResults(raw)


class TobitResults:
    """Tobit estimation results.

    Coefficient-level properties (`params`, `std_errors`, etc.) are
    dictionaries keyed by coefficient name, so one coefficient is
    `result.params["x1"]`. They include an entry for `"sigma"` (the
    standard deviation of the error term) after the regression
    coefficients. Use `params_table()` for a row-oriented listing (a
    list of dicts), for example for a JSON response.

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and a short table of the coefficients and
    their standard errors. Its layout may change between versions, so
    read the fields listed below or use `params_table()` rather than
    parsing it.

    Fields by purpose:

    - Coefficients and `sigma`: `params`, `std_errors`, `test_stats`,
      `p_values`, `conf_int`; the names in order: `param_names`;
      `sigma` on its own: `sigma`.
    - Covariance of the coefficients and `sigma`: `cov_params`,
      `cov_params_rank_deficient`.
    - Which distribution the tests use: `stat_dist` (always
      `"normal"`), `stat_df`.
    - Overall Wald test: `wald_statistic`, `wald_p_value`, `wald_df`,
      `wald_dist`.
    - Fit: `log_likelihood`, `aic`, `bic`.
    - Censoring bounds used: `lower`, `upper`.
    - Optimizer: `solver`, `converged`, `n_iter`.
    - Sample and model size: `n_obs`, `df_model`, `df_resid`,
      `dep_var_name`.
    - Settings echoed back: `cov_type`, `n_clusters`.
    - Methods: `predict()`, `augment()`, `marginal_effects()`,
      `marginal_effects_cov()` (all take a `target`),
      `censoring_fit_check()`, `params_table()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `Tobit.fit()`.
    """

    def __init__(self, raw: _lib.TobitResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of coefficient names (`"const"` first when
        `include_intercept=True`; `"sigma"` last)."""
        return self._raw.param_names

    @property
    def dep_var_name(self) -> str:
        """Column name of the dependent variable."""
        return self._raw.dep_var_name

    @property
    def params(self) -> dict[str, float]:
        """Coefficient name to coefficient value (includes `"sigma"`)."""
        return by_param(self._raw.param_names, self._raw.params)

    @property
    def std_errors(self) -> dict[str, float]:
        """Coefficient name to standard error (includes `"sigma"`)."""
        return by_param(self._raw.param_names, self._raw.std_errors)

    @property
    def cov_params(self) -> dict[str, dict[str, float]]:
        """Covariance matrix of the coefficients and `sigma`, by name.

        `"sigma"` is the last row and column. Computed with the `cov_type`
        of the options, so `std_errors[a]` is the square root of
        `cov_params[a][a]`. The covariance of `a` and `b` is
        `cov_params["a"]["b"]`, and the keys are in `param_names` order.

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
        `cov_params` is below the number of parameters `p` (including `sigma`).
        With `G` clusters the bound is `G - 1` when `converged` is `True` and
        `G` otherwise. The standard errors can all be positive while some
        linear combinations of the parameters have an estimated variance of
        zero, so a Wald test or delta method built from `cov_params` can
        silently use one of them. `repr()` adds a line that states the bound.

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
        """Coefficient name to z-statistic (includes `"sigma"`).

        Tobit uses a z-test (standard normal), not a t-test.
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
        """Coefficient name to two-sided p-value (includes `"sigma"`)."""
        return by_param(self._raw.param_names, self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, tuple[float, float]]:
        """Coefficient name to confidence interval `(lower, upper)`
        (includes `"sigma"`)."""
        return conf_int_by_param(self._raw)

    @property
    def sigma(self) -> float:
        """Point estimate of the error term's standard deviation.

        Equal to `params["sigma"]`; provided as a convenience shortcut.
        """
        return self._raw.sigma

    @property
    def log_likelihood(self) -> float:
        """Log-likelihood at the fitted parameters."""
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
    def n_obs(self) -> int:
        """Number of observations."""
        return self._raw.n_obs

    @property
    def df_model(self) -> int:
        """Model degrees of freedom (number of slope coefficients,
        excluding the intercept and `sigma`)."""
        return self._raw.df_model

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom: `n` minus the number of estimated
        parameters, which are the regression coefficients (including the
        intercept, if any) and `sigma`."""
        return self._raw.df_resid

    @property
    def wald_statistic(self) -> float:
        """Wald test statistic for overall model significance (all
        slope coefficients jointly zero; the Tobit analogue of OLS's
        F-statistic and Logit/Probit's likelihood-ratio statistic).

        `NaN` when `df_model == 0` (no slope coefficients to test).
        """
        return self._raw.wald_statistic

    @property
    def wald_p_value(self) -> float:
        """P-value of the Wald test (chi-squared distribution with
        `df_model` degrees of freedom). `NaN` when `df_model == 0`."""
        return self._raw.wald_p_value

    @property
    def wald_dist(self) -> Literal["chi2"]:
        """Distribution of `wald_statistic`: always `"chi2"` (chi-squared)."""
        return self._raw.wald_dist

    @property
    def wald_df(self) -> int | None:
        """Degrees of freedom of the chi-squared Wald test
        (`wald_statistic`). `None` when there are no slope coefficients."""
        return self._raw.wald_df

    @property
    def converged(self) -> bool:
        """Whether the fit converged. Always `True` when
        `raise_on_non_convergence` is `True`, because a failure raises
        an error instead. With `False`, it is `False` when the solver
        did not converge within `max_iter` iterations or stopped more
        than 0.01 standard errors from the maximum (see `tol` in the
        options), and also when the censoring status is separated, the
        likelihood is unbounded, or one of these checks could not be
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

    @property
    def lower(self) -> float | None:
        """Lower censoring bound actually used (echoes
        `TobitOptions.lower`). `None` means no censoring from below."""
        return self._raw.lower

    @property
    def upper(self) -> float | None:
        """Upper censoring bound actually used (echoes
        `TobitOptions.upper`). `None` means no censoring from above."""
        return self._raw.upper

    def params_table(self) -> list[dict[str, float | str]]:
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response. Same
        shape as `LogitResults.params_table()`. Includes a row for
        `"sigma"` in addition to the regression coefficients (see
        `params`).

        Returns:
            A list of dictionaries, one per coefficient (including
            `"sigma"`). Keys are `param_name`, `param`, `std_error`, `test_stat`,
            `p_value`, `conf_lower`, `conf_upper`.
        """
        return params_table_rows(self._raw)

    def predict(
        self,
        *,
        new_data: pl.DataFrame | None = None,
        target: str = "expected_observed",
    ) -> pl.Series:
        """Predicted values for `target`, on the training data or `new_data`.

        Args:
            new_data: New data to predict on. Must contain columns with
                the same names as the `x` columns passed at fit time
                (matched by name; column order does not matter). If
                `include_intercept=True` was used at fit time, the
                constant column is added automatically and must not be
                included here. If `None` (default), returns the
                predicted values for the training data used in
                `fit()`.
            target: Which quantity to predict. One of
                `"expected_latent"` (`E[y* | x] = x'β`),
                `"expected_observed"` (default; `E[y | x]`, the
                censoring-adjusted conditional expectation, directly
                comparable to the observed `y`),
                `"prob_uncensored"` (`P(lower < y < upper | x)`), or
                `"expected_uncensored"` (`E[y | lower < y < upper, x]`,
                the expectation restricted to the uncensored region;
                with a single lower bound of 0 this is
                `E[y | y > 0, x]`).
                Case-insensitive. Independent of `new_data`: the same
                four targets are available whether predicting on the
                training data or new data, and for left-, right- and
                two-sided censoring.

                The last three are related by `E[y | x] = lower *
                P(y* <= lower | x) + upper * P(y* >= upper | x) +
                P(lower < y < upper | x) * E[y | lower < y < upper, x]`,
                where `y*` is the latent variable; the term of a bound
                that does not exist is dropped (with a single lower bound
                of 0 this is `E[y | x] = P(y > 0 | x) *
                E[y | y > 0, x]`).

        Returns:
            A `polars.Series` named `"predicted_<target>"` (the
            lowercased `target`, as `augment()` names its column) of
            the predicted values of `target`, one per observation, in
            row order.

        Raises:
            ValidationError: `target` is not one of the four known
                values, or `new_data` is missing a required `x`
                column, or a column contains missing/NaN/infinite
                values. A subclass of `ValueError`.
            ComputationError: `target="expected_uncensored"` with a
                two-sided censoring model whose uncensored interval is
                narrower than 1% of the estimated `sigma` (the
                conditional expectation is not computable reliably).
                A subclass of `RuntimeError`.
        """
        return self._raw.predict(new_data, target)

    def augment(
        self,
        *,
        new_data: pl.DataFrame | None = None,
        target: str = "expected_observed",
    ) -> pl.DataFrame:
        """Source data with the predicted values appended as a column.

        Same `target`/`new_data` semantics as `predict()`, but returns
        a polars DataFrame (the training data, or `new_data` when
        given, plus a new predicted-value column) instead of a
        `polars.Series`. It exists to attach predictions back to their source
        rows.

        The appended column is named `"predicted_{target}"`, using the
        lowercased `target` (e.g. `target="expected_observed"` or
        `target="Expected_Observed"` both produce
        `"predicted_expected_observed"`), since the meaning of the
        prediction depends on `target`. This also lets `augment()` be
        called once per `target` on the same DataFrame without a name
        collision.

        Args:
            new_data: Same as `predict()`. If `None` (default), returns
                the training data used in `fit()` with the predicted
                values appended.
            target: Same as `predict()`.

        Returns:
            A polars DataFrame: the source data's columns plus
            `"predicted_{target}"`, in the same row order as the
            source.

        Raises:
            ValidationError: Same as `predict()`, or the source data
                already has a column named `"predicted_{target}"`
                (which would otherwise be silently overwritten).
            ComputationError: Same as `predict()`.
        """
        return self._raw.augment(new_data, target)

    def marginal_effects(
        self,
        *,
        at: str = "overall",
        target: str = "expected_observed",
        confidence_level: float = 0.95,
    ) -> list[dict[str, float | str]]:
        """Marginal effects (`dy/dx`) with delta-method standard errors.

        The formula differs per `target`. The constant term (intercept)
        and `"sigma"` are excluded from the output.
        `confidence_level` is an argument of its own: it need not equal the
        `confidence_level` of the options used to fit the model.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`.
                Case-insensitive.
            target: Which quantity's marginal effect to compute. Same
                four values as `predict()`. Case-insensitive.
            confidence_level: Confidence level for the confidence
                interval, in the range (0, 1). Defaults to 0.95.

        Returns:
            A list of dictionaries, one per explanatory variable
            (excluding the intercept). Keys are `param_name`, `effect`,
            `std_error`, `test_stat`, `p_value`, `conf_lower`,
            `conf_upper`. `test_stat` is
            always a z-statistic (normal distribution). `effect` is
            the marginal effect estimate, the derivative of the
            quantity chosen by `target` with respect to the variable.

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`, `target` is not one of the four known
                values, or `confidence_level` is out of range. A
                subclass of `ValueError`.
            ComputationError: Same as `predict()`.
        """
        raw = self._raw.marginal_effects(at, target, confidence_level)
        return marginal_effect_rows(raw)

    def marginal_effects_cov(
        self,
        *,
        at: str = "overall",
        target: str = "expected_observed",
    ) -> dict[str, dict[str, float]]:
        """Covariance matrix of the marginal effects.

        The delta-method covariance `J Sigma J'` of the effects returned
        by `marginal_effects()` for the same `at` and `target`, where
        `Sigma` is `cov_params` (so it follows the `cov_type` of the
        fit). Use it to test a combination of effects, such as the
        difference between two of them. It does not depend on a
        confidence level.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`.
                Case-insensitive.
            target: Which quantity's marginal effect to use: one of
                `"expected_latent"`, `"expected_observed"` (default),
                `"prob_uncensored"` or `"expected_uncensored"`, as in
                `predict()`. Case-insensitive.

        Returns:
            A dictionary of dictionaries, like `cov_params`: the
            covariance of the effects of `a` and `b` is
            `result["a"]["b"]`. The keys are the explanatory variables
            in the `param_name` order of `marginal_effects()` (neither
            the intercept nor `"sigma"` is included), and the square
            roots of the diagonal are the `std_error` column of
            `marginal_effects()`. Floating-point rounding can make the
            matrix asymmetric at the 1e-16 level, so compare entries
            with a tolerance.

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`, or `target` is not one of the four known
                values. A subclass of `ValueError`.
            ComputationError: Same as `marginal_effects()`.
        """
        names, rows = self._raw.marginal_effects_cov(at, target)
        return cov_params_by_param(names, rows)

    def censoring_fit_check(self) -> list[dict[str, float | str]]:
        """Censoring goodness-of-fit check.

        For each category (`"lower"`, `"uncensored"`, `"upper"`) of this
        model, compares the observed rate (the fraction of training
        observations in the category: exactly at the lower bound,
        strictly inside the bounds, or exactly at the upper bound) with
        the model-implied average probability. Replaces Logit/Probit's
        `pred_table()`, which is not meaningful for Tobit's continuous
        `y`. A side whose bound (`TobitOptions.lower` or `upper`) is
        `None` has no category and is left out of the result.

        Returns:
            A list of dictionaries, one per applicable category (at
            most 3: `"lower"`, `"uncensored"`, `"upper"`). Keys are
            `category`, `observed_rate`, `model_implied_rate`.
        """
        raw = self._raw.censoring_fit_check()
        rows: list[dict[str, float | str]] = []
        if raw.lower is not None:
            rows.append(
                {
                    "category": "lower",
                    "observed_rate": raw.lower.observed_rate,
                    "model_implied_rate": raw.lower.model_implied_rate,
                }
            )
        rows.append(
            {
                "category": "uncensored",
                "observed_rate": raw.uncensored.observed_rate,
                "model_implied_rate": raw.uncensored.model_implied_rate,
            }
        )
        if raw.upper is not None:
            rows.append(
                {
                    "category": "upper",
                    "observed_rate": raw.upper.observed_rate,
                    "model_implied_rate": raw.upper.model_implied_rate,
                }
            )
        return rows
