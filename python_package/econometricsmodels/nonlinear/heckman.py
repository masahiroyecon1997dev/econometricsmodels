"""Python wrapper for the Heckman sample selection model.

A thin wrapper around `econometricsmodels._lib.fit_heckman` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
lists of column names for the two equations and an options object for
the estimation settings.

`HeckmanOptions` is re-exported as-is from `_lib`. There is no
`summary()`: results are returned as structured data.

The coefficients belong to two equations and one extra term, so every
coefficient-level result is nested by the keys `"outcome"`,
`"selection"` and `"auxiliary"`.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import HeckmanOptions
from .._results_utils import (
    by_equation_param,
    cov_params_by_equation_param,
    cov_params_by_param,
    equation_params_table_rows,
    equation_results_repr,
    marginal_effect_rows,
)

__all__ = ["Heckman", "HeckmanOptions", "HeckmanResults"]

# Names of the parameters in the `"auxiliary"` block, by estimator.
_AUXILIARY_NAMES = {
    "two_step": ["inverse_mills_ratio"],
    "mle": ["rho", "sigma"],
}


class Heckman:
    """Heckman sample selection model (Tobit type II).

    The outcome `y` is observed only for the rows that are selected:

    - selection: `s = 1` if `z'γ + u > 0`, otherwise `0`,
    - outcome: `y = x'β + ε`, observed when `s = 1`,

    where `x` holds the columns of `x`, `z` those of `x_select`, and
    `s` is the column named by `selected`. The errors `u` and `ε` are
    independent of the explanatory variables and jointly normal with
    correlation `ρ`; `u` has variance 1 and `ε` has standard deviation
    `σ`. `HeckmanOptions.estimator` chooses how it is estimated:

    - `"two_step"` (default), Heckman's two-step estimator: a probit of
      the selection indicator on `x_select`, then least squares of `y`
      on `x` and the inverse Mills ratio from the probit, using the
      selected rows.
    - `"mle"`, maximum likelihood of both equations together, started
      from the two-step estimates. In small samples the likelihood can
      have more than one maximum; `fit()` returns the one reached from
      the two-step estimates, which is not guaranteed to be the
      highest.

    Args:
        data: A polars DataFrame with all rows, both selected and not
            selected.
        y: Column name of the outcome. It must have a value on every
            selected row and be null on every other row (`NaN` is not
            null).
        x: List of column names of the explanatory variables of the
            outcome equation. They must have values on the selected
            rows; on the other rows they may be null, unless the column
            is also in `x_select`.
        selected: Column name of the selection indicator: a `Boolean`
            column, or a numeric column of 0 and 1. No nulls.
        x_select: List of column names of the explanatory variables of
            the selection equation. List every one of them, including
            those shared with `x`. At least one must not be in `x`
            (the exclusion restriction). No nulls.
        options: Estimation options. Defaults to `HeckmanOptions()`
            (two-step, classical standard errors, with intercept,
            confidence_level=0.95) when omitted. `include_intercept`
            applies to both equations.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import Heckman
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [
        ...             None, 2.6, 1.9, None, 3.9, None,
        ...             3.2, 4.9, None, 4.1, None, 6.6,
        ...         ],
        ...         "x1": [
        ...             0.5, 1.0, 1.5, 2.0, 2.5, 3.0,
        ...             3.5, 4.0, 4.5, 5.0, 5.5, 6.0,
        ...         ],
        ...         "z1": [
        ...             0.2, 1.4, 1.1, 0.9, 1.6, 0.3,
        ...             1.2, 0.4, 0.8, 1.8, 0.1, 1.0,
        ...         ],
        ...     }
        ... ).with_columns(s=pl.col("y").is_not_null())
        >>> result = Heckman(
        ...     df, y="y", x=["x1"], selected="s", x_select=["x1", "z1"]
        ... ).fit()
        >>> list(result.params)
        ['outcome', 'selection', 'auxiliary']
        >>> result.n_obs, result.n_selected
        (12, 7)
        >>> round(result.params["outcome"]["x1"], 3)
        0.741
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        selected: str,
        x_select: list[str],
        *,
        options: HeckmanOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._selected = selected
        self._x_select = x_select
        self._options = options if options is not None else HeckmanOptions()

    def fit(self) -> HeckmanResults:
        """Estimate the model.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` is a string instead of a list of column names). A
                builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid: a column
                is missing; `x` or `x_select` is empty; `x_select` has
                no column that is not also in `x`
                (`EXCLUSION_RESTRICTION_MISSING`); `y` or an `x` column
                is null on a selected row, or `y` is not null on a row
                that is not selected; `selected`, `x_select` or
                `cluster` has a null; a column contains NaN or infinity;
                `selected` has a value other than 0 and 1
                (`OUTCOME_NOT_BINARY`), or the same value on every row
                (`SELECTION_INDICATOR_CONSTANT`); `y` has the same
                value on every selected row while
                `include_intercept=True` (`OUTCOME_CONSTANT`); there are
                too few selected rows, observations or clusters;
                `confidence_level` is out of range; or an
                `estimator`/`cov_type`/`solver` string is unknown, etc.
                A subclass of `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. a singular design matrix, a perfect
                fit of the outcome equation, non-convergence,
                separation in the selection equation, or a failed line
                search of `"bfgs"` or `"lbfgs"`, `LINE_SEARCH_FAILED`).
                With `estimator="mle"` also an estimate of `rho` that
                runs to -1 or 1 (`SELECTION_CORRELATION_AT_BOUND`). A
                subclass of `RuntimeError`.

        An error raised while one of the two equations is checked or
        estimated (of either class) says which in its
        `params["stage"]`: `"SELECTION_EQUATION"` or
        `"OUTCOME_EQUATION"`. Errors about an input column, such as a
        null in `x_select`, have no `stage` and name the column and the
        argument instead.
        """
        raw = _lib.fit_heckman(
            self._data,
            self._y,
            self._x,
            self._selected,
            self._x_select,
            self._options,
        )
        return HeckmanResults(raw)


class HeckmanResults:
    """Heckman estimation results.

    Coefficient-level properties (`params`, `std_errors`, etc.) are
    nested dictionaries: first by equation, then by coefficient name.
    The outer keys are `"outcome"` (the coefficients of `x`),
    `"selection"` (those of `x_select`) and `"auxiliary"`. The entries
    of `"auxiliary"` depend on the estimator: `"inverse_mills_ratio"`,
    the coefficient of the inverse Mills ratio (`ρσ`), for
    `"two_step"`; `"rho"` and `"sigma"` for `"mle"`. A coefficient is
    read as `result.params["outcome"]["x1"]`. Use `params_table()` for a
    row-oriented listing (a list of dicts), for example for a JSON
    response.

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and a short table of the coefficients and
    their standard errors by equation. Its layout may change between
    versions, so read the fields listed below or use `params_table()`
    rather than parsing it.

    Fields by purpose:

    - Coefficients: `params`, `std_errors`, `test_stats`, `p_values`,
      `conf_int`; the coefficient names by equation: `param_names`.
    - Covariance of the coefficients: `cov_params`,
      `cov_params_rank_deficient`.
    - Which distribution the tests use: `stat_dist` (always
      `"normal"`), `stat_df`.
    - Errors of the two equations: `sigma`, `rho`, `rho_truncated`.
    - Test of no selection bias: `selection_bias_statistic`,
      `selection_bias_p_value`.
    - Overall Wald test of the outcome equation: `wald_statistic`,
      `wald_p_value`, `wald_df`, `wald_dist`.
    - Fit (`None` for the two-step estimator): `log_likelihood`,
      `aic`, `bic`.
    - Optimizer (of the selection probit, or of the joint likelihood
      with `"mle"`): `solver`, `converged`, `n_iter`.
    - Sample and model size: `n_obs`, `n_selected`, `df_model`,
      `df_resid`, `dep_var_name`, `selected_name`.
    - Settings echoed back: `estimator`, `cov_type`, `n_clusters`.
    - Methods: `predict()`, `augment()` (both take a `target`),
      `pred_table()`, `marginal_effects()`, `marginal_effects_cov()`
      (both take a `target`), `params_table()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `Heckman.fit()`.
    """

    def __init__(self, raw: _lib.HeckmanResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return equation_results_repr(
            type(self).__name__, self._raw, self._equation_names()
        )

    def _equation_names(self) -> dict[str, list[str]]:
        """Coefficient names by equation, in the order of the values."""
        return {
            "outcome": self._raw.outcome_param_names,
            "selection": self._raw.selection_param_names,
            "auxiliary": list(_AUXILIARY_NAMES[self._raw.estimator]),
        }

    def _nested(self, values: list[float]) -> dict[str, dict[str, float]]:
        return by_equation_param(self._equation_names(), values)

    @property
    def param_names(self) -> dict[str, list[str]]:
        """Coefficient names by equation: `"outcome"`, `"selection"`
        and `"auxiliary"`. In the first two, `"const"` comes first when
        `include_intercept=True`, then the columns in the order
        given."""
        return self._equation_names()

    @property
    def dep_var_name(self) -> str:
        """Column name of the outcome."""
        return self._raw.dep_var_name

    @property
    def selected_name(self) -> str:
        """Column name of the selection indicator."""
        return self._raw.selected_name

    @property
    def params(self) -> dict[str, dict[str, float]]:
        """Equation, then coefficient name, to estimate.

        `params["outcome"]` are the effects on the mean of the outcome
        in the whole population, `x'β`; `params["selection"]` are
        probit coefficients; and `params["auxiliary"]` holds
        `"inverse_mills_ratio"` (`ρσ`) for the two-step estimator, or
        `"rho"` and `"sigma"` for maximum likelihood.
        """
        return self._nested(self._raw.params)

    @property
    def std_errors(self) -> dict[str, dict[str, float]]:
        """Equation, then coefficient name, to standard error.

        With the two-step estimator, the standard errors of the outcome
        equation account for the selection probit being estimated first
        (see `HeckmanOptions.cov_type`); maximum likelihood estimates
        all parameters together. With `"hc1"` and `"cluster"`, the
        small-sample correction uses all rows and the parameters of
        both equations, so the standard errors of the two-step
        selection equation differ slightly from those of `Probit` on the
        same data.
        """
        return self._nested(self._raw.std_errors)

    @property
    def cov_params(
        self,
    ) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
        """Covariance matrix of the coefficients, as nested dicts.

        Computed with the `cov_type` of the options. The covariance of
        the coefficient of `x1` in the outcome equation and that of
        `z1` in the selection equation is
        `cov_params["outcome"]["x1"]["selection"]["z1"]`, and the
        standard error `std_errors["outcome"]["x1"]` is the square root
        of `cov_params["outcome"]["x1"]["outcome"]["x1"]`. The keys
        follow the order of `params` on both sides.

        The matrix is symmetric up to rounding error, so compare entries
        with a tolerance rather than with `==`.
        """
        return cov_params_by_equation_param(
            self._equation_names(), self._raw.cov_params
        )

    @property
    def cov_params_rank_deficient(self) -> bool:
        """Whether `cov_params` is rank-deficient because of too few clusters.

        `True` with `cov_type="cluster"` when the upper bound on the rank of
        `cov_params` is below the number of parameters `p` (both equations and
        the auxiliary parameters). With `G` clusters the bound is `G - 1` when
        `converged` is `True` and `G` otherwise. The standard errors can all be
        positive while some linear combinations of the parameters have an
        estimated variance of zero, so a Wald test or delta method built from
        `cov_params` can silently use one of them. `repr()` adds a line that
        states the bound.

        A converged fit is close to the maximum but not exactly there: with
        a `tol` looser than the default, `cov_params` can have full rank
        although this is `True`.

        `False` does not guarantee full rank: a dummy that is non-zero in
        one cluster only, for example, also loses rank. Standard errors are
        unreliable with few clusters even when this is `False`.
        """
        return self._raw.cov_params_rank_deficient

    @property
    def test_stats(self) -> dict[str, dict[str, float]]:
        """Equation, then coefficient name, to z-statistic."""
        return self._nested(self._raw.test_stats)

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
    def p_values(self) -> dict[str, dict[str, float]]:
        """Equation, then coefficient name, to two-sided p-value."""
        return self._nested(self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, dict[str, tuple[float, float]]]:
        """Equation, then coefficient name, to confidence interval
        `(lower, upper)`."""
        return by_equation_param(
            self._equation_names(),
            list(zip(self._raw.conf_lower, self._raw.conf_upper)),
        )

    @property
    def sigma(self) -> float:
        """Standard deviation of the error of the outcome equation. The
        two-step estimator gives no standard error for it; with
        `"mle"`, it is `params["auxiliary"]["sigma"]`, with the standard
        error `std_errors["auxiliary"]["sigma"]`."""
        return self._raw.sigma

    @property
    def rho(self) -> float:
        """Correlation between the errors of the two equations, in
        `[-1, 1]`. The two-step estimator gives no standard error for
        it; with `"mle"`, it is `params["auxiliary"]["rho"]`, with the
        standard error `std_errors["auxiliary"]["rho"]`."""
        return self._raw.rho

    @property
    def rho_truncated(self) -> bool:
        """Whether the two-step estimate of `rho` fell outside
        `[-1, 1]`. It is then set to the bound it crossed, and `sigma`
        to the absolute value of the coefficient of the inverse Mills
        ratio, so that `rho * sigma` still equals that coefficient. The
        coefficients themselves do not change. Always `False` for
        maximum likelihood."""
        return self._raw.rho_truncated

    @property
    def selection_bias_statistic(self) -> float:
        """z-statistic of the test of no selection bias (`ρ = 0`).

        With the two-step estimator it is the test statistic of the
        coefficient of the inverse Mills ratio. With maximum likelihood
        it is the statistic of a Wald test of `atanh(ρ) = 0`, so it
        differs from the one in the `"rho"` row of `test_stats`."""
        return self._raw.selection_bias_statistic

    @property
    def selection_bias_p_value(self) -> float:
        """Two-sided p-value of `selection_bias_statistic`."""
        return self._raw.selection_bias_p_value

    @property
    def wald_statistic(self) -> float:
        """Wald test statistic that all slope coefficients of the
        outcome equation are zero. The intercept, the auxiliary
        parameters and the selection equation are not part of the test.
        Computed with the `cov_type` of the options."""
        return self._raw.wald_statistic

    @property
    def wald_p_value(self) -> float:
        """P-value of the Wald test (chi-squared distribution with
        `wald_df` degrees of freedom)."""
        return self._raw.wald_p_value

    @property
    def wald_dist(self) -> Literal["chi2"]:
        """Distribution of `wald_statistic`: always `"chi2"`
        (chi-squared)."""
        return self._raw.wald_dist

    @property
    def wald_df(self) -> int:
        """Degrees of freedom of the Wald test: `df_model`."""
        return self._raw.wald_df

    @property
    def log_likelihood(self) -> float | None:
        """Log-likelihood of both equations. `None` for the two-step
        estimator, which has no likelihood."""
        return self._raw.log_likelihood

    @property
    def aic(self) -> float | None:
        """Akaike information criterion, counting `rho` and `sigma` as
        parameters. `None` for the two-step estimator."""
        return self._raw.aic

    @property
    def bic(self) -> float | None:
        """Bayesian information criterion, with `n_obs` as the sample
        size. `None` for the two-step estimator."""
        return self._raw.bic

    @property
    def n_obs(self) -> int:
        """Number of rows, including the ones not selected."""
        return self._raw.n_obs

    @property
    def n_selected(self) -> int:
        """Number of selected rows."""
        return self._raw.n_selected

    @property
    def df_model(self) -> int:
        """Model degrees of freedom: the number of slope coefficients
        of the outcome equation."""
        return self._raw.df_model

    @property
    def df_resid(self) -> int | None:
        """`n_obs` minus the number of parameters, for maximum
        likelihood. `None` for the two-step estimator: its two steps use
        different numbers of rows and coefficients, so the model has no
        single value."""
        return self._raw.df_resid

    @property
    def converged(self) -> bool:
        """Whether the optimizer of the selection probit (`"two_step"`)
        or of the joint likelihood (`"mle"`) converged. With `"mle"`, a
        converged result is a local maximum of the likelihood, not
        necessarily the highest one. Always `True` when
        `raise_on_non_convergence` is `True`, because a failure raises an
        error instead. With `False`, it is `False` when the solver did not
        converge within `max_iter` iterations or stopped more than 0.01
        standard errors from the maximum; when separation was detected
        or the separation check could not be completed; and, for maximum
        likelihood, when the estimate of `rho` ran to -1 or 1 or the solver
        stopped at a point that is not a maximum (a saddle point)."""
        return self._raw.converged

    @property
    def n_iter(self) -> int:
        """Actual number of solver iterations of the optimizer that
        `converged` describes."""
        return self._raw.n_iter

    @property
    def estimator(self) -> Literal["two_step", "mle"]:
        """Estimator actually used."""
        return self._raw.estimator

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
        """Optimization solver actually used (normalized to
        lowercase)."""
        return self._raw.solver

    def params_table(self) -> list[dict[str, float | str]]:
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response. Same
        shape as `OLSResults.params_table()` with an `equation` key;
        `test_stat` is a z-statistic here (see `stat_dist`).

        Returns:
            A list of dictionaries, one per coefficient, ordered by
            equation (`"outcome"`, `"selection"`, `"auxiliary"`) and,
            within an equation, as in `param_names`. Keys are
            `param_name`, `equation`, `param`, `std_error`,
            `test_stat`, `p_value`, `conf_lower`, `conf_upper`.
        """
        return equation_params_table_rows(self._raw, self._equation_names())

    def predict(
        self,
        *,
        new_data: pl.DataFrame | None = None,
        target: str = "expected_latent",
    ) -> pl.Series:
        """Predicted values for `target`, on the training data or
        `new_data`.

        Args:
            new_data: New data to predict on. Must contain the columns
                that `target` uses, with the same names as at fit time
                (matched by name; column order does not matter), without
                nulls. The outcome and selection indicator are not
                needed. The intercept is added automatically. If `None`
                (default), returns the predicted values for every row of
                the training data, selected or not.
            target: Which quantity to predict. Case-insensitive.

                - `"expected_latent"` (default): `x'β`, the mean of the
                  outcome in the whole population. Uses `x`.
                - `"expected_selected"`: `x'β + ρσλ(z'γ)`, the mean of
                  the outcome given selection, where `λ` is the inverse
                  Mills ratio. Uses `x` and `x_select`.
                - `"prob_selected"`: `Φ(z'γ)`, the probability of
                  selection. Uses `x_select`.

        Returns:
            A `polars.Series` named `"predicted_<target>"` (the
            lowercased `target`, as `augment()` names its column), one
            value per row, in row order. On the training data, a value
            is null when a column that `target` uses is null on that row
            (possible for `x` on rows that are not selected).

        Raises:
            ValidationError: `target` is not one of the three known
                values, or `new_data` is missing a column that `target`
                uses, or such a column contains missing/NaN/infinite
                values. A subclass of `ValueError`.
        """
        return self._raw.predict(new_data, target)

    def augment(
        self,
        *,
        new_data: pl.DataFrame | None = None,
        target: str = "expected_latent",
    ) -> pl.DataFrame:
        """Source data with the predicted values appended as a column.

        Same `target`/`new_data` semantics as `predict()`, but returns
        a polars DataFrame (the training data, or `new_data` when
        given, plus a new `"predicted_<target>"` column) instead of a
        `polars.Series`. It exists to attach predictions back to their
        source rows.

        Args:
            new_data: Same as `predict()`. If `None` (default), returns
                the training data used in `fit()` with the predicted
                values appended.
            target: Same as `predict()`.

        Returns:
            A polars DataFrame: the source data's columns plus
            `"predicted_<target>"`, in the same row order as the source.

        Raises:
            ValidationError: Same as `predict()`, or the source data
                already has a column named `"predicted_<target>"`
                (which would otherwise be silently overwritten).
        """
        return self._raw.augment(new_data, target)

    def pred_table(self, *, threshold: float = 0.5) -> list[dict[str, float]]:
        """Classification (confusion) table of the selection equation.

        Counts all training rows by actual selection (0 or 1) and
        predicted selection. A row is predicted as selected when its
        probability of selection exceeds `threshold`. It has no
        `new_data` argument: it describes the training data only.

        Args:
            threshold: Probability threshold above which a row is
                classified as selected. Defaults to 0.5.

        Returns:
            A list of two dictionaries, one per actual class (0 then
            1). Keys are `actual`, `predicted_0`, `predicted_1`
            (row counts).
        """
        raw = self._raw.pred_table(threshold)
        return [
            {"actual": actual, "predicted_0": row[0], "predicted_1": row[1]}
            for actual, row in enumerate(raw)
        ]

    def marginal_effects(
        self,
        *,
        at: str = "overall",
        target: str = "expected_latent",
        confidence_level: float = 0.95,
    ) -> list[dict[str, float | str]]:
        """Marginal effects (`dy/dx`) with delta-method standard errors.

        The constant term (intercept) is excluded from the output.
        `confidence_level` is an argument of its own: it need not equal
        the `confidence_level` of the options used to fit the model.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`. Taken over
                all rows, selected or not. Case-insensitive.
            target: Which quantity's marginal effect to compute. Same
                three values as `predict()`. Case-insensitive. The rows
                depend on it: the columns of `x` for
                `"expected_latent"`, of `x_select` for
                `"prob_selected"`, and of either for
                `"expected_selected"` (those of `x` first, then those
                only in `x_select`). For `"expected_selected"`, a column
                in both has one row that adds its direct effect and its
                effect through selection.
            confidence_level: Confidence level for the confidence
                interval, in the range (0, 1). Defaults to 0.95.

        Returns:
            A list of dictionaries, one per explanatory variable. Keys
            are `param_name`, `effect`, `std_error`, `test_stat`,
            `p_value`, `conf_lower`, `conf_upper`. `test_stat` is always
            a z-statistic (normal distribution). Every column is treated
            as continuous (no discrete change for 0/1 columns).

        Raises:
            ValidationError: `at` or `target` is not a known value, or
                `confidence_level` is out of range. A subclass of
                `ValueError`.
        """
        raw = self._raw.marginal_effects(at, target, confidence_level)
        return marginal_effect_rows(raw)

    def marginal_effects_cov(
        self,
        *,
        at: str = "overall",
        target: str = "expected_latent",
    ) -> dict[str, dict[str, float]]:
        """Covariance matrix of the marginal effects.

        The delta-method covariance `J Sigma J'` of the effects returned
        by `marginal_effects()` for the same `at` and `target`, where
        `Sigma` is `cov_params` (so it follows the `cov_type` of the
        fit). Use it to test a combination of effects, such as the
        difference between two of them. It does not depend on a
        confidence level.

        Args:
            at: Same as `marginal_effects()`.
            target: Same as `marginal_effects()`.

        Returns:
            A dictionary of dictionaries: the covariance of the effects
            of `a` and `b` is `result["a"]["b"]`. Unlike `cov_params`,
            it is not nested by equation. The keys follow the
            `param_name` order of `marginal_effects()`, and the square
            roots of the diagonal are its `std_error` column.
            Floating-point rounding can make the matrix asymmetric at
            the 1e-16 level, so compare entries with a tolerance.

        Raises:
            ValidationError: `at` or `target` is not a known value. A
                subclass of `ValueError`.
        """
        names, rows = self._raw.marginal_effects_cov(at, target)
        return cov_params_by_param(names, rows)
