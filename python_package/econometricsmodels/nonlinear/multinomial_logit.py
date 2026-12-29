"""Python wrapper for MultinomialLogit (multinomial logistic regression).

A thin wrapper around `econometricsmodels._lib.fit_multinomial_logit`
(the Rust implementation). Validation and estimation happen on the Rust
side; this module only provides the Python-facing API shape for polars
DataFrames: a list of column names for `x` and an options object for
the estimation settings.

`MultinomialLogitOptions` is re-exported as-is from `_lib`. There is no
`summary()`: results are returned as structured data.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import MultinomialLogitOptions
from .._results_utils import (
    by_category_param,
    category_marginal_effect_rows,
    category_marginal_effects_cov_by_key,
    category_params_table_rows,
    cov_params_by_category_param,
    results_repr,
)

__all__ = [
    "MultinomialLogit",
    "MultinomialLogitOptions",
    "MultinomialLogitResults",
]


class MultinomialLogit:
    """Multinomial logistic regression estimator (multinomial logit).

    For an outcome with `J` unordered categories the model is
    `P(y = j | x) = exp(x'β_j) / Σ_l exp(x'β_l)`, with the coefficients
    of one category, the base category, fixed at zero. There is one set
    of coefficients for each of the other `J - 1` categories.

    Args:
        data: A polars DataFrame containing the dependent and
            independent variables.
        y: Column name of the dependent variable. Its values must be
            whole numbers that code the categories as consecutive
            integers (for example 0, 1, 2), from 3 to 10 categories.
            Any starting value is allowed, including negative codes.
            The order of the codes has no meaning. For two categories,
            use `Logit` or `Probit`.
        x: List of column names of the independent variables. The same
            columns enter the equation of every category.
        options: Estimation options. Defaults to
            `MultinomialLogitOptions()` (classical, Newton-Raphson,
            intercept, the smallest code as the base category) when
            omitted.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import MultinomialLogit
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [0, 1, 0, 2, 1, 0, 2, 1, 2, 0, 1, 2],
        ...         "x1": [
        ...             1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
        ...             7.0, 8.0, 9.0, 3.5, 4.5, 2.5,
        ...         ],
        ...     }
        ... )
        >>> result = MultinomialLogit(df, y="y", x=["x1"]).fit()
        >>> result.base_category
        0
        >>> list(result.params)
        ['1', '2']
        >>> round(result.params["1"]["x1"], 3)
        0.34
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x: list[str],
        *,
        options: MultinomialLogitOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x = x
        self._options = (
            options if options is not None else MultinomialLogitOptions()
        )

    def fit(self) -> MultinomialLogitResults:
        """Estimate the multinomial logit model by maximum likelihood.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x` is a string instead of a list of column names). A
                builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid: a
                column is missing or contains missing values or
                NaN/infinity; `y` has a value that is not a whole
                number, fewer than 3 or more than 10 categories, a gap
                between its codes, or the same value in every row
                (`OUTCOME_CONSTANT`); `base_category` is not a code in
                `y`; there are too few observations or clusters;
                `confidence_level` is out of range; or a
                `cov_type`/`solver` string is unknown, etc. A subclass of
                `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. a singular design, non-convergence,
                a singular Hessian/OPG matrix, or complete or
                quasi-complete separation of the outcome, for which
                no finite maximum likelihood estimate exists). A
                subclass of `RuntimeError`.
        """
        raw = _lib.fit_multinomial_logit(
            self._data, self._y, self._x, self._options
        )
        return MultinomialLogitResults(raw)


class MultinomialLogitResults:
    """MultinomialLogit estimation results.

    Coefficient-level properties (`params`, `std_errors`, etc.) are
    nested dictionaries: first by category, then by coefficient name. The
    outer keys are the outcome codes as strings (`str(code)`, as in
    `predict()`) of every category except the base category, in
    increasing order of the codes. The inner keys are `param_names`,
    which are the same for every category. A coefficient is read as
    `result.params["2"]["x1"]`. Use `params_table()` for a row-oriented
    listing (a list of dicts), for example for a JSON response.

    Printing a result shows a header line (the dependent variable,
    `n_obs` and `cov_type`) and a short table of the coefficients and
    their standard errors by category. Its layout may change between
    versions, so read the fields listed below or use `params_table()`
    rather than parsing it.

    Fields by purpose:

    - Coefficients: `params`, `std_errors`, `test_stats`, `p_values`,
      `conf_int`; the coefficient names
      within one category: `param_names`.
    - Outcome categories: `categories`, `base_category`.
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
    - Methods: `predict()` (probabilities of every category),
      `augment()`, `pred_table()`, `marginal_effects()`,
      `marginal_effects_cov()`, `params_table()`.

    Note:
        Users normally do not construct this directly; it is returned
        by `MultinomialLogit.fit()`.
    """

    def __init__(self, raw: _lib.MultinomialLogitResult) -> None:
        self._raw = raw

    def __repr__(self) -> str:
        return results_repr(
            type(self).__name__,
            self._raw,
            category_codes=self._equation_codes(),
        )

    def _equation_codes(self) -> list[int]:
        """Codes of the categories that have coefficients."""
        base = self._raw.base_category
        return [code for code in self._raw.categories if code != base]

    def _nested(self, values: list[float]) -> dict[str, dict[str, float]]:
        return by_category_param(
            self._equation_codes(), self._raw.param_names, values
        )

    @property
    def param_names(self) -> list[str]:
        """Names of the coefficients of one category, the same for
        every category: `"const"` when an intercept is included, then
        the columns of `x` in the order given."""
        return self._raw.param_names

    @property
    def categories(self) -> list[int]:
        """The outcome codes, in increasing order, including the base
        category."""
        return self._raw.categories

    @property
    def base_category(self) -> int:
        """The outcome code of the base category, whose coefficients are
        zero and therefore not listed in `params`."""
        return self._raw.base_category

    @property
    def dep_var_name(self) -> str:
        """Column name of the dependent variable."""
        return self._raw.dep_var_name

    @property
    def params(self) -> dict[str, dict[str, float]]:
        """Category, then coefficient name, to estimate.

        The coefficient of `x_m` in category `j` is the change in
        `ln(P(y = j) / P(y = base_category))` for a one-unit change in
        `x_m`.
        """
        return self._nested(self._raw.params)

    @property
    def std_errors(self) -> dict[str, dict[str, float]]:
        """Category, then coefficient name, to standard error."""
        return self._nested(self._raw.std_errors)

    @property
    def cov_params(
        self,
    ) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
        """Covariance matrix of the coefficients, as nested dicts.

        Computed with the `cov_type` of the options. The covariance of
        the coefficient of `x1` in category `1` and that of `x2` in
        category `2` is `cov_params["1"]["x1"]["2"]["x2"]`, and the
        standard error `std_errors["1"]["x1"]` is the square root of
        `cov_params["1"]["x1"]["1"]["x1"]`. The keys follow the order of
        `params` on both sides.

        The matrix is symmetric up to rounding error, so compare entries
        with a tolerance rather than with `==`.
        """
        return cov_params_by_category_param(
            self._equation_codes(),
            self._raw.param_names,
            self._raw.cov_params,
        )

    @property
    def cov_params_rank_deficient(self) -> bool:
        """Whether `cov_params` is rank-deficient because of too few clusters.

        `True` with `cov_type="cluster"` when the upper bound on the rank of
        `cov_params` is below the number of parameters `p` (over every
        category). With `G` clusters the bound is `G - 1` when `converged` is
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
    def test_stats(self) -> dict[str, dict[str, float]]:
        """Category, then coefficient name, to z-statistic.

        MultinomialLogit uses a z-test (standard normal), not a t-test.
        """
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
        """Category, then coefficient name, to two-sided p-value."""
        return self._nested(self._raw.p_values)

    @property
    def conf_int(self) -> dict[str, dict[str, tuple[float, float]]]:
        """Category, then coefficient name, to confidence interval
        `(lower, upper)`."""
        return by_category_param(
            self._equation_codes(),
            self._raw.param_names,
            list(zip(self._raw.conf_lower, self._raw.conf_upper)),
        )

    @property
    def log_likelihood(self) -> float:
        """Log-likelihood at the fitted coefficients."""
        return self._raw.log_likelihood

    @property
    def log_likelihood_null(self) -> float:
        """Log-likelihood of the intercept-only model, which predicts
        every category with its share in the sample. It is the same
        with `include_intercept=False`, where it is a restricted version
        of the fitted model only if the columns of `x` can form a
        constant."""
        return self._raw.log_likelihood_null

    @property
    def lr_statistic(self) -> float:
        """Likelihood-ratio test statistic (overall significance of the
        slope coefficients), comparing the fitted model with the
        intercept-only model. With `include_intercept=False` the two
        models are nested only if the columns of `x` can form a constant;
        otherwise the statistic can be negative."""
        return self._raw.lr_statistic

    @property
    def lr_p_value(self) -> float:
        """P-value of the likelihood-ratio test (chi-squared
        distribution with `lr_df` degrees of freedom). NaN when `lr_df`
        is `None`."""
        return self._raw.lr_p_value

    @property
    def lr_df(self) -> int | None:
        """Degrees of freedom of the chi-squared likelihood-ratio test:
        `df_model`, or `None` when that is 0 (one column in `x` and
        `include_intercept=False`)."""
        return self._raw.lr_df

    @property
    def pseudo_r_squared(self) -> float:
        """McFadden pseudo R-squared, relative to the intercept-only
        model."""
        return self._raw.pseudo_r_squared

    @property
    def aic(self) -> float:
        """Akaike Information Criterion (AIC), counting the
        coefficients of all categories."""
        return self._raw.aic

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion (BIC), counting the
        coefficients of all categories."""
        return self._raw.bic

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self._raw.n_obs

    @property
    def df_model(self) -> int:
        """Model degrees of freedom: `(J - 1) * (k - 1)`, where `J` is
        the number of categories and `k` the number of coefficients of
        one category."""
        return self._raw.df_model

    @property
    def df_resid(self) -> int:
        """Residual degrees of freedom: `n_obs - (J - 1) * k`."""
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

    def params_table(self) -> list[dict[str, float | int | str]]:
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response. Same
        shape as `OLSResults.params_table()` with a `category` key, and
        one row per category (except the base category) and
        coefficient; `test_stat` is a z-statistic here (see
        `stat_dist`).

        Returns:
            A list of dictionaries, ordered by category and, within a
            category, by `param_names`. Keys are `param_name`,
            `category` (the outcome code), `param`, `std_error`,
            `test_stat`, `p_value`, `conf_lower`, `conf_upper`.
        """
        return category_params_table_rows(self._raw, self._equation_codes())

    def predict(
        self, *, new_data: pl.DataFrame | None = None
    ) -> dict[str, pl.Series]:
        """Predicted probability of every category.

        Note:
            Returns probabilities, not a predicted category. For each
            observation the probabilities of the categories sum to 1.
            To classify each observation, take the category with the
            highest probability yourself; `pred_table()` gives only
            the counts of this classification, for the training data. `pl.DataFrame(result.predict())`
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
            A dictionary with one entry per category, including the
            base category, in the order of `categories`. The key is the
            outcome code as a string (`str(code)`, such as `"1"`) and
            the value is a `polars.Series` named
            `"predicted_probability_<code>"` of the probability of that
            category for each observation, in row order.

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
        predictions back to their source rows.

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

    def pred_table(self) -> list[dict[str, float]]:
        """Classification (confusion) table.

        Counts the training observations by actual category and
        predicted category. The predicted category is the one with the
        highest predicted probability (ties go to the lower code).
        Unlike `predict()`, it has no `new_data` argument: it describes
        the training data only.

        Note:
            Classifying by the highest probability rarely predicts
            small categories (those with a small share of the sample),
            so some columns can be all zeros even when the model fits
            well.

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
        `j` is `dP(y = j)/dx_m`, with delta-method standard errors.
        It is given for every category, including the base category,
        and does not depend on which category is the base. For each
        column, the effects sum to zero over the categories. An effect
        can differ in sign from the coefficient of the same column and
        category, which is measured relative to the base category.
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
            always a z-statistic (normal distribution). The intercept
            has no row. Every column is treated as continuous (no
            discrete change for 0/1 columns).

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
        by `marginal_effects()` for the same `at`, where `Sigma` is the
        covariance of the coefficients of every category except the base
        category (`cov_params`, so it follows the `cov_type` of the
        fit). It includes the
        covariance between effects on different categories and on
        different columns of `x`. Use it to test a combination of
        effects, such as the difference between the effects of one
        column on two categories. It does not depend on a confidence
        level.

        Args:
            at: The representative point at which to evaluate the
                marginal effects. One of `"overall"` (default, average
                marginal effects), `"mean"`, or `"median"`.
                Case-insensitive.

        Returns:
            A dictionary of dictionaries with one key per (column of
            `x`, category) written `"name[code]"`: `"x1[2]"` is the
            effect of `x1` on the probability of category `2`, and the
            covariance of `"a[2]"` and `"b[3]"` is
            `result["a[2]"]["b[3]"]`. Unlike `cov_params`, it is not
            nested by category first. The keys follow the row order of
            `marginal_effects()`, and the square roots of the diagonal
            are its `std_error` column. Floating-point rounding can make
            the matrix asymmetric at the 1e-16 level, so compare entries
            with a tolerance.

        Note:
            The matrix is singular because the effects of a column sum
            to zero over the categories, so do not invert it, for
            example to build a joint test of all effects. Drop one
            category per column first. Variances of contrasts, such as
            `"x1[2]"` minus `"x1[3]"`, are valid.

        Raises:
            ValidationError: `at` is not one of `"overall"`, `"mean"`,
                `"median"`. A subclass of `ValueError`.
        """
        names, categories, rows = self._raw.marginal_effects_cov(at)
        return category_marginal_effects_cov_by_key(names, categories, rows)
