"""Python wrapper for IV (instrumental variables: 2SLS, GMM, k-class).

A thin wrapper around `econometricsmodels._lib.fit_iv` (the Rust
implementation). Validation and estimation happen on the Rust side; this
module only provides the Python-facing API shape for polars DataFrames:
lists of column names for `x_exog`, `x_endog` and `instruments`, and an
options object for the estimation settings.

`IVOptions` is re-exported as-is from `_lib`. `IVOptions.estimator`
selects `"2sls"` (default), `"gmm"`, `"liml"` or `"kclass"`; a single
`IV`/`IVResults` pair serves all of them. There is no `summary()`: results
are returned as structured data.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from .. import _lib
from .._lib import IVOptions
from .._results_utils import (
    by_param,
    c_statistic_result,
    conf_int_by_param,
    cov_params_by_param,
    cragg_donald_result,
    effective_f_result,
    kleibergen_paap_result,
    params_table_rows,
    results_repr,
    without_keys,
)
from ..diagnostics import (
    CraggDonaldResult,
    CStatisticResult,
    EffectiveFResult,
    KleibergenPaapResult,
)
from ..linear.ols import OLSResults
from ..linear.wls import WLSResults

__all__ = ["IV", "IVOptions", "IVResults"]


class IV:
    """Instrumental variables estimator (2SLS, GMM, LIML and k-class).

    Estimates a linear model for `y` whose regressors are `x_exog` and
    `x_endog`. A constant is added to the exogenous regressors unless
    `include_intercept=False`. The excluded instruments are variables
    that are not in the model for `y`, are correlated with the
    endogenous variables and are uncorrelated with the error.

    Args:
        data: A polars DataFrame containing the dependent variable,
            exogenous/endogenous independent variables, and instrument
            columns.
        y: Column name of the dependent variable.
        x_exog: List of column names of the exogenous independent
            variables. May be empty.
        x_endog: List of column names of the endogenous independent
            variables.
        instruments: List of column names of the excluded instruments.
            No column may appear in more than one of `y`, `x_exog`,
            `x_endog` and `instruments`.
        options: Estimation options. Defaults to `IVOptions()`
            (`estimator="2sls"`, classical, with intercept,
            confidence_level=0.95) when omitted. `IVOptions.weight`
            names a column of analytic weights (not for
            `estimator="gmm"`). It must differ from `y`; it may also be one of
            `x_exog`,
            `x_endog` or `instruments`.

    Examples:
        >>> import polars as pl
        >>> from econometricsmodels import IV
        >>> df = pl.DataFrame(
        ...     {
        ...         "y": [1.0, 2.5, 2.0, 4.5, 5.0, 5.5],
        ...         "endog1": [1.0, 2.0, 3.0, 3.5, 5.0, 6.0],
        ...         "z1": [1.0, 1.5, 3.5, 3.0, 5.5, 5.0],
        ...     }
        ... )
        >>> result = IV(
        ...     df, y="y", x_exog=[], x_endog=["endog1"], instruments=["z1"]
        ... ).fit()
        >>> round(result.params["endog1"], 3)
        0.858
    """

    def __init__(
        self,
        data: pl.DataFrame,
        y: str,
        x_exog: list[str],
        x_endog: list[str],
        instruments: list[str],
        *,
        options: IVOptions | None = None,
    ) -> None:
        self._data = data
        self._y = y
        self._x_exog = x_exog
        self._x_endog = x_endog
        self._instruments = instruments
        self._options = options if options is not None else IVOptions()

    def fit(self) -> IVResults:
        """Estimate the IV model.

        Returns:
            The estimation results.

        Raises:
            TypeError: An argument has the wrong type (for example
                `x_exog` is a string instead of a list of column names).
                A builtin exception, not a `ValidationError`.
            ValidationError: The input or options are invalid (a
                column is missing, contains missing values or
                NaN/infinity, `y`/`x_exog`/`x_endog`/`instruments`
                overlap, `x_endog` or `instruments` is empty,
                insufficient observations, `confidence_level` out of
                range, an unknown `cov_type` or (`estimator="gmm"` only)
                `gmm_type`/`gmm_weight_type` string, an option the
                chosen `estimator`/`gmm_type`/`cov_type` does not
                use (e.g. `cluster` without `cov_type="cluster"`,
                `gmm_max_iter` with a `gmm_type` other than
                `"iterated"` or `"cue"`, or `windmeijer=True` unless
                `estimator="gmm"`, `gmm_type="two_step"` and a robust,
                cluster or hac `gmm_weight_type`; also `windmeijer=True`
                with a `cov_type` that does not match that weight),
                `weight` being the same column as `y`,
                containing a value that is not finite or not strictly
                positive, or given with `estimator="gmm"`,
                `estimator="kclass"` without `kappa`, a `kappa` that is
                negative or not finite, a `fuller_alpha` that is not
                positive and finite, too few
                instruments for identification, or `y` constant with
                an intercept). A subclass of `ValueError`.
            ComputationError: A problem was detected during
                computation (e.g. a singular first- or second-stage
                design matrix, a perfect fit of the structural
                equation or of a first stage: residuals zero up to
                rounding, a `kappa` so large that the k-class matrix
                is not positive definite, or a `fuller_alpha` so large that
                `kappa` would be negative). A subclass of
                `RuntimeError`.
        """
        raw = _lib.fit_iv(
            self._data,
            self._y,
            self._x_exog,
            self._x_endog,
            self._instruments,
            self._options,
        )
        return IVResults(raw)


class IVResults:
    """IV estimation results.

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
    - Which distribution the tests use: `stat_dist` (`"normal"` for
      GMM, `"t"` otherwise), `stat_df`.
    - Overall Wald test: `wald_statistic`, `wald_p_value`,
      `wald_dist`, `wald_df_num`, `wald_df_denom`.
    - Weak instruments: `weak_instrument_f_statistics`,
      `weak_instrument_f_df_num`, `weak_instrument_f_df_denom`.
    - Overidentification (for 2SLS and LIML the Sargan statistic or a
      Hansen J statistic that follows `cov_type`, for GMM the Hansen J
      statistic, none for `estimator="kclass"`): `overid_test` (which one),
      `overid_statistic`,
      `overid_p_value`, `overid_df`.
    - Endogeneity (Wu-Hausman, every estimator): `wu_hausman_statistic`,
      `wu_hausman_p_value`, `wu_hausman_df_num`, `wu_hausman_df_denom`.
    - Fit: `r_squared`, `adj_r_squared`.
    - Estimator used: `estimator`, `kappa`, `gmm_type`,
      `gmm_weight_type`, `converged`, `n_iter`.
    - Sample and model size: `n_obs`, `df_model`, `df_resid`,
      `dep_var_name`.
    - Settings echoed back: `cov_type`, `windmeijer`,
      `hac_bandwidth_used`, `hac_kernel_used`, `n_clusters`,
      `cluster_used`.
    - Residuals: `residuals` (structural residuals, on the original
      scale when `IVOptions.weight` is given).
    - First stage: `first_stage` (one `OLSResults` per endogenous
      variable, or `WLSResults` when `IVOptions.weight` is given).
    - Methods: `augment()` (the data plus a `"residuals"` column),
      `params_table()`.
    - Weak-instrument diagnostics (methods, computed when called):
      `cragg_donald()`, `kleibergen_paap()`, `effective_f()`.
    - Exogeneity and instrument validity, for every estimator (method,
      computed when called): `c_stat()`. Unlike the Wu-Hausman test,
      which is a regression test, it is the difference of two Hansen J
      statistics, and it can test a subset of the endogenous variables
      or of the instruments.

    Note:
        Users normally do not construct this directly; it is returned
        by `IV.fit()`.
    """

    # 最初の参照で作る第一段階の結果（pickle・copyには含めない）。
    _first_stage: dict[str, OLSResults | WLSResults] | None = None

    def __init__(self, raw: _lib.IVResult) -> None:
        self._raw = raw

    def __getstate__(self) -> dict[str, object]:
        # 参照のキャッシュはpickle・copyに含めない（`_raw`から作り直せる）。
        return without_keys(self.__dict__, ("_first_stage",))

    def __setstate__(self, state: dict[str, object]) -> None:
        # キャッシュを状態に含む版（`theta_*`が`dict`）のpickleは、ここで捨てて作り直す。
        self.__dict__.update(without_keys(state, ("_first_stage",)))

    def __repr__(self) -> str:
        return results_repr(type(self).__name__, self._raw)

    @property
    def param_names(self) -> list[str]:
        """List of coefficient names (`"const"` first when
        `include_intercept=True`)."""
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

        `True` with `cov_type="cluster"` when the upper bound on the rank of
        `cov_params` is below the number of coefficients `p`. With `G` clusters
        the bound is `G - 1`, except that it is `G` for `estimator="liml"` or
        `"kclass"` with a kappa other than 1 and for an over-identified GMM
        with `gmm_type="cue"`. `repr()` adds a line that states the bound.
        `fit()` does not require more clusters than slope coefficients for the
        first stages, which have their own flag (`first_stage`).

        `False` does not guarantee full rank: a dummy that is non-zero in
        one cluster only, for example, also loses rank. Standard errors are
        unreliable with few clusters even when this is `False`.
        """
        return self._raw.cov_params_rank_deficient

    @property
    def test_stats(self) -> dict[str, float]:
        """Coefficient name to test statistic.

        z-statistic for `estimator="gmm"`, t-statistic otherwise;
        `stat_dist` tells which.
        """
        return by_param(self._raw.param_names, self._raw.test_stats)

    @property
    def stat_dist(self) -> Literal["t", "normal"]:
        """Distribution of `test_stats`: `"normal"` for
        `estimator="gmm"`, `"t"` otherwise."""
        return self._raw.stat_dist

    @property
    def stat_df(self) -> int | None:
        """Degrees of freedom of the t distribution behind `test_stats`,
        or `None` when `stat_dist` is `"normal"`. May differ from
        `df_resid` (e.g. cluster-robust inference uses `G - 1`), so use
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
        """Structural residuals (in observation order, `y - Xβ̂`, using
        the actual endogenous variables rather than their first-stage
        fitted values).

        A `polars.Series` named `residuals`. With `IVOptions.weight`
        they are on the original scale, not multiplied by the square
        root of the weight.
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
        """Residual degrees of freedom: `n - k`, where `k` is the number
        of coefficients, including the constant if there is one."""
        return self._raw.df_resid

    @property
    def df_model(self) -> int:
        """Model degrees of freedom: the number of coefficients without
        the constant."""
        return self._raw.df_model

    @property
    def converged(self) -> bool:
        """Whether the estimation converged.

        Only `gmm_type="iterated"` and `"cue"` can fail to converge. The
        value is always `True` for `"one_step"`, `"two_step"` and the
        estimators other than GMM, which do not iterate, and also for `"cue"`
        with an
        exactly identified model, where no optimization is run.
        """
        return self._raw.converged

    @property
    def n_iter(self) -> int:
        """Number of estimations run, counting the initial one: `1` for
        `estimator="2sls"`, `"liml"`, `"kclass"` and `gmm_type="one_step"`, `2`
        for
        `"two_step"`, and at most `gmm_max_iter` for `"iterated"`. For
        `"cue"` it is the number of optimizer iterations (`2` when
        exactly identified)."""
        return self._raw.n_iter

    @property
    def cov_type(self) -> str:
        """Standard error type actually used (normalized to lowercase)."""
        return self._raw.cov_type

    @property
    def windmeijer(self) -> bool:
        """Whether the Windmeijer (2005) correction was applied.

        When `True`, `cov_params` (and so the standard errors, test
        statistics, confidence intervals and the overall Wald test)
        has the correction. Always `False` unless `estimator="gmm"`. The
        coefficients and the Hansen J statistic are the same with and
        without it."""
        return self._raw.windmeijer

    @property
    def hac_bandwidth_used(self) -> float | None:
        """Bandwidth of the HAC kernel actually used: the explicit
        `hac_bandwidth` if given, otherwise the value chosen
        automatically, `floor(4 * (n / 100) ** (2 / 9))`. It is a
        `float` even when the value is a whole number. Set when
        `cov_type="hac"` or, for `estimator="gmm"` with `gmm_type`
        `"two_step"`, `"iterated"` or `"cue"`,
        `gmm_weight_type="hac"` (both share `hac_bandwidth`, so the
        value is the same); `None` otherwise."""
        return self._raw.hac_bandwidth_used

    @property
    def hac_kernel_used(self) -> str | None:
        """HAC kernel actually used: `"bartlett"` (also when
        `hac_kernel` was not given), `"parzen"` or `"qs"` (quadratic
        spectral). Set in the same cases as `hac_bandwidth_used`."""
        return self._raw.hac_kernel_used

    @property
    def n_clusters(self) -> int | None:
        """Number of clusters `G` actually used. Set when
        `cov_type="cluster"` (then `stat_df` is `G - 1` unless
        `estimator="gmm"`) or, for
        `estimator="gmm"` with `gmm_type` `"two_step"`, `"iterated"` or
        `"cue"`, `gmm_weight_type="cluster"` (both share `cluster`, so the
        value is the same); `None` otherwise."""
        return self._raw.n_clusters

    @property
    def cluster_used(self) -> str | None:
        """Name of the cluster column actually used (the `cluster`
        option). Set under the same condition as `n_clusters`; `None`
        otherwise."""
        return self._raw.cluster_used

    @property
    def estimator(self) -> Literal["2sls", "gmm", "liml", "kclass"]:
        """Estimator actually used (normalized to lowercase): `"2sls"`,
        `"gmm"`, `"liml"` or `"kclass"`."""
        return self._raw.estimator

    @property
    def kappa(self) -> float | None:
        """The constant `kappa` of the k-class estimator that was used.

        For `estimator="liml"` the LIML value, which is at least 1; with
        `fuller_alpha`, that value minus `fuller_alpha / (n - l)`, where
        `n` is the number of observations and `l` the number of exogenous
        variables (including the constant) and excluded instruments. The
        LIML value is defined in Definitions: IV. For
        `estimator="kclass"` the given `kappa`. `None` for
        `estimator="2sls"` and `"gmm"`.
        """
        return self._raw.kappa

    @property
    def gmm_weight_type(
        self,
    ) -> Literal["classical", "robust", "hac", "cluster"] | None:
        """Weight matrix actually used for GMM point estimation
        (normalized to lowercase): `"classical"`, `"robust"`, `"hac"` or
        `"cluster"`. `None` unless `estimator="gmm"`, and for
        `gmm_type="one_step"`, which does not use a weight type."""
        return self._raw.gmm_weight_type

    @property
    def gmm_type(
        self,
    ) -> Literal["one_step", "two_step", "iterated", "cue"] | None:
        """GMM estimation type actually used (normalized to
        lowercase): `"one_step"`, `"two_step"`, `"iterated"` or `"cue"`. `None`
        unless `estimator="gmm"`."""
        return self._raw.gmm_type

    @property
    def r_squared(self) -> float:
        """Coefficient of determination (R²).

        With `IVOptions.weight`, the total sum of squares is the weighted
        one (around the weighted mean when there is a constant).
        """
        return self._raw.r_squared

    @property
    def adj_r_squared(self) -> float:
        """Degrees-of-freedom-adjusted R² (weighted like `r_squared`)."""
        return self._raw.adj_r_squared

    @property
    def wald_statistic(self) -> float:
        """Wald test statistic for all slope coefficients being zero.

        Unless `estimator="gmm"` this is the F-type statistic (the Wald
        statistic divided by the number of slope coefficients; the
        counterpart of `OLSResults.f_statistic`, a classical F-test when
        `cov_type="classical"`, a robust Wald test otherwise). For
        `estimator="gmm"` it is the undivided Wald statistic, which
        follows a chi-squared distribution. `wald_dist` tells which.
        """
        return self._raw.wald_statistic

    @property
    def wald_p_value(self) -> float:
        """P-value of `wald_statistic` (F or chi-squared, see
        `wald_dist`)."""
        return self._raw.wald_p_value

    @property
    def wald_dist(self) -> Literal["f", "chi2"]:
        """Distribution of `wald_statistic`: `"chi2"` (chi-squared) for
        `estimator="gmm"`, `"f"` (F distribution) otherwise."""
        return self._raw.wald_dist

    @property
    def wald_df_num(self) -> int | None:
        """Numerator degrees of freedom of `wald_statistic` (the number of
        slope coefficients; the only degrees of freedom for `"chi2"`).
        `None` when there are no slope coefficients."""
        return self._raw.wald_df_num

    @property
    def wald_df_denom(self) -> int | None:
        """Denominator degrees of freedom of `wald_statistic` for `"f"`
        (`df_resid`, or `G - 1` with cluster-robust inference). `None` for
        `"chi2"`."""
        return self._raw.wald_df_denom

    @property
    def weak_instrument_f_statistics(self) -> dict[str, float]:
        """Weak-instrument diagnostic: partial F-statistic for each
        endogenous variable, keyed by variable name in the order of
        `x_endog`.

        Tests the excluded instruments' joint significance after
        partialling out `x_exog`, always under the classical
        (homoskedastic) formula regardless of `cov_type`. Not the
        same as the plain F-statistic of the corresponding regression
        in `first_stage`, which includes `x_exog`'s contribution
        too. Computed the same way for every estimator.
        """
        return self._raw.weak_instrument_f_statistics

    @property
    def weak_instrument_f_df_num(self) -> int | None:
        """Numerator degrees of freedom of the weak-instrument F
        statistics (the number of excluded instruments; the same for
        every endogenous variable)."""
        return self._raw.weak_instrument_f_df_num

    @property
    def weak_instrument_f_df_denom(self) -> int | None:
        """Denominator degrees of freedom of the weak-instrument F
        statistics (residual degrees of freedom of the first-stage
        regressions; the same for every endogenous variable)."""
        return self._raw.weak_instrument_f_df_denom

    @property
    def overid_test(self) -> Literal["sargan", "hansen_j"] | None:
        """Which test `overid_statistic` holds.

        `"sargan"` or `"hansen_j"`, the formula used and not the value:
        with `estimator="gmm"` it is always `"hansen_j"`, even where the
        statistic equals the Sargan statistic (a classical weight or
        `gmm_type="one_step"`). With `estimator="2sls"` and `"liml"` it
        is `"sargan"` for `cov_type="classical"` and `"hansen_j"` for the
        other covariances.

        `None` exactly when `overid_statistic` is `None`.
        """
        return self._raw.overid_test

    @property
    def overid_statistic(self) -> float | None:
        """Overidentification test statistic.

        With `estimator="2sls"` it follows `cov_type`. For `"classical"`
        it is the Sargan statistic, which assumes homoskedastic errors.
        For the other covariances it is the Hansen J statistic with the
        weight matrix of that covariance, evaluated at the GMM estimate
        that uses this weight matrix. With `"hc0"` to `"hc3"` the four give
        the same value, because the weight matrix has no small-sample
        or leverage correction, as with `gmm_weight_type="robust"`.
        With `estimator="gmm"` it is the Hansen J statistic of the fit.
        With `estimator="liml"` it follows `cov_type` in the same way as
        for 2SLS, with the residuals of the LIML (or Fuller) estimate, and
        with `estimator="kclass"` it is always `None`.

        `None` when just identified (`len(instruments) ==
        len(x_endog)`, degrees of freedom 0). It is also `None` for
        2SLS and LIML when the weight matrix of the covariance is singular
        (the fit still succeeds). It is always the case with
        `cov_type="cluster"` when the number of clusters is smaller
        than the number of exogenous regressors (including the
        intercept) plus excluded instruments, and with
        `hac_kernel="qs"` when `1.2 * n / hac_bandwidth` does not
        exceed that number. It can also happen, rarely, for numerical
        reasons, for example with nearly collinear regressors.
        """
        return self._raw.overid_statistic

    @property
    def overid_p_value(self) -> float | None:
        """P-value of the overidentification test.

        `None` under the same conditions as `overid_statistic`.
        """
        return self._raw.overid_p_value

    @property
    def overid_df(self) -> int | None:
        """Degrees of freedom of the chi-squared overidentification test
        (`len(instruments) - len(x_endog)`). `None` under the same
        conditions as `overid_statistic`."""
        return self._raw.overid_df

    @property
    def wu_hausman_statistic(self) -> float | None:
        """Wu-Hausman endogeneity test statistic (regression-based).

        Adds the first-stage residuals to the structural equation and
        tests their joint significance (`linearmodels`'
        `wooldridge_regression` formulation), jointly over all
        endogenous variables. Unlike
        `weak_instrument_f_statistics`, this is always computed under
        the `cov_type` in `options`.

        It is computed with every estimator. It uses neither the
        second-stage coefficients nor the GMM weight, so for the same
        data and `cov_type` it has the same value with each of them.
        For a test based on Hansen J statistics, use `c_stat()`.

        `None` when the augmented regression cannot be estimated, which
        does not affect the other results. This happens when its design
        is singular, when it fits perfectly (the second-stage regressors
        and the first-stage residuals explain `y` exactly), when there
        are too few observations or clusters for the extra residual
        columns, or when the `"qs"` bandwidth is too large for the
        augmented regression.
        """
        return self._raw.wu_hausman_statistic

    @property
    def wu_hausman_df_num(self) -> int | None:
        """Numerator degrees of freedom of the Wu-Hausman F test (the
        number of endogenous variables). `None` under the same conditions
        as `wu_hausman_statistic`."""
        return self._raw.wu_hausman_df_num

    @property
    def wu_hausman_df_denom(self) -> int | None:
        """Denominator degrees of freedom of the Wu-Hausman F test.
        `None` under the same conditions as `wu_hausman_statistic`."""
        return self._raw.wu_hausman_df_denom

    @property
    def wu_hausman_p_value(self) -> float | None:
        """P-value of the Wu-Hausman test.

        `None` under the same conditions as `wu_hausman_statistic`.
        """
        return self._raw.wu_hausman_p_value

    def params_table(self) -> list[dict[str, float | str]]:
        """Row-oriented summary table of the coefficients.

        Shaped to be usable almost as-is in a REST API response (same
        policy as `OLSResults.params_table()`). Returned as `list[dict]`
        rather than a polars DataFrame, per the project's policy of
        not using DataFrames for the parameter table itself.

        Returns:
            A list of dictionaries, one per coefficient. Keys are
            `param_name`, `param`, `std_error`, `test_stat`, `p_value`,
            `conf_lower`, `conf_upper`.
        """
        return params_table_rows(self._raw)

    @property
    def first_stage(self) -> dict[str, OLSResults | WLSResults]:
        """Per-endogenous-variable first-stage regression results.

        Each first-stage regression is `x_endog[i] ~ x_exog +
        instruments`, estimated by plain OLS. Returns the existing
        `OLSResults` type rather than a new IV-specific type — the
        first stage is a genuine, valid OLS regression in its own
        right. The `f_statistic`/`f_p_value` of each regression include
        `x_exog`'s contribution and are **not** the weak-instrument
        partial F-statistic (`weak_instrument_f_statistics`).

        When `IVOptions.weight` is given, each regression is instead
        the WLS regression with the same weight, and the values are
        `WLSResults`: the R² and the log-likelihood are the
        weighted ones and `residuals` are on the original scale.

        Each result keeps the same copy of the data as `IVResults`
        (the copy that `fit()` made, not a new one), so `augment()`
        appends `predicted` and `residuals` to it, as for a regression
        fitted directly with `OLS` (or `WLS`).
        The post-estimation tests (for example `white_test()`) work as
        on a regression fitted directly with `OLS` (or with `WLS` and the
        same weight, for the `WLSResults` returned with
        `IVOptions.weight`). `predict(new_data=...)` needs only the
        regressor columns, not the weight.

        With `hac_kernel="qs"`, `f_statistic`, `f_p_value`, `f_df_num`
        and `f_df_denom` of a regression are `None` when the bandwidth is
        at least `1.2 * n` divided by its number of slope coefficients.

        With `cov_type="cluster"` and a number of clusters that is larger
        than the slope coefficients of the structural equation but not
        larger than those of a first-stage regression, the cluster-robust
        covariance of the first-stage slopes is singular and the overall
        F-test cannot be computed: that regression's `f_statistic`,
        `f_p_value`, `f_df_num` and `f_df_denom` are `None`. Its
        coefficients, standard errors and the weak-instrument F-statistic
        are unaffected (the latter is the classical nested F-test, not
        cluster-robust, so with few clusters it is not cluster-robust
        evidence of instrument relevance).

        A dictionary keyed by endogenous variable name, in the order of
        `x_endog`; the values are the first-stage `OLSResults`, or
        `WLSResults` when `IVOptions.weight` is given. The results are
        built on first access and the same objects are returned
        afterwards, in a new dictionary each time.
        """
        if self._first_stage is None:
            self._first_stage = {
                name: WLSResults(raw)
                if isinstance(raw, _lib.WLSResult)
                else OLSResults(raw)
                for name, raw in self._raw.first_stage.items()
            }
        return dict(self._first_stage)

    def cragg_donald(self) -> CraggDonaldResult:
        """Cragg-Donald statistic and Stock-Yogo critical values.

        The Cragg-Donald statistic measures the joint strength of the
        excluded instruments for all endogenous variables, assuming
        homoskedastic errors; it does not depend on `cov_type`. With one
        endogenous variable it equals the partial F-statistic in
        `weak_instrument_f_statistics`. The Stock-Yogo critical values are
        tabulated for a limited number of endogenous variables and
        excluded instruments (see `CraggDonaldResult`).

        The Stock-Yogo critical values are derived for independent,
        homoskedastic errors; with heteroskedastic, clustered or
        autocorrelated errors use `kleibergen_paap()` or `effective_f()`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the variables from the copy of the data
        kept at `fit()` and recomputes the statistic on every call.
        The statistic is the same for every estimator; it follows
        neither `cov_type` nor `gmm_weight_type`.

        Returns:
            A `CraggDonaldResult` with the statistic, the numbers of
            endogenous variables and excluded instruments, and the
            critical values (`None` where not tabulated, and for
            `estimator="liml"` and `"kclass"`, because the tables are
            for 2SLS).

        Raises:
            ComputationError: The statistic is undefined for these data,
                for example because the instruments are collinear with the
                exogenous variables or a first stage fits perfectly.
        """
        return cragg_donald_result(self._raw.cragg_donald())

    def kleibergen_paap(self) -> KleibergenPaapResult:
        """Kleibergen-Paap rk LM and rk Wald F statistics.

        Robust versions of the Cragg-Donald analysis. The covariance of
        the first-stage scores follows the `cov_type` (and `cluster`,
        `hac_bandwidth`, `hac_kernel`, `hac_time`) of the options passed
        to `fit()`, so with
        `cov_type="classical"` the rk Wald F equals the Cragg-Donald
        statistic. The rk LM statistic tests that the first stage is
        underidentified. The result has no critical values; for one
        endogenous variable use `effective_f()`.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the variables from the copy of the data
        kept at `fit()` and recomputes the statistic on every call.
        It works the same for every estimator. For GMM it follows
        `cov_type`, not `gmm_weight_type`.

        Returns:
            A `KleibergenPaapResult`. Either statistic is `None` when
            only the other is defined (the Wald F needs one more cluster
            than the LM).

        Raises:
            ComputationError: Neither statistic is defined for these
                data, for example because the instruments are collinear
                with the exogenous variables or the covariance of the
                scores is singular, or `hac_kernel="qs"` has a bandwidth
                of at least `1.2 * n / (len(instruments) - len(x_endog)
                + 1)`.
        """
        return kleibergen_paap_result(self._raw.kleibergen_paap())

    def effective_f(self, *, alpha: float = 0.05) -> EffectiveFResult:
        """Montiel Olea-Pflueger effective F statistic.

        A weak-instrument statistic for one endogenous variable that is
        valid under heteroskedasticity, clustering and autocorrelation.
        The covariance follows the `cov_type` (and `cluster`,
        `hac_bandwidth`, `hac_kernel`, `hac_time`) of the options passed
        to `fit()`; with
        `cov_type="classical"` it equals the Cragg-Donald statistic. With
        one or two excluded instruments, prefer the simplified critical
        values (see `EffectiveFResult`).

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the variables from the copy of the data
        kept at `fit()` and recomputes the statistic on every call.
        The statistic is the same for every estimator. For GMM it
        follows `cov_type`, not `gmm_weight_type`. The critical values
        concern the bias of 2SLS, so they are `None` for
        `estimator="liml"` and `"kclass"`.

        Args:
            alpha: Level of the critical values, strictly between 0 and
                1. Defaults to 0.05.

        Returns:
            An `EffectiveFResult` with the statistic and the critical
            values for the worst-case Nagar bias thresholds (`None` for
            `estimator="liml"` and `"kclass"`).

        Raises:
            TypeError: `alpha` is not a real number.
            ValidationError: `alpha` is not strictly between 0 and 1, or
                the model does not have exactly one endogenous variable.
            ComputationError: The statistic is undefined for these data,
                for example because the covariance of the scores is
                singular (too few clusters or observations, or a `"qs"`
                bandwidth of at least `1.2 * n / len(instruments)`).
        """
        return effective_f_result(self._raw.effective_f(alpha))

    def c_stat(
        self,
        *,
        variables: list[str] | None = None,
        instruments: list[str] | None = None,
    ) -> CStatisticResult:
        """C statistic (difference-in-Hansen test).

        Tests whether endogenous variables in `variables` are in fact
        exogenous, and whether excluded instruments in `instruments` are
        uncorrelated with the error. Pass `variables`, `instruments` or
        both.

        The model is estimated by two-step GMM with and without the tested
        moment conditions, and the statistic is the difference of the two
        Hansen J statistics. Under the null that the tested moment
        conditions are valid, it is chi-squared distributed. The test is
        conditional: the remaining instruments are taken as valid. Both J
        statistics use the same estimate of the covariance of the moment
        conditions, so the statistic is never negative.

        Where that covariance comes from depends on the fit:

        - `estimator="gmm"` with `gmm_type` `"two_step"`, `"iterated"` or
          `"cue"`: `gmm_weight_type` (grouped by `cluster` for the cluster
          weight, and using `hac_bandwidth`, `hac_kernel` and `hac_time`
          for the HAC weight).
        - `estimator="2sls"`, `"liml"` or `"kclass"`, and
          `gmm_type="one_step"`: the covariance of the same kind
          as `cov_type` (`"classical"`; `"hc0"` to `"hc3"` as a robust
          covariance; `"hac"`; `"cluster"`).

        For `gmm_type="two_step"` and `"iterated"` the statistic does not
        depend on `gmm_max_iter` or `gmm_tol`, and a model fitted with
        `gmm_type="one_step"` gets the two-step statistic. For
        `gmm_type="cue"` the statistic uses the CUE minimum with all
        instruments and the CUE minimum without the tested ones (capped at the
        value of the restricted objective at the full-model estimate, since
        the minimization is local), found with the same `gmm_max_iter` and
        `gmm_tol`; if either minimization does not converge, the statistic is
        undefined and the call raises an error. With the classical
        covariance (and two-step) it is a difference of Sargan statistics
        that share one error variance.

        This is a post-estimation diagnostic: it is never computed by
        `fit()`. It re-reads the variables from the copy of the data kept at
        `fit()` and estimates the model again on every call; it costs
        up to about as much as `fit()`.

        Args:
            variables: Names from `x_endog` whose exogeneity is tested.
                Defaults to `None` (no endogenous variable is tested). The
                names are reported in the order of `x_endog`, not the order
                given.
            instruments: Names from the excluded `instruments` whose
                orthogonality is tested. Defaults to `None` (no instrument
                is tested). At least as many instruments as endogenous
                variables must remain.

        Returns:
            A `CStatisticResult` with the statistic, p-value, degrees of
            freedom and the two J statistics.

        Raises:
            TypeError: `variables` or `instruments` is not a list of str.
            ValidationError: Neither argument is given, a list is empty or
                repeats a name, a name in `variables` is not in `x_endog`,
                a name in `instruments` is not among the excluded
                instruments, so many instruments are tested that fewer
                excluded instruments than endogenous variables remain, or
                the model was fitted with `IVOptions.weight` (the weight
                matrix is not defined for weighted data).
            ComputationError: The statistic is undefined for these data, for
                example because the instruments are collinear, or because
                there are fewer clusters than the columns of the full
                instrument set (the exogenous regressors, the tested
                endogenous variables and all excluded instruments), or
                only as many with `gmm_type="cue"`, or because, with a HAC
                weight (`gmm_weight_type="hac"` after `estimator="gmm"`,
                `cov_type="hac"` otherwise) and `hac_kernel="qs"`, the
                bandwidth is at least `1.2 * n` divided by that number of
                columns. Unlike
                `fit()`, which rejects too few clusters for the cluster
                weight of GMM (`gmm_weight_type="cluster"`) with a
                `ValidationError`, the diagnostic can only detect this
                while computing.
        """
        return c_statistic_result(self._raw.c_stat(variables, instruments))
