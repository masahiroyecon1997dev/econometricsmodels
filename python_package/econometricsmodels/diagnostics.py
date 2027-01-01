"""Result types of post-estimation diagnostics.

Post-estimation diagnostics (for example `OLSResults.white_test()`,
`IVResults.cragg_donald()` and `FEIVResults.c_stat()`) are separate
methods that the user calls after fitting; they are never computed by
`fit()`. Each returns a frozen dataclass so that values are read as
attributes (`result.p_value`), like the properties of the fit results.
Use `to_dict()` to get a plain `dict`. The hypothesis tests (those of OLS,
the C statistic of IV and FEIV, and the pre-trend test of DID) share
`DiagnosticResult`. The
weak-instrument diagnostics of IV and FEIV are not tests with a single
p-value: the Cragg-Donald and effective F statistics are compared with
critical values, and the Kleibergen-Paap result holds two statistics (the
rk LM statistic has a p-value, the rk Wald F does not). Each has its own
result type.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

__all__ = [
    "BreuschGodfreyTestResult",
    "BreuschPaganTestResult",
    "CStatisticResult",
    "ChiSquareFResult",
    "CraggDonaldResult",
    "CutpointIdentificationResult",
    "DiagnosticResult",
    "DurbinWatsonTestResult",
    "EffectiveFResult",
    "JarqueBeraTestResult",
    "KleibergenPaapResult",
    "PreTrendTestResult",
    "ResetTestResult",
    "WhiteTestResult",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class DiagnosticResult:
    """Result of a post-estimation diagnostic test.

    The part common to every hypothesis test. Tests with a chi-squared
    or F reference distribution return `ChiSquareFResult`, which adds the
    degrees of freedom. The Durbin-Watson test has neither, and returns
    `DurbinWatsonTestResult` directly.

    Attributes:
        statistic: Value of the test statistic.
        p_value: P-value of the test.
        distribution: Null distribution of `statistic`.
    """

    statistic: float
    p_value: float
    distribution: str

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain `dict`.

        Returns:
            A dictionary with one key per field.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class ChiSquareFResult(DiagnosticResult):
    """Result of a test with a chi-squared or an F null distribution.

    Attributes:
        df: Degrees of freedom of the chi-squared test, or the numerator
            degrees of freedom of the F test.
        df_denom: Denominator degrees of freedom of the F test, or `None`
            for a chi-squared test.
        distribution: Null distribution of `statistic`: `"chi2"` or
            `"f"`.
    """

    df: int
    df_denom: int | None
    distribution: Literal["chi2", "f"]


@dataclass(frozen=True, slots=True, kw_only=True)
class WhiteTestResult(ChiSquareFResult):
    """Result of `OLSResults.white_test()`.

    The auxiliary regression always includes a constant, whether or not
    the model was fitted with `include_intercept`. The first element of
    `aux_terms` is therefore always that constant, `"const"`, and for the
    LM test `df == len(aux_terms) - 1`.

    The term labels (`"x1"`, `"x1^2"`, `"x1:x2"`) only describe what was
    used. They are not a formula and are never parsed. A column name that
    itself contains `^` or `:` makes a label ambiguous, and so does a
    column named `"const"` in a model fitted with
    `include_intercept=False` (the first element is still the constant).

    Attributes are read-only, but `aux_terms` and `dropped_terms` are plain
    lists: do not modify them in place, and note that the instance is
    therefore not hashable. `to_dict()` returns copies.

    Attributes:
        aux_terms: Terms of the auxiliary regression that was run: the
            constant, then the independent variables, their squares and
            their pairwise products, without the dropped terms.
        dropped_terms: Terms left out because they were constant,
            numerically identical to an earlier term (for example the
            square of a 0/1 dummy, which equals the dummy itself), or
            nearly a linear combination of the constant and earlier
            terms.
    """

    aux_terms: list[str]
    dropped_terms: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class BreuschPaganTestResult(ChiSquareFResult):
    """Result of `OLSResults.breusch_pagan_test()`.

    The auxiliary regression always includes a constant, whether or not
    the model was fitted with `include_intercept`. The first element of
    `aux_terms` is therefore always that constant, `"const"`, and for the
    LM test `df == len(aux_terms) - 1`.

    The other terms are the names of the columns that were used, as given.
    A column named `"const"` is ambiguous with the constant (the first
    element is still the constant).

    Attributes are read-only, but `aux_terms` and `dropped_terms` are plain
    lists: do not modify them in place, and note that the instance is
    therefore not hashable. `to_dict()` returns copies.

    Attributes:
        aux_terms: Terms of the auxiliary regression that was run: the
            constant, then the variables that were used, without the
            dropped ones.
        dropped_terms: Variables left out because they were constant,
            numerically identical to an earlier variable, or nearly a
            linear combination of the constant and earlier variables.
    """

    aux_terms: list[str]
    dropped_terms: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class BreuschGodfreyTestResult(ChiSquareFResult):
    """Result of `OLSResults.breusch_godfrey_test()`.

    `df` always equals `nlags` (the chi-squared degrees of freedom for the
    LM test, the numerator degrees of freedom for the F test). `nlags` is
    kept as a separate field so the lag order reads directly.

    Attributes:
        nlags: Number of lags of the residuals in the auxiliary regression.
    """

    nlags: int


@dataclass(frozen=True, slots=True, kw_only=True)
class JarqueBeraTestResult(ChiSquareFResult):
    """Result of `OLSResults.jarque_bera_test()`.

    `distribution` is always `"chi2"`, `df` is always 2 and `df_denom` is
    always `None`. `skewness` and `kurtosis` are those of the residuals,
    centered at their mean.

    Attributes:
        skewness: Skewness of the residuals (0 for a symmetric
            distribution).
        kurtosis: Kurtosis of the residuals, not the excess kurtosis: it
            is 3 for a normal distribution.
    """

    skewness: float
    kurtosis: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetTestResult(ChiSquareFResult):
    """Result of `OLSResults.reset_test()`.

    `df` is the rank of the added columns (the numerator degrees of
    freedom of the F test, and the chi-squared degrees of freedom of the
    LM test). It is smaller than `len(powers)` when a power is dropped:
    a column that is a linear combination of the model's columns or of an
    earlier power (for example when the fitted values take only a few
    distinct values) adds no information and is listed in
    `dropped_powers`.

    Attributes are read-only, but `powers` and `dropped_powers` are plain
    lists: do not modify them in place, and note that the instance is
    therefore not hashable. `to_dict()` returns copies.

    Attributes:
        powers: The powers of the fitted values that were requested, in
            the given order.
        dropped_powers: Powers whose column was left out because it adds
            no rank.
    """

    powers: list[int]
    dropped_powers: list[int]


@dataclass(frozen=True, slots=True, kw_only=True)
class DurbinWatsonTestResult(DiagnosticResult):
    """Result of `OLSResults.durbin_watson_test()`.

    `statistic` is the Durbin-Watson `d` (near 2 without serial
    correlation, near 0 for positive and near 4 for negative first-order
    autocorrelation). The statistic is not chi-squared or F distributed,
    so the result has no `df` or `df_denom`. `distribution` is
    `"dw_exact"` for `method="exact"` and `"normal"` for
    `method="normal"`.

    Attributes:
        distribution: `"dw_exact"` or `"normal"`.
        nobs: Number of observations.
        method: How the p-value was computed: `"exact"` or `"normal"`.
        alternative: The alternative hypothesis: `"greater"` (positive
            autocorrelation), `"less"` or `"two-sided"`.
    """

    distribution: Literal["dw_exact", "normal"]
    nobs: int
    method: Literal["exact", "normal"]
    alternative: Literal["greater", "less", "two-sided"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PreTrendTestResult(ChiSquareFResult):
    """Result of `DIDResults.pre_trend_test()`.

    `distribution` is always `"chi2"`, `df_denom` is always `None` and
    `df` is the number of tested coefficients (`len(relative_times)`).

    Attributes are read-only, but `relative_times` and `excluded` are plain
    lists: do not modify them in place, and note that the instance is
    therefore not hashable. `to_dict()` returns copies.

    Attributes:
        relative_times: Relative times of the tested coefficients of the
            event study, in ascending order.
        excluded: Relative times before the treatment that were left out
            of the test, one dict each with the keys `relative_time` and
            `reason`: `"mixed_with_anticipation"` (the coefficient also
            averages periods of anticipation) or `"zero_std_error"` (its
            standard error is zero up to rounding). Empty if none.
    """

    relative_times: list[int]
    excluded: list[dict[str, Any]]


@dataclass(frozen=True, slots=True, kw_only=True)
class CraggDonaldResult:
    """Result of `IVResults.cragg_donald()` and `FEIVResults.cragg_donald()`.

    The Cragg-Donald statistic measures the joint strength of the excluded
    instruments for all endogenous variables. It is not a test with a
    p-value: compare it with the Stock-Yogo critical values. Use
    `tsls_bias_critical_values` to limit the bias of the 2SLS estimate and
    `tsls_size_critical_values` to limit the size distortion of its Wald
    test. A statistic above the critical value for a level rejects, at the
    5% significance level, that the instruments are weak at that level. With
    one endogenous variable it equals the partial F-statistic in
    `IVResults.weak_instrument_f_statistics`.

    For `estimator="liml"` and `"kclass"` both sets of critical values
    are `None`, because the tables are for 2SLS. The statistic itself
    does not depend on the estimator.

    The critical values are tabulated for a limited number of endogenous
    variables and excluded instruments. Outside the table the statistic is
    still valid and the corresponding field is `None`. With more than 30
    excluded instruments the critical values are `None` and are not
    extrapolated; they are taken from Tables 1 and 2 of the working-paper
    version of Stock and Yogo (2005), NBER Technical Working Paper 284
    (https://www.nber.org/papers/t0284), which stop at 30 excluded
    instruments.

    Attributes are read-only, but the critical values are plain dicts: do
    not modify them in place, and note that the instance is therefore not
    hashable. `to_dict()` returns copies. The keys of those dicts are
    numbers, which `json.dumps` writes as strings.

    Attributes:
        statistic: Cragg-Donald Wald F statistic.
        n_endog: Number of endogenous variables.
        n_excluded: Number of excluded instruments.
        tsls_bias_critical_values: Critical values for the relative bias
            of 2SLS, keyed by the largest acceptable relative bias (0.05,
            0.10, 0.20, 0.30), or `None` when not tabulated (tabulated for
            1 to 3 endogenous variables, and from `n_endog + 2` to 30
            excluded instruments) and for `"liml"` and `"kclass"`.
        tsls_size_critical_values: Critical values for the size distortion
            of the 5% Wald test of 2SLS, keyed by the largest acceptable
            actual size of that test (0.10, 0.15, 0.20, 0.25), or `None`
            when not tabulated (tabulated for 1 or 2 endogenous variables,
            and from `n_endog` to 30 excluded instruments) and for `"liml"`
            and `"kclass"`.
    """

    statistic: float
    n_endog: int
    n_excluded: int
    tsls_bias_critical_values: dict[float, float] | None
    tsls_size_critical_values: dict[float, float] | None

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain `dict`.

        Returns:
            A dictionary with one key per field.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class CutpointIdentificationResult:
    """Result of `cutpoint_identification_check()` of `OrderedLogitResults`
    and `OrderedProbitResults`.

    The check compares the standard error of each cutpoint with the range
    of the fitted linear index (the largest minus the smallest `x'b` over
    the estimation sample). If a cutpoint lies between categories that are
    far apart in the index, the likelihood is almost flat in that cutpoint:
    the gradient is below `tol` long before the maximum, and the cutpoint
    and its standard error change with `tol` and with the solver, while the
    log-likelihood and the slopes barely change. A standard error as wide
    as the whole range of the index means that the data do not pin the
    cutpoint down, so do not read it or its test as informative. This is a
    diagnostic, not a hypothesis test: it has no p-value, so it does not
    share `DiagnosticResult`.

    Attributes are read-only, but `se_ratio` and `flagged` are plain
    containers: do not modify them in place, and note that the instance is
    therefore not hashable. `to_dict()` returns copies.

    Attributes:
        se_ratio: For each cutpoint name (`"1|2"`), its standard error
            divided by the range of the linear index. `inf` if the index
            has no spread.
        max_se_ratio: The largest value in `se_ratio`.
        threshold: The value from which a cutpoint is flagged (1.0).
        flagged: Names of the cutpoints with `se_ratio >= threshold`, in
            the order of the cutpoints.
        is_flagged: `True` if `flagged` is not empty.
    """

    se_ratio: dict[str, float]
    max_se_ratio: float
    threshold: float
    flagged: list[str]
    is_flagged: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain `dict`.

        Returns:
            A dictionary with one key per field.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class KleibergenPaapResult:
    """Result of `IVResults.kleibergen_paap()` and
    `FEIVResults.kleibergen_paap()`.

    The Kleibergen-Paap statistics are robust versions of the
    Cragg-Donald analysis: the covariance of the first-stage scores
    follows the `cov_type` of the fit. The rk LM statistic tests that the
    first stage is underidentified (the instruments do not span the
    endogenous variables) and is chi-squared with
    `n_excluded - n_endog + 1` degrees of freedom. The rk Wald F statistic
    is the robust counterpart of the Cragg-Donald statistic. It has no
    p-value and no critical values here, and comparing it with the
    Stock-Yogo values (see `CraggDonaldResult`) is only a heuristic; for
    one endogenous variable use `IVResults.effective_f()`. The rejection of
    the LM test does not show that the instruments are strong, because its
    null is underidentification. With `cov_type` `"cluster"` or `"dk"`,
    both statistics need more clusters (periods) than the degrees of
    freedom of the rk LM statistic. They are computed independently, so
    one of them can still be `None`.

    Attributes are read-only and `to_dict()` returns a new `dict`.

    Attributes:
        rk_lm_statistic: rk LM statistic, or `None` when it is undefined.
        rk_lm_df: Degrees of freedom of the rk LM statistic, or `None`
            exactly when `rk_lm_statistic` is `None`.
        rk_lm_p_value: P-value of the rk LM statistic, or `None` exactly
            when `rk_lm_statistic` is `None`.
        rk_wald_f: rk Wald F statistic, or `None` when it is undefined.
        n_endog: Number of endogenous variables.
        n_excluded: Number of excluded instruments.
    """

    rk_lm_statistic: float | None
    rk_lm_df: int | None
    rk_lm_p_value: float | None
    rk_wald_f: float | None
    n_endog: int
    n_excluded: int

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain `dict`.

        Returns:
            A dictionary with one key per field.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class EffectiveFResult:
    """Result of `IVResults.effective_f()` and `FEIVResults.effective_f()`.

    The effective F statistic of Montiel Olea and Pflueger (2013) is a
    weak-instrument statistic for one endogenous variable that stays valid
    under heteroskedasticity, clustering and autocorrelation. Compare it
    with a critical value: a `statistic` above the critical value for
    `tau` is evidence that the instruments are not weak at that `tau`.
    The critical values are keyed by `tau` (0.05, 0.10, 0.20, 0.30).

    Precisely, the null hypothesis is that the worst-case Nagar bias of
    2SLS exceeds `tau` times a worst-case benchmark, and exceeding the
    critical value rejects it at level `alpha`. The benchmark is the bias
    when the instruments are uninformative and the two errors are
    perfectly correlated; with homoskedastic errors it is the OLS bias.

    `critical_values`, when not `None`, is the sharper set;
    `simplified_critical_values` is conservative. Both concern the bias of
    2SLS, so for `estimator="liml"` and `"kclass"` they and `bias_bound`
    are `None`, and only the statistic is reported. Otherwise
    `simplified_critical_values` is always available.
    With one excluded instrument 2SLS has no finite mean, and with two no
    finite variance, so a bias-based critical value is a weaker guide there;
    prefer `simplified_critical_values`. With two excluded instruments and
    `cov_type="classical"`, `bias_bound` is 0 and `critical_values` are the
    same for every `tau`.

    Attributes are read-only, but the critical values are plain dicts: do
    not modify them in place, and note that the instance is therefore not
    hashable. `to_dict()` returns copies. The keys of those dicts are
    numbers, which `json.dumps` writes as strings.

    Attributes:
        statistic: Effective F statistic.
        n_excluded: Number of excluded instruments.
        alpha: Level of the critical values.
        simplified_critical_values: Critical values of the simplified 2SLS
            bias bound, keyed by `tau`, or `None` for `estimator="liml"`
            and `"kclass"`.
        critical_values: Critical values that use the data-dependent
            bound `bias_bound` on the worst-case bias (equal to or smaller
            than `simplified_critical_values`), keyed by `tau`, or `None`
            when the bound is not defined and for `"liml"` and
            `"kclass"`.
        bias_bound: The bound on the worst-case Nagar bias of 2SLS relative
            to the benchmark, between 0 and 1 inclusive (it is 0 with two
            excluded instruments and `cov_type="classical"`), or `None`
            when it is not defined.
    """

    statistic: float
    n_excluded: int
    alpha: float
    simplified_critical_values: dict[float, float] | None
    critical_values: dict[float, float] | None
    bias_bound: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain `dict`.

        Returns:
            A dictionary with one key per field.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class CStatisticResult(ChiSquareFResult):
    """Result of `IVResults.c_stat()` and `FEIVResults.c_stat()`.

    The C statistic (difference-in-Hansen test) is the difference of the
    Hansen J statistics of two models that differ in the moment conditions
    of the tested variables and instruments. It is chi-squared distributed
    with `df` degrees of freedom, where `df` is the number of tested
    endogenous variables plus the number of tested instruments, and the
    null hypothesis is that all of the tested moment conditions are valid:
    the tested endogenous variables are exogenous, and the tested
    instruments are uncorrelated with the error. A small p-value rejects
    it. The test is conditional: the instruments that are not tested are
    taken as valid. Both J statistics use the same estimate of the
    covariance of the moment conditions, so `statistic` is never negative
    and equals `j_with_tested - j_without_tested`.

    `distribution` is `"chi2"` and `df_denom` is `None`.

    Attributes are read-only, but `variables` and `instruments` are plain
    lists: do not modify them in place, and note that the instance is
    therefore not hashable. `to_dict()` returns copies.

    Attributes:
        variables: Tested endogenous variables, in the order of `x_endog`
            (empty if none were tested).
        instruments: Tested excluded instruments, in the order of
            `instruments` (empty if none were tested).
        j_with_tested: Hansen J statistic of the model that uses the tested
            moment conditions: the tested variables are treated as
            exogenous, and the tested instruments are used.
        j_without_tested: Hansen J statistic of the model without them.
            It is exactly 0 when that model is just identified.
    """

    variables: list[str]
    instruments: list[str]
    j_with_tested: float
    j_without_tested: float
