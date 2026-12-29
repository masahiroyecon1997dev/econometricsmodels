# IV: usage

**IV**: **Usage** · [Options and results](../api/iv.md) · [Definitions](../methods/iv.md)

`IV` estimates a linear model in which some regressors are endogenous, that is, correlated with the error term (because of omitted variables, measurement error or simultaneity). Four estimators are available: 2SLS (the default), GMM, LIML (with Fuller's modification) and a general k-class. The independent variables are split into three groups:

- `x_exog`: exogenous regressors, which are assumed uncorrelated with the error. They act as their own instruments.
- `x_endog`: endogenous regressors, the ones you are worried about.
- `instruments`: the excluded instruments, variables that are not in the model for `y`, are correlated with the endogenous regressors and are uncorrelated with the error. There must be at least one per endogenous variable; with more, the model is overidentified and can be tested (below).

For panel data with fixed effects and an endogenous regressor, see [FEIV](fe_iv.md) (two-stage least squares or GMM).

Why these names rather than a single `x`: see [Why `IV` has `x_exog` and `x_endog` instead of `x`](../guide/api-conventions.md#why-iv-has-x_exog-and-x_endog-instead-of-x).

```python
import polars as pl
from econometricsmodels import IV

df = pl.DataFrame(
    {
        "y": [1.0, 2.4, 2.9, 4.3, 5.1, 5.8, 7.2, 7.9],
        "endog1": [1.1, 1.9, 2.8, 3.6, 4.4, 5.3, 6.0, 6.9],
        "z1": [0.9, 2.1, 2.7, 3.9, 4.2, 5.6, 5.8, 7.1],
    }
)

result = IV(df, y="y", x_exog=[], x_endog=["endog1"], instruments=["z1"]).fit()

print(result.params)  # {"const": ..., "endog1": ...}
print(result.std_errors)  # {"const": ..., "endog1": ...}
print(result.r_squared)
```

`IVOptions.estimator` selects `"2sls"` (default), `"gmm"`, `"liml"` or `"kclass"` (see [LIML and k-class](#liml-and-k-class)). `cov_type` supports the same range as [OLS](ols.md#switching-the-type-of-standard-error), and the guidance on [choosing between them](ols.md#choosing-the-type-of-standard-error) applies. With `estimator="gmm"`, two further options control the point estimate: `gmm_type` (`"two_step"` by default, `"one_step"`, which gives the 2SLS estimate, `"iterated"`, or `"cue"`, the continuously updated estimator; see below) and `gmm_weight_type`, the weight matrix (`"classical"` by default, `"robust"`, `"cluster"` or `"hac"`; not allowed with `"one_step"`). `cov_type` chooses the type of standard error independently of `gmm_weight_type` (except with `windmeijer=True`, below); the values still depend on the weight matrix, which changes the estimate and enters the covariance formula. See [Options and results](../api/iv.md) for the full list of options. `IV` has no `predict()`: the fitted values of an IV regression are not predictions of `y` from the observed regressors. `augment()` therefore appends only the `"residuals"` column (the structural residuals) to the data passed to `fit()`.

## 2SLS and GMM

The example below has two instruments for one endogenous variable, so the model is overidentified. With the default classical weight, GMM gives the same coefficients as 2SLS; its advantage appears with a weight matrix that allows heteroskedasticity or clustering.

```python
from econometricsmodels import IVOptions

iv_df = pl.DataFrame(
    {
        "y": [0.53, 2.41, 2.53, 1.31, 3.27, -3.04, 0.37, 0.95, 2.06, 2.16, 2.44, 3.88,
              1.52, -2.06, 0.04, 4.1, 1.63, -1.63, 3.24, 1.23, 0.73, 1.0, 1.36, -3.18],
        "x1": [-0.01, 1.05, 0.74, 0.72, 1.62, -1.21, -0.63, -1.32, -0.11, 1.0, -0.02, 0.5,
               -1.91, 0.15, -0.91, 1.78, 0.89, 0.95, -0.06, 0.61, 0.66, -0.34, -0.5, -0.11],
        "endog1": [-0.42, 0.21, -0.07, -0.29, 0.85, -2.35, 0.86, 0.38, 0.44, -0.06, 0.85, 1.85,
                   0.66, -1.38, 0.23, 1.76, -0.41, -1.59, 1.1, 0.37, -0.37, -0.1, -0.15, -2.69],
        "z1": [-0.61, -0.59, -0.28, -0.73, 0.77, -1.6, 0.82, -0.63, -0.55, -1.35, -0.14, -0.25,
               0.19, -0.53, 0.09, 1.82, 0.41, -0.57, 0.95, -0.13, 0.59, 0.61, -0.39, -1.93],
        "z2": [-0.35, 0.55, -0.38, 0.44, 0.98, -0.54, 1.23, 1.62, 1.08, 1.17, 1.1, 2.25,
               0.19, 0.0, 0.6, -0.91, -1.55, -0.88, 0.37, 0.47, -1.54, -1.88, -0.32, -0.19],
    }
)

two_sls = IV(
    iv_df, y="y", x_exog=["x1"], x_endog=["endog1"], instruments=["z1", "z2"]
).fit()

gmm = IV(
    iv_df,
    y="y",
    x_exog=["x1"],
    x_endog=["endog1"],
    instruments=["z1", "z2"],
    options=IVOptions(estimator="gmm", gmm_weight_type="robust"),
).fit()

print(two_sls.params["endog1"], two_sls.stat_dist)  # t and F tests
print(gmm.params["endog1"], gmm.stat_dist)  # normal and chi-squared tests
```

`gmm_type="cue"` is the continuously updated estimator: it minimizes the Hansen J statistic itself and does not rely on a first-step estimate of the weight matrix. Use it to check a two-step fit whose Hansen J test rejects, or when there are many instruments. It is slower than the other types because it runs a numerical optimizer. If the optimizer does not converge, `fit()` raises an error unless `raise_on_non_convergence=False`; in that case read `converged` and `n_iter`. With an exactly identified model it returns the 2SLS estimate and has no Hansen J statistic.

```python
cue = IV(
    iv_df,
    y="y",
    x_exog=["x1"],
    x_endog=["endog1"],
    instruments=["z1", "z2"],
    options=IVOptions(
        estimator="gmm",
        gmm_type="cue",
        gmm_weight_type="robust",
        raise_on_non_convergence=False,
    ),
).fit()

print(cue.params["endog1"], cue.converged, cue.n_iter)
print(cue.overid_statistic, gmm.overid_statistic)  # Hansen J: CUE and two-step
```

Two-step standard errors tend to be too small in small samples and with many instruments. `windmeijer=True` applies the Windmeijer (2005) correction, which changes the standard errors and what follows from them, not the coefficients or the Hansen J statistic. It needs `gmm_type="two_step"` and a `cov_type` that matches the weight: `gmm_weight_type="robust"` with `"hc0"` or `"hc1"`, `"cluster"` with `"cluster"`, or `"hac"` with `"hac"`. The weight and `cov_type` both default to `"classical"`, so both have to be set. See [Definitions: IV](../methods/iv.md#windmeijer-correction-windmeijertrue).

2SLS reports t and F statistics; GMM, which is an asymptotic estimator, reports normal and chi-squared statistics. The definitions are in [Definitions: IV](../methods/iv.md#estimators-estimator).

## LIML and k-class

`estimator="liml"` is limited-information maximum likelihood. With many or weak instruments it has less median bias than 2SLS, but its estimates are more dispersed. Adding `fuller_alpha` (usually 1 or 4) gives Fuller's modification, which reduces the dispersion. Both belong to the k-class, a family of estimators indexed by a constant `kappa`; `estimator="kclass"` lets you set `kappa` yourself (0 gives the OLS coefficients, 1 the 2SLS ones). `result.kappa` is the constant that was used.

The standard errors are the usual large-sample ones: they are not corrected for a number of instruments that is large relative to the sample (Bekker-type standard errors are not provided).

```python
liml = IV(
    iv_df,
    y="y",
    x_exog=["x1"],
    x_endog=["endog1"],
    instruments=["z1", "z2"],
    options=IVOptions(estimator="liml"),
).fit()

fuller = IV(
    iv_df,
    y="y",
    x_exog=["x1"],
    x_endog=["endog1"],
    instruments=["z1", "z2"],
    options=IVOptions(estimator="liml", fuller_alpha=1.0),
).fit()

print(liml.kappa, fuller.kappa)  # LIML is at least 1; Fuller's is smaller
print(liml.params["endog1"], fuller.params["endog1"], two_sls.params["endog1"])
print(liml.overid_statistic, liml.wu_hausman_statistic)
```

With an exactly identified model, LIML without `fuller_alpha` equals 2SLS. Tests are t and F, as for 2SLS. The robust, cluster and HAC standard errors assume that `kappa` is close to 1, which holds for LIML, and for Fuller's modification when `fuller_alpha` is small relative to the number of observations; at `kappa=0` they are not the OLS ones. When the regressors in `x_endog` are in fact endogenous, a `kappa` fixed away from 1 does not give a consistent estimate. A `fuller_alpha` so large that `kappa` would be negative raises a `ComputationError`. The overidentification test is reported for `"liml"` and not for `"kclass"`, and `cragg_donald()` and `effective_f()` report no critical values for either, because those critical values are derived for 2SLS; the statistics themselves are still reported. See [Definitions: IV](../methods/iv.md#liml-and-kclass-the-k-class).

## Observation weights, for example grouped data

`IVOptions.weight` names a column of analytic weights, as in [WLS](wls.md): the error variance of an observation is proportional to `1 / weight`. A typical use is a regression on group means, where the weight is the group size. Every estimator except `"gmm"` supports it.

```python
grouped = pl.DataFrame(
    {
        "y": [1.0, 2.2, 2.9, 4.4, 5.0, 6.1, 7.0, 8.2, 8.8, 10.1],
        "endog1": [0.9, 1.8, 3.1, 3.7, 4.6, 5.8, 6.4, 7.5, 8.1, 9.2],
        "z1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "z2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0, 10.0, 9.0],
        "group_size": [12.0, 30.0, 18.0, 25.0, 40.0, 22.0, 15.0, 35.0, 28.0, 20.0],
    }
)

weighted = IV(
    grouped,
    y="y",
    x_exog=[],
    x_endog=["endog1"],
    instruments=["z1", "z2"],
    options=IVOptions(weight="group_size"),
).fit()

unweighted = IV(
    grouped,
    y="y",
    x_exog=[],
    x_endog=["endog1"],
    instruments=["z1", "z2"],
).fit()

print(weighted.params, unweighted.params)  # the weights change the estimate
print(weighted.residuals)  # on the original scale, in the units of y
print(type(weighted.first_stage()["endog1"]).__name__)  # WLSResults
```

The weights are not normalized, and multiplying all of them by a constant changes no result. Every statistic, including the overidentification and Wu-Hausman tests and the post-estimation weak-instrument diagnostics, is computed for the weighted model; `residuals` stay on the original scale, and `first_stage()` returns `WLSResults`. `c_stat()` is not available for a weighted fit. See [Definitions: IV](../methods/iv.md#weights-weight).

## Diagnostics and first-stage results

With `IVOptions.weight`, every diagnostic below is computed on the weighted data (see [Observation weights](#observation-weights-for-example-grouped-data)); only `c_stat()` is not available.

```python
print(two_sls.weak_instrument_f_statistics)  # {"endog1": ...}
print(two_sls.overid_test)  # "sargan" (2SLS, classical)
print(two_sls.overid_statistic, two_sls.overid_p_value)  # Sargan (2SLS, classical)
print(two_sls.wu_hausman_statistic, two_sls.wu_hausman_p_value)  # every estimator
print(gmm.overid_statistic, gmm.overid_p_value)  # Hansen J (GMM)

first_stage = two_sls.first_stage()
print(first_stage["endog1"].params)  # OLSResults for endog1 ~ x_exog + instruments
```

Each first-stage result shares the copy of the data that the `IVResults` keeps (see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)). `augment()` and the post-estimation tests therefore work on it as on a regression fitted directly with `OLS`, or with `WLS` for a weighted fit. See [OLS: diagnostics](ols.md#diagnostics-white-test-for-heteroskedasticity) and [WLS: post-estimation tests](wls.md#post-estimation-tests).

`fit()` computes the following diagnostics:

- **Weak instruments** (`weak_instrument_f_statistics`, one per endogenous variable). The F statistic tests that the excluded instruments do not explain the endogenous variable in the first stage. A small value means the instruments are weak, and the IV estimate and its standard errors are then unreliable. A common rule of thumb is a value above about 10; no verdict is reported, and the statistic assumes homoskedastic errors (see [Inference conventions](../guide/inference-conventions.md#weak-instruments)).
- **Overidentification** (`overid_test`, `overid_statistic`, `overid_p_value`, `overid_df`). `overid_test` is `"sargan"` or `"hansen_j"` and says which test the statistic is (`None` when the statistic is `None`; GMM is always `"hansen_j"`). The statistic depends on the estimator and on `cov_type`: for 2SLS and LIML it is the Sargan statistic with `cov_type="classical"` and the Hansen J statistic with the weight of `cov_type` otherwise; for GMM it is the Hansen J statistic with the weight of `gmm_weight_type`; `"kclass"` reports none.
    - *What it tests.* The null hypothesis is that all instruments are valid, that is uncorrelated with the error. A small p-value says that at least one instrument is invalid or the model is misspecified; a large one is consistent with validity but does not prove it. To test whether particular instruments are valid, treating the others as valid, use [`c_stat(instruments=...)`](#exogeneity-and-instrument-validity-post-estimation).
    - *Robustness.* The Sargan test assumes homoskedastic errors. Every other version is robust to what the covariance allows for (heteroskedasticity, clustering, autocorrelation). `"hc0"` to `"hc3"` give the same value.
    - *When it is `None`.* All three fields are `None` with `estimator="kclass"`, and when the model is just identified (as many instruments as endogenous variables), because there is nothing to test. For 2SLS and LIML they are also `None` when the weight matrix of the covariance is singular: always with `cov_type="cluster"` and fewer clusters than the exogenous regressors (including the constant) and the excluded instruments together, and rarely, with nearly collinear regressors, for numerical reasons. The fit itself still succeeds.
- **Endogeneity** (`wu_hausman_statistic`, `wu_hausman_p_value`, every estimator). The null hypothesis is that the suspect regressors are in fact exogenous, so that OLS would be consistent. A small p-value supports treating them as endogenous and using IV; a large one means the data cannot distinguish IV from OLS, and OLS is then more precise. The test follows `cov_type` and does not use the GMM weight, so for the same data and `cov_type` it takes the same value with every `estimator`. [`c_stat()`](#exogeneity-and-instrument-validity-post-estimation) is the alternative: it tests exogeneity through the difference of two Hansen J statistics, can test a subset of the endogenous variables and can also test instruments.

The other diagnostics are methods that `fit()` never calls: the [weak-instrument statistics](#weak-instrument-diagnostics-post-estimation) (`cragg_donald()`, `kleibergen_paap()`, `effective_f()`) and the [C statistic](#exogeneity-and-instrument-validity-post-estimation) (`c_stat()`).

See [Definitions: IV](../methods/iv.md#diagnostics) for what each diagnostic tests, and [Options and results](../api/iv.md) for when it is `None`.

## Weak-instrument diagnostics, post-estimation

`cragg_donald()`, `kleibergen_paap()` and `effective_f()` are methods rather than fields. They are optional, and a statistic can be undefined for data on which the fit itself succeeds, so `fit()` never computes them. Each re-reads the copy of the data kept at `fit()` (changes you make to your DataFrame afterwards are not seen; see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)) and recomputes the statistic on every call, and each works the same for every `estimator`, except that `cragg_donald()` and `effective_f()` report no critical values for `"liml"` and `"kclass"`.

```python
cd = two_sls.cragg_donald()
print(cd.statistic)
print(cd.tsls_size_critical_values[0.10])  # keys: 0.10, 0.15, 0.20, 0.25

kp = two_sls.kleibergen_paap()
print(kp.rk_lm_statistic, kp.rk_lm_p_value, kp.rk_wald_f)

eff = two_sls.effective_f(alpha=0.05)
print(eff.statistic)
print(eff.simplified_critical_values[0.10])  # keys: 0.05, 0.10, 0.20, 0.30
```

Which statistic to use:

| Errors | One endogenous variable | Several endogenous variables |
|---|---|---|
| Homoskedastic | `cragg_donald()` (equal to the partial F in `weak_instrument_f_statistics`), with critical values | `cragg_donald()`, with critical values (tabulated for up to three endogenous variables) |
| Heteroskedastic, clustered or autocorrelated | `effective_f()`, with critical values | `kleibergen_paap()`, without critical values |

- `cragg_donald()` is the joint statistic for all endogenous variables and comes with Stock-Yogo critical values. It assumes homoskedastic errors and ignores `cov_type`.
- `kleibergen_paap()` follows the `cov_type` of the fit (for GMM, `cov_type` and not `gmm_weight_type`), so it stays valid under heteroskedasticity, clustering and autocorrelation, and it handles several endogenous variables. With `cov_type="cluster"` it needs more clusters than the degrees of freedom of the rk LM statistic. It returns no critical values. It holds two "rk" (rank) statistics, named for what they test, the rank of the first-stage coefficient matrix. The rk LM test has the null of underidentification, so rejecting it does not show that the instruments are strong. The rk Wald F is the robust counterpart of the Cragg-Donald statistic; with `cov_type="classical"` the two are equal.
- `effective_f()` follows the `cov_type` of the fit and is for one endogenous variable, with critical values for the worst-case 2SLS bias. It is the statistic designed for one endogenous variable under heteroskedastic, clustered or autocorrelated errors. With one or two excluded instruments, prefer its `simplified_critical_values` (the more conservative set): with one instrument 2SLS has no finite mean and with two no finite variance, so the sharper `critical_values` rest on an approximation that is a weaker guide (see [Definitions: IV](../methods/iv.md#weak-instruments-post-estimation)).

The critical values are for 2SLS: with `estimator="liml"` or `"kclass"` only the statistics are reported.

The critical values are `dict`s keyed by the threshold, and a table that does not cover your model gives `None`. A statistic above the critical value for a threshold rejects the null that the instruments are weak by that criterion: a 2SLS relative bias above the threshold or an actual size of the 5% Wald test above the threshold (for example 0.10) for `cragg_donald()`, and a worst-case bias above the threshold for `effective_f()`. It does not prove that the instruments are strong.

If no statistic can be computed for your data, the method raises a `ComputationError`. Two kinds of field can still be `None`: one of the two Kleibergen-Paap statistics (when only the other is defined), and critical values that the tables do not cover (`cragg_donald()`) or the bound that is not defined (`effective_f()`). With `estimator="liml"` or `"kclass"`, all critical values and `bias_bound` are `None`. `effective_f()` raises a `ValidationError` for several endogenous variables or an `alpha` outside (0, 1). The definitions are in [Definitions: IV](../methods/iv.md#weak-instruments-post-estimation).

## Exogeneity and instrument validity, post-estimation

`c_stat()` is the C statistic (difference-in-Hansen test). Like the weak-instrument diagnostics it is a method that `fit()` never calls, and it works with every `estimator` (but not for a fit with `IVOptions.weight`; see [Observation weights](#observation-weights-for-example-grouped-data)). It asks whether a chosen subset of the model's assumptions holds: that some endogenous variables are in fact exogenous, or that some excluded instruments are uncorrelated with the error. It estimates the model twice, with and without those assumptions (the tested moment conditions), and compares the two Hansen J statistics.

```python
# Are the endogenous variables in fact exogenous?
c = gmm.c_stat(variables=["endog1"])
print(c.statistic, c.p_value, c.df)

# Is an excluded instrument uncorrelated with the error?
c = two_sls.c_stat(instruments=["z1"])
# j_without_tested is 0 here: without z1 the model is just identified,
# so the statistic equals j_with_tested.
print(c.statistic, c.p_value, c.j_with_tested, c.j_without_tested)
```

**Arguments.** Give one or both lists.

- `variables` lists the endogenous variables (from `x_endog`) to treat as exogenous. A small p-value rejects their exogeneity, so IV is needed; a large one means the data cannot tell, and OLS would be more precise if they were exogenous. Like every difference-in-Hansen test, this one takes the remaining instruments as valid.
- `instruments` lists the excluded instruments to test. A small p-value says that at least one tested instrument is not valid, or the model is misspecified; a large one is consistent with their validity but does not prove it. At least as many instruments as endogenous variables must remain, otherwise the model without the tested instruments is not identified.

**Null hypothesis.** All tested moment conditions are valid. The statistic is chi-squared with one degree of freedom for each tested variable and instrument.

**Covariance of the moment conditions.** It depends on how the model was fitted:

- `estimator="gmm"` with `gmm_type` `"two_step"`, `"iterated"` or `"cue"`: it follows `gmm_weight_type`.
- `estimator="2sls"`, `"liml"` or `"kclass"`, and `gmm_type="one_step"` (none of which has a weight matrix to choose): it is the weight of the same kind as `cov_type`.

The statistic is computed by two-step GMM, also for a model fitted with `gmm_type="one_step"` or `"iterated"`. With `gmm_type="cue"` it is the difference of two continuously updated minima, found with the `gmm_max_iter` and `gmm_tol` of the fit; if either minimization does not converge, `c_stat()` raises a `ComputationError`.

**Errors.**

- If no statistic can be computed for your data, the method raises a `ComputationError`. A cluster weight needs at least as many clusters as there are columns in the model with the tested moment conditions (the exogenous regressors, the tested endogenous variables and all excluded instruments), and more than that with `gmm_type="cue"`. This can be more than the fit needed.
- A `ValidationError` is raised when neither list is given, when a list is empty or repeats a name, when a name is not an `x_endog` variable or an excluded instrument, or when the test would leave the model unidentified. A value that is not a list of strings raises a `TypeError`.

The definition is in [Definitions: IV](../methods/iv.md#exogeneity-and-instrument-validity-post-estimation-c_stat).

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for its layout and for an example that builds a standard error from it.

## See also

[OLS](ols.md), [FEIV](fe_iv.md) (for panel data with fixed effects), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
