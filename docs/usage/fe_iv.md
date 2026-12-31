# FEIV: usage

**FEIV**: **Usage** · [Options and results](../api/fe_iv.md) · [Definitions](../methods/fe_iv.md)

`FEIV` estimates a panel regression with fixed effects in which some regressors are endogenous. It removes the fixed effects as [FE](fe.md) does and then applies two-stage least squares (FE-2SLS, the default) or the generalized method of moments (FE-GMM, `estimator="gmm"`) to the within-transformed data. For example, it can estimate the effect of `endog` on `y` from the variation within each firm, with `endog` instrumented. As in [IV](iv.md), `estimator` in `FEIVOptions` selects the estimator and the arguments are the same for both. The arguments combine those of [IV](iv.md) and [FE](fe.md):

- `x_exog`: exogenous regressors. May be empty.
- `x_endog`: endogenous regressors. At least one.
- `instruments`: the excluded instruments, with at least as many as `x_endog`. An instrument must vary within the groups of `effects`: one that is constant within every group of a column in `effects` has no variation left after the within transformation, and `fit()` raises a `ValidationError`.
- `effects`: a list of one to five columns that define the fixed effects, exactly as in [FE](fe.md#two-way-effects): the entity first, then the time period for two-way effects, and further grouping columns after that.

Why `x_exog` and `x_endog` rather than a single `x`: see [Why `IV` has `x_exog` and `x_endog` instead of `x`](../guide/api-conventions.md#why-iv-has-x_exog-and-x_endog-instead-of-x).

```python
import polars as pl
from econometricsmodels import FEIV, FEIVOptions

panel = pl.DataFrame(
    {
        "firm": [f"firm{i}" for i in range(1, 9) for _ in range(6)],
        "year": list(range(2015, 2021)) * 8,
        "y": [
              -5.23, 0.31, -0.71, 1.88, -1.74, -2.64, -2.12, 4.91, 0.57, 1.90, 1.15, -1.27,
              -1.32, 0.24, 2.05, 2.61, -0.39, -0.04, -1.58, -0.11, 1.12, 2.46, -0.86, -4.36,
              -4.01, -1.31, 0.81, 2.93, 2.66, 0.93, -2.14, 0.55, -2.73, 2.61, -6.43, -3.84,
              -4.41, 2.34, 0.71, 0.14, -3.24, -4.15, -4.37, -2.50, -0.30, -5.27, 0.01, -1.48,
        ],
        "x1": [
              0.47, -0.27, -0.72, -0.17, 0.79, -0.69, -1.65, 1.80, 0.44, -0.96, -0.09, -1.56,
              -0.07, 0.86, -1.93, 0.87, 0.81, -0.27, 0.10, -0.33, -0.45, -1.86, 1.63, -0.67,
              0.13, -0.23, 0.46, 0.57, -1.02, 0.36, -0.27, -0.88, 1.30, 1.18, -0.90, -0.30,
              -1.01, -1.14, -0.98, 0.55, -1.42, -1.46, 0.29, -0.72, 1.23, -0.96, -0.49, -0.78,
        ],
        "endog": [
              -2.29, -0.01, -0.66, 1.31, -1.27, -2.06, -1.84, 2.43, -0.03, 1.27, 1.26, -1.75,
              -1.51, -1.01, 1.76, 0.77, -0.18, 0.31, -0.86, -1.11, 0.54, 2.22, -1.41, -2.96,
              -2.55, -2.17, 0.62, 1.76, 2.08, -1.10, -0.13, 0.46, -1.20, 1.42, -3.94, -2.51,
              -1.39, 1.81, 1.60, -0.19, -1.16, -2.34, -2.00, -1.22, -1.36, -2.09, 1.41, -0.86,
        ],
        "z1": [
              -1.20, -0.84, 0.60, 0.02, -0.46, -0.24, -1.43, 1.23, -1.22, 0.04, 2.14, -2.55,
              -1.41, -0.72, 0.12, -1.71, -0.24, -0.03, 0.17, -2.39, 0.65, 1.60, 0.44, -0.72,
              -0.61, -2.65, 0.48, 1.50, 0.65, -2.98, -0.43, -0.10, -0.48, 1.03, -1.74, -0.72,
              0.60, 0.99, 0.17, 1.06, 0.52, -1.06, 1.29, -0.51, -1.63, 0.44, 1.81, 0.96,
        ],
        "z2": [
              1.00, 0.19, -2.47, 0.68, 0.16, -2.64, -0.65, -0.88, 1.06, 0.12, 0.30, 0.24,
              -1.33, -1.96, 0.06, -0.29, -0.01, -0.17, -0.50, 0.56, 0.19, -0.62, -1.90, -2.59,
              -1.44, -0.15, 0.91, -0.42, 0.68, 1.16, 2.38, 0.29, 1.49, 0.23, -1.24, -2.27,
              0.30, 0.89, 2.47, -0.67, 0.49, -0.12, -2.37, 0.37, -0.32, -1.28, 1.69, -0.62,
        ],
    }
)

result = FEIV(
    panel,
    y="y",
    x_exog=["x1"],
    x_endog=["endog"],
    instruments=["z1", "z2"],
    effects=["firm"],
).fit()

print(result.params)  # {"x1": ..., "endog": ...}: no intercept
print(result.std_errors)
print(result.n_groups)  # {"firm": 8}
```

There is no intercept, since the fixed effects absorb it. As in `IV`, `FEIVOptions.cov_type` defaults to `"classical"`. When each entity is observed over several periods, classical standard errors are typically too small, so consider `cov_type="cluster"` with `cluster` set to the entity column, or `"dk"` for dependence across entities in the same period. The choices are explained in [FE: choosing the type of standard error](fe.md#choosing-the-type-of-standard-error); `"hc0"` and `"hac"` are not available. Like `IV` and `FE`, `FEIV` has no `predict()` or `summary()`, and `augment()` appends only the `"residuals"` column.

[GMM](#gmm-estimator) is chosen with `estimator="gmm"`. See [Options and results](../api/fe_iv.md) for the full list of options.

## Choosing between FE and FEIV

Use [FE](fe.md) when every regressor is exogenous once the effects are removed. Use `FEIV` when a regressor is still correlated with the error within the entities, for example because of reverse causality or a time-varying omitted variable, and you have an instrument for it.

## Two-way effects and the fixed effects themselves

Pass the time period as the second column of `effects` to add time effects. `fixed_effects` holds the effect of every group of every column in `effects`, as tables like those of [`FEResults.fixed_effects`](fe.md#two-way-effects) and with the same reference groups. It uses the actual endogenous regressors with the estimated coefficients, and it re-reads the copy of the data kept at `fit()` (see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)) and estimates the model again the first time you read it:

```python
two_way = FEIV(
    panel,
    y="y",
    x_exog=["x1"],
    x_endog=["endog"],
    instruments=["z1", "z2"],
    effects=["firm", "year"],
).fit()

print(two_way.params)
print(two_way.n_groups)  # {"firm": 8, "year": 6}
print(list(two_way.fixed_effects))  # ["firm", "year"]
print(two_way.fixed_effects["firm"])  # columns "firm" and "effect"
```

## Diagnostics and first-stage results

The diagnostics are the same as in [IV](iv.md#diagnostics-and-first-stage-results): the weak-instrument partial F statistic, the overidentification test and the Wu-Hausman endogeneity test are computed by `fit()` and read as fields, and the Cragg-Donald, Kleibergen-Paap and effective F statistics are methods that you call afterwards. The first stage, the weak-instrument diagnostics and the Wu-Hausman test depend only on the first stage (and, for Wu-Hausman, on a least-squares auxiliary regression), so they are the same with `estimator="2sls"` and with `estimator="gmm"`: for the same data and `cov_type` the two estimators return the same values. Only the overidentification test differs: with 2SLS it follows `cov_type`, with GMM it follows `gmm_weight_type` (see below and [GMM estimator](#gmm-estimator)).

```python
print(result.weak_instrument_f_statistics)  # {"endog": ...}
print(result.overid_test)  # "sargan"
print(result.overid_statistic, result.overid_p_value)  # Sargan, because cov_type is "classical" (the default)
print(result.wu_hausman_statistic, result.wu_hausman_p_value)

first_stage = result.first_stage
print(first_stage["endog"].params)  # FEResults for endog ~ x_exog + instruments
print(first_stage["endog"].fixed_effects["firm"])
```

How to read them is the same as for `IV` (see [Diagnostics and first-stage results](iv.md#diagnostics-and-first-stage-results)): a weak-instrument F below about 10 signals weak instruments, a small p-value of the overidentification test (Sargan or Hansen J) signals an invalid instrument or a misspecified model, and a small Wu-Hausman p-value supports treating the regressor as endogenous. The differences from `IV` are:

- **Overidentification with 2SLS.** `overid_test` (`"sargan"` or `"hansen_j"`) says which test `overid_statistic` is. As in `IV`, the test follows `cov_type`: the Sargan statistic with `"classical"`, and the Hansen J statistic with the robust weight (`"hc1"` to `"hc3"`) or the cluster weight (`"cluster"`). It differs from `IV` in two ways: for `cov_type="dk"`, which `IV` does not have, the statistic is `None`, and the Sargan and robust-weight statistics are corrected for the degrees of freedom used by the absorbed fixed effects. As in `IV`, it is also `None` when the weight matrix is singular, for example with `"cluster"` and fewer clusters than the exogenous regressors plus excluded instruments. On a panel the errors are usually correlated within an entity over time, so prefer `cov_type="cluster"`; the robust weight does not allow for that correlation. See [Definitions: FEIV](../methods/fe_iv.md#overidentification-overid_statistic).
- **Degrees of freedom.** Every statistic is computed from the within-transformed data. The diagnostics count the absorbed fixed effects, with exceptions for the cluster forms: the Hansen J statistic with the cluster weight is not adjusted for them, and the cluster Kleibergen-Paap and effective F statistics do not count the effects nested in the clusters. With \(n\) observations and \(n_{\text{abs}}\) absorbed fixed-effect parameters (the sum of the values of `n_groups`, less one for every column of `effects` after the first), the Sargan statistic uses the error variance \(\hat\varepsilon'\hat\varepsilon/(n - n_{\text{abs}})\) and the partial F has \(n - l - n_{\text{abs}}\) residual degrees of freedom, where \(l\) is the number of exogenous regressors plus instruments. [Definitions: FEIV](../methods/fe_iv.md#degrees-of-freedom-of-the-diagnostics) gives the count for each diagnostic.
- **First stage.** `first_stage` holds one [`FEResults`](../api/fe.md) per endogenous variable, in the order of `x_endog`, with the same fixed effects and `cov_type` as the structural equation. Its overall F statistic is `None`: it is not computed for a first stage.
- **Fit statistics.** The structural R² statistics (`r_squared_within`, `r_squared_between`, `r_squared_overall`) are computed from the structural residuals, so they can be low or negative. `FEIV` has no log-likelihood, AIC or BIC.

## Weak-instrument diagnostics, post-estimation

`cragg_donald()`, `kleibergen_paap()` and `effective_f()` are methods, not fields. `fit()` never computes them; each re-reads the copy of the data kept at `fit()` (see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)) and estimates the model again, so it costs about as much as `fit()`.

```python
cd = result.cragg_donald()
print(cd.statistic)
print(cd.tsls_size_critical_values[0.10])  # keys: 0.10, 0.15, 0.20, 0.25

kp = result.kleibergen_paap()
print(kp.rk_lm_statistic, kp.rk_lm_p_value, kp.rk_wald_f)

eff = result.effective_f(alpha=0.05)
print(eff.statistic)
print(eff.simplified_critical_values[0.10])  # keys: 0.05, 0.10, 0.20, 0.30
```

Which one to use, and how to read the critical values, is the same as in [IV](iv.md#weak-instrument-diagnostics-post-estimation): `cragg_donald()` assumes homoskedastic errors, whereas `kleibergen_paap()` and `effective_f()` follow the `cov_type` of the fit (and its `cluster`, `dk_time`, `dk_bandwidth` and `dk_kernel`). `effective_f()` is for one endogenous variable. They return the same result types as in `IV` (see [Options and results](../api/fe_iv.md)). Two cases are specific to the panel:

- With `cov_type="dk"`, `kleibergen_paap()` and `effective_f()` need more time periods `T` than `r = (number of excluded instruments) - (number of endogenous variables) + 1`. With `T <= r` neither Kleibergen-Paap statistic is defined (the rk LM statistic would be a constant that does not depend on the data), and the method raises a `ComputationError`. With `cov_type="cluster"`, `kleibergen_paap()` likewise needs more clusters than `r`.
- With `cov_type="hc2"` or `"hc3"`, the leverages include the absorbed fixed effects, as in the covariance of the coefficients.

If a statistic cannot be computed for your data, the method raises a `ComputationError`; see [Validation and errors](../guide/validation.md).

## GMM estimator

`FEIVOptions(estimator="gmm")` applies the generalized method of moments to the within-transformed data, weighting the moment conditions by an estimate of their covariance. Use it when you have more instruments than endogenous regressors and want a point estimate that weights the moment conditions in this way. (A Hansen J test and a C statistic that allow for correlation within the clusters are also available with `estimator="2sls"` and `cov_type="cluster"`.) With more instruments than endogenous regressors the GMM estimate is asymptotically more efficient than 2SLS, under heteroskedasticity or correlation within the clusters, but with few clusters the estimated weight matrix can be unstable. When the model is just identified, the two estimators give the same coefficients.

```python
gmm = FEIV(
    panel,
    y="y",
    x_exog=["x1"],
    x_endog=["endog"],
    instruments=["z1", "z2"],
    effects=["firm"],
    options=FEIVOptions(
        estimator="gmm",
        cov_type="cluster",
        gmm_weight_type="cluster",
        cluster="firm",
    ),
).fit()

print(gmm.params)  # {"x1": ..., "endog": ...}: no intercept
print(gmm.std_errors)
print(gmm.estimator, gmm.gmm_type, gmm.gmm_weight_type)  # gmm two_step cluster
print(gmm.overid_statistic, gmm.overid_p_value)  # Hansen J
```

`FEIVOptions` has the same GMM options as `IVOptions` (`gmm_type`, `gmm_weight_type`, `gmm_max_iter`, `gmm_tol`, `raise_on_non_convergence`, `windmeijer`), accepted only with `estimator="gmm"`. The defaults of the weight and of the standard errors are the same as in `IV` (`"classical"`), and neither is usually what a panel needs:

- **Weight matrix.** `gmm_weight_type` defaults to `"classical"`, which gives the 2SLS point estimate, also with two steps. `"cluster"` (with `cluster`, as in the example above) allows the errors of a group to be correlated over time, which is the usual situation in a panel: the within transformation even makes the errors of an entity sum to zero. Prefer it, especially when the panel is short. `"robust"` assumes the errors are uncorrelated and `"classical"` that they are also homoskedastic; there is no `"hac"` weight.
- **`gmm_type`.** `"one_step"` uses the fixed weight \((\tilde Z'\tilde Z)^{-1}\), where \(\tilde Z\) holds the within-transformed exogenous regressors and excluded instruments, and has no weight type; it gives the 2SLS point estimate. `"two_step"` (the default) re-estimates once with the estimated weight, and `"iterated"` repeats that until the coefficients converge. `"cue"` is the continuously updated estimator: it minimizes the Hansen J statistic itself and does not rely on a first-step estimate of the weight matrix. Use it to check a two-step fit whose Hansen J test rejects, or when there are many instruments. It is slower because it runs a numerical optimizer, and `fit()` raises an error if the optimizer does not converge, unless `raise_on_non_convergence=False` (then read `converged` and `n_iter`). For an exactly identified model it returns the 2SLS estimate and has no Hansen J statistic.
- **Standard errors.** `cov_type` defaults to `"classical"` as for 2SLS and is chosen independently of the weight, except with `windmeijer=True`. `"hc0"` is not available. The tests use the normal distribution and the overall Wald test the chi-squared distribution, not the t and F distributions of 2SLS: `stat_dist` is `"normal"` and `wald_dist` is `"chi2"`.
- **Small-sample standard errors.** Two-step standard errors tend to be too small in small samples and with many instruments. `windmeijer=True` applies the Windmeijer (2005) correction. It needs `gmm_type="two_step"` and either `gmm_weight_type="cluster"` with `cov_type="cluster"` or `gmm_weight_type="robust"` with `cov_type="hc1"`. See [Definitions: FEIV](../methods/fe_iv.md#windmeijer-correction-windmeijertrue).

To iterate the weight until the coefficients converge, and use heteroskedasticity-robust standard errors:

```python
options = FEIVOptions(
    estimator="gmm",
    gmm_type="iterated",
    gmm_weight_type="cluster",
    cluster="firm",
    cov_type="hc1",
)
iterated = FEIV(
    panel,
    y="y",
    x_exog=["x1"],
    x_endog=["endog"],
    instruments=["z1", "z2"],
    effects=["firm"],
    options=options,
).fit()
print(iterated.gmm_type, iterated.gmm_weight_type, iterated.cov_type)  # iterated cluster hc1
print(iterated.n_iter, iterated.converged)
```

To use the continuously updated estimator, and read whether it converged:

```python
cue = FEIV(
    panel,
    y="y",
    x_exog=["x1"],
    x_endog=["endog"],
    instruments=["z1", "z2"],
    effects=["firm"],
    options=FEIVOptions(
        estimator="gmm",
        gmm_type="cue",
        gmm_weight_type="cluster",
        cluster="firm",
        raise_on_non_convergence=False,
    ),
).fit()
print(cue.gmm_type, cue.converged, cue.n_iter)
print(cue.overid_statistic, gmm.overid_statistic)  # Hansen J: CUE and two-step
```

### Overidentification: the Hansen J test

With `estimator="gmm"` and more instruments than endogenous regressors, `fit()` computes the Hansen J statistic of the overidentifying restrictions, in `overid_statistic`, `overid_p_value` and `overid_df` (for 2SLS, see [Diagnostics and first-stage results](#diagnostics-and-first-stage-results)). A small p-value signals an invalid instrument or a misspecified model. It is `None` when the model is just identified.

The covariance of the moment conditions in J is the one of the weight used for the point estimate, so J follows `gmm_weight_type`, and with the cluster weight it is robust to correlation within the clusters. With `gmm_weight_type="classical"` it equals the Sargan statistic that 2SLS reports with `cov_type="classical"`. With two steps, J with the `"robust"` weight equals the statistic of 2SLS with `"hc1"` to `"hc3"`, and J with the `"cluster"` weight equals that of 2SLS with `"cluster"` (same `cluster` column). With the `"robust"` weight, J is corrected for the degrees of freedom used by the absorbed effects, but on a short panel it is not in general robust to heteroskedasticity, because the within transformation mixes the errors of different periods. Prefer the cluster weight there (see [Definitions: FEIV](../methods/fe_iv.md#hansen-j-statistic)).

### What differs between the estimators

Both estimators have the same fields and methods, except that with `estimator="2sls"` and `cov_type="dk"`, `overid_*` are `None` and `c_stat()` raises a `ValidationError`. The estimators also differ in the test distributions, the overidentification test and the weight of `c_stat()`; [Options and results: what each estimator provides](../api/fe_iv.md#what-each-estimator-provides) lists the details.

## Exogeneity and instrument validity, post-estimation

`c_stat()` is a method, not a field: `fit()` never computes it. It tests whether endogenous regressors in `variables` are in fact exogenous and whether excluded instruments in `instruments` are valid, as the difference of two Hansen J statistics. It works with both estimators. It re-reads the copy of the data kept at `fit()` (see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)) and estimates the model twice, and costs about as much as `fit()`. With `gmm_type="cue"` each estimate is a numerical minimization, so the call can cost more than `fit()`, and it raises a `ComputationError` if either minimization does not converge.

```python
exogeneity = gmm.c_stat(variables=["endog"])
print(exogeneity.statistic, exogeneity.p_value, exogeneity.df)

validity = gmm.c_stat(instruments=["z2"])
print(validity.statistic, validity.p_value)
print(validity.j_with_tested, validity.j_without_tested)
```

A small p-value rejects the null that the tested moment conditions are valid: for `variables` that the tested regressors are exogenous, for `instruments` that the tested instruments are uncorrelated with the error (given that the remaining instruments are valid). `df` is the number of tested variables plus the number of tested instruments. It returns a `CStatisticResult`, the same type as [`IVResults.c_stat()`](iv.md#exogeneity-and-instrument-validity-post-estimation), and is read in the same way.

**Weight matrix.** The covariance of the moment conditions does not follow `cov_type` with GMM, but does with 2SLS:

- `estimator="gmm"`: it follows `gmm_weight_type` (the classical weight for `gmm_type="one_step"`).
- `estimator="2sls"`, which has no weight to choose: it follows `cov_type`, as in [IV](iv.md#exogeneity-and-instrument-validity-post-estimation). It is the classical weight for `"classical"`; the robust weight for `"hc1"`, `"hc2"` and `"hc3"` (the small-sample corrections of those types do not apply to the weight); and the cluster weight for `"cluster"`, grouped by `cluster`.
- `cov_type="dk"` with 2SLS has no corresponding weight matrix, and `c_stat()` raises a `ValidationError` (`C_STATISTIC_COV_TYPE_NOT_SUPPORTED`). Use another `cov_type` or `estimator="gmm"`.

**Short panels.** As with the Hansen J test, the statistic with the robust weight is not in general robust to heteroskedasticity on a short panel. The cluster weight does not have this problem when every column of `effects` is nested in the clusters; with other clusters the same caveats as for Hansen J apply (see [Definitions: FEIV](../methods/fe_iv.md#exogeneity-and-instrument-validity-post-estimation-c_stat)).

**Number of clusters.** With the cluster weight the statistic needs at least as many clusters as the columns of the full instrument set (the exogenous regressors, the tested endogenous variables and all excluded instruments), and more than that with `gmm_type="cue"`. With `estimator="gmm"`, `fit()` checks the clusters needed for the weight of the fit, and a shortfall raises a `ValidationError`. `c_stat()` can detect this only while computing, and raises a `ComputationError`.

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`. It holds the slope coefficients only, in the order of `param_names` (`x_exog` first, then `x_endog`): there is no `"const"` and no fixed effect. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for its layout and for an example that builds a standard error from it.

## See also

[IV](iv.md), [FE](fe.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
