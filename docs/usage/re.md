# RE: usage

**RE**: **Usage** · [Options and results](../api/re.md) · [Definitions](../methods/re.md)

`RE` estimates a random effects (GLS) panel regression: entity effects (one column in `effects`), or entity and time effects (two columns in `effects`), on balanced or unbalanced panels. The variance components are estimated by Swamy-Arora by default; `REOptions(variance_method="wallace_hussain")` or `"amemiya"` selects the other estimators. Unlike FE, RE has an intercept, and a Hausman test comparing against the equivalent FE specification is computed automatically as part of `fit()`. It can also fit a model without regressors, for the [intraclass correlation](#model-without-regressors-the-intraclass-correlation).

```python
import polars as pl
from econometricsmodels import RE

df = pl.DataFrame(
    {
        "y": [1.0, 2.5, 3.0, 4.2, 5.1, 6.0],
        "x1": [2.0, 4.0, 1.0, 5.0, 3.0, 6.0],
        "id": ["a", "a", "b", "b", "c", "c"],
    }
)

result = RE(df, y="y", x=["x1"], effects=["id"]).fit()

print(result.params)  # {"const": ..., "x1": ...}
print(result.std_errors)
print(result.hausman_statistic, result.hausman_p_value)
```

`REOptions.cov_type` has the same default and support as [FE](fe.md#choosing-the-type-of-standard-error) (`"classical"` by default; `"cluster"` requires `cluster`; `"hc0"` unsupported), and the Driscoll-Kraay type (`cov_type="dk"`) needs `dk_time`. With `dk_kernel="qs"`, the limit of the bandwidth is stricter than in FE, because it counts the slope coefficients of the auxiliary regression of the Hausman test (up to twice the number of regressors); see [Definitions](../methods/re.md#hausman-test). See [Options and results](../api/re.md) for the full list of options. Like FE, RE has no `predict()` or `summary()`, and `augment()` appends only the `"residuals"` column.

## Two-way effects

The example panel has six firms observed in six years.

```python
from econometricsmodels import REOptions

panel = pl.DataFrame(
    {
        "firm": [f"firm{i}" for i in range(1, 7) for _ in range(6)],
        "year": list(range(2015, 2021)) * 6,
        "y": [1.37, 0.04, 0.1, 1.32, 0.96, 1.03, 0.46, 2.14, -0.27, 1.22, 0.59, 3.04,
              -0.33, 1.83, -3.18, -1.24, 0.82, 0.33, -3.02, 0.01, -2.52, -2.68, -0.38, -0.54,
              -0.1, 1.72, -1.51, -1.07, -0.05, 0.28, -2.55, -1.66, -0.84, -3.91, -0.29, -1.17],
        "x1": [0.11, -0.93, -0.03, 0.7, -1.34, -0.46, -1.6, -0.99, -1.54, 0.06, -0.97, 0.57,
               -0.12, -0.46, -2.79, -0.81, -0.32, -0.16, -2.42, -1.37, -1.87, -1.7, 0.17, -1.7,
               -0.49, 0.43, -1.04, -0.57, -0.34, -0.39, -2.22, -0.92, 0.37, -2.54, -0.13, -0.87],
        "x2": [-0.64, 2.0, 0.76, -1.2, 0.07, 0.58, -0.19, 0.68, -0.07, 0.67, 1.44, -0.68,
               0.2, -0.46, 0.13, -1.19, -0.58, -0.2, 0.9, 1.15, -1.32, -0.79, 0.65, -1.99,
               -0.46, -0.1, 1.26, 0.69, -0.33, -0.37, -0.25, 1.52, -0.43, -0.3, 0.35, -0.12],
    }
)

one_way = RE(panel, y="y", x=["x1", "x2"], effects=["firm"]).fit()

# Entity and time effects: two columns in `effects`
two_way = RE(panel, y="y", x=["x1", "x2"], effects=["firm", "year"]).fit()
print(two_way.sigma2_u, two_way.sigma2_lambda, two_way.sigma2_eps)
```

In a two-way model the order of `effects` matters: the first column is the entity (`sigma2_u`, `theta_entity`) and the second is the time period (`sigma2_lambda`, `theta_time`). Swapping the two columns leaves the coefficients unchanged but swaps the labels of the variance components and weights. `RE` supports one or two columns in `effects`; a third column is rejected with a `ValidationError`. The number of groups in each column is in `two_way.n_groups`, a dictionary keyed by column name in the order of `effects`. The weights of the GLS transformation are available as `polars.DataFrame` tables: `theta_entity`, with the entity column of `effects` and `"theta"`, and for two-way models `theta_time`, with the time column and `"theta"`, in time order (`None` for one-way). Because `"theta"` is the name of the value column, a column of `effects` cannot have that name. In a two-way model on an unbalanced panel the transformation is not a set of weights, so these values only describe the size of each group's effect and cannot be used to rebuild the transformed data (see [Definitions: RE](../methods/re.md#model-and-estimator)).

Two-way effects work on unbalanced panels too, including rows that repeat the same entity and period. The effects of an unbalanced panel are removed by alternating projections in the within regression behind the variance components, so `REOptions` has `tol` and `max_iter` (the same as `FEOptions`; a model that does not need the projections ignores them). The effect with fewer levels may have at most 3,000 levels. A panel in which the entities and periods are connected through only a few observations needs many passes: raise `max_iter` or loosen `tol` if `fit()` raises `ABSORPTION_NOT_CONVERGED`.

## Variance components and standard errors

`variance_method` and `cov_type` are chosen independently. The example changes one at a time: first the estimator of the variance components, then the standard errors, here Driscoll-Kraay (`"dk"`), which are robust to correlation across firms in the same year.

```python
# Another estimator of the variance components
wallace = RE(
    panel,
    y="y",
    x=["x1", "x2"],
    effects=["firm"],
    options=REOptions(variance_method="wallace_hussain"),
).fit()

# Driscoll-Kraay standard errors: name the column of the time periods
dk = RE(
    panel,
    y="y",
    x=["x1", "x2"],
    effects=["firm"],
    options=REOptions(cov_type="dk", dk_time="year"),
).fit()
print(one_way.sigma2_u, wallace.sigma2_u, dk.std_errors)
```

`variance_method` chooses how the variance of the entity effect (`sigma2_u`), of the time effect (`sigma2_lambda`, two-way only) and of the idiosyncratic error (`sigma2_eps`) are estimated: `"swamy_arora"` (the default), `"wallace_hussain"` or `"amemiya"`. The formulas and the time-invariant regressors that `"amemiya"` rejects are in [Definitions: RE](../methods/re.md#variance-components-variance_method). On an unbalanced panel the default Swamy-Arora estimator follows R's `plm` and matches linearmodels' `RandomEffects` only with `small_sample=True`, so `sigma2_u` and the estimates differ from linearmodels' default there (see [Inference conventions](../guide/inference-conventions.md#linearmodels)). Time-invariant regressors are accepted (FE rejects them).

## Reading the Hausman test

`fit()` always computes a Hausman test, and its result is in `hausman_statistic`, `hausman_p_value` and `hausman_df`. The null hypothesis is that the effects (the entity effects, and the time effects in a two-way model) are uncorrelated with the regressors, which is what makes RE consistent and efficient. The test compares RE with the FE model that has the same `effects`. A small p-value rejects it: the RE coefficients differ systematically from those of [FE](fe.md), and FE is the safer choice. A large p-value means the data do not show a difference, and RE, which is more efficient, can be used. Like any test, a large p-value does not prove that the null is true, especially in a small panel.

```python
print(one_way.hausman_statistic, one_way.hausman_p_value, one_way.hausman_df)
```

The test follows `cov_type`: with the default `"classical"` it is the classical version, and with `cov_type="cluster"` the cluster-robust one. It tests the regressors that vary within entities: the three values are `None` when no coefficient can be tested. See [Definitions: RE](../methods/re.md#hausman-test).

With `cov_type="dk"` the Hausman test can reject a true null far too often, and not only on short panels. Without cross-sectional dependence, prefer `"cluster"`. The reasons and simulated rejection rates are in [Hausman test with Driscoll-Kraay](../methods/re.md#hausman-test-with-driscoll-kraay).

## Fixed or random effects?

Choose [FE](fe.md) when the entity effects (or the time effects in a two-way model) may be correlated with the regressors, and RE when you believe they are not, for example when units are sampled at random from a large population, or when you need the coefficient of a regressor that does not change over time. The Hausman test above compares the two on your data. If a regressor is correlated with the error itself, use [FEIV](fe_iv.md), a fixed effects estimator with instruments; this package has no random effects instrumental-variable estimator.

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`. The constant `"const"` comes first. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for its layout and for an example that builds a standard error from it.

## Model without regressors: the intraclass correlation

To ask how much of the variation in `y` lies between entities, fit RE without regressors, the "null" or "unconditional" model of multilevel analysis. Pass `x=[]` together with `REOptions(null_model=True)`. The option is required so that a list of regressors that ends up empty by mistake raises an error instead of being fitted.

```python
null = RE(
    panel,
    y="y",
    x=[],
    effects=["firm"],
    options=REOptions(null_model=True),
).fit()
print(null.icc, null.sigma2_u, null.sigma2_eps)
```

`icc` is the intraclass correlation `sigma2_u / (sigma2_u + sigma2_eps)`, defined for one-way effects (it is `None` for two-way effects and for models with regressors). For example, an `icc` of 0.3 means that an estimated 30% of the variance of `y` is between firms and the rest is within firms; 0 means that no variance between firms is detected. The only coefficient is `"const"`, so `f_statistic` and `hausman_statistic` (with their p-values and degrees of freedom) are `None` and the three panel R² are reported as 0.

The variance components come from the moment estimators of `variance_method`, not from REML or maximum likelihood, so they generally differ from the estimates of mixed-model software (some coincide on balanced panels, see [Definitions: RE](../methods/re.md#model-without-regressors)). `log_likelihood`, `aic` and `bic` are computed from the regression on the transformed data and should not be compared with theirs, on balanced panels either. Groups with a single observation (entities, or periods in a two-way model) are rejected, as in every RE model.

## See also

[FE](fe.md), [FEIV](fe_iv.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
