# Heckman: usage

**Heckman**: **Usage** · [Options and results](../api/heckman.md) · [Definitions](../methods/heckman.md)

`Heckman` estimates a sample selection model (Tobit type II). Use it when the outcome is observed only for some of the rows, and whether a row is observed may be related to the unobserved part of the outcome. The standard example is the wage, which is observed only for people who work: people who work may differ from the others in ways that also affect their wage, so a regression on the workers alone can be biased.

The model has two equations:

- selection: a row is observed (`s = 1`) if `z'γ + u > 0`,
- outcome: `y = x'β + ε`, observed when `s = 1`,

where `x` holds the columns of `x`, `z` those of `x_select`, and `s` is the column named by `selected`. The errors `u` and `ε` are independent of the explanatory variables and jointly normal with correlation `ρ`; `u` has variance 1 and `ε` has standard deviation `σ`. By default the model is estimated with Heckman's two-step estimator: a probit of the selection indicator on `x_select`, then least squares of `y` on `x` and the inverse Mills ratio from the probit, using the selected rows. Maximum likelihood estimation of both equations together is also available ([Choosing the estimator](#choosing-the-estimator)).

The constructor takes four column arguments:

| Argument | Columns | Content |
|---|---|---|
| `y` | one | The outcome. A value on every selected row, null on every other row |
| `x` | a list | Explanatory variables of the outcome equation |
| `selected` | one | The selection indicator: a `Boolean` column, or numbers 0 and 1 |
| `x_select` | a list | All explanatory variables of the selection equation |

```python
import random

import polars as pl
from econometricsmodels import Heckman

# Simulated data: the wage (lwage) is observed only for people who work.
rng = random.Random(0)
rows = []
for _ in range(1000):
    educ = rng.gauss(12, 2)
    exper = rng.uniform(0, 20)
    kids = rng.randint(0, 3)
    u = rng.gauss(0, 1)
    e = 0.5 * (0.6 * u + 0.8 * rng.gauss(0, 1))  # sigma = 0.5, rho = 0.6
    works = 0.9 + 0.3 * (educ - 12) + 0.05 * (exper - 10) - 0.6 * kids + u > 0
    lwage = 1.0 + 0.1 * educ + 0.02 * exper + e if works else None
    rows.append((lwage, works, educ, exper, kids))
df = pl.DataFrame(
    rows, schema=["lwage", "works", "educ", "exper", "kids"], orient="row"
)

result = Heckman(
    df,
    y="lwage",
    x=["educ", "exper"],
    selected="works",
    x_select=["educ", "exper", "kids"],
).fit()

print(result.n_obs, result.n_selected)  # 1000 516
print(result.params)  # {"outcome": ..., "selection": ..., "auxiliary": ...}
print(result.sigma, result.rho)  # about 0.53 and 0.63
print(result.selection_bias_statistic, result.selection_bias_p_value)  # z of about 5.1
```

## Preparing the data

Pass all rows, both selected and not selected: the selection probit needs the rows without an outcome. `y` must be null on the rows that are not selected, so that a value recorded for such a row is not silently ignored. `NaN` is not null. If your data holds `0` or another placeholder for the rows that are not selected, turn it into a null first:

```python
prepared = df.with_columns(
    pl.when(pl.col("works")).then(pl.col("lwage")).alias("lwage")  # null otherwise
)
```

The columns of `x` need values on the selected rows. On the other rows they may be null, unless the column is also in `x_select`; `NaN` and infinite values are rejected on every row. The columns of `x_select`, `selected` and `cluster` must not contain nulls on any row. Missing values are never dropped for you (see [Validation and errors](../guide/validation.md)).

## Choosing `x_select`

`x_select` lists every explanatory variable of the selection equation. The columns of `x` are not added to it for you; the usual specification includes all of them.

At least one column of `x_select` must not be in `x` (the *exclusion restriction*): a variable that affects whether a row is observed, but not the outcome itself. In the example it is `kids`. Without such a variable the model is identified only by the curvature of the inverse Mills ratio, which is close to a straight line over much of its range, so the estimates can be very imprecise. `fit()` raises a `ValidationError` (`EXCLUSION_RESTRICTION_MISSING`) in that case. It can only compare column names: whether the variable really affects selection, and really has no effect of its own on the outcome, is your assumption to justify. A variable that barely affects selection gives large standard errors.

## Choosing the estimator

`HeckmanOptions(estimator="mle")` estimates the two equations together by maximum likelihood. It gives standard errors for `rho` and `sigma`, and `log_likelihood`, `aic` and `bic`. If the model is correct, it is asymptotically more efficient than the two-step estimator. It also relies more heavily on the joint normality of the errors, and it can fail where the two-step estimator does not: when the likelihood keeps increasing as `rho` approaches -1 or 1, `fit()` raises a `ComputationError` (`SELECTION_CORRELATION_AT_BOUND`). That happens mostly in small samples with strongly correlated errors; try another `solver`, use `"two_step"`, or change the regressors of the two equations.

```python
from econometricsmodels import HeckmanOptions

mle = Heckman(
    df,
    y="lwage",
    x=["educ", "exper"],
    selected="works",
    x_select=["educ", "exper", "kids"],
    options=HeckmanOptions(estimator="mle"),
).fit()

print(mle.params["auxiliary"])  # rho about 0.55 (two-step: 0.63), sigma about 0.52
print(mle.std_errors["auxiliary"]["rho"])
print(mle.log_likelihood, mle.aic, mle.bic)
```

In small samples the likelihood can have more than one maximum. `fit()` returns the one that the solver reaches from the two-step estimates, which is not guaranteed to be the highest (see [Definitions](../methods/heckman.md#more-than-one-maximum)). Treat an `"mle"` estimate with caution if `rho` is close to -1 or 1, or far from the two-step estimate. Fitting with another `solver` and comparing `log_likelihood` can reveal a higher maximum. Agreement with the two-step estimate does not show that the maximum found is the highest one.

## Reading the coefficients

The coefficients belong to two equations and an `"auxiliary"` block (the coefficient of the inverse Mills ratio, or `rho` and `sigma` with `"mle"`), so `params`, `std_errors`, `test_stats`, `p_values` and `conf_int` are nested dictionaries: first the equation, then the coefficient name. `param_names` lists the names by equation.

The output below is for the default two-step estimator.

```python
print(result.param_names)
# {"outcome": ["const", "educ", "exper"],
#  "selection": ["const", "educ", "exper", "kids"],
#  "auxiliary": ["inverse_mills_ratio"]}

print(result.params["outcome"]["educ"])  # effect on the mean of lwage in the population
print(result.params["selection"]["kids"])  # probit coefficient
print(result.params["auxiliary"]["inverse_mills_ratio"])  # rho * sigma

for row in result.params_table():
    print(row["equation"], row["param_name"], row["param"], row["std_error"])

table = pl.DataFrame(result.params_table())
```

The coefficients of the selection equation are probit coefficients, not changes in probability. A positive coefficient of the inverse Mills ratio means that the unobserved factors that make a row more likely to be selected also go with a higher outcome. For changes in the probability of selection or in the mean of the outcome, use [marginal effects](#predictions-and-marginal-effects).

`cov_params` has the same two levels on both sides: `result.cov_params["outcome"]["educ"]["selection"]["kids"]` is the covariance between a coefficient of the outcome equation and one of the selection equation.

## Standard errors

In the two-step estimator, the second step uses an estimated regressor (the inverse Mills ratio), and the errors of that regression are heteroskedastic, so the usual least squares standard errors are in general wrong (when `ρ` is not zero). `Heckman` never reports them; every `cov_type` accounts for both steps.

| `cov_type` | Use it when |
|---|---|
| `"classical"` (default) | You trust the model, including the joint normality of the errors (Heckman's analytical correction; for `"mle"`, the observed information) |
| `"opg"` | With `"mle"` only: like `"classical"`, it relies on the model being correct, but it builds the covariance matrix from the outer product of the scores instead of the second derivatives |
| `"hc0"`, `"hc1"` | You want standard errors that do not rely on the model's variance formula (a sandwich estimator); `"hc1"` adds a small-sample factor |
| `"cluster"` | You expect observations to be correlated within groups (name the column in `cluster=`) |

`"hc2"`, `"hc3"` and `"hac"` are not available. The coefficients, `sigma` and `rho` do not depend on `cov_type`.

Keep the default unless you have a reason to change it, and use `"cluster"` when the observations are grouped. The other types change only the standard errors, not the estimates: if the assumptions of the model about the errors fail (for example, `u` is not normal), the estimates themselves can be inconsistent, whichever `cov_type` you choose.

```python
from econometricsmodels import HeckmanOptions

robust = Heckman(
    df,
    y="lwage",
    x=["educ", "exper"],
    selected="works",
    x_select=["educ", "exper", "kids"],
    options=HeckmanOptions(cov_type="hc1"),
).fit()

print(result.std_errors["outcome"]["educ"], robust.std_errors["outcome"]["educ"])

# a made-up grouping of the rows, for illustration
grouped = df.with_columns((pl.int_range(pl.len()) % 50).alias("region"))
clustered = Heckman(
    grouped,
    y="lwage",
    x=["educ", "exper"],
    selected="works",
    x_select=["educ", "exper", "kids"],
    options=HeckmanOptions(cov_type="cluster", cluster="region"),
).fit()
print(clustered.std_errors["outcome"]["educ"])
```

With `"cluster"` there must be at least two clusters and more clusters than slope coefficients of the outcome equation.

## Testing for selection bias

If the errors of the two equations are uncorrelated (`ρ = 0`), a least squares regression on the selected rows is not biased by the selection. `fit()` tests this (`selection_bias_statistic`, `selection_bias_p_value`), using the standard error of the chosen `cov_type`. With the two-step estimator, this is the z statistic of the inverse Mills ratio. With `"mle"`, it is a Wald test on `atanh(ρ)`, so its p-value differs from that in the `"rho"` row of the coefficient table. A large p-value does not show that there is no bias: with a weak exclusion restriction the test has little power.

## Overall test and `rho`

`wald_statistic` and `wald_p_value` test that all slope coefficients of the outcome equation are zero. There is no R². The two-step estimator has no likelihood (`log_likelihood`, `aic` and `bic` are `None`).

The two-step estimate of `rho` can fall outside `[-1, 1]`. It is then set to `-1` or `1`, `sigma` is set to the absolute value of the coefficient of the inverse Mills ratio, and `rho_truncated` is `True`. This can happen when the model fits the data poorly, the sample is small or the exclusion restriction is weak.

```python
print(result.wald_statistic, result.wald_p_value, result.wald_df)
print(result.rho_truncated)  # False
```

## Predictions and marginal effects

`predict()`, `augment()` and `marginal_effects()` take a `target`, which says which quantity they report:

| `target` | Quantity | Use it to answer |
|---|---|---|
| `"expected_latent"` (default) | `x'β`, the mean of the outcome in the whole population (the "latent" outcome: `y` as it would be if observed on every row) | What would the outcome be for anyone, observed or not? |
| `"expected_selected"` | `x'β + ρσλ(z'γ)`, the mean of the outcome given selection, with `λ` the inverse Mills ratio | What do we expect to observe among the selected? |
| `"prob_selected"` | `Φ(z'γ)`, the probability of selection | How likely is the outcome to be observed? |

```python
# predict() returns a polars Series named "predicted_<target>"
latent = result.predict()
probability = result.predict(target="prob_selected")

# out-of-sample: new_data needs the columns that the target uses
new_data = pl.DataFrame({"educ": [12.0, 16.0], "exper": [5.0, 5.0], "kids": [0, 2]})
predicted = result.predict(new_data=new_data, target="expected_selected")

# augment() returns the data with the predictions as a new column
augmented = result.augment(target="prob_selected")

# the classification table of the selection equation (training data)
print(result.pred_table())
```

On the training data, `predict()` returns a value for every row, selected or not; a value is null only where a column used by the `target` is null on that row.

`marginal_effects()` returns the derivative of the chosen quantity with respect to each explanatory variable, with delta-method standard errors. For `"expected_selected"`, a variable that is in both equations has one row that adds its direct effect and its effect through selection. Use `at` to choose where the effects are evaluated: `"overall"` (default, the average over all rows, selected or not), `"mean"` or `"median"`. `marginal_effects_cov()` returns the covariance matrix of these effects as a dictionary of dictionaries keyed by column name; the square roots of its diagonal are the `std_error` column.

```python
for row in result.marginal_effects(target="expected_selected"):
    print(row["param_name"], row["effect"], row["std_error"])

cov = result.marginal_effects_cov(target="expected_selected")
print(cov["educ"]["exper"])
```

The value is the derivative for every variable, so for a 0/1 variable it is not the discrete change from 0 to 1. The definitions are in [Definitions: Heckman](../methods/heckman.md#marginal-effects).

## Convergence and separation

`solver`, `max_iter`, `tol` and `raise_on_non_convergence` of `HeckmanOptions` apply to the probit of the first step in the two-step estimator, and to the joint likelihood with `"mle"`. `converged` and `n_iter` describe that optimization. By default, non-convergence and [separation](../methods/logit.md#separation) of the selection equation raise a `ComputationError`. With `raise_on_non_convergence=False` the result is returned with `converged=False` where it can be computed; in the two-step estimator the second step uses the last iterate and can still fail, for example when separation makes the inverse Mills ratio collinear with the constant. With `"mle"`, a `rho` that runs to -1 or 1 is treated in the same way: by default `fit()` raises `SELECTION_CORRELATION_AT_BOUND`, and with `raise_on_non_convergence=False` it returns the point with `converged=False` unless the covariance matrix cannot be computed there. See [Solvers and convergence](../methods/logit.md#solvers-and-convergence).

An error raised while one of the two equations is checked or estimated, such as separation in the selection equation or collinear columns in the outcome equation, says which in the exception's `e.params["stage"]`: `"SELECTION_EQUATION"` or `"OUTCOME_EQUATION"`. Errors about an input column, such as a null in `x_select`, have no `stage` and name the column and the argument instead.

## See also

[Probit](probit.md), [Tobit](tobit.md) (a censored outcome, where a single equation determines both whether the outcome is censored and its value), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
