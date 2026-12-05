# Probit: usage

**Probit**: **Usage** · [Options and results](../api/probit.md) · [Definitions](../methods/probit.md)

`Probit` estimates a binary probit regression model by maximum likelihood. The dependent variable `y` must be coded 0/1. The probability that `y` is 1 is `Φ(x'β)`, where `Φ` is the standard normal CDF. It is the same model as [Logit](logit.md) with a normal (probit) link instead of a logistic one; see [Probit or Logit](#probit-or-logit) below for how to choose between them. With an intercept (the default), a `y` that has the same value in every row raises a `ValidationError`. For three or more ordered categories, use [OrderedProbit](ordered_probit.md) or [OrderedLogit](ordered_logit.md).

```python
import polars as pl
from econometricsmodels import Probit

df = pl.DataFrame(
    {
        "y": [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "group": [1, 1, 2, 2, 3, 3, 4, 4],
    }
)

result = Probit(df, y="y", x=["x1"]).fit()

print(result.params)  # {"const": ..., "x1": ...}
print(result.std_errors)  # {"const": ..., "x1": ...}
print(result.pseudo_r_squared)
```

## Probit or Logit

Probit and [Logit](logit.md) differ only in the link function, which amounts to the distribution of the error of an unobserved continuous outcome: standard normal for Probit, standard logistic for Logit. The logistic distribution has a standard deviation of π/√3 ≈ 1.81 instead of 1, so the two models measure the coefficients on different scales. Logit estimates are typically about 1.6 to 1.8 times the probit ones (in the example above, about 1.6, both for `const` and for `x1`). The ratio is not reliable for an estimate that is close to zero relative to its standard error. Do not compare coefficients across the two models.

What can be compared are the predicted probabilities and the marginal effects, which are usually close (in the example above the probabilities differ by at most about 0.02, and the average marginal effect of `x1` is 0.108 for Probit and 0.104 for Logit). The choice is therefore mostly a matter of convention in your field: choose Logit if you want to report odds ratios, which the coefficients of Probit do not give. The two models have the same number of parameters, so their log-likelihoods, AIC and BIC can be compared directly (a higher log-likelihood, or a lower AIC, fits better). This is a comparison of fit, not a test, and in practice the difference is often small.

## Standard errors and solvers

`ProbitOptions` supports `cov_type` (`"classical"`, `"opg"`, `"hc0"`, `"hc1"`, or `"cluster"`) and `solver` (`"newton"`, `"bfgs"`, or `"lbfgs"`); see [Options and results](../api/probit.md) for the full list of options. The coefficients do not depend on `cov_type`. Tests and confidence intervals always use the normal distribution (`stat_dist` is `"normal"`). All three solvers target the same estimate; in the verification scenarios `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `2e-7` in relative terms, about `2e-6` near separation (see [Solvers and convergence](../methods/logit.md#solvers-and-convergence)). Use `"newton"` when the closest agreement is needed.

Keep the default unless you have a reason to change it, and use `"cluster"` when the observations are grouped.

| `cov_type` | Use it when |
|---|---|
| `"classical"` (default) | You trust the model specification (the inverse of the observed information matrix) |
| `"opg"` | You trust the model specification and want the estimate based on the outer product of the scores |
| `"hc0"`, `"hc1"` | You want standard errors that do not rely on the model being exactly right (a sandwich estimator; under misspecification they describe the pseudo-true parameters the estimate converges to); `"hc1"` rescales `"hc0"` by `n / (n - k)`, with `n` observations and `k` coefficients (the constant included) |
| `"cluster"` | You expect observations to be correlated within groups (name the column in `cluster=`) |

HC2, HC3 and HAC are not available for the maximum-likelihood models.

```python
from econometricsmodels import ProbitOptions

robust = Probit(df, y="y", x=["x1"], options=ProbitOptions(cov_type="hc0")).fit()
clustered = Probit(
    df, y="y", x=["x1"], options=ProbitOptions(cov_type="cluster", cluster="group")
).fit()

print(robust.std_errors["x1"], clustered.std_errors["x1"])
print(result.converged, result.n_iter)  # convergence of the default solver
```

A fit that does not converge raises a `ComputationError`, and so does data that are perfectly separated by a regressor: no finite estimate exists then (see [Definitions: separation](../methods/logit.md#separation)).

## Predictions and marginal effects

### Predicted probabilities and classification table

`ProbitResults.predict()` returns predicted probabilities, not a 0/1 class prediction. With no arguments it returns fitted probabilities for the training data; passing `new_data` (the columns of `x`, matched by name; the outcome is not needed) returns out-of-sample predictions instead. `pred_table()` returns a 2x2 classification (confusion) table for a given probability threshold (`threshold`, default 0.5), for the training data only.

```python
predicted = result.predict()
print(predicted)  # [0.10, 0.18, 0.29, ...] (a plain list of probabilities)

new_data = pl.DataFrame({"x1": [1.0, 2.0]})
predicted = result.predict(new_data=new_data)
print(predicted)  # [0.10, 0.18] (probabilities for the two new rows)

table = result.pred_table()
for row in table:
    print(row["actual"], row["predicted_0"], row["predicted_1"])
```

`ProbitResults.augment()` takes the same `new_data` argument as `predict()`, but returns a polars DataFrame (the source data plus a new `"predicted_probability"` column) instead of a plain list.

```python
augmented = result.augment(new_data=new_data)
print(
    augmented
)  # original `new_data` columns, plus a "predicted_probability" column
```

### Marginal effects

`ProbitResults.marginal_effects()` returns `dy/dx` for each explanatory variable (the constant term is excluded), with delta-method standard errors. The value is the derivative for every variable, so for a 0/1 variable it is not the discrete change from 0 to 1. Use `at` to choose the representative point: `"overall"` (default, average marginal effects), `"mean"`, or `"median"`.

```python
for row in result.marginal_effects():
    print(row["param_name"], row["effect"], row["std_error"], row["p_value"])

# Marginal effects evaluated at the mean of the explanatory variables
mean_effects = result.marginal_effects(at="mean")
```

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for its layout and for an example that builds a standard error from it.

## See also

[Logit](logit.md), [Tobit](tobit.md), [OrderedProbit](ordered_probit.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
