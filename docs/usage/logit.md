# Logit: usage

**Logit**: **Usage** · [Options and results](../api/logit.md) · [Definitions](../methods/logit.md)

`Logit` estimates a binary logistic regression model by maximum likelihood. The dependent variable `y` must be coded 0/1. With an intercept (the default), a `y` that has the same value in every row raises a `ValidationError`. For three or more ordered categories, use [OrderedLogit](ordered_logit.md) or [OrderedProbit](ordered_probit.md), and for categories with no order [MultinomialLogit](multinomial_logit.md). [Probit](probit.md) has the same interface as `Logit` with a normal link in place of the logistic one; see [Probit or Logit](probit.md#probit-or-logit) for how to choose between them.

```python
import polars as pl
from econometricsmodels import Logit

df = pl.DataFrame(
    {
        "y": [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "group": [1, 1, 2, 2, 3, 3, 4, 4],
    }
)

result = Logit(df, y="y", x=["x1"]).fit()

print(result.params)  # {"const": ..., "x1": ...}
print(result.std_errors)  # {"const": ..., "x1": ...}
print(result.pseudo_r_squared)
```

A positive coefficient raises the probability that `y` is 1. `math.exp(result.params["x1"])` is the odds ratio: the factor by which the odds of `y` being 1 change when `x1` increases by one unit. For changes in probability, use [marginal effects](#marginal-effects).

## Standard errors and solvers

`LogitOptions` supports `cov_type` (`"classical"`, `"opg"`, `"hc0"`, `"hc1"`, or `"cluster"`) and `solver` (`"newton"`, `"bfgs"`, or `"lbfgs"`); see [Options and results](../api/logit.md) for the full list of options. The coefficients do not depend on `cov_type`. The tests of individual coefficients and the confidence intervals use the normal distribution (`stat_dist` is `"normal"`); the overall likelihood-ratio test uses a chi-squared distribution. All three solvers target the same estimate; `"bfgs"` and `"lbfgs"` stop at a convergence criterion and agree with `"newton"` to about `2e-7` in relative terms (see [Solvers and convergence](../methods/logit.md#solvers-and-convergence)); use `"newton"` when the closest agreement is needed.

For the standard errors, keep the default `cov_type` unless you have a reason to change it, and use `"cluster"` when the observations are grouped.

| `cov_type` | Use it when |
|---|---|
| `"classical"` (default) | You trust the model specification (the inverse of the observed information matrix) |
| `"opg"` | You trust the model specification and want the estimate based on the outer product of the scores |
| `"hc0"`, `"hc1"` | You want standard errors that remain meaningful if the model is not exactly right (a sandwich estimator, see the note below the table); `"hc1"` rescales `"hc0"` by `n / (n - k)`, with `n` observations and `k` coefficients (the constant included) |
| `"cluster"` | You expect observations to be correlated within groups (name the column in `cluster=`) |

HC2, HC3 and HAC are not available for the maximum-likelihood models.

If the model is misspecified, the estimates need not be close to the effects you have in mind: they converge to the values that fit the data best in the likelihood sense (the "pseudo-true" parameters). The sandwich standard errors measure the uncertainty around those values; they do not correct the estimates. In particular, if the error of the latent outcome is heteroskedastic or not logistic, the estimates are generally inconsistent (they do not approach the true coefficients even in large samples), whichever `cov_type` you choose.

For `"cluster"` there must be more clusters than slope coefficients.

```python
from econometricsmodels import LogitOptions

robust = Logit(df, y="y", x=["x1"], options=LogitOptions(cov_type="hc0")).fit()
clustered = Logit(
    df, y="y", x=["x1"], options=LogitOptions(cov_type="cluster", cluster="group")
).fit()

print(robust.std_errors["x1"], clustered.std_errors["x1"])
print(result.converged, result.n_iter)  # convergence of the default solver
```

By default, a fit that does not converge raises a `ComputationError`; with `raise_on_non_convergence=False` the last iterate is returned with `converged=False` instead. A `ComputationError` is also raised for separation, where some combination of the regressors predicts the outcome perfectly, for all or some of the observations (for example, a dummy variable that equals 1 only when `y` is 1): no finite estimate exists then (see [Definitions: separation](../methods/logit.md#separation)).

## Overall test and fit statistics

`lr_statistic`, `lr_p_value` and `lr_df` give the likelihood-ratio test against the intercept-only model. `pseudo_r_squared` (McFadden), `log_likelihood`, `log_likelihood_null`, `aic` and `bic` are also available.

```python
print(result.lr_statistic, result.lr_p_value, result.lr_df)  # lr_df is 1
print(result.aic, result.bic)
```

## Predictions and marginal effects

### Predicted probabilities and classification table

`LogitResults.predict()` returns predicted probabilities (not a 0/1 class prediction, unlike `OLSResults.predict()`, which returns a point prediction of `y` — this is the standard statsmodels convention). With no arguments, it returns fitted probabilities for the training data; passing `new_data` returns out-of-sample predictions for new data instead (same `new_data` semantics as `OLSResults.predict()`). `pred_table()` returns a 2x2 classification (confusion) table for a given probability threshold (default 0.5), for the training data only.

```python
predicted = result.predict()
print(predicted)  # a polars Series named "predicted_probability"

new_data = pl.DataFrame({"x1": [1.0, 2.0]})
predicted = result.predict(new_data=new_data)
print(predicted)  # [0.11, 0.18] (probabilities for the two new rows)

table = result.pred_table()
for row in table:
    print(row["actual"], row["predicted_0"], row["predicted_1"])
```

`LogitResults.augment()` takes the same `new_data` argument as `predict()`, but returns a polars DataFrame (the source data plus a new `"predicted_probability"` column) instead of a Series, mirroring `OLSResults.augment()`.

```python
augmented = result.augment(new_data=new_data)
print(
    augmented
)  # original `new_data` columns, plus a "predicted_probability" column
```

### Marginal effects

`LogitResults.marginal_effects()` returns `dy/dx` for each explanatory variable (the constant term is excluded), with delta-method standard errors. The value is the derivative for every variable, so for a 0/1 variable it is not the discrete change from 0 to 1. Use `at` to choose the representative point: `"overall"` (default, average marginal effects), `"mean"`, or `"median"`.

```python
for row in result.marginal_effects():
    print(row["param_name"], row["effect"], row["std_error"], row["p_value"])

# Marginal effects evaluated at the mean of the explanatory variables
mean_effects = result.marginal_effects(at="mean")
```

`marginal_effects_cov()` returns the covariance matrix of these effects as a dictionary of dictionaries, like `cov_params`: the covariance of the effects of `a` and `b` is `result.marginal_effects_cov()["a"]["b"]`. The square roots of its diagonal are the `std_error` column of `marginal_effects()`. It takes the same `at` as `marginal_effects()`, and the constant term is excluded.

To ask whether two effects differ, divide the difference of the two `effect` values by the square root of `cov[a][a] + cov[b][b] - 2 * cov[a][b]`. Call `marginal_effects()` and `marginal_effects_cov()` with the same `at`.

```python
import random

rng = random.Random(0)
x1 = [rng.gauss(0, 1) for _ in range(300)]
x2 = [rng.gauss(0, 1) for _ in range(300)]
y = [float(0.8 * a - 0.5 * b + rng.gauss(0, 1) > 0) for a, b in zip(x1, x2)]
two = Logit(pl.DataFrame({"y": y, "x1": x1, "x2": x2}), y="y", x=["x1", "x2"]).fit()

effects = {row["param_name"]: row["effect"] for row in two.marginal_effects()}
cov = two.marginal_effects_cov()
diff = effects["x1"] - effects["x2"]
se = (cov["x1"]["x1"] + cov["x2"]["x2"] - 2 * cov["x1"]["x2"]) ** 0.5
print(diff, se, diff / se)  # the difference, its standard error and z
```

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`, as a dictionary of dictionaries keyed by coefficient name: the covariance of `const` and `x1` is `result.cov_params["const"]["x1"]`, and the standard errors are the square roots of its diagonal. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for an example that builds a standard error from it.

## See also

[Probit](probit.md), [Tobit](tobit.md), [MultinomialLogit](multinomial_logit.md), [OrderedLogit](ordered_logit.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
