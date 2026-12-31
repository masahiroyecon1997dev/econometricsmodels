# Tobit: usage

**Tobit**: **Usage** · [Options and results](../api/tobit.md) · [Definitions](../methods/tobit.md)

`Tobit` estimates a censored normal regression model by maximum likelihood. The model has an unobserved (latent) outcome `y* = x'β + ε` with normal errors `ε ~ N(0, σ²)`. The observed `y` equals `y*` censored at a lower bound, an upper bound, or both. `TobitOptions.lower` (default `0.0`) and `upper` (default `None`) set the bounds; `None` means that side is not censored. With an intercept (the default), a `y` that has the same value in every row raises a `ValidationError`.

```python
import polars as pl
from econometricsmodels import Tobit, TobitOptions

df = pl.DataFrame(
    {
        "y": [0.0, 0.0, 1.2, 2.5, 3.1, 4.8, 6.0],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "group": [1, 1, 2, 2, 3, 3, 4],
    }
)

result = Tobit(df, y="y", x=["x1"]).fit()  # left-censored at 0 by default

print(result.params)  # {"const": ..., "x1": ..., "sigma": ...}
print(result.sigma)
print(result.wald_statistic, result.wald_p_value)
```

A coefficient is the effect of a regressor on the mean of the latent outcome `y*`, not on the mean of the observed `y`; for effects on the observed outcome, use [`marginal_effects()`](#predictions-and-marginal-effects).

`param_names` ends with `"sigma"` — the error standard deviation is reported as an estimated parameter with its own standard error. The test of the joint hypothesis that all slopes are zero is a Wald test (`wald_statistic` / `wald_p_value`). There is no likelihood-ratio test or pseudo R², because the log-likelihood of the intercept-only censored model has no closed form.

## Setting the censoring bounds

`TobitOptions(lower=..., upper=...)` gives the bounds. An observation is censored when `y` equals a bound exactly, so the bounds must have the same floating-point values as the data. A side set to `None` is not censored, and at least one bound is required.

```python
# Right-censored at 5.0 (for example a capped score): no lower bound
capped = pl.DataFrame(
    {
        "y": [0.5, 1.2, 2.0, 3.1, 3.8, 5.0, 5.0],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }
)
right = Tobit(
    capped, y="y", x=["x1"], options=TobitOptions(lower=None, upper=5.0)
).fit()

# Censored on both sides: at 0.0 below and at 5.0 above
both_sides = pl.DataFrame(
    {
        "y": [0.0, 0.0, 1.2, 2.5, 3.1, 5.0, 5.0],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }
)
two_sided = Tobit(
    both_sides, y="y", x=["x1"], options=TobitOptions(lower=0.0, upper=5.0)
).fit()
print(two_sided.params)
```

`fit()` raises a `ValidationError` if both bounds are `None`, if `lower >= upper`, if a bound is NaN or infinite, if a value of `y` lies outside the bounds, or if no observation lies strictly between the bounds.

## Standard errors and solvers

`TobitOptions` supports `cov_type` (`"classical"`, `"opg"`, `"hc0"`, `"hc1"`, or `"cluster"`) and `solver` (`"newton"`, `"bfgs"`, or `"lbfgs"`); see [Options and results](../api/tobit.md) for the full list of options. The coefficients and `sigma` do not depend on `cov_type`. The tests of individual parameters and the confidence intervals use the normal distribution; the overall Wald test uses a chi-squared distribution. All three solvers target the same estimate; in the verification scenarios `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `2e-7` in relative terms (see [Solvers and convergence](../methods/logit.md#solvers-and-convergence)). Use `"newton"` when the closest agreement is needed.

For the standard errors, keep the default `cov_type` unless you have a reason to change it, and use `"cluster"` when the observations are grouped.

| `cov_type` | Use it when |
|---|---|
| `"classical"` (default) | You trust the model specification (the inverse of the observed information matrix) |
| `"opg"` | You trust the model specification and want the estimate based on the outer product of the scores |
| `"hc0"`, `"hc1"` | You want standard errors that remain meaningful if the model is not exactly right (a sandwich estimator, see the note below the table); `"hc1"` rescales `"hc0"` by `n / (n - p)`, with `n` observations and `p` parameters (the coefficients, the constant included, and `sigma`) |
| `"cluster"` | You expect observations to be correlated within groups (name the column in `cluster=`) |

HC2, HC3 and HAC are not available for the maximum-likelihood models.

If the model is misspecified, the estimates need not be close to the effects you have in mind: they converge to the values that fit the data best in the likelihood sense (the "pseudo-true" parameters). The sandwich standard errors measure the uncertainty around those values; they do not correct the estimates. In particular, if the errors of the latent outcome are heteroskedastic or not normal, the Tobit estimates are generally inconsistent (they do not approach the true values even in large samples), whichever `cov_type` you choose.

```python
robust = Tobit(df, y="y", x=["x1"], options=TobitOptions(cov_type="hc0")).fit()
clustered = Tobit(
    df, y="y", x=["x1"], options=TobitOptions(cov_type="cluster", cluster="group")
).fit()

print(robust.std_errors["x1"], clustered.std_errors["x1"])
print(result.converged, result.n_iter)  # convergence of the default solver
```

For `"cluster"` there must be more clusters than slope coefficients. By default, a fit that does not converge raises a `ComputationError`.

## Predictions and marginal effects

`predict()`, `augment()` and `marginal_effects()` take a `target`, which says which quantity they report:

| `target` | Quantity | Use it to answer |
|---|---|---|
| `"expected_latent"` | `E[y* | x]`, which equals `x'β`; the mean of the uncensored latent outcome | What would the outcome be without censoring? |
| `"expected_observed"` (default) | `E[y | x]`: the censoring-adjusted mean of the observed outcome | What do we expect to observe, censoring included? |
| `"prob_uncensored"` | `P(lower < y < upper | x)` | How likely is the outcome to be strictly inside the bounds? |
| `"expected_uncensored"` | `E[y | lower < y < upper, x]`: the mean among uncensored observations (`E[y | y > 0, x]` for a single lower bound of 0) | Among those not at a bound, what do we expect? |

`marginal_effects()` returns the derivative of the chosen quantity with respect to each explanatory variable, so its effect depends on the `target`. Use `at` to choose where the effect is evaluated: `"overall"` (default, the average of the effects over the observations), `"mean"` or `"median"` (the effect at the mean or median of the regressors). Standard errors use the delta method, and the constant term is excluded. The value is the derivative for every variable, so for a 0/1 variable it is not the discrete change from 0 to 1. The definitions are in [Definitions: Tobit](../methods/tobit.md#predictions-and-marginal-effects-target).

```python
for row in result.marginal_effects(target="expected_observed"):
    print(row["param_name"], row["effect"], row["std_error"])

# predict() returns a polars Series named "predicted_<target>"
fitted = result.predict(target="expected_observed")

# out-of-sample: new_data needs the columns of x, matched by name
new_data = pl.DataFrame({"x1": [1.0, 2.0]})
predicted = result.predict(new_data=new_data, target="expected_observed")
```

`marginal_effects_cov()` returns the covariance matrix of these effects as a dictionary of dictionaries, like `cov_params`: the covariance of the effects of `a` and `b` is `result.marginal_effects_cov()["a"]["b"]`. The square roots of its diagonal are the `std_error` column of `marginal_effects()`. It takes the same `at` and `target` as `marginal_effects()`, and the constant term and `"sigma"` are excluded.

To ask whether two effects differ, divide the difference of the two `effect` values by the square root of `cov[a][a] + cov[b][b] - 2 * cov[a][b]`. Call `marginal_effects()` and `marginal_effects_cov()` with the same `at` and `target`.

```python
import random

rng = random.Random(0)
x1 = [rng.gauss(0, 1) for _ in range(300)]
x2 = [rng.gauss(0, 1) for _ in range(300)]
y = [max(0.0, 0.5 + 0.8 * a - 0.5 * b + rng.gauss(0, 1)) for a, b in zip(x1, x2)]
two = Tobit(pl.DataFrame({"y": y, "x1": x1, "x2": x2}), y="y", x=["x1", "x2"]).fit()

target = "expected_observed"
effects = {row["param_name"]: row["effect"] for row in two.marginal_effects(target=target)}
cov = two.marginal_effects_cov(target=target)
diff = effects["x1"] - effects["x2"]
se = (cov["x1"]["x1"] + cov["x2"]["x2"] - 2 * cov["x1"]["x2"]) ** 0.5
print(diff, se, diff / se)  # the difference, its standard error and z
```

`augment()` takes the same `target`/`new_data` arguments as `predict()`, but returns a polars DataFrame instead of a Series. The appended column is named `"predicted_{target}"` (e.g. `"predicted_expected_observed"`), since `predict()`'s meaning depends on `target` — this also lets you call `augment()` once per `target` on the same DataFrame without a column name collision.

```python
augmented = result.augment(target="expected_observed")
print(augmented)  # original columns, plus "predicted_expected_observed"

# Stack a second target onto the same DataFrame without a name collision
augmented = result.augment(new_data=augmented, target="prob_uncensored")
```

## Censoring fit check

`censoring_fit_check()` compares the observed share of observations in each category (`"lower"` / `"uncensored"` / `"upper"`; a side without a bound has no category) with the share the model implies. A large gap suggests the censored-normal model does not describe the data well.

```python
for row in result.censoring_fit_check():
    print(row["category"], row["observed_rate"], row["model_implied_rate"])
```

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`, as a dictionary of dictionaries keyed by coefficient name: the covariance of `const` and `x1` is `result.cov_params["const"]["x1"]`, and the standard errors are the square roots of its diagonal. It also contains `"sigma"`, as the last row and column. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for an example that builds a standard error from it.

## See also

[Logit](logit.md), [Probit](probit.md), [Heckman](heckman.md) (the outcome is observed only for a selected part of the rows, with a separate equation for selection), [MultinomialLogit](multinomial_logit.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
