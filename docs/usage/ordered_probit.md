# OrderedProbit: usage

**OrderedProbit**: **Usage** · [Options and results](../api/ordered_probit.md) · [Definitions](../methods/ordered_probit.md)

`OrderedProbit` estimates an ordered probit regression model by maximum likelihood. Use it when the outcome has three or more categories with a natural order, such as a rating from 1 to 5 or "low / medium / high", but the distances between the categories have no meaning. It is the same model as [OrderedLogit](ordered_logit.md) with a normal (probit) link instead of a logistic one: the unobserved continuous outcome behind the categories has a normally distributed error. See [Ordered probit or ordered logit](#ordered-probit-or-ordered-logit) below for how to choose between them.

The dependent variable `y` must code the categories as consecutive integers, from the lowest category to the highest: for example 1, 2, 3, or 0, 1, 2, 3 (any starting value is allowed, including negative codes). It needs from 3 to 30 categories, and every code between the lowest and the highest must occur. With two categories, use [Probit](probit.md) or [Logit](logit.md). If a code is missing, first check whether that category is really empty or the data has an error; the codes are not renumbered for you. To renumber the observed codes as 0, 1, 2, ..., use `pl.col("rating").rank("dense") - 1`.

```python
import polars as pl
from econometricsmodels import OrderedProbit

df = pl.DataFrame(
    {
        "rating": [1, 1, 2, 1, 2, 3, 2, 3, 3, 2, 1, 3, 2, 2, 3, 1],
        "x1": [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
            9.0, 3.5, 2.5, 7.5, 4.5, 6.5, 5.5, 3.0,
        ],
        "x2": [
            0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        ],
        "group": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
    }
)

result = OrderedProbit(df, y="rating", x=["x1", "x2"]).fit()

print(result.params)  # {"x1": 0.85, "x2": -0.07, "1|2": 2.87, "2|3": 5.33}
print(result.std_errors)  # the same keys
print(result.pseudo_r_squared)
```

There is no `include_intercept` option, and no `"const"` coefficient: the cutpoints play the role of the intercept. Do not add a constant column to `x` yourself; a column with the same value in every row is rejected with a `ValidationError` (see [Validation and errors](../guide/validation.md#method-specific)).

If your outcome is a polars `Enum` with the categories in order, `pl.col("rating").to_physical()` gives their positions (0, 1, 2, ...) as integers that keep that order. A `String` or `Categorical` column does not carry the order of your categories (a `Categorical` sorts its labels as text, and its `to_physical()` codes follow the order in which the values first appear), so map its labels to integer codes yourself.

## Coefficients and cutpoints

The parameter-level fields (`params`, `std_errors`, `test_stats`, `p_values`, `conf_int`, `cov_params` and `params_table()`) list the slope coefficients, one per column of `x`, followed by the `K - 1` cutpoints (`K` is the number of categories). A cutpoint separates two adjacent categories and is named after their codes joined by `|`: with codes 1 to 3 the cutpoints are `"1|2"` and `"2|3"`. The names come from your codes, so with codes 0 to 2 they would be `"0|1"` and `"1|2"`.

To work with the cutpoints without parsing these names, use `categories` (the codes, in increasing order), `cutpoints` (the values, in the same order) and `cutpoint_names` (their keys in `params`). `cutpoints[j]` lies between `categories[j]` and `categories[j + 1]`.

```python
print(result.categories)  # [1, 2, 3]
print(result.cutpoint_names)  # ["1|2", "2|3"]
print(result.cutpoints)  # [2.87, 5.33]

for name, value in zip(result.cutpoint_names, result.cutpoints):
    print(name, value, result.std_errors[name])
```

A positive coefficient moves probability towards the higher categories. The model has a latent outcome whose error has a standard deviation of 1, so `result.params["x1"]` is the shift of that latent outcome, in standard deviations of the error, when `x1` increases by one unit. Unlike those of OrderedLogit, the coefficients have no odds-ratio interpretation. The model assumes that the same coefficients apply at every cutpoint (the parallel-lines assumption, see [Definitions](../methods/ordered_probit.md#parallel-lines)); no test of this assumption is implemented. For the change in the probability of each category, use [marginal effects](#marginal-effects).

## Ordered probit or ordered logit

OrderedProbit and [OrderedLogit](ordered_logit.md) differ only in the distribution of the latent error: standard normal here, standard logistic there. The logistic distribution has a standard deviation of π/√3 ≈ 1.81 instead of 1, so the two models measure the coefficients and the cutpoints on different scales. When neither the lowest nor the highest category is rare, ordered logit estimates are typically about 1.6 to 1.8 times the ordered probit ones (in the example above, 1.67 for `x1` and 1.64 and 1.67 for the cutpoints); with a rare end category the ratio can be well above that. The ratio is not reliable for an estimate that is close to zero relative to its standard error: for `x2` it is 2.7. Do not compare coefficients across the two models.

What can be compared are the predicted probabilities and the [marginal effects](#marginal-effects), which are usually very close (in the example above the probabilities differ by at most about 0.02, and the average marginal effect of `x1` on category 1 is -0.139 here and -0.140 for OrderedLogit). The choice is therefore mostly a matter of convention in your field: choose OrderedLogit if you want to report odds ratios, and OrderedProbit if your field reports probit models or to match a binary Probit fitted elsewhere in the analysis. The two models have the same number of parameters, so their log-likelihoods, AIC and BIC can be compared directly (a higher log-likelihood, or a lower AIC, fits better). This is a comparison of fit, not a test, and in practice the difference is often small.

## Standard errors and solvers

`OrderedProbitOptions` takes the same `cov_type` (`"classical"`, `"opg"`, `"hc0"`, `"hc1"` or `"cluster"`) and `solver` (`"newton"`, `"bfgs"` or `"lbfgs"`) as `ProbitOptions`; see [Options and results](../api/ordered_probit.md) for the full list. The estimates do not depend on `cov_type`, and the tests of individual parameters and the confidence intervals use the normal distribution (`stat_dist` is `"normal"`), and the overall likelihood-ratio test uses a chi-squared distribution. All three solvers target the same estimate; in the verification scenarios `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `2e-7` in relative terms (see [Solvers and convergence](../methods/ordered_probit.md#solvers-and-convergence)). Use `"newton"` when the closest agreement is needed.

For the standard errors, keep the default `cov_type` unless you have a reason to change it, and use `"cluster"` when the observations are grouped.

| `cov_type` | Use it when |
|---|---|
| `"classical"` (default) | You trust the model specification (the inverse of the observed information matrix) |
| `"opg"` | You trust the model specification and want the estimate based on the outer product of the scores |
| `"hc0"`, `"hc1"` | You want standard errors that remain meaningful if the model is not exactly right (a sandwich estimator, see the note below the table); `"hc1"` rescales `"hc0"` by `n / (n - p)`, with `n` observations and `p` parameters (the slope coefficients and the cutpoints) |
| `"cluster"` | You expect observations to be correlated within groups (name the column in `cluster=`) |

HC2, HC3 and HAC are not available for the maximum-likelihood models.

If the model is misspecified, the estimates need not be close to the effects you have in mind: they converge to the values that fit the data best in the likelihood sense (the "pseudo-true" parameters). The sandwich standard errors measure the uncertainty around those values; they do not correct the estimates. In particular, if the error of the latent outcome is heteroskedastic or not normal, the estimates are generally inconsistent (they do not approach the true values even in large samples), whichever `cov_type` you choose.

```python
from econometricsmodels import OrderedProbitOptions

clustered = OrderedProbit(
    df,
    y="rating",
    x=["x1", "x2"],
    options=OrderedProbitOptions(cov_type="cluster", cluster="group"),
).fit()

print(clustered.std_errors["x1"])
print(result.converged, result.n_iter)  # convergence of the default solver
```

For `"cluster"` there must be more clusters than slope coefficients; the cutpoints are not counted. A fit that does not converge raises a `ComputationError`, and so does data in which some combination of the regressors puts the categories in order (separation, for example a dummy variable that equals 1 only in the highest category): no finite estimate exists then (see [Definitions: separation](../methods/ordered_probit.md#separation)).

## Checking that the data determine the cutpoints

When one category lies far from the others in the linear index and the remaining categories overlap only slightly, the cutpoint next to it can be almost undetermined even though a finite estimate exists. The fit still reports `converged=True`, but that cutpoint and its standard error change with `tol` and with `solver`. `cutpoint_identification_check()` divides each cutpoint's standard error by the range of the fitted linear index and flags the cutpoints for which the ratio is at least 1. It is a post-estimation diagnostic: `fit()` does not run it.

```python
check = result.cutpoint_identification_check()
print(check.se_ratio)   # {"1|2": 0.02, "2|3": 0.02}: one ratio per cutpoint
print(check.flagged)    # [] when no cutpoint is flagged
```

For a flagged cutpoint, do not read the cutpoint, its standard error or its test; the slopes and the other cutpoints are not affected. `check.to_dict()` gives a plain `dict`. See [Definitions: flat likelihood in a cutpoint](../methods/ordered_probit.md#flat-likelihood-in-a-cutpoint).

## Overall test and fit statistics

`lr_statistic`, `lr_p_value` and `lr_df` give the likelihood-ratio test against the model with the cutpoints only, so `lr_df` is the number of slope coefficients. `pseudo_r_squared` (McFadden), `log_likelihood`, `log_likelihood_null`, `aic` and `bic` are also available; `aic` and `bic` count the slope coefficients and the cutpoints.

```python
print(result.lr_statistic, result.lr_p_value, result.lr_df)  # lr_df is 2
print(result.aic, result.bic)
```

## Predicted probabilities and classification table

`OrderedProbitResults.predict()` returns the predicted probability of every category, not a predicted category. The result is a dictionary keyed by the category code as a string (`"1"`, `"2"`, ...), in the order of `categories`; each value is a polars `Series` of the probabilities in row order, named `"predicted_probability_<code>"` like the columns of `augment()`, and for each row they sum to 1. `pl.DataFrame(result.predict())` turns it into a table with one column per category. With no arguments it uses the training data; passing `new_data` (the columns of `x`, matched by name; the outcome is not needed) returns out-of-sample predictions instead, with the same `new_data` semantics as `OLSResults.predict()`.

```python
probabilities = result.predict()
print(probabilities["3"][:3])  # probability of category 3 in the first three rows

new_data = pl.DataFrame({"x1": [2.0, 8.0], "x2": [0.0, 1.0]})
print(pl.DataFrame(result.predict(new_data=new_data)))  # columns "1", "2", "3"
```

`OrderedProbitResults.augment()` takes the same `new_data` argument, but returns a polars DataFrame: the source data plus one `"predicted_probability_<code>"` column per category (here `"predicted_probability_1"` to `"predicted_probability_3"`). If the data already has a column with one of these names, it raises a `ValidationError` instead of overwriting it.

```python
augmented = result.augment(new_data=new_data)
print(augmented.columns)
# ["x1", "x2", "predicted_probability_1", "predicted_probability_2",
#  "predicted_probability_3"]
```

`pred_table()` returns a classification (confusion) table for the training data: one row per actual category, with `actual` (the code) and a `predicted_<code>` count for every category. Each observation is assigned to the category with the highest predicted probability (ties go to the lower code).

```python
for row in result.pred_table():
    print(row)  # {"actual": 1, "predicted_1": 4.0, "predicted_2": 1.0, ...}
```

Classifying by the highest probability rarely predicts small categories (those with a small share of the sample, or a narrow interval between their cutpoints), because their probability is seldom the largest even for the observations that are in them. A column of zeros in the table is therefore common even when the model fits well. Look at the predicted probabilities, not only at the table, to judge how well the model describes such a category.

## Marginal effects

`OrderedProbitResults.marginal_effects()` returns the effect of each column of `x` on the probability of each category, with delta-method standard errors: one row per (column, category), ordered by the columns of `x` and, within a column, by increasing category. Each row has the keys `param_name`, `category` (the category code), `effect`, `std_error`, `test_stat`, `p_value`, `conf_lower` and `conf_upper`. For each column the effects sum to zero over the categories, because the probabilities do. The value is the derivative for every column, so for a 0/1 column it is not the discrete change from 0 to 1. Use `at` to choose the representative point: `"overall"` (default, average marginal effects), `"mean"`, or `"median"`.

```python
for row in result.marginal_effects():
    print(row["param_name"], row["category"], row["effect"], row["std_error"])
# x1 1 -0.139 ...
# x1 2 0.019 ...
# x1 3 0.120 ...
# x2 1 ...

# Marginal effects evaluated at the mean of the columns of x
mean_effects = result.marginal_effects(at="mean")
```

`marginal_effects_cov()` returns the covariance matrix of these effects as a dictionary of dictionaries, like `cov_params`, with one key per (column, category) written `"name[code]"`, in the row order of `marginal_effects()`: `"x1[2]"` is the effect of `x1` on the probability of category `2`, and the covariance of `"x1[2]"` and `"x2[3]"` is `result.marginal_effects_cov()["x1[2]"]["x2[3]"]`. The square roots of its diagonal are the `std_error` column of `marginal_effects()`. It includes the covariance between categories, so the variance of a contrast such as the effect of `x1` on category 2 minus its effect on category 3 is `cov["x1[2]"]["x1[2]"] + cov["x1[3]"]["x1[3]"] - 2 * cov["x1[2]"]["x1[3]"]`. The matrix is singular: for each column the effects sum to zero over the categories, and all effects are functions of the `k + K - 1` parameters and one combination of them leaves every effect unchanged to first order, so its rank is at most `min(k * (K - 1), k + K - 2)`. Do not invert it, for example to build a joint test of all effects.

```python
cov = result.marginal_effects_cov()
print(cov["x1[2]"]["x1[2]"] ** 0.5)  # the standard error of the effect of x1 on category 2
```

Read a row as the change in the probability of that category for a one-unit increase in the column: here, on average over the sample, a one-unit increase in `x1` lowers the probability of category 1 by about 0.14 (14 percentage points) and raises that of category 3 by about 0.12. With a positive coefficient the effect on the lowest category is negative and the effect on the highest category is positive; an intermediate category can move either way. The definition is on the [definitions page](../methods/ordered_probit.md#marginal-effects).

## Covariance matrix of the parameters

`result.cov_params` is the covariance matrix of the slope coefficients and the cutpoints under your `cov_type`, as a dictionary of dictionaries keyed by parameter name: the covariance of `x1` and the cutpoint `"1|2"` is `result.cov_params["x1"]["1|2"]`, and the standard errors are the square roots of its diagonal. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for an example that builds a standard error from it.

## See also

[OrderedLogit](ordered_logit.md), [Probit](probit.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
