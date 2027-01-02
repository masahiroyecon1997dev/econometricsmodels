# MultinomialLogit: usage

**MultinomialLogit**: **Usage** · [Options and results](../api/multinomial_logit.md) · [Definitions](../methods/multinomial_logit.md)

`MultinomialLogit` estimates a multinomial logistic regression model (multinomial logit) by maximum likelihood. Use it when the outcome has three or more categories with no natural order, such as the mode of transport (car, bus, train) or a choice among brands. If the categories are ordered, such as a rating from 1 to 5, see [OrderedLogit](ordered_logit.md) and [OrderedProbit](ordered_probit.md). With two categories, use [Logit](logit.md) or [Probit](probit.md).

The dependent variable `y` must code the categories as consecutive integers: for example 0, 1, 2, or 1, 2, 3 (any starting value is allowed, including negative codes). It needs from 3 to 10 categories, and every code between the lowest and the highest must occur. The order of the codes has no meaning. If a code is missing, first check whether that category is really empty or the data has an error; the codes are not renumbered for you. To renumber the observed codes as 0, 1, 2, ..., use `pl.col("mode").rank("dense") - 1`. A `String`, `Categorical` or `Enum` column is not accepted, so map your labels to integer codes yourself, for example with `pl.col("mode").replace_strict({"car": 0, "bus": 1, "train": 2})`.

The same columns of `x` enter the equation of every category, so `x` describes the observation (the person who chooses, for example), not the alternative. A model with a single coefficient for a regressor that differs between the alternatives, such as the price of each mode of transport, is a conditional logit model, which is not implemented.

```python
import polars as pl
from econometricsmodels import MultinomialLogit

# Mode of transport: 0 = car, 1 = bus, 2 = train.
df = pl.DataFrame(
    {
        "mode": [
            1, 0, 1, 1, 2, 2, 2, 1, 1, 2, 2, 2,
            0, 1, 1, 1, 2, 2, 2, 2, 2, 0, 0, 0,
        ],
        "income": [
            2.9, 5.8, 1.1, 2.9, 7.7, 2.2, 5.2, 1.5, 3.4, 4.8, 6.7, 7.4,
            8.0, 2.7, 6.0, 4.1, 5.7, 8.4, 6.4, 8.7, 6.7, 5.6, 7.8, 7.4,
        ],
        "distance": [
            5.4, 6.0, 7.7, 9.0, 4.8, 6.1, 6.9, 7.1, 1.2, 6.8, 8.4, 4.6,
            1.8, 8.7, 3.4, 3.8, 8.2, 7.9, 2.3, 8.2, 2.7, 3.3, 8.9, 4.3,
        ],
        "region": [1, 2, 3, 4, 5, 6, 7, 8] * 3,
    }
)

result = MultinomialLogit(df, y="mode", x=["income", "distance"]).fit()

print(result.base_category)  # 0
print(result.params["1"])  # {"const": 9.11, "income": -1.51, "distance": -0.17}
print(result.params["2"]["income"])  # -0.28
print(result.std_errors["1"]["income"])  # 0.63
print(result.pseudo_r_squared)
```

## Coefficients and the base category

The coefficients of one category, the base category, are fixed at zero, and every other category has its own set of coefficients. By default the base category is the smallest code in `y`; set `base_category` to choose another one.

The coefficient-level fields (`params`, `std_errors`, `test_stats`, `p_values` and `conf_int`) are therefore nested dictionaries: first the category, then the coefficient name. The outer keys are the codes as strings (`str(code)`) of every category except the base category, and the inner keys are `param_names` (`"const"` and then the columns of `x`). `categories` lists all the codes, including the base category.

```python
print(result.categories)  # [0, 1, 2]
print(result.param_names)  # ["const", "income", "distance"]
print(list(result.params))  # ["1", "2"]
```

A coefficient compares its category with the base category: `result.params["1"]["income"]` is the change in `ln(P(mode = 1) / P(mode = 0))` when `income` increases by one unit, and `math.exp()` of it is the factor by which the odds of bus against car change. A negative coefficient does not mean that the probability of bus falls, because the probabilities of the base category and of the other categories change at the same time. For the change in the probability of each category, use [marginal effects](#marginal-effects).

Changing the base category changes the coefficients, their standard errors and tests, but not the model: the fitted probabilities, the log-likelihood and the marginal effects are the same.

```python
from econometricsmodels import MultinomialLogitOptions

train_base = MultinomialLogit(
    df,
    y="mode",
    x=["income", "distance"],
    options=MultinomialLogitOptions(base_category=2),
).fit()

print(list(train_base.params))  # ["0", "1"]
print(train_base.params["1"]["income"])  # -1.23, which is -1.51 - (-0.28)
```

`params_table()` lists the same results with one row per category and coefficient, which is convenient for a table or a JSON response. Each row has the keys `param_name`, `category` (the category code), `param`, `std_error`, `test_stat`, `p_value`, `conf_lower` and `conf_upper`.

```python
for row in result.params_table():
    print(row["category"], row["param_name"], row["param"], row["std_error"])

table = pl.DataFrame(result.params_table())
```

The model assumes independence of irrelevant alternatives (IIA): the odds between two categories do not depend on which other categories exist or on their characteristics. It is restrictive when some categories are close substitutes for each other. No test of this assumption is implemented; see [Definitions](../methods/multinomial_logit.md#independence-of-irrelevant-alternatives).

## Standard errors and solvers

`MultinomialLogitOptions` takes the same options as `LogitOptions`, plus `base_category`; see [Options and results](../api/multinomial_logit.md) for the full list. The estimates do not depend on `cov_type`. The tests of individual coefficients and the confidence intervals use the normal distribution (`stat_dist` is `"normal"`), and the overall likelihood-ratio test uses a chi-squared distribution. For the standard errors, keep the default `cov_type` unless you have a reason to change it, and use `"cluster"` when the observations are grouped.

| `cov_type` | Use it when |
|---|---|
| `"classical"` (default) | You trust the model specification (the inverse of the observed information matrix) |
| `"opg"` | You trust the model specification and want the estimate based on the outer product of the scores |
| `"hc0"`, `"hc1"` | You want standard errors that remain meaningful if the model is not exactly right (a sandwich estimator); `"hc1"` rescales `"hc0"` by `n / (n - p)`, with `n` observations and `p` coefficients in all categories |
| `"cluster"` | You expect observations to be correlated within groups (name the column in `cluster=`) |

HC2, HC3 and HAC are not available for the maximum-likelihood models. If the model is misspecified, the estimates converge to the values that fit the data best in the likelihood sense (the "pseudo-true" parameters). The sandwich standard errors measure the uncertainty around those values; they do not correct the estimates.

```python
clustered = MultinomialLogit(
    df,
    y="mode",
    x=["income", "distance"],
    options=MultinomialLogitOptions(cov_type="cluster", cluster="region"),
).fit()

print(clustered.std_errors["1"]["income"])
print(result.converged, result.n_iter)  # convergence of the default solver
```

For `"cluster"` there must be more clusters than slope coefficients, counted over all categories: here 2 columns in `x` times 2 categories other than the base category, so at least 5 clusters.

All three solvers, `"newton"` (the default), `"bfgs"` and `"lbfgs"`, target the same estimate; in the verification scenarios `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `4e-6` in relative terms. With strongly correlated regressors or many coefficients, `"newton"` with the default `tol` can leave the estimate slightly off the maximum while still counting as converged; use a smaller `tol` (for example `1e-8`) when you need the estimate as close to the maximum as possible.

## Separation

By default, a fit that does not converge raises a `ComputationError`, and so does separated data: data in which some combination of the regressors rules out categories for some observations (for example, a dummy variable that equals 1 only in one category), so that no finite estimate exists. With `raise_on_non_convergence=False` the result is returned with `converged=False` instead. The separation check runs whenever the optimizer converges. Its cost grows quickly with the number of coefficients, so a model with many regressors and categories can spend most of its time in it. See [Definitions: separation](../methods/multinomial_logit.md#separation), including what happens when the check cannot be completed numerically.

## Overall test and fit statistics

`lr_statistic`, `lr_p_value` and `lr_df` give the likelihood-ratio test against the model with intercepts only, so, with an intercept, `lr_df` is the number of slope coefficients in all categories. `pseudo_r_squared` (McFadden), `log_likelihood`, `log_likelihood_null`, `aic` and `bic` are also available; `aic` and `bic` count the coefficients of all categories.

```python
print(result.lr_statistic, result.lr_p_value, result.lr_df)  # lr_df is 4
print(result.aic, result.bic)
```

With `include_intercept=False` the model with intercepts only is a restricted version of the fitted model only if the columns of `x` can form a constant (for example, one dummy for every level of a categorical variable). Otherwise the LR statistic can be negative, and the test and the pseudo R-squared are not meaningful.

## Predicted probabilities and classification table

`MultinomialLogitResults.predict()` returns the predicted probability of every category, including the base category, not a predicted category. The result is a dictionary keyed by the category code as a string (`"0"`, `"1"`, ...), in the order of `categories`; each value is a polars `Series` of the probabilities in row order, named `"predicted_probability_<code>"` like the columns of `augment()`, and for each row they sum to 1. `pl.DataFrame(result.predict())` turns it into a table with one column per category. With no arguments it uses the training data; passing `new_data` (the columns of `x`, matched by name; the outcome is not needed) returns out-of-sample predictions instead.

```python
probabilities = result.predict()
print(probabilities["2"][:3])  # probability of the train in the first three rows

new_data = pl.DataFrame({"income": [2.0, 8.0], "distance": [3.0, 7.0]})
print(pl.DataFrame(result.predict(new_data=new_data)))  # columns "0", "1", "2"
```

`MultinomialLogitResults.augment()` takes the same `new_data` argument, but returns a polars DataFrame: the source data plus one `"predicted_probability_<code>"` column per category. If the data already has a column with one of these names, it raises a `ValidationError` instead of overwriting it.

```python
augmented = result.augment(new_data=new_data)
print(augmented.columns)
# ["income", "distance", "predicted_probability_0",
#  "predicted_probability_1", "predicted_probability_2"]
```

`pred_table()` returns a classification (confusion) table for the training data: one row per actual category, with `actual` (the code) and a `predicted_<code>` count for every category. Each observation is assigned to the category with the highest predicted probability (ties go to the lower code).

```python
for row in result.pred_table():
    print(row)  # {"actual": 0, "predicted_0": 1.0, "predicted_1": 0.0, ...}
```

Classifying by the highest probability rarely predicts small categories (those with a small share of the sample), because their probability is seldom the largest even for the observations that are in them. A column of zeros in the table can therefore occur even when the model fits well. Look at the predicted probabilities, not only at the table.

## Marginal effects

`MultinomialLogitResults.marginal_effects()` returns the effect of each column of `x` on the probability of each category, including the base category, with delta-method standard errors: one row per (column, category), ordered by the columns of `x` and, within a column, by increasing category. Each row has the keys `param_name`, `category` (the category code), `effect`, `std_error`, `test_stat`, `p_value`, `conf_lower` and `conf_upper`. For each column the effects sum to zero over the categories, because the probabilities always sum to 1. The sign of an effect can differ from the sign of the coefficient of the same column and category. The value is the derivative for every column, so for a 0/1 column it is not the discrete change from 0 to 1. Use `at` to choose the representative point: `"overall"` (default, average marginal effects), `"mean"`, or `"median"`.

```python
for row in result.marginal_effects():
    print(row["param_name"], row["category"], row["effect"], row["std_error"])
# income 0 0.063 ...
# income 1 -0.115 ...
# income 2 0.052 ...
# distance 0 ...

# Marginal effects evaluated at the mean of the columns of x
mean_effects = result.marginal_effects(at="mean")
```

For example, `-0.115` for `income` and category `1` means that the probability of the bus changes by about `-0.115` per unit of income, on average over the observations.

`marginal_effects_cov()` returns the covariance matrix of these effects as a dictionary of dictionaries. Unlike `cov_params`, it is not nested by category: each key is `"name[code]"`, so `"income[1]"` is the effect of `income` on the probability of category `1`. The keys follow the row order of `marginal_effects()`, and the square roots of the diagonal are its `std_error` column. The keys stay unique even if a column name contains brackets, because the code is the part inside the last pair.

The matrix includes the covariance between categories, so you can test a contrast such as the effect of `income` on the probability of the bus minus its effect on the probability of the train. Call `marginal_effects()` and `marginal_effects_cov()` with the same `at`.

```python
effects = {
    (row["param_name"], row["category"]): row["effect"]
    for row in result.marginal_effects()
}
cov = result.marginal_effects_cov()
diff = effects[("income", 1)] - effects[("income", 2)]
var = (
    cov["income[1]"]["income[1]"]
    + cov["income[2]"]["income[2]"]
    - 2 * cov["income[1]"]["income[2]"]
)
print(diff, var**0.5, diff / var**0.5)  # the contrast, its standard error and z
```

The matrix is singular, because the effects of a column sum to zero over the categories, so it cannot be inverted. For a joint test of all effects, first drop one category for each column.

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`, nested four levels deep: category and name of the first coefficient, then category and name of the second. The covariance of the `income` coefficient of category `1` and the `distance` coefficient of category `2` is `result.cov_params["1"]["income"]["2"]["distance"]`, and the standard errors are the square roots of the diagonal entries.

```python
# The difference between the income coefficients of the bus and the train
diff = result.params["1"]["income"] - result.params["2"]["income"]
var = (
    result.cov_params["1"]["income"]["1"]["income"]
    + result.cov_params["2"]["income"]["2"]["income"]
    - 2 * result.cov_params["1"]["income"]["2"]["income"]
)
print(diff, var**0.5)  # the same as train_base.params["1"]["income"] and its SE
```

## See also

[Logit](logit.md), [OrderedLogit](ordered_logit.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
