# OLS: usage

**OLS**: **Usage** · [Options and results](../api/ols.md) · [Definitions](../methods/ols.md)

Pass the column names of the dependent variable (`y`) and independent variables (`x`), along with the polars DataFrame to estimate on, to `OLS`, then call `.fit()`. The data set below also has grouping and time columns, which the later examples on this page use.

```python
import polars as pl
from econometricsmodels import OLS

df = pl.DataFrame(
    {
        "y": [4.7, 6.3, 8.9, 10.2, 10.4, 14.7, 13.1, 17.8, 19.2, 21.9, 22.5, 26.0],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        "x2": [3.1, 4.5, 3.9, 1.1, 1.5, 4.4, 0.0, 4.1, 4.0, 2.3, 1.5, 1.4],
        "firm_size": [11.0, 31.0, 29.0, 47.0, 35.0, 31.0, 30.0, 20.0, 10.0, 18.0, 38.0, 18.0],
        "group_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        "period": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "year": [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012],
    }
)

result = OLS(df, y="y", x=["x1"]).fit()

print(result.params)  # {"const": ..., "x1": ...}
print(result.std_errors)  # {"const": ..., "x1": ...}
print(result.r_squared)
```

With `include_intercept` (default `True`), a constant term (`const`) is automatically added to the design matrix, separate from the columns specified in `x`.

## Switching the type of standard error

Setting `cov_type` on `OLSOptions` lets you switch to heteroskedasticity-robust standard errors (HC0–HC3), cluster-robust standard errors, or HAC standard errors (Newey-West by default).

```python
from econometricsmodels import OLS, OLSOptions

# Heteroskedasticity-robust standard errors (HC1)
options = OLSOptions(cov_type="hc1")
result = OLS(df, y="y", x=["x1"], options=options).fit()

# Cluster-robust standard errors (specify a column name from data)
options = OLSOptions(cov_type="cluster", cluster="group_id")
result = OLS(df, y="y", x=["x1"], options=options).fit()

# HAC (Newey-West) standard errors: name the column that gives the time order.
# The row order is never assumed, so add an index column if the rows are already sorted.
options = OLSOptions(cov_type="hac", hac_time="period")
result = OLS(df, y="y", x=["x1"], options=options).fit()

# The same with the quadratic spectral kernel and a chosen bandwidth
options = OLSOptions(
    cov_type="hac", hac_time="period", hac_kernel="qs", hac_bandwidth=2.5
)
result = OLS(df, y="y", x=["x1"], options=options).fit()
```

`hac_kernel` is `"bartlett"` (Newey-West, the default), `"parzen"` or `"qs"` (quadratic spectral). Keep the default unless you need a particular kernel, for example to reproduce another analysis. The meaning of `hac_bandwidth` depends on the kernel: with `"bartlett"` and `"parzen"` it is the number of lags and must be a whole number; with `"qs"` it is a scale that may be fractional, and every lag is used, so the fit takes longer on long series. With `"qs"`, it must also be below `1.2 * n / q`, where `q` is the number of slope coefficients; `fit()` raises `ValidationError` otherwise (see [the definition](../methods/ols.md#hac-kernel-hac)). When `hac_bandwidth` is omitted, the bandwidth is chosen automatically as `floor(4 * (n / 100) ** (2 / 9))`, whatever the kernel. The automatic bandwidth is subject to the same limit, so with `"qs"` it can be rejected when there are many slope coefficients relative to `n`; pass a smaller `hac_bandwidth` or use another kernel. The kernel and the bandwidth actually used are available as `result.hac_kernel_used` and `result.hac_bandwidth_used`, which are `None` for any other `cov_type`. See [the definition](../methods/ols.md#hac-kernel-hac) for the weights of each kernel.

With `cov_type="cluster"`, `result.n_clusters` is the number of clusters `G` (the p-values and confidence intervals use `G - 1` degrees of freedom, as in `result.stat_df`) and `result.cluster_used` is the name of the cluster column. Both are `None` for any other `cov_type`. (The maximum likelihood methods and Heckman have `n_clusters` but not `cluster_used`.)

See [Options and results](../api/ols.md) for the full list of available options.

## Choosing the type of standard error

The coefficients are the same for every `cov_type`; only the standard errors, the t statistics, the p-values and the confidence intervals change. Choose by what you believe about the errors:

| If the errors may be... | Use | Notes |
|---|---|---|
| Homoskedastic and uncorrelated | `"classical"` (default) | The textbook formula; unreliable (too small or too large) if the variance of the errors depends on the regressors |
| Heteroskedastic, observations independent | `"hc0"` to `"hc3"` | HC1 rescales HC0 by `n / (n - k)`. HC2 and HC3 correct for the leverage of each observation and are more cautious in small samples. |
| Correlated within groups (firms, schools, regions) | `"cluster"` with `cluster=` | Name the column of the level at which errors can be correlated. The result is unreliable with few clusters; at least two are required, and more than the number of slope coefficients |
| Serially correlated (time series) | `"hac"` with `hac_time=` | Newey-West by default. Also robust to heteroskedasticity. The bandwidth is chosen automatically unless you set `hac_bandwidth` |

If the observations are independent and you are not sure that the errors are homoskedastic, use `"hc1"` or `"hc3"`. A large difference between these and the classical standard errors is itself a sign of heteroskedasticity, or of a misspecified model. The panel models have their own defaults and the Driscoll-Kraay type, which is robust to correlation across entities as well: see [FE: choosing the standard error](fe.md#choosing-the-type-of-standard-error). The formulas and degrees of freedom are in [Definitions: OLS](../methods/ols.md#covariance-of-the-coefficients-cov_type).

```python
for cov_type in ("classical", "hc3"):
    fitted = OLS(df, y="y", x=["x1"], options=OLSOptions(cov_type=cov_type)).fit()
    print(cov_type, fitted.std_errors["x1"], fitted.p_values["x1"])
```

## Retrieving results

`OLSResults` exposes coefficients, standard errors, etc. as dictionaries keyed by coefficient name (`str`). If you need a row-oriented listing — e.g. for a REST API response — use `params_table()`.

`residuals` (in observation order) is a polars `Series` named `"residuals"`, not a list. Use `result.residuals.to_list()` for a plain list, for example before `json.dumps`.

```python
for row in result.params_table():
    print(row["param_name"], row["param"], row["std_error"], row["p_value"])
```

### Fields shared by every method

The results of every method in the package, not only OLS, share these fields, so code that reads one result type works with the others. The exception is [MultinomialLogit](multinomial_logit.md), which has one set of coefficients per category: its `params`, `std_errors`, `test_stats`, `p_values` and `conf_int` are nested by category, then by coefficient name, and `cov_params` by category and name on both axes.

| Field | Content |
|---|---|
| `params`, `std_errors`, `test_stats`, `p_values` | `dict` keyed by coefficient name |
| `conf_int` | `dict` of `(lower, upper)` keyed by coefficient name |
| `cov_params` | Covariance matrix of the coefficients: a `dict` of `dict`s keyed by coefficient name on both axes (Tobit also has `"sigma"` as the last row and column). See [below](#covariance-matrix-of-the-coefficients) |
| `cov_params_rank_deficient` | `True` when there are too few clusters or periods for `cov_params` to have full rank. See [below](#covariance-matrix-of-the-coefficients) |
| `param_names` | The coefficient names, in order (`"const"` first when there is an intercept) |
| `stat_dist`, `stat_df` | The distribution behind `test_stats` and `p_values` (`"t"` or `"normal"`) and its degrees of freedom (`None` for the normal distribution) |
| `cov_type`, `n_obs`, `df_resid` | The standard error type used, the number of observations and the residual degrees of freedom |
| `log_likelihood`, `aic`, `bic` | Information criteria (OLS, WLS, Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, FE, RE) |

The remaining fields depend on the method (for example `r_squared` for OLS, `lr_statistic` for Logit, `hausman_statistic` for RE) and are listed on each method's API page.

## Covariance matrix of the coefficients

Every results class has `cov_params`: the covariance matrix of the coefficients under the `cov_type` you chose, as a dictionary of dictionaries keyed by coefficient name on both axes (MultinomialLogit nests it by category and name). The covariance of `x1` and `x2` is `result.cov_params["x1"]["x2"]`, and the standard errors are the square roots of its diagonal. The names follow `param_names`: FE has no `"const"`, RE has it first, and Tobit adds `"sigma"` as the last row and column.

With the matrix you can test a linear combination of coefficients or apply the delta method yourself, as in the example below. The formulas for each `cov_type` are in [Definitions](../methods/ols.md#covariance-of-the-coefficients-cov_type).

```python
import math

two_vars = OLS(df, y="y", x=["x1", "x2"]).fit()
cov = two_vars.cov_params

# Estimate, standard error and t statistic of the sum of the `x1` and `x2`
# coefficients: Var(b1 + b2) = Var(b1) + Var(b2) + 2 Cov(b1, b2)
estimate = two_vars.params["x1"] + two_vars.params["x2"]
variance = cov["x1"]["x1"] + cov["x2"]["x2"] + 2 * cov["x1"]["x2"]
std_error = math.sqrt(variance)
t_stat = estimate / std_error
print(estimate, std_error, t_stat)
```

Compare `t_stat` with the distribution named in `stat_dist`: here a t distribution with `two_vars.stat_df` degrees of freedom, so the two-sided p-value is twice the upper tail probability of `abs(t_stat)` (for example `2 * scipy.stats.t.sf(abs(t_stat), two_vars.stat_df)`; SciPy is not a dependency of this package). Logit, Probit, Tobit and GMM use the standard normal distribution instead (`stat_dist` is `"normal"` and `stat_df` is `None`).

With few clusters `cov_params` can be singular although every standard error is positive. `result.cov_params_rank_deficient` is `True` in that case, and `print(result)` adds a line with the bound on the rank. Do not build a test from the matrix then. See [Rank-deficient covariance matrix](../guide/validation.md#rank-deficient-covariance-matrix) for when this happens and what `False` does not guarantee.

## Predicted values

`OLSResults.predict()` returns predicted values. With no arguments, it returns the fitted values for the training data used in `fit()`; passing `new_data` returns out-of-sample predictions for new data instead.

```python
# Fitted values for the training data
fitted = result.predict()

# Predictions for new data (columns must match the `x` columns used at fit
# time by name; column order does not matter, and the constant column must
# not be included)
new_data = pl.DataFrame({"x1": [13.0, 14.0]})
predicted = result.predict(new_data=new_data)

print(predicted)  # a polars Series named "predicted"
```

`OLSResults.augment()` takes the same `new_data` argument, but instead returns the source data (the training data, or `new_data` when given) with the predicted values appended as a `"predicted"` column: a polars DataFrame rather than a Series. For the training data (`new_data=None`) a `"residuals"` column comes before `"predicted"`; with `new_data` there is none, even if `new_data` contains `y`. If the data already has a column named `"predicted"` or `"residuals"`, `augment()` raises a `ValidationError` instead of overwriting it.

```python
augmented = result.augment(new_data=new_data)
print(augmented)  # original `new_data` columns, plus a "predicted" column
```

Apart from `augment()`, `predict()` and `residuals` return a polars `Series` (named `"predicted"` and `"residuals"`, like the columns of `augment()`). The other results are plain Python values (numbers, lists and `dict`s) and the package's own result objects, such as those of the diagnostic methods. WLS, Logit, Probit, Tobit, MultinomialLogit, OrderedLogit and OrderedProbit also have `augment()`; only OLS and WLS accept `interval`.

### Confidence and prediction intervals

`augment(interval=...)` adds the columns `"lower"` and `"upper"` after `"predicted"`, the limits of an interval around the predicted value. `predict()` has no `interval` argument; it always returns the point predictions. Without `interval`, `augment()` adds no interval columns.

- `interval="confidence"` is the confidence interval of the mean of `y` at each row: it says how precisely the fitted line is known there.
- `interval="prediction"` is the interval for a single new observation. It is wider than the confidence interval at the same level, because it also includes the error variance.

`confidence_level` is the level of the interval. If you leave it out, the `confidence_level` of the `OLSOptions` passed to `fit()` is used (0.95 unless you changed it). It is only used, and only checked, when `interval` is given.

```python
# Interval for the mean of y at each row of `new_data` (95% by default)
print(result.augment(new_data=new_data, interval="confidence"))

# Interval for a new observation, at the 90% level. The prediction interval
# needs the classical covariance (the default `cov_type`), so fit again
# with the default options: `result` above was refitted with HAC.
default_fit = OLS(df, y="y", x=["x1"]).fit()
print(
    default_fit.augment(
        new_data=new_data, interval="prediction", confidence_level=0.9
    )
)  # new_data columns, "predicted", "lower", "upper"
```

The confidence interval follows `cov_type`: it uses the covariance matrix of that `cov_type` and the same degrees of freedom as the coefficient t-tests (`G - 1` for `"cluster"`, where `G` is the number of clusters). The prediction interval assumes errors with a constant variance, so it needs `cov_type="classical"`. With any other `cov_type` (`"hc0"` to `"hc3"`, `"hac"` or `"cluster"`) it raises a `ValidationError`; fit again with the default `cov_type` to get a prediction interval. See [Definitions](../methods/ols.md#confidence-and-prediction-intervals) for the formulas.

## Categorical regressors (dummy variables)

There is no formula interface, so a categorical column is turned into dummy columns before estimation. This applies to every method in the package, not only OLS. Build the dummies from a fixed list of levels, with one level left out as the baseline: the full set of dummies adds up to the constant column, so keeping all of them together with the intercept makes the regressors perfectly collinear. Building the dummies from the same list for the estimation data and for `new_data` gives both frames the same columns, even when `new_data` contains only some of the levels.

```python
levels = ["north", "south", "west"]  # "north" is the baseline (left out)


def region_dummies(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        (pl.col("region") == level).alias(f"region={level}")
        for level in levels[1:]
    )


sales = pl.DataFrame(
    {
        "y": [4.7, 6.3, 8.9, 10.2, 10.4, 14.7, 13.1, 17.8, 19.2],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        "region": ["north", "south", "west"] * 3,
    }
)
dummy_names = [f"region={level}" for level in levels[1:]]
region_result = OLS(region_dummies(sales), y="y", x=["x1", *dummy_names]).fit()
print(region_result.params)  # {"const": ..., "x1": ..., "region=south": ..., "region=west": ...}

# One new observation from a single region still gets every dummy column
new_sales = pl.DataFrame({"x1": [10.0], "region": ["west"]})
print(region_result.predict(new_data=region_dummies(new_sales)))
```

Each `region=...` coefficient is the difference in the expected value of `y` relative to the baseline region (`"north"`), holding the other regressors fixed. Boolean columns are accepted as numbers (see [Accepted data](../guide/accepted-data.md)), so the comparison above needs no cast.

A value that is not in `levels` (a typo, or a level that was never seen) gets 0 in every dummy column, so it is treated as the baseline without an error. Check that the values are all in `levels` if that matters.

`DataFrame.to_dummies()` is convenient when you only estimate the model, but it returns one column per level, so drop one of them (for example with `drop_first=True`) when the model has an intercept; otherwise the columns are collinear with `const` and `fit()` raises a `ComputationError`. It also creates columns only for the values present in the frame it is called on. Called on a `new_data` that lacks some levels, it returns different columns, and `predict()` then reports the missing column. Use it only when the estimation data and `new_data` are guaranteed to contain the same levels. `drop_first=True` drops the level that appears first in the frame, so the baseline depends on the row order, and a frame with a single level is left with no dummy column.

## Diagnostics: White test for heteroskedasticity

`OLSResults.white_test()` is a post-estimation diagnostic: it is never computed by `fit()`, and you call it when you want it. It regresses the squared residuals on the independent variables, their squares and their pairwise products. `statistic="lm"` (default) returns the LM version `n * R²` (chi-squared); `statistic="f"` returns the F version of the same auxiliary regression. This test and the other diagnostics below read the columns they need from the copy of the data that `fit()` kept, so changes you make to your DataFrame after `fit()` are not seen (see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)).

```python
result = OLS(df, y="y", x=["x1", "x2"]).fit()  # two regressors
white = result.white_test()
print(white.statistic, white.p_value, white.df)  # attribute access
print(white.aux_terms)  # ["const", "x1", "x2", "x1^2", "x2^2", "x1:x2"]
print(white.dropped_terms)  # terms left out, e.g. ["d^2"] for a 0/1 dummy d

white.to_dict()  # a JSON-ready dict
white_f = result.white_test(statistic="f")
```

**How to read it.** The null hypothesis is that the error variance is constant (homoskedasticity). A small p-value (below 0.05, say) is evidence of heteroskedasticity, although the White test also reacts to some kinds of misspecification of the mean. If you reject, use a heteroskedasticity-robust `cov_type` (see [above](#choosing-the-type-of-standard-error)); a large p-value does not prove that the errors are homoskedastic.

The auxiliary regression always includes a constant, even when the model was fitted with `include_intercept=False`, so the first element of `aux_terms` is always `"const"`. Terms that are constant or numerically identical to an earlier term (the square of a 0/1 dummy equals the dummy itself) are dropped, and so are terms that are nearly a linear combination of the constant and earlier terms. The second case arises, for example, when the model contains `x` and a stored column `xsq` that is `x**2` rounded when saved: `xsq` comes before the test's own `x^2`, so `x^2` appears in `dropped_terms`. Keeping both would make the auxiliary regression nearly rank deficient. The degrees of freedom count the terms that remain. The term labels only describe what was used; they are not a formula and are never parsed. The test does not depend on `cov_type`. R's `lmtest::bptest` gives the same values, but statsmodels' `het_white` keeps the near-dependent terms and reports a different statistic and `df`; the rule and tolerance are in [Definitions](../methods/ols.md#white_test).

## Diagnostics: Breusch-Pagan test for heteroskedasticity

`OLSResults.breusch_pagan_test(*, variables=None, statistic="lm", studentize=True)` is another post-estimation test for heteroskedasticity, never computed by `fit()`. It regresses the squared residuals on a constant and the columns you name in `variables`; with no `variables` it uses the model's regressors. Unlike the White test you choose which variables may drive the error variance, and they need not be in the model.

```python
result = OLS(df, y="y", x=["x1", "x2"]).fit()
bp = result.breusch_pagan_test()  # the model's regressors
print(bp.statistic, bp.p_value, bp.df)
print(bp.aux_terms)  # ["const", "x1", "x2"]

bp_size = result.breusch_pagan_test(variables=["firm_size"])  # any numeric column
bp_f = result.breusch_pagan_test(variables=["x1"], statistic="f")  # F version
bp_orig = result.breusch_pagan_test(studentize=False)  # original version
```

**How to read it.** The null hypothesis is that the error variance is unrelated to the variables you named. A small p-value means the variance depends on them, so use a heteroskedasticity-robust `cov_type`. A large p-value says only that these variables do not explain the variance; others might. By default this is the studentized (Koenker) version, which does not assume normal errors. `studentize=False` gives the original Breusch-Pagan statistic, which assumes normal errors and is sensitive to non-normal errors (such as heavy tails); it changes the LM version only, not the F version. The auxiliary regression always includes a constant. Columns that are constant, duplicated or nearly dependent on earlier columns are dropped (`dropped_terms` shows them), and the test does not depend on `cov_type`.

## Diagnostics: Breusch-Godfrey test for serial correlation

`OLSResults.breusch_godfrey_test(time, nlags, *, statistic="lm")` tests for serial correlation of the errors by regressing the residuals on the regressors and their own lags. It is a post-estimation diagnostic, never computed by `fit()`. `time` is the column that gives the time order and `nlags` the number of lags; both are required, because the row order is never assumed to be the time order and there is no natural default lag.

```python
bg = result.breusch_godfrey_test("year", 2)  # LM version (chi-squared)
print(bg.statistic, bg.p_value, bg.df, bg.nlags)
bg_f = result.breusch_godfrey_test("year", 2, statistic="f")  # F version
bg.to_dict()  # a JSON-ready dict
```

**How to read it.** The null hypothesis is that the errors are not serially correlated up to `nlags`. A small p-value is evidence of serial correlation, in which case the ordinary standard errors are not reliable: use `cov_type="hac"` or add the missing dynamics to the model. The rows may be in any order: they are sorted by `time` before the lags are taken. Only the order of the `time` values is used (gaps between periods are not checked), and the values must be distinct. Lags before the first observation are filled with zero. The test is meaningless for cross-sectional data.

## Diagnostics: Jarque-Bera test for normality

`OLSResults.jarque_bera_test()` tests whether the errors are normally distributed, from the skewness and the kurtosis of the residuals. Unlike the White, Breusch-Pagan and Breusch-Godfrey tests, which look at the variance and the serial correlation of the errors, this test looks at their shape. It is a post-estimation diagnostic, never computed by `fit()`. It takes no arguments and uses only the residuals.

```python
jb = result.jarque_bera_test()
print(jb.statistic, jb.p_value)  # a small p-value rejects normality
print(jb.skewness, jb.kurtosis)  # kurtosis is 3 for a normal distribution
jb.to_dict()  # a JSON-ready dict
```

**How to read it.** The null hypothesis is that the errors are normal. A small p-value means the residuals are skewed or have heavier or lighter tails than a normal distribution; `skewness` and `kurtosis` show which. The test is asymptotic and does not adjust for the number of coefficients, so in small samples the p-value is only a rough guide. Non-normal errors do not bias the OLS coefficients; they matter for the exact t and F tests in small samples. If normality is rejected in a large sample, the usual t and F tests remain approximately valid; in a small sample, treat the p-values of the coefficients with caution. The residuals are centered at their mean, so the test also applies to a model fitted with `include_intercept=False`, whose residuals need not average to zero. It does not depend on `cov_type`.

## Diagnostics: RESET test for functional form

`OLSResults.reset_test(*, powers=(2, 3), statistic="lm")` tests whether the model's functional form is adequate. It adds powers of the fitted values to the model and tests that their coefficients are all zero. It is a post-estimation diagnostic, never computed by `fit()`.

```python
reset = result.reset_test()  # powers 2 and 3, LM version (chi-squared)
print(reset.statistic, reset.p_value, reset.df)
reset_f = result.reset_test(statistic="f")  # F version
reset_sq = result.reset_test(powers=(2,))  # only the square
print(reset_sq.powers, reset_sq.dropped_powers)  # [2] []
```

**How to read it.** The null hypothesis is that the model is correctly specified, so adding nonlinear functions of the fitted values does not help. A small p-value means the model misses a nonlinearity (a squared term, an interaction, a log transformation) or has another kind of misspecification that the fitted values pick up. The test does not say which: if the p-value is small, add the candidate nonlinear terms (a square, an interaction or a log) to `x` and refit.

`powers` are distinct integers of 2 or more; the default `(2, 3)` is the default of R and statsmodels. The default `statistic` is the LM version; use `statistic="f"` to compare with R's `resettest()` or statsmodels' `linear_reset()`, which report the F statistic. The degrees of freedom are the number of added columns that add rank: when the fitted values take only a few distinct values, a power can be a combination of the model's columns, and it is then left out and listed in `dropped_powers`. If no power adds rank (for example a model with a single 0/1 dummy), the test is not defined and raises `ComputationError` (`DIAGNOSTIC_STATISTIC_UNDEFINED`). The test uses the model's regressors as they are, so it also applies to a model fitted with `include_intercept=False`, and it does not depend on `cov_type`.

## Diagnostics: Durbin-Watson test for serial correlation

`OLSResults.durbin_watson_test(time, *, alternative="greater", method="exact")` tests for first-order serial correlation of the errors, in the order of the `time` column. `time` is required: the row order is never taken as the time order. It is a post-estimation diagnostic, never computed by `fit()`.

```python
dw = result.durbin_watson_test("year")  # exact p-value, positive autocorrelation
print(dw.statistic, dw.p_value, dw.nobs)
dw_big = result.durbin_watson_test("year", method="normal")  # for a very large n
dw_two = result.durbin_watson_test("year", alternative="two-sided")
```

A small p-value (for example below 0.05 with the default `alternative="greater"`) rejects the null of no first-order serial correlation; judge by `p_value`, not by a fixed cutoff for `d`, because its null distribution depends on your regressors. See [Definitions: OLS](../methods/ols.md) for the formula.

**How to read it.** The statistic is near 2 without serial correlation, and small for positive autocorrelation, so the default `alternative="greater"` rejects when `d` is small. `"less"` tests negative autocorrelation and `"two-sided"` both. The exact p-value is computed under normal errors given the regressors and needs an eigendecomposition of an `n x n` matrix (about a second for `n = 1500`, and cubic in `n`). There is no automatic switch: pass `method="normal"` (the normal approximation from the moments of `d`) once `n` reaches a few thousand. With `method="exact"`, treat a p-value below about 1e-15 as effectively zero: it may be shown as 0 or as rounding noise. The test is not valid when the regressors include a lagged dependent variable; use `breusch_godfrey_test()` then. It does not depend on `cov_type`.

## See also

[WLS](wls.md) (known weights), [IV](iv.md) (endogenous regressors), [FE](fe.md) (panel data), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
