# WLS: usage

**WLS**: **Usage** · [Options and results](../api/wls.md) · [Definitions](../methods/wls.md)

`WLS` is [OLS](ols.md) with an added `weight` argument (the column name of the weight column; see [Why `WLS` has `weight`](../guide/api-conventions.md#why-wls-has-weight)). Every weight must be finite and strictly positive; a zero, negative, missing, NaN or infinite weight raises a `ValidationError`.

The weights are **analytic weights**: they say how precise each observation is, with the variance of its error proportional to `1 / weight`. A typical case is data in which each row is the mean of a different number of individuals, and the weight is that number. Weights need not be normalized. Frequency weights (a row that stands for that many identical observations) and survey (sampling) weights are not supported: `weight` is always treated as an analytic weight, so the default classical standard errors are not valid for them, and no survey design (strata, sampling stages, finite population correction) is taken into account.

```python
import polars as pl
from econometricsmodels import WLS

df = pl.DataFrame(
    {
        "y": [2.1, 3.9, 6.2, 8.1, 9.8],
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "w": [1.0, 2.0, 1.0, 2.0, 1.0],
    }
)

result = WLS(df, y="y", x=["x1"], weight="w").fit()

print(result.params)
print(result.std_errors)
```

Estimation options are set with `WLSOptions`: `cov_type`, `include_intercept`, `confidence_level`, `cluster`, `hac_lags` and `hac_time`. See [Options and results](../api/wls.md) for every option and result field and [Definitions: WLS](../methods/wls.md) for how the weights enter the estimates and fit statistics. `r_squared` is computed from weighted sums of squares, so it is not directly comparable with the `r_squared` of an unweighted fit. `log_likelihood`, `aic` and `bic` are those of `y` itself under error variances proportional to `1 / weight` (the log-likelihood includes the term for the weights).

## Standard errors

[Choosing the type of standard error](ols.md#choosing-the-type-of-standard-error) applies unchanged: the options mean the same as for [OLS](ols.md), and the weights do not change the degrees of freedom or the lag length.

```python
from econometricsmodels import WLSOptions

robust = WLS(df, y="y", x=["x1"], weight="w", options=WLSOptions(cov_type="hc1")).fit()
print(robust.std_errors["x1"], robust.p_values["x1"])
```

## Retrieving results

The fields are the same as those of `OLSResults`, listed in [OLS: retrieving results](ols.md#retrieving-results): `params`, `std_errors`, `test_stats`, `p_values`, `conf_int`, `params_table()` and so on. The residuals are on the original scale, not the weighted residuals (see [Definitions: WLS](../methods/wls.md#predictions)).

```python
for row in result.params_table():
    print(row["param_name"], row["param"], row["std_error"], row["p_value"])
```

The post-estimation tests of `OLSResults` (`white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `jarque_bera_test()`, `reset_test()` and `durbin_watson_test()`) are not available for `WLSResults`. `WLSResults.predict()` and `WLSResults.augment()` work exactly like their `OLSResults` counterparts (see [Predicted values](ols.md#predicted-values)); weights play no role in either the training-data or out-of-sample case.

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for its layout and for an example that builds a standard error from it.

## See also

[OLS](ols.md), [IV](iv.md) (endogenous regressors; 2SLS also accepts [analytic weights](iv.md#weighted-2sls-for-example-grouped-data)), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
