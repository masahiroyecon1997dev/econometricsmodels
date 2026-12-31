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

Estimation options are set with `WLSOptions`: `cov_type`, `include_intercept`, `confidence_level`, `cluster`, `hac_bandwidth`, `hac_kernel` and `hac_time`. See [Options and results](../api/wls.md) for every option and result field and [Definitions: WLS](../methods/wls.md) for how the weights enter the estimates and fit statistics. `r_squared` is computed from weighted sums of squares, so it is not directly comparable with the `r_squared` of an unweighted fit. `log_likelihood`, `aic` and `bic` are those of `y` itself under error variances proportional to `1 / weight` (the log-likelihood includes the term for the weights).

## Standard errors

[Choosing the type of standard error](ols.md#choosing-the-type-of-standard-error) applies unchanged: the options mean the same as for [OLS](ols.md), and the weights do not change the degrees of freedom or the automatic HAC bandwidth.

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

`WLSResults.predict()` and `WLSResults.augment()` work exactly like their `OLSResults` counterparts (see [Predicted values](ols.md#predicted-values)); `predict()` needs no weight column, and `augment()` returns the original-scale `predicted` and `residuals`, not the weighted ones.

`augment(interval=...)` works as for OLS (see [Confidence and prediction intervals](ols.md#confidence-and-prediction-intervals)), with one difference: the weight of a new observation matters only for `interval="prediction"`. The error variance of a new observation is inversely proportional to its weight, so `new_data` must then contain the weight column, under the name used in `fit()`. The column is only read, not added to the output. `interval="confidence"` needs no weights. For the formulas, see [Definitions](../methods/wls.md#confidence-and-prediction-intervals).

## Post-estimation tests

`WLSResults` has the six post-estimation tests of `OLSResults`: `white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `jarque_bera_test()`, `reset_test()` and `durbin_watson_test()`. They take the same arguments and return the same result types as for OLS (see for example [the White test](ols.md#diagnostics-white-test-for-heteroskedasticity) and [the Durbin-Watson test](ols.md#diagnostics-durbin-watson-test-for-serial-correlation)), and like them are never computed by `fit()`.

The tests are applied to the weighted residuals \(\sqrt{w_i}\,\hat\varepsilon_i\), not to `residuals`, so every null hypothesis is about the errors after weighting; for example, a small p-value from `white_test()` or `breusch_pagan_test()` says that the weights do not remove the heteroskedasticity. The auxiliary regression of those two tests uses the original regressors, not the weighted ones. See [Definitions: WLS](../methods/wls.md#post-estimation-diagnostics) for the weighted model used by each test.

```python
sample = pl.DataFrame(
    {
        "y": [
            1.9, 3.2, 1.1, 5.4, 3.3, -0.3, 4.6, 1.5,
            0.4, 3.9, 6.1, -0.2, 1.2, 2.8, 0.9, 2.7,
        ],
        "x1": [
            0.5, 1.2, -0.3, 2.1, 0.9, -1.4, 1.8, 0.2,
            -0.7, 1.5, 2.4, -1.1, 0.0, 1.0, -0.2, 0.8,
        ],
        "w": [
            1.0, 2.0, 0.5, 3.0, 1.5, 0.8, 2.5, 1.0,
            0.6, 2.0, 3.5, 0.7, 1.0, 1.8, 0.9, 1.4,
        ],
        "t": list(range(16)),
    }
)
fitted = WLS(sample, y="y", x=["x1"], weight="w").fit()

white = fitted.white_test()
print(white.statistic, white.p_value, white.df)
print(fitted.breusch_pagan_test().p_value)
print(fitted.breusch_godfrey_test("t", 2).p_value)  # time order and lags are required
print(fitted.jarque_bera_test().p_value)
print(fitted.reset_test().p_value)
print(fitted.durbin_watson_test("t").p_value)
```

With weights that suit the data, `white_test()` and `breusch_pagan_test()` should not reject; a small p-value means the weights do not remove the heteroskedasticity. In this example `"t"` is only the order of the rows (an illustration), which `breusch_godfrey_test()` and `durbin_watson_test()` need; a small p-value from them points to serial correlation of the weighted errors. `jarque_bera_test()` tests normality and `reset_test()` the functional form of the weighted model.

The weight column is read again from the copy of the data kept at `fit()` (see [Data kept by results](../guide/accepted-data.md#data-kept-by-results)), so the results of `WLS.fit()` can run the tests even after a pickle round trip (see [Pickling](../guide/pickling.md)). The `WLSResults` returned by `first_stage()` of a weighted [IV](iv.md) fit support them too.

## Covariance matrix of the coefficients

`result.cov_params` is the covariance matrix of the coefficients under your `cov_type`. See [OLS: covariance matrix of the coefficients](ols.md#covariance-matrix-of-the-coefficients) for its layout and for an example that builds a standard error from it.

## See also

[OLS](ols.md), [IV](iv.md) (endogenous regressors; every estimator except GMM also accepts [analytic weights](iv.md#observation-weights-for-example-grouped-data)), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
