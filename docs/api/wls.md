# WLS: options and results

**WLS**: [Usage](../usage/wls.md) · **Options and results** · [Definitions](../methods/wls.md)

`WLS` fits a weighted least squares regression: `OLS` with a `weight` column. The standard error types (`cov_type`: classical, HC0–HC3, cluster, HAC) are the ones available for [OLS](ols.md). The `weight` argument names the column of `data` that holds the analytic weights, which must be finite and strictly positive (see [Usage: WLS](../usage/wls.md)). For the definitions behind the estimates, standard errors and fit statistics, see [Definitions: WLS](../methods/wls.md).

## Options at a glance

Pass a `WLSOptions` as `options=`. It has the same fields as `OLSOptions`; the weight column is the `weight` argument of `WLS`, not an option.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `cov_type` | Standard error type: `"classical"`, `"hc0"` to `"hc3"`, `"hac"`, `"cluster"` | `"classical"` | See the table below |
| `cluster` | Column that defines the clusters | `None` | Only with `cov_type="cluster"` |
| `hac_time` | Column that gives the time order | `None` | Required with `cov_type="hac"`; the row order is never assumed to be the time order |
| `hac_bandwidth` | Bandwidth of the HAC kernel: the number of lags for `"bartlett"` and `"parzen"`, a scale for `"qs"` | `None` (automatic) | Only with `cov_type="hac"`; a whole number unless `hac_kernel="qs"`; with `"qs"` it also has an [upper limit](../methods/ols.md#hac-kernel-hac) |
| `hac_kernel` | HAC kernel: `"bartlett"`, `"parzen"` or `"qs"` | `None` (`"bartlett"`) | Only with `cov_type="hac"`; see [Definitions: OLS](../methods/ols.md#hac-kernel-hac) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `include_intercept` | Add a constant column (`const`) | `True` | Set to `False` if `x` already contains a constant |

Which options go with which `cov_type` (an option set where it is not used raises a `ValidationError`):

| `cov_type` | Required | Optional |
|---|---|---|
| `"classical"`, `"hc0"` to `"hc3"` | | |
| `"hac"` | `hac_time` | `hac_bandwidth`, `hac_kernel` |
| `"cluster"` | `cluster` | |

`WLSResults` has the same post-estimation tests as `OLSResults`: `white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `jarque_bera_test()`, `reset_test()` and `durbin_watson_test()`. They have the same arguments and the same result classes (`WhiteTestResult` and the others; see [OLS](ols.md)), and are applied to the weighted residuals (see [Definitions: WLS](../methods/wls.md#post-estimation-diagnostics)).

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.WLS
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.WLSOptions

::: econometricsmodels.WLSResults
