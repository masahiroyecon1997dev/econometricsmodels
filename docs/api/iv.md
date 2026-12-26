# IV: options and results

**IV**: [Usage](../usage/iv.md) · **Options and results** · [Definitions](../methods/iv.md)

`IV` estimates a linear model with endogenous regressors by two-stage least squares (2SLS) or generalized method of moments (GMM), with the same pattern as [OLS](ols.md): construct the estimator, then call `.fit()`. The independent variables are split into `x_exog` (exogenous) and `x_endog` (endogenous), plus `instruments` (the excluded instruments, at least one per endogenous variable). `IVOptions.estimator` selects the estimator, and a single `IV`/`IVResults` pair serves both. The estimators, covariance types and diagnostics are defined in [Definitions: IV](../methods/iv.md).

## Options at a glance

Pass an `IVOptions` as `options=`. For an option whose default is `None`, the value that is used when it is left unset is given in parentheses.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `estimator` | `"2sls"` or `"gmm"` | `"2sls"` | |
| `cov_type` | Standard error type: `"classical"`, `"hc0"` to `"hc3"`, `"hac"`, `"cluster"` | `"classical"` | For GMM it is independent of `gmm_weight_type`, except with `windmeijer=True`, which requires the two to match. For 2SLS it also selects the overidentification test: Sargan with `"classical"`, otherwise the Hansen J with the weight of that covariance (see [Definitions: IV](../methods/iv.md#overidentification-overid_statistic)). Also used by the Wu-Hausman test (with both estimators, independent of the GMM weight), `kleibergen_paap()`, `effective_f()` and, for 2SLS and `gmm_type="one_step"`, `c_stat()` |
| `cluster` | Column that defines the clusters | `None` | With `cov_type="cluster"` or `gmm_weight_type="cluster"` |
| `hac_time` | Column that gives the time order | `None` | Required with `cov_type="hac"` or `gmm_weight_type="hac"` |
| `hac_lags` | Number of Newey-West lags | `None` (automatic) | Only with `cov_type="hac"` or `gmm_weight_type="hac"` |
| `gmm_type` | `"one_step"`, `"two_step"`, `"iterated"` or `"cue"` (continuously updated GMM) | `None` (`"two_step"`) | GMM only |
| `gmm_weight_type` | Weight matrix for the point estimate: `"classical"`, `"robust"`, `"cluster"`, `"hac"` | `None` (`"classical"`) | GMM only; not with `gmm_type="one_step"`. Also the weight used by `c_stat()` |
| `gmm_max_iter` | Maximum number of estimations (`"iterated"`) or optimizer iterations (`"cue"`), 3 to 10,000 | `None` (`100`) | `gmm_type="iterated"` or `"cue"` only |
| `gmm_tol` | Convergence tolerance | `None` (`1e-6`) | `gmm_type="iterated"` or `"cue"` only. The comparison with the previous coefficients (for `"cue"`, with the coefficients before the last optimizer step) also has an absolute floor of `min(gmm_tol, 1e-8)`. `"cue"` also requires the Newton step from the final point, in units of the standard errors, to be shorter than `gmm_tol` (see [Definitions: IV](../methods/iv.md#continuously-updated-gmm-gmm_typecue)) |
| `raise_on_non_convergence` | Raise an error if iteration does not converge | `None` (`True`) | `gmm_type="iterated"` or `"cue"` only |
| `windmeijer` | Apply the Windmeijer (2005) correction to the covariance of two-step GMM | `False` | `estimator="gmm"` and `gmm_type="two_step"` with `gmm_weight_type` of `"robust"`, `"cluster"` or `"hac"`, and a `cov_type` that matches it (see below). Changes `cov_params` and what follows from it, not the coefficients or the Hansen J statistic (see [Definitions: IV](../methods/iv.md#windmeijer-correction-windmeijertrue)) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `include_intercept` | Add a constant to `x_exog` | `True` | |
| `weight` | Column of analytic weights (the error variance is proportional to `1 / weight`) | `None` | 2SLS only (`estimator="gmm"` raises `ValidationError`). Every weight must be finite and strictly positive, and the column must differ from `y`. The effects on the results are in [Definitions: IV](../methods/iv.md#weights-weight) |

Which options go with which `cov_type` (an option set where it is not used raises a `ValidationError`):

| `cov_type` | Required | Optional |
|---|---|---|
| `"classical"`, `"hc0"` to `"hc3"` | | |
| `"hac"` | `hac_time` | `hac_lags` |
| `"cluster"` | `cluster` | |

For GMM, `gmm_weight_type` is chosen separately from `cov_type`: `"cluster"` needs `cluster`, and `"hac"` needs `hac_time` (and takes `hac_lags`). The GMM-only options (`gmm_type`, `gmm_weight_type`, `gmm_max_iter`, `gmm_tol`, `raise_on_non_convergence`) raise a `ValidationError` with `estimator="2sls"`. `gmm_max_iter`, `gmm_tol` and `raise_on_non_convergence` need `gmm_type="iterated"` or `"cue"`, and `gmm_weight_type` is not allowed with `gmm_type="one_step"`. `windmeijer=True` raises a `ValidationError` unless `gmm_type="two_step"` and `gmm_weight_type` is `"robust"`, `"cluster"` or `"hac"`, and also when `cov_type` does not match the weight: `"hc0"` or `"hc1"` for `"robust"`, `"cluster"` for `"cluster"`, `"hac"` for `"hac"` (they then share `cluster`, `hac_lags` and `hac_time`). The estimator, GMM type, weight type and whether the correction was applied (`windmeijer`) are echoed back on the results.

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.IV
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.IVOptions

::: econometricsmodels.IVResults

With `IVOptions.weight`, `first_stage()` returns `WLSResults` instead of `OLSResults`, and `c_stat()` raises `ValidationError`.

`IVResults.cragg_donald()`, `kleibergen_paap()` and `effective_f()` return these result types (see [Usage](../usage/iv.md#weak-instrument-diagnostics-post-estimation)):

::: econometricsmodels.CraggDonaldResult

::: econometricsmodels.KleibergenPaapResult

::: econometricsmodels.EffectiveFResult

`IVResults.c_stat()` returns this result type (see [Usage](../usage/iv.md#exogeneity-and-instrument-validity-post-estimation)):

::: econometricsmodels.CStatisticResult
