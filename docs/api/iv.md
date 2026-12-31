# IV: options and results

**IV**: [Usage](../usage/iv.md) · **Options and results** · [Definitions](../methods/iv.md)

`IV` estimates a linear model with endogenous regressors by two-stage least squares (2SLS), generalized method of moments (GMM), limited-information maximum likelihood (LIML) or a k-class estimator, with the same pattern as [OLS](ols.md): construct the estimator, then call `.fit()`. The independent variables are split into `x_exog` (exogenous) and `x_endog` (endogenous), plus `instruments` (the excluded instruments, at least one per endogenous variable). `IVOptions.estimator` selects the estimator, and a single `IV`/`IVResults` pair serves all of them. The estimators, covariance types and diagnostics are defined in [Definitions: IV](../methods/iv.md).

## Options at a glance

Pass an `IVOptions` as `options=`. For an option whose default is `None`, the value that is used when it is left unset is given in parentheses.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `estimator` | `"2sls"`, `"gmm"`, `"liml"` or `"kclass"` | `"2sls"` | |
| `kappa` | The constant `kappa` of the k-class estimator, at least 0 (0 gives the OLS coefficients, 1 the 2SLS ones) | `None` | Required with `estimator="kclass"`; not allowed with any other estimator. Robust standard errors are built for `kappa` near 1 (see [Definitions: IV](../methods/iv.md#liml-and-k-class)) |
| `fuller_alpha` | Fuller's modification of LIML, a positive number (usually 1 or 4) | `None` (plain LIML) | `estimator="liml"` only. A value so large that `kappa` would be negative raises `ComputationError` |
| `cov_type` | Standard error type: `"classical"`, `"hc0"` to `"hc3"`, `"hac"`, `"cluster"` | `"classical"` | For GMM it is independent of `gmm_weight_type`, except with `windmeijer=True`, which requires the two to match. For 2SLS and LIML it also selects the overidentification test: Sargan with `"classical"`, otherwise the Hansen J with the weight of that covariance (see [Definitions: IV](../methods/iv.md#overidentification-overid_statistic)). Also used by the Wu-Hausman test (with every estimator, independent of the GMM weight), `kleibergen_paap()`, `effective_f()` and, for every estimator except GMM with a weight matrix, `c_stat()` |
| `cluster` | Column that defines the clusters | `None` | With `cov_type="cluster"` or `gmm_weight_type="cluster"` |
| `hac_time` | Column that gives the time order | `None` | Required with `cov_type="hac"` or `gmm_weight_type="hac"` |
| `hac_bandwidth` | Bandwidth of the HAC kernel: the number of lags for `"bartlett"` and `"parzen"`, a scale for `"qs"` | `None` (automatic) | Only with `cov_type="hac"` or `gmm_weight_type="hac"`; a whole number unless `hac_kernel="qs"`; with `"qs"` it also has an [upper limit](../methods/iv.md#limits-of-the-qs-bandwidth) |
| `hac_kernel` | HAC kernel: `"bartlett"`, `"parzen"` or `"qs"` | `None` (`"bartlett"`) | Only with `cov_type="hac"` or `gmm_weight_type="hac"`; see [Definitions: OLS](../methods/ols.md#hac-kernel-hac) |
| `gmm_type` | `"one_step"`, `"two_step"`, `"iterated"` or `"cue"` (continuously updated GMM) | `None` (`"two_step"`) | GMM only |
| `gmm_weight_type` | Weight matrix for the point estimate: `"classical"`, `"robust"`, `"cluster"`, `"hac"` | `None` (`"classical"`) | GMM only; not with `gmm_type="one_step"`. Also the weight used by `c_stat()` |
| `gmm_max_iter` | Maximum number of estimations (`"iterated"`) or optimizer iterations (`"cue"`), 3 to 10,000 | `None` (`100`) | `gmm_type="iterated"` or `"cue"` only |
| `gmm_tol` | Convergence tolerance | `None` (`1e-6`) | `gmm_type="iterated"` or `"cue"` only. The comparison with the previous coefficients (for `"cue"`, with the coefficients before the last optimizer step) also has an absolute floor of `min(gmm_tol, 1e-8)`. `"cue"` also requires the Newton step from the final point, in units of the standard errors, to be shorter than `gmm_tol` (see [Definitions: IV](../methods/iv.md#continuously-updated-gmm-gmm_typecue)) |
| `raise_on_non_convergence` | Raise an error if iteration does not converge | `None` (`True`) | `gmm_type="iterated"` or `"cue"` only |
| `windmeijer` | Apply the Windmeijer (2005) correction to the covariance of two-step GMM | `False` | `estimator="gmm"` and `gmm_type="two_step"` with `gmm_weight_type` of `"robust"`, `"cluster"` or `"hac"`, and a `cov_type` that matches it (see below). Changes `cov_params` and what follows from it, not the coefficients or the Hansen J statistic (see [Definitions: IV](../methods/iv.md#windmeijer-correction-windmeijertrue)) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `include_intercept` | Add a constant to `x_exog` | `True` | |
| `weight` | Column of analytic weights (the error variance is proportional to `1 / weight`) | `None` | Not for `estimator="gmm"` (it raises `ValidationError`). Every weight must be finite and strictly positive, and the column must differ from `y`. The effects on the results are in [Definitions: IV](../methods/iv.md#weights-weight) |

Which options go with which `cov_type` (an option set where it is not used raises a `ValidationError`):

| `cov_type` | Required | Optional |
|---|---|---|
| `"classical"`, `"hc0"` to `"hc3"` | | |
| `"hac"` | `hac_time` | `hac_bandwidth`, `hac_kernel` |
| `"cluster"` | `cluster` | |

For GMM, `gmm_weight_type` is chosen separately from `cov_type`: `"cluster"` needs `cluster`, and `"hac"` needs `hac_time` (and takes `hac_bandwidth` and `hac_kernel`). The GMM-only options (`gmm_type`, `gmm_weight_type`, `gmm_max_iter`, `gmm_tol`, `raise_on_non_convergence`) raise a `ValidationError` with any other estimator, and so do `kappa` without `estimator="kclass"` and `fuller_alpha` without `estimator="liml"`. `gmm_max_iter`, `gmm_tol` and `raise_on_non_convergence` need `gmm_type="iterated"` or `"cue"`, and `gmm_weight_type` is not allowed with `gmm_type="one_step"`. `windmeijer=True` raises a `ValidationError` unless `gmm_type="two_step"` and `gmm_weight_type` is `"robust"`, `"cluster"` or `"hac"`, and also when `cov_type` does not match the weight: `"hc0"` or `"hc1"` for `"robust"`, `"cluster"` for `"cluster"`, `"hac"` for `"hac"` (they then share `cluster`, `hac_kernel`, `hac_bandwidth` and `hac_time`). The estimator, GMM type, weight type and whether the correction was applied (`windmeijer`) are echoed back on the results.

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
