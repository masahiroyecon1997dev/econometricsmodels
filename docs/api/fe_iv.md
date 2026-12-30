# FEIV: options and results

**FEIV**: [Usage](../usage/fe_iv.md) · **Options and results** · [Definitions](../methods/fe_iv.md)

`FEIV` estimates a fixed effects panel regression with endogenous regressors by two-stage least squares (FE-2SLS) or by the generalized method of moments (FE-GMM), with the same pattern as [OLS](ols.md): construct the estimator, then call `.fit()`. As in [IV](iv.md), `FEIVOptions.estimator` selects the estimator, and a single `FEIV`/`FEIVResults` pair serves both. The independent variables are split into `x_exog` (exogenous, may be empty) and `x_endog` (endogenous, at least one), plus `instruments` (the excluded instruments, at least one per endogenous variable). `effects` is a required list of one to five columns, as in [FE](fe.md) (see [why `effects` is an argument](../guide/api-conventions.md#why-fe-feiv-and-re-have-effects)). There is no intercept, since the effects absorb it. The estimators, covariance types and diagnostics are defined in [Definitions: FEIV](../methods/fe_iv.md).

## Options at a glance

Pass an `FEIVOptions` as `options=`. `effects` is an argument of `FEIV`, not an option, and there is no `include_intercept`. The options are those of [`FEOptions`](fe.md) with `estimator` and the six GMM options of [`IVOptions`](iv.md) added, and `"hc0"` and `"hac"` are not available. For an option whose default is `None`, the value that is used when it is left unset is given in parentheses.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `estimator` | `"2sls"` or `"gmm"` | `"2sls"` | |
| `cov_type` | Standard error type: `"classical"`, `"hc1"`, `"hc2"`, `"hc3"`, `"cluster"`, `"dk"` | `"classical"` | `"hc0"` is not available. Panel errors are usually correlated within a group over time, and classical standard errors are then typically too small: consider `"cluster"`. Also used by the first-stage regressions, by `kleibergen_paap()` and `effective_f()`, and by the Wu-Hausman test; with `estimator="gmm"` independent of `gmm_weight_type`, except with `windmeijer=True`, which requires the two to match. With `estimator="2sls"` it also selects the overidentification test (Sargan with `"classical"`, Hansen J with `"hc1"` to `"hc3"` and `"cluster"`) and the weight of `c_stat()`; `"dk"` has no weight matrix, so with it `overid_*` are `None` and `c_stat()` raises a `ValidationError` |
| `cluster` | Column that defines the clusters | `None` | Required with `cov_type="cluster"` or, with GMM, `gmm_weight_type="cluster"`; never taken from `effects` |
| `dk_time` | Column that defines the time periods of the Driscoll-Kraay kernel | `None` | Required with `cov_type="dk"`; never taken from `effects` |
| `dk_bandwidth` | Kernel bandwidth, from 0 to the number of `dk_time` periods minus 1 | `None` (automatic) | Only with `cov_type="dk"`; a whole number unless `dk_kernel="qs"`; with `"qs"` it also has an [upper limit](../methods/fe.md#driscoll-kraay-dk) |
| `dk_kernel` | Kernel: `"bartlett"`, `"parzen"` or `"qs"` (quadratic spectral) | `None` (`"bartlett"`) | Only with `cov_type="dk"`; see [Definitions: FE](../methods/fe.md#driscoll-kraay-dk) |
| `gmm_type` | `"one_step"` (the fixed weight \((\tilde Z'\tilde Z)^{-1}\), where \(\tilde Z\) holds the within-transformed exogenous regressors and excluded instruments; the point estimate is that of 2SLS), `"two_step"`, `"iterated"` (repeat the second step until the coefficients converge) or `"cue"` (continuously updated GMM, see [Definitions: FEIV](../methods/fe_iv.md#continuously-updated-gmm-gmm_typecue)) | `None` (`"two_step"`) | `estimator="gmm"` only |
| `gmm_weight_type` | Weight matrix of the point estimate: `"classical"`, `"robust"` or `"cluster"` | `None` (`"classical"`) | `estimator="gmm"` only; not with `gmm_type="one_step"`, which has no weight type; there is no `"hac"`. `"classical"` gives the 2SLS point estimate. Also the weight used by `c_stat()` (with `estimator="2sls"` the weight follows `cov_type`) |
| `gmm_max_iter` | Maximum number of estimations (`"iterated"`) or optimizer iterations (`"cue"`), 3 to 10,000 | `None` (`100`) | `gmm_type="iterated"` or `"cue"` only |
| `gmm_tol` | Convergence tolerance | `None` (`1e-6`) | `gmm_type="iterated"` or `"cue"` only. The comparison with the previous coefficients (for `"cue"`, with the coefficients before the last optimizer step) also has an absolute floor of `min(gmm_tol, 1e-8)`. `"cue"` also requires the Newton step from the final point, in units of the standard errors, to be shorter than `gmm_tol` (see [Definitions: FEIV](../methods/fe_iv.md#continuously-updated-gmm-gmm_typecue)) |
| `raise_on_non_convergence` | Raise an error if iteration does not converge | `None` (`True`) | `gmm_type="iterated"` or `"cue"` only |
| `windmeijer` | Apply the Windmeijer (2005) correction to the covariance of two-step GMM; the coefficients and the Hansen J statistic do not change | `False` | Requires `estimator="gmm"`, `gmm_type="two_step"` (the default) and one of two pairs: `gmm_weight_type="robust"` with `cov_type="hc1"`, or `gmm_weight_type="cluster"` with `cov_type="cluster"` (and `cluster`). The weight and `cov_type` both default to `"classical"`, so both have to be set (see [Definitions: FEIV](../methods/fe_iv.md#windmeijer-correction-windmeijertrue)) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `tol` | Convergence tolerance of the alternating projections that remove the effects of a two-way model on an unbalanced panel, or of a model with three or more effects | `None` (`1e-12`) | Ignored on a balanced two-way panel and in a one-way model; a loose value also coarsens the detection of regressors collinear with the effects. Not related to `gmm_tol` |
| `max_iter` | Maximum number of passes of those projections, from 1 to 10,000 | `10000` | A thinly connected panel needs many passes; reaching the limit raises `ComputationError`. Not related to `gmm_max_iter` |

The alternating projections that `tol` and `max_iter` control subtract the group means of each column of `effects` in turn, repeating until they stop changing (see [Definitions: FE](../methods/fe.md#model-and-estimator)).

Which options go with which setting (an option set where it is not used raises a `ValidationError`):

| Setting | Required | Optional |
|---|---|---|
| `cov_type` `"classical"` (default), `"hc1"` to `"hc3"` | | |
| `cov_type="cluster"` | `cluster` | |
| `cov_type="dk"` | `dk_time` | `dk_bandwidth`, `dk_kernel` |
| `estimator="gmm"`, `gmm_weight_type="cluster"` | `cluster` | |

`cluster` is shared by `cov_type="cluster"` and, with `estimator="gmm"`, `gmm_weight_type="cluster"`. It is required as soon as either needs it, and it is rejected when neither the covariance nor the weight uses it, which is the case with the defaults. `gmm_type`, `gmm_weight_type`, `gmm_max_iter`, `gmm_tol` and `raise_on_non_convergence` need `estimator="gmm"`; `gmm_max_iter`, `gmm_tol` and `raise_on_non_convergence` also need `gmm_type="iterated"` or `"cue"`, and `gmm_weight_type` is not allowed with `gmm_type="one_step"`. `windmeijer=True` is allowed only with the combinations listed in its row of the first table of this section. The estimator, GMM type, weight type and whether the correction was applied (`windmeijer`) are echoed back on the results (`estimator`, `gmm_type`, `gmm_weight_type`; both GMM fields are `None` for `"2sls"`, and `gmm_weight_type` is `None` for `"one_step"`).

`dk_time` is independent of `effects`: `effects` sets the effects of the model, whereas `dk_time` sets the periods of the Driscoll-Kraay kernel, and it may be the same column as the second column of `effects` or a different one. It cannot be the `y` column or the first column of `effects`.

## What each estimator provides

Both estimators have the same fields and methods. With `estimator="2sls"` and `cov_type="dk"`, `overid_*` are `None` and `c_stat()` raises a `ValidationError`. The estimators differ in the following:

| Result | `estimator="2sls"` | `estimator="gmm"` |
|---|---|---|
| `first_stage()`, `fixed_effects()` | yes | yes (`fixed_effects()` uses that estimator's coefficients) |
| `cragg_donald()`, `kleibergen_paap()`, `effective_f()` | yes | yes, the same values |
| `weak_instrument_f_statistics` and its degrees of freedom, `wu_hausman_*` | yes | yes, the same values |
| `overid_*` (`overid_test` names the test) | follows `cov_type`: Sargan (`"classical"`), Hansen J (`"hc1"` to `"hc3"`, `"cluster"`), `None` (`"dk"`, or a singular weight matrix) | Hansen J, follows `gmm_weight_type` |
| `c_stat()` weight | follows `cov_type` (`"dk"` raises a `ValidationError`) | follows `gmm_weight_type` (classical for `gmm_type="one_step"`) |
| `stat_dist`, `wald_dist` | `"t"`, `"f"` | `"normal"`, `"chi2"` |

The first stage and the weak-instrument diagnostics depend only on the first stage, and the Wu-Hausman test also on a least-squares auxiliary regression, so for the same data and `cov_type` none of them depends on the estimator; `fixed_effects()` uses the coefficients of the estimator used.

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.FEIV
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.FEIVOptions

::: econometricsmodels.FEIVResults

`FEIVResults.first_stage()` returns an [`FEResults`](fe.md) for each endogenous variable. `FEIVResults.cragg_donald()`, `kleibergen_paap()` and `effective_f()` return the same result types as `IVResults`, which are described on the [IV page](iv.md#econometricsmodels.CraggDonaldResult) (see also [Usage](../usage/fe_iv.md#weak-instrument-diagnostics-post-estimation)): `CraggDonaldResult`, `KleibergenPaapResult` and `EffectiveFResult`. `FEIVResults.c_stat()` returns a `CStatisticResult`, the same result type as `IVResults.c_stat()`, which is described on the [IV page](iv.md#econometricsmodels.CStatisticResult) (see also [Usage](../usage/fe_iv.md#exogeneity-and-instrument-validity-post-estimation)).
