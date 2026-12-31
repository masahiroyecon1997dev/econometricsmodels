# FE: options and results

**FE**: [Usage](../usage/fe.md) · **Options and results** · [Definitions](../methods/fe.md)

`FE` estimates a one-way (entity), two-way (entity and time) or higher-dimensional fixed effects ("within") panel regression, with the same constructor and `.fit()` as [OLS](ols.md). `effects` is a required list of one to five columns: the entity, then the time period, then further grouping columns (see [why `effects` is an argument](../guide/api-conventions.md#why-fe-feiv-and-re-have-effects)). The panel may be unbalanced and a combination of the columns may repeat. The number of groups of each column is in `FEResults.n_groups`, keyed by column name, and `FEResults.fixed_effects` holds one table of effects for each column, in the same order. A column of `effects` cannot be named `"effect"`, which is the name of the value column of those tables. There is no intercept, since the effects absorb it. The estimator, covariance estimators, R² statistics and the recovery of the fixed effects are defined in [Definitions: FE](../methods/fe.md).

## Options at a glance

Pass an `FEOptions` as `options=`. `effects` is an argument of `FE`, not an option, and there is no `include_intercept`.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `cov_type` | Standard error type: `"classical"`, `"hc1"`, `"hc2"`, `"hc3"`, `"cluster"`, `"dk"` | `"classical"` | `"hc0"` is not available. Panel errors are usually correlated within a group over time, and classical standard errors are then typically too small: consider `"cluster"` |
| `cluster` | Column that defines the clusters | `None` | Required with `cov_type="cluster"`, and only used with it; never taken from `effects` |
| `dk_time` | Column that defines the time periods of the Driscoll-Kraay kernel | `None` | Required with `cov_type="dk"`; never taken from `effects` |
| `dk_bandwidth` | Kernel bandwidth, from 0 to the number of `dk_time` periods minus 1 | `None` (automatic) | Only with `cov_type="dk"`; a whole number unless `dk_kernel="qs"`; with `"qs"` it also has an [upper limit](../methods/fe.md#driscoll-kraay-dk) |
| `dk_kernel` | Kernel: `"bartlett"`, `"parzen"` or `"qs"` (quadratic spectral) | `None` (`"bartlett"`) | Only with `cov_type="dk"`; see [Definitions: FE](../methods/fe.md#driscoll-kraay-dk) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `tol` | Convergence tolerance of the alternating projections that remove the effects of a two-way model on an unbalanced panel, or of a model with three or more effects | `None` (`1e-12`) | Ignored on a balanced two-way panel and in a one-way model; a loose value also coarsens the detection of regressors collinear with the effects |
| `max_iter` | Maximum number of passes of those projections, from 1 to 10,000 | `10000` | A thinly connected panel needs many passes; reaching the limit raises `ComputationError` |

The alternating projections that `tol` and `max_iter` control subtract the group means of each column of `effects` in turn, repeating until they stop changing (see [Definitions: FE](../methods/fe.md#model-and-estimator)).

Which options go with which `cov_type` (an option set where it is not used raises a `ValidationError`):

| `cov_type` | Required | Optional |
|---|---|---|
| `"classical"` (default), `"hc1"` to `"hc3"` | | |
| `"cluster"` | `cluster` | |
| `"dk"` | `dk_time` | `dk_bandwidth`, `dk_kernel` |

`dk_time` is independent of `effects`: `effects` sets the effects of the model, whereas `dk_time` sets the periods of the Driscoll-Kraay kernel, and it may be the same column as the second column of `effects` or a different one. It cannot be the `y` column or the first column of `effects`.

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.FE
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.FEOptions

::: econometricsmodels.FEResults
