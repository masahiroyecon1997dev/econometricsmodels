# RE: options and results

**RE**: [Usage](../usage/re.md) · **Options and results** · [Definitions](../methods/re.md)

`RE` estimates a random effects (GLS) panel regression, with the same constructor and `.fit()` as [OLS](ols.md). Like [FE](fe.md), it requires `effects`: one column (entity effects) or two (entity then time effects) (see [why `effects` is an argument](../guide/api-conventions.md#why-fe-feiv-and-re-have-effects)). In a two-way model the order matters: the first column gives `sigma2_u` and `theta_entity`, the second gives `sigma2_lambda` and `theta_time`. Swapping the columns therefore changes the estimates. A column of `effects` cannot be named `"theta"`, which is the name of the value column of `theta_entity` and `theta_time`. The number of groups of each column is in `REResults.n_groups`, a dictionary keyed by column name in the order of `effects`. Unlike FE, RE keeps an intercept (`REResults.param_names[0]` is always `"const"`) and accepts time-invariant regressors. Two-way effects accept unbalanced panels, including repeated rows for the same entity and period; the effect with fewer levels may then have at most 3,000 levels (`TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE`). The variance components, the GLS transformation, the covariance estimators and the Hausman test are defined in [Definitions: RE](../methods/re.md). The Hausman test is computed by `fit()` and exposed as `hausman_statistic`, `hausman_p_value` and `hausman_df`.

## Options at a glance

Pass an `REOptions` as `options=`. `effects` is an argument of `RE`, not an option.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `cov_type` | Standard error type: `"classical"`, `"hc1"`, `"hc2"`, `"hc3"`, `"cluster"`, `"dk"` | `"classical"` | `"hc0"` is not available. Panel errors are usually correlated within a group over time, and classical standard errors are then typically too small: consider `"cluster"` |
| `cluster` | Column that defines the clusters | `None` | Required with `cov_type="cluster"`, and only used with it; never taken from `effects` |
| `dk_time` | Column that defines the time periods of the Driscoll-Kraay kernel | `None` | Required with `cov_type="dk"`; never taken from `effects` |
| `dk_bandwidth` | Kernel bandwidth, from 0 to the number of `dk_time` periods minus 1 | `None` (automatic) | Only with `cov_type="dk"`; a whole number unless `dk_kernel="qs"`; with `"qs"` it also has an [upper limit](../methods/re.md#hausman-test) |
| `dk_kernel` | Kernel: `"bartlett"`, `"parzen"` or `"qs"` (quadratic spectral) | `None` (`"bartlett"`) | Only with `cov_type="dk"`; see [Definitions: FE](../methods/fe.md#driscoll-kraay-dk) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `variance_method` | `"swamy_arora"`, `"wallace_hussain"` or `"amemiya"` | `"swamy_arora"` | See [Definitions](../methods/re.md#variance-components-variance_method) |
| `tol` | Convergence tolerance of the alternating projections that remove the effects in the within regression behind the variance components | `None` (`1e-12`) | Used only by a two-way model on an unbalanced panel; every model checks the value. Same meaning as [`FEOptions.tol`](fe.md) |
| `max_iter` | Maximum number of those passes, from 1 to 10,000 | `10000` | Used only by a two-way model on an unbalanced panel; every model checks the value. If it is reached, `fit()` raises `ABSORPTION_NOT_CONVERGED` |
| `null_model` | Fit the model without regressors; with one-way effects this gives the intraclass correlation `REResults.icc` | `False` | `True` requires `x=[]`, and `x=[]` requires `True`; see [Definitions](../methods/re.md#model-without-regressors) |

Which options go with which `cov_type` (an option set where it is not used raises a `ValidationError`):

| `cov_type` | Required | Optional |
|---|---|---|
| `"classical"` (default), `"hc1"` to `"hc3"` | | |
| `"cluster"` | `cluster` | |
| `"dk"` | `dk_time` | `dk_bandwidth`, `dk_kernel` |

`variance_method` applies whatever the `cov_type`.

`dk_time` is independent of `effects`: `effects` sets the effects of the model, whereas `dk_time` sets the periods of the Driscoll-Kraay kernel. It may be the same column as the second column of `effects` or a different one. It cannot be the `y` column or the first column of `effects`.

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.RE
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.REOptions

::: econometricsmodels.REResults
