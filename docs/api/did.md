# DID: options and results

**DID**: [Usage](../usage/did.md) · **Options and results** · [Definitions](../methods/did.md)

`DID` estimates the effect of a treatment by difference-in-differences (Callaway and Sant'Anna, 2021), with one treatment date or staggered dates, on a panel (balanced or unbalanced) or on repeated cross sections. Besides `data` and `y`, its constructor takes `treated`, `treatment_time`, `entity` and `time` (see [the arguments of every model](../guide/api-conventions.md#arguments-and-column-options-of-every-model)). `entity` is `None` for repeated cross sections. `params` holds one value, `"att"`, the overall average treatment effect on the treated. The disaggregated effects are lists of dicts: `group_time_effects` (every cohort and period), `event_study` (by time since the treatment started), `cohort_effects` (by cohort) and `calendar_effects` (by calendar period). The test distribution is the standard normal. There are no residuals, predicted values or R².

The estimators, the control groups, the aggregations, the standard errors and the pre-trend test are defined in [Definitions: DID](../methods/did.md).

## Options at a glance

Pass a `DIDOptions` as `options=`.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `cov_type` | Standard error type: `"robust"` or `"cluster"` | `"robust"` | Use `"cluster"` when the treatment is assigned to groups of units, such as states |
| `cluster` | Column that defines the clusters | `None` | Required with `cov_type="cluster"`, and only used with it. Constant within each entity of a panel |
| `covariates` | Numeric columns that parallel trends are conditional on | `[]` | Doubly robust estimator. See [Definitions](../methods/did.md#covariates-doubly-robust-estimator) |
| `control_group` | `"never_treated"` or `"not_yet_treated"` | `"never_treated"` | See [control units](../methods/did.md#control-units) |
| `anticipation` | Number of periods before the treatment in which units may react to it | `0` | Counted in periods of the data |
| `relative_time` | How the time since the treatment is counted: `"periods"` or `"values"` | `"periods"` | `"values"` needs an integer `time` column |
| `repeated_cross_section` | Every row is a different unit | `False` | `True` together with `entity=None` |
| `confidence_level` | Level of `conf_int` and of the intervals in the tables, in (0, 1) | `0.95` | |

Which options go with which `cov_type` (an option set where it is not used raises a `ValidationError`):

| `cov_type` | Required | Optional |
|---|---|---|
| `"robust"` (default) | | |
| `"cluster"` | `cluster` | |

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.DID
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.DIDOptions

::: econometricsmodels.DIDResults

::: econometricsmodels.PreTrendTestResult
