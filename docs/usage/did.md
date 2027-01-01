# DID: usage

**DID**: **Usage** · [Options and results](../api/did.md) · [Definitions](../methods/did.md)

`DID` estimates the effect of a treatment by difference-in-differences, following Callaway and Sant'Anna (2021). Use it when some units start to receive a treatment at some point (a policy, a program, a product launch) and others do not, and you observe the outcome before and after. It handles both a single treatment date and dates that differ between units (staggered adoption) with the same arguments.

Units that start treatment in the same period form a *cohort*. For every cohort `g` and period `t`, `DID` compares the change in the mean outcome of the cohort from a base period (by default the last period before its treatment starts) to `t` with the same change among control units. The result is written ATT(g,t), for *average treatment effect on the treated*. From the start of the treatment, it is the average effect on cohort `g` in period `t`; before it, it is a check that should be close to zero. The ATT(g,t) are then averaged into an overall effect, an event study, and effects by cohort and by calendar period. The main assumption is *parallel trends*: without the treatment, the outcome of the cohort would have changed by the same amount as that of the controls.

The constructor takes five column arguments:

| Argument | Content |
|---|---|
| `y` | The outcome |
| `treated` | 1 for a unit that is treated at some point, 0 for a control unit |
| `treatment_time` | The period in which the treatment starts, as a value of `time`. Null for control units |
| `entity` | The unit identifier, or `None` for [repeated cross sections](#repeated-cross-sections) |
| `time` | The period of the observation |

The example simulates a panel of 200 counties in 40 states observed from 2010 to 2017. Some states adopt a policy in 2013, others in 2015, and half never do. The effect is 0.5 in the first year and grows by 0.5 in every later year, so the true overall effect ([as defined below](#reading-the-results)) is 1.25.

```python
import random

import polars as pl
from econometricsmodels import DID, DIDOptions

rng = random.Random(6)
rows = []
for state in range(40):
    adopt = [2013, 2015, None, None][state % 4]
    state_effect = rng.gauss(0, 1)
    shocks = {year: rng.gauss(0, 0.4) for year in range(2010, 2018)}  # shared by the state
    for county in range(5):
        county_effect = state_effect + rng.gauss(0, 1)
        income = rng.gauss(11 if adopt else 10, 1)
        for year in range(2010, 2018):
            effect = 0.5 * (year - adopt + 1) if adopt and year >= adopt else 0.0
            y = county_effect + 0.3 * (year - 2010) + effect + shocks[year] + rng.gauss(0, 0.5)
            rows.append(
                (f"s{state}-c{county}", f"s{state}", year, y,
                 int(adopt is not None), adopt, income)
            )
df = pl.DataFrame(
    rows,
    schema=["county", "state", "year", "y", "treated", "adopt_year", "income"],
    orient="row",
)

result = DID(
    df,
    y="y",
    treated="treated",
    treatment_time="adopt_year",
    entity="county",
    time="year",
    options=DIDOptions(cov_type="cluster", cluster="state"),
).fit()

print(result.params["att"], result.std_errors["att"])  # about 1.22 and 0.14
print(pl.DataFrame(result.event_study))
```

The standard errors are clustered by state because the policy is adopted state by state (see [standard errors](#standard-errors)).

## Preparing the data

Give one row per unit and period. `treated` and `treatment_time` describe the unit, so they repeat on all its rows, including the rows before the treatment:

| `county` | `year` | `treated` | `adopt_year` |
|---|---|---|---|
| `s0-c0` | 2012 | 1 | 2013 |
| `s0-c0` | 2013 | 1 | 2013 |
| `s2-c0` | 2012 | 0 | null |
| `s2-c0` | 2013 | 0 | null |

Keeping them as two columns means that a treated unit whose treatment date is missing raises an error instead of being used as a control. `treatment_time` must have the same dtype as `time`.

If your data instead has a column that is 1 while a unit is under treatment (here called `under_treatment`), take the first such period of each unit:

```python
# A 0/1 column like the one you may have
flagged = df.with_columns(
    under_treatment=(pl.col("year") >= pl.col("adopt_year"))
    .fill_null(False)
    .cast(pl.Int8)
)

first = pl.col("year").filter(pl.col("under_treatment") == 1).min().over("county")
prepared = flagged.with_columns(
    adopt_year=first, treated=first.is_not_null().cast(pl.Int8)
)
```

This gives the wrong period if the row in which a unit's treatment started is missing from the data, so use a recorded date when you have one. If your data has a first-treatment column `g` that is 0 for units never treated, build both columns from it: `treated=(pl.col("g") != 0).cast(pl.Int8)` and `adopt_year=pl.when(pl.col("g") != 0).then(pl.col("g"))`.

The treatment is assumed to be **permanent**: once a unit is treated, it stays treated.

- If the treatment can be withdrawn, **drop the rows from the withdrawal onwards**. `DID` cannot detect a withdrawal from these columns, and would count the later rows as treated.
- If the treatment is changed again later (a second reform), give the date of the first one. The estimated effects then include what follows. Drop the rows from the second reform onwards if you want the effect of the first alone.
- Treatments that switch on and off repeatedly, several kinds of treatment, and treatment intensities are not supported.

A unit that is already treated in the first period of the data (with `anticipation`, within the first `1 + anticipation` periods) has no period to compare with, and `fit()` raises an error; decide yourself whether to drop such units. A treatment date after the last period of the data is an error too: for units that are not treated by the end of the data, set `treated` to 0 and `treatment_time` to null. A date between two observed periods counts from the later one: with data every two years, units treated in 2015 and in 2016 form one cohort, 2016.

## Reading the results

`params["att"]` is the overall effect: the post-treatment ATT(g,t) are averaged within each cohort, and the cohorts are weighted by their number of units. Four tables break it down. Each is a list of dicts, which `pl.DataFrame` turns into a table.

```python
print(pl.DataFrame(result.cohort_effects))
print(pl.DataFrame(result.calendar_effects))
print(pl.DataFrame(result.group_time_effects))
```

- `event_study`: the effect by time since the treatment started, averaged over the cohorts. `relative_time` 0 is the first treated period and negative values are before it. The base period (`-1` here) has the effect 0 by construction and no standard error.
- `cohort_effects`: the average effect of each cohort, with its `weight` in the overall effect and `n_periods`, the number of post-treatment periods it is averaged over.
- `calendar_effects`: the effect in each period, averaged over the cohorts treated by then.
- `group_time_effects`: every ATT(g,t), with the numbers of treated and control units used.

**Differences between cohorts need care.** In the example, both cohorts were simulated with the same effect in each year since treatment, yet the 2013 cohort has the larger average: the effect grows with time since treatment, and the 2013 cohort is averaged over five periods against three. Compare `n_periods` before comparing `cohort_effects`, and compare cohorts at the same `relative_time` in `group_time_effects`:

```python
effects = pl.DataFrame(result.group_time_effects)
print(
    effects.filter(pl.col("relative_time").is_between(0, 2))
    .pivot(on="cohort", index="relative_time", values="effect")
)
```

For the same reason, rows of `event_study` that average different sets of cohorts (`n_cohorts`) are not directly comparable: here the effects at `relative_time` 3 and 4 come from the 2013 cohort only, and those at -5 and -4 from the 2015 cohort only.

`std_error`, `test_stat`, `p_value`, `conf_lower` and `conf_upper` are `None` where the standard error is zero up to rounding. A (g,t) with an empty group (no control units, no unit of the cohort observed in both periods, or, in repeated cross sections, an empty cell) has `effect` `None` (see [control group](#choosing-the-control-group)). The meaning of every column is listed in [Options and results](../api/did.md).

## Standard errors

`DIDOptions.cov_type` is `"robust"` by default, which treats the units (counties here) as independent. **If the treatment is assigned to groups of units, such as states, use `cov_type="cluster"` with `cluster` set to that group.** Units in the same group share shocks, so `"robust"` standard errors can be much too small then.

```python
robust = DID(
    df, y="y", treated="treated", treatment_time="adopt_year",
    entity="county", time="year",
).fit()

print(robust.std_errors["att"])  # treats the 200 counties as independent
print(result.std_errors["att"])  # treats the 40 states as independent
```

Clustered standard errors are reliable when there are many clusters in each cohort and in the control group; a large total number of clusters is not enough if only a few of them are treated. Serial correlation within a unit over time is accounted for by both types.

**With one unit or one cluster in a cohort or in the control group, the standard errors are too small**, because that group contributes no variation. Estimates are still returned, so check `n_treated` and `n_control`. These count units, not clusters, so also check how many clusters each cohort and the control group contain.

The standard errors are analytical (no bootstrap), with no small-sample correction. Each confidence interval is pointwise; simultaneous confidence bands are not provided.

## Testing for pre-trends

`pre_trend_test()` is a Wald test that the event study effects before the treatment are all zero:

```python
test = result.pre_trend_test()
print(test.statistic, test.p_value, test.df, test.relative_times)
```

A small p-value is evidence against parallel trends. A large one does not show that they hold: the test may have little power. It also uses the averages over cohorts, so **differences between cohorts that offset each other go unnoticed**. Look at the pre-treatment rows of `group_time_effects` as well. The test needs more independent units than tested coefficients: clusters with `cov_type="cluster"`, otherwise entities (rows in repeated cross sections).

## Choosing the control group

- `control_group="never_treated"` (default) compares each cohort with the units that are never treated.
- `control_group="not_yet_treated"` also uses the cohorts that are not yet treated in the two compared periods. This gives more controls, and also works when every unit is treated at some point, provided the start dates differ. It then needs parallel trends among these cohorts too.

```python
not_yet = DID(
    df, y="y", treated="treated", treatment_time="adopt_year",
    entity="county", time="year",
    options=DIDOptions(
        control_group="not_yet_treated", cov_type="cluster", cluster="state"
    ),
).fit()

print(not_yet.params["att"])
```

With `"not_yet_treated"` and no never-treated unit, no control remains from the period in which the last cohort is treated (`anticipation` periods earlier if it is set). The last cohort therefore has no estimate in any period and does not enter `params["att"]` or the other averages. Except in base periods, those (g,t) have `effect` `None` and `n_control` 0.

## Anticipation

If units may react before the treatment starts (a law announced a year ahead, for example), set `anticipation` to that number of periods of the data. The base period moves earlier by as many periods, so each cohort needs at least `1 + anticipation` periods before its treatment. The anticipation periods are left out of `params["att"]`, `cohort_effects`, `calendar_effects` and the pre-trend test; `group_time_effects` and `event_study` still show their effects.

```python
anticipated = DID(
    df, y="y", treated="treated", treatment_time="adopt_year",
    entity="county", time="year",
    options=DIDOptions(anticipation=1, cov_type="cluster", cluster="state"),
).fit()

print(anticipated.params["att"])
print(pl.DataFrame(anticipated.event_study))
```

## Relative time with gaps in the periods

By default, `relative_time` counts the periods of the data in time order, whatever the row order: with data for 2008, 2010, 2012 and 2014 and a treatment that starts in 2010, the year 2014 is `relative_time` 2. With `relative_time="values"` it is the difference of the time values (4 here), which needs an integer `time` column. This changes the labels and how the event study groups the cohorts, not the ATT(g,t).

## Covariates

If parallel trends are plausible only among units with similar characteristics, list those characteristics in `covariates`. Every ATT(g,t) is then estimated with the doubly robust estimator of Sant'Anna and Zhao (2020), which combines a logit model for belonging to the cohort (the *propensity score*) with a regression model for the outcome, and remains consistent if either the propensity score model or the regression models for the controls are correctly specified.

In the example, the adopting states have higher incomes. Suppose incomes also make the outcome grow faster: the comparison without covariates is then biased.

```python
trending = df.with_columns(y=pl.col("y") + 0.2 * pl.col("income") * (pl.col("year") - 2010))

without = DID(
    trending, y="y", treated="treated", treatment_time="adopt_year",
    entity="county", time="year",
    options=DIDOptions(cov_type="cluster", cluster="state"),
).fit()
adjusted = DID(
    trending, y="y", treated="treated", treatment_time="adopt_year",
    entity="county", time="year",
    options=DIDOptions(covariates=["income"], cov_type="cluster", cluster="state"),
).fit()

print(without.params["att"], adjusted.params["att"])  # about 1.8 and 1.2: only the second is near the truth
```

- Covariates must be numeric columns. For a category, make dummy columns and leave one category out (an intercept is added); see [OLS: categorical regressors](ols.md#categorical-regressors-dummy-variables).
- In a panel, the value in the earlier of the two compared periods is used. For effects after the treatment starts that is the base period, so changes in a covariate caused by the treatment are not used. In repeated cross sections, each row's own value is used.
- Control units whose estimated propensity score is 0.995 or more get no weight in the average over the control units (they still enter the logit model and the regressions), and are counted in the `n_trimmed` column of `group_time_effects`.
- If a model for some (g,t) cannot be fitted (the covariates separate the cohort from the controls, the logit model does not converge, the covariates are collinear, or there are too few units), `fit()` raises an error that names the cohort and the period. Use fewer covariates.

R's `did` returns no estimate for a (g,t) whose largest propensity score is 0.999 or more, whereas this package returns one unless its models cannot be fitted; see [Verification details](../guide/verification-details.md#did).

## Unbalanced panels

A unit need not be observed in every period. Each ATT(g,t) uses the units observed in both the base period and `t`, and `n_treated` and `n_control` show how many that is. A unit that is not observed in both periods of any comparison enters no ATT(g,t), and no error is raised. A treated unit like that still counts in the size of its cohort, and so affects the weights of the averages over cohorts. If units drop out for reasons related to the treatment or to the outcome, the estimates can be biased.

## Repeated cross sections

When every row is a different unit, such as separate surveys each year, pass `entity=None` and `DIDOptions(repeated_cross_section=True)`. Both are required, so that a variable that happens to be `None` does not change the design. The ATT(g,t) then use the means of the cohort and of the controls in the two periods. `treated` and `treatment_time` describe the group that a row belongs to (the state of a respondent, for example), so they are also set on the rows observed before the treatment.

```python
# For illustration only: df is a panel, treated here as if every row were a
# different unit. Do not do this with a real panel.
pooled = DID(
    df, y="y", treated="treated", treatment_time="adopt_year",
    entity=None, time="year",
    options=DIDOptions(
        repeated_cross_section=True, cov_type="cluster", cluster="state"
    ),
).fit()

print(pooled.n_obs, pooled.n_entities)  # 1600 None
```

This assumes that the composition of each cohort and of the controls does not change between the periods.

## DID and fixed effects regression

With a balanced panel of two periods and one treatment date, a two-way fixed effects regression of `y` on a dummy for being under treatment ([FE](fe.md)) gives the same point estimate as `DID` without covariates. With staggered adoption, that regression also compares newly treated units with units treated earlier. When the effects change with the time since treatment, some of them can get negative weights, and the coefficient can even have the opposite sign to all of them. Effects that differ between cohorts but are constant over time are still averaged with positive weights, though not with the weights that `DID` uses. `DID` only uses never-treated or not-yet-treated units as controls.

## See also

[FE](fe.md), [Accepted data](../guide/accepted-data.md), [Validation and errors](../guide/validation.md), [Inference conventions](../guide/inference-conventions.md) and [Verification](../guide/verification.md).
