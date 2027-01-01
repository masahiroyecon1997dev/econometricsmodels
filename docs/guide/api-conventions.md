# Arguments and options

Every model is called the same way: the data, the columns that define the model, and an optional options object.

```python
from econometricsmodels import FE, OLS, FEOptions, OLSOptions

# data: a polars DataFrame with the columns y, x1, x2 and id
OLS(data, y="y", x=["x1", "x2"], options=OLSOptions(cov_type="hc1")).fit()
FE(data, y="y", x=["x1", "x2"], effects=["id"], options=FEOptions(cov_type="hc1")).fit()
```

This page gives the rule for what is an argument and what is an option, lists the arguments of every model, and explains why `IV` takes `x_exog` and `x_endog` instead of `x`, and why `WLS` takes `weight`, not `weights`.

## The rule

**A required column is an argument. An optional or conditionally required setting is a field of the options object.**

- Required columns are the inputs that define the model. Without them the model does not exist, so they come right after `data` and have no default.
- Everything else belongs to the options object (`OLSOptions`, `FEOptions`, ...). That includes *column options*: options that name a column that only some analyses need, namely `cluster`, `hac_time`, `dk_time` and, in `DID`, `covariates`. They default to `None` (`covariates` to `[]`). They are required when another option asks for them (for example, `cov_type="hac"` needs `hac_time`, and `cov_type="cluster"` needs `cluster`). The same holds in `FE`, `FEIV` and `RE`: no column of `effects` is used as the cluster column unless you name it in `cluster`.
- `options` is always the last parameter, and it can only be passed by keyword (`options=...`). The same holds for every other optional parameter of the models and their results, so a new optional parameter never changes the meaning of an existing positional call.

The one required column that can be `None` is `entity` in `DID`: `entity=None` means repeated cross sections, which have no unit identifier, and needs `DIDOptions(repeated_cross_section=True)` as well, so that a variable that happens to be `None` does not change the design silently.

## Naming

- A column argument that takes one column is a `str` and has a singular name: `y`, `weight`, and column options such as `cluster` and `hac_time`.
- A column argument that takes several columns is a `list[str]`. It is called `x`, starts with `x_`, or is a plural: `x`, `x_exog`, `x_endog`, `instruments`, `effects`.

The `TypeError` raised for a value of the wrong type is described in [Argument types](accepted-data.md#argument-types).

## Arguments and column options of every model

| Model | Required arguments after `data` | Options that name a column |
|---|---|---|
| [`OLS`](../usage/ols.md) | `y`, `x` | `cluster`, `hac_time` |
| [`WLS`](../usage/wls.md) | `y`, `x`, `weight` | `cluster`, `hac_time` |
| [`Logit`](../usage/logit.md) | `y`, `x` | `cluster` |
| [`Probit`](../usage/probit.md) | `y`, `x` | `cluster` |
| [`Tobit`](../usage/tobit.md) | `y`, `x` | `cluster` |
| [`MultinomialLogit`](../usage/multinomial_logit.md) | `y`, `x` | `cluster` |
| [`Heckman`](../usage/heckman.md) | `y`, `x`, `selected`, `x_select` | `cluster` |
| [`OrderedLogit`](../usage/ordered_logit.md) | `y`, `x` | `cluster` |
| [`OrderedProbit`](../usage/ordered_probit.md) | `y`, `x` | `cluster` |
| [`IV`](../usage/iv.md) | `y`, `x_exog`, `x_endog`, `instruments` | `cluster`, `hac_time` |
| [`FE`](../usage/fe.md) | `y`, `x`, `effects` | `cluster`, `dk_time` |
| [`RE`](../usage/re.md) | `y`, `x`, `effects` | `cluster`, `dk_time` |
| [`FEIV`](../usage/fe_iv.md) | `y`, `x_exog`, `x_endog`, `instruments`, `effects` | `cluster`, `dk_time` |
| [`DID`](../usage/did.md) | `y`, `treated`, `treatment_time`, `entity`, `time` | `covariates`, `cluster` |

`effects` in `FE`, `FEIV` and `RE` is always a list, even for one-way effects (`effects=["id"]`, not `effects="id"`); see [Why `FE`, `FEIV` and `RE` have `effects`](#why-fe-feiv-and-re-have-effects).

The other options (`cov_type`, `include_intercept`, `confidence_level`, and so on) are described on each model's "Options and results" page, for example [OLS](../api/ols.md).

## Why `IV` has `x_exog` and `x_endog` instead of `x`

An instrumental-variables model has two kinds of regressors, and telling them apart is the point of the method: exogenous regressors are their own instruments, endogenous regressors need excluded instruments. A single `x` would hide that split and would have to be told which columns are endogenous somewhere else. The split into `x_exog`, `x_endog` and `instruments` is the one used by linearmodels (`exog`, `endog`, `instruments`), and Stata's `ivregress` writes the same three groups, as `[exogenous] (endogenous = instruments)`. The `x_` prefix keeps the names consistent with `x`. `instruments` lists only the excluded instruments; the exogenous regressors are added to the first stage automatically. [`FEIV`](../usage/fe_iv.md) (with either estimator) uses the same three arguments, followed by `effects`.

## Why `WLS` has `weight`

The weights are a single column, so the argument is a `str` and singular, like `y` and `cluster`. The name is not `weights` because the package uses one rule for all models: a `str` argument is one column, and a plural name would suggest a list. If you type `weights`, Python reports the unexpected name. Recent versions of Python also suggest the right one (the output below is from Python 3.14):

```text
TypeError: WLS.__init__() got an unexpected keyword argument 'weights'. Did you mean 'weight'?
```

The package accepts only one spelling, so that each concept has one name.

## Why `FE`, `FEIV` and `RE` have `effects`

The effects define the structure of the model: which groups are removed or modeled, and whether the time period is part of it. Without them the model does not exist, so they are a required argument, not an option. The entity and the time period are both dimensions of the effects, so they are passed together in one list, and one signature covers every case:

- One column gives one-way effects and two columns give two-way effects. `FE` and `FEIV` also accept three to five columns (higher-dimensional fixed effects); `RE` accepts at most two.
- The columns play different roles, so the position decides which is which. The first column is the entity (in `RE`, it also decides the variance component `sigma2_u`), the second is the time period, and the third and later columns of `FE` and `FEIV` only identify groups. The package does not check the order.

The Driscoll-Kraay time column `dk_time` is a different thing: it is an option, required only for `cov_type="dk"`, and it is independent of `effects`.

## Properties and methods of results

**A property is an estimation result that `fit()` and its options determine on their own. Everything else is a method.** A member of a results object is a method, and is written with parentheses, in three cases:

| Case | Methods |
|---|---|
| You can specify something | `predict()`, `augment()`, `marginal_effects()`, `marginal_effects_cov()`, `white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `reset_test()`, `durbin_watson_test()`, `c_stat()`, `effective_f()` |
| A diagnostic that `fit()` does not compute, even without arguments | `jarque_bera_test()`, `cragg_donald()`, `kleibergen_paap()`, `pred_table()`, `censoring_fit_check()`, `cutpoint_identification_check()`, `pre_trend_test()` |
| A conversion into another shape | `params_table()` |

Everything else is a property, read without parentheses: `params`, `std_errors`, `residuals`, and also `first_stage` (`IV` and `FEIV`), `fixed_effects` (`FE` and `FEIV`) and `theta_entity` and `theta_time` (`RE`). Note that `cov_params` and `conf_int` are properties here, whereas statsmodels users know them as the methods `cov_params()` and `conf_int()`.

Some properties build their value when you first read it, and return the same value afterwards. In `FEIV`, the first read of `fixed_effects` estimates the model again, so it costs about as much as `fit()` (also when a tool such as a debugger's variable view reads the property).

## Where to look next

- [Accepted data](accepted-data.md): the input type, the column types each role accepts, and the `TypeError` raised for a wrong argument type.
- The "Options and results" page of each model, for example [OLS](../api/ols.md): what each option does.
- [FE](../usage/fe.md), [FEIV](../usage/fe_iv.md) and [RE](../usage/re.md): how `effects` sets one-way, two-way or higher-dimensional effects.
