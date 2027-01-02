# Validation and errors

This page explains how to read and handle the exceptions econometricsmodels raises, why it rejects invalid input instead of repairing it, when each error occurs, and, just as important, what it does **not** check. An estimation that runs without an error is not evidence that the model is appropriate for your data.

## Reading an error

A call that cannot run raises one of three exceptions. The first thing to decide is which one, because it tells you who has to act:

| Exception | Base class | Meaning | Usually fixed by |
|---|---|---|---|
| `ValidationError` | `ValueError` | The data or an option is invalid. It can be decided from the inputs alone, before any estimation work. | Changing the data or the options. |
| `ComputationError` | `RuntimeError` | The inputs are acceptable on their face, but a numerical routine fails or cannot be trusted (a singular matrix, an optimizer that does not converge). | Changing the model, or rescaling the data. |
| `TypeError` | `Exception` | An argument has the wrong *type*, as opposed to a wrong value. Built in, so it has no `code`. | Changing the code that calls the estimator. |

### What an exception contains

`ValidationError` and `ComputationError` carry the same four attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `code` | `str` | A stable identifier of the situation, such as `COLUMN_NOT_FOUND`. |
| `params` | `dict` | The values that appear in the text, keyed by name. |
| `message` | `str` | What is wrong. |
| `hint` | `str` or `None` | What to do next. |

`str(e)` is `message` and `hint` joined by a space. For an unknown column:

```python
import polars as pl
from econometricsmodels import OLS, ValidationError

df = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [1.0, 2.0, 3.0, 5.0]})

try:
    OLS(df, y="y", x=["zz"]).fit()
except ValidationError as e:
    print(e.code)  # COLUMN_NOT_FOUND
    print(e.params)  # {'column': 'zz', 'argument': 'x', 'data_argument': 'data'}
    print(e.message)  # Column 'zz' (given as x) does not exist in data.
    print(e.hint)  # Check the spelling against data.columns.
    print(e)  # message and hint, joined by a space
```

`params` holds exactly the values that were substituted into `message` and `hint`, so it is also where the data for your own handling comes from. The keys differ by `code`: a missing-values error has `column` and `count`, a collinearity error has `columns` (a list). The keys and their types for every code are in [Error codes](error-codes.md).

### Handling an error in code

Branch on the exception class for the coarse distinction, and on `code` for anything finer. Never parse `message` or `hint`: their wording can be improved between versions. `code`, the class of a `code`, and the keys and types of `params` are the stable interface.

```python
from econometricsmodels import (
    OLS,
    ComputationError,
    ErrorCode,
    ValidationError,
)

try:
    result = OLS(df, y="y", x=["x1", "x2"]).fit()
except ValidationError as e:
    if e.code == ErrorCode.COLUMN_CONTAINS_NULL:
        # e.params["column"], e.params["count"]: your decision how to clean
        ...
    else:
        raise
except ComputationError as e:
    if e.code == ErrorCode.DESIGN_MATRIX_SINGULAR:
        print("Collinear columns:", e.params["columns"])
    else:
        raise
```

`ErrorCode` is a `StrEnum`, so `e.code == ErrorCode.COLUMN_NOT_FOUND` and `e.code == "COLUMN_NOT_FOUND"` are both true. New codes can be added in a later version, so keep a fallback for a `code` you do not know, such as showing `str(e)`. [Error codes](error-codes.md) lists every code and shows how to write your own messages, for example in another language. The reference for the exception classes is on the [Errors](../api/errors.md) page.

In an application, a useful split is to treat `ValidationError` as a response to the caller ("your input is wrong", for example HTTP 400 or 422), with `code` and `params` passed on so the client can render a message, and `ComputationError` as "this data does not support this model". An internal error (a bug in the package) is also a `ComputationError`, with the code `INTERNAL_ERROR`; it is never silently swallowed. A panic in the Rust core during `fit()` or a method of a results object is converted to this error too, instead of PyO3's `PanicException`, which `except Exception` would not catch. (Creating or changing an options object is not covered; it does no estimation work.)

### Which class is raised

The boundary follows the nature of the check: could you see the problem by looking at the inputs, without running the estimator? If so it is a `ValidationError`; if it needs a numerical routine such as a matrix factorization, or only shows up in an estimated quantity, it is a `ComputationError`. The class does not depend on where in `fit()` the check happens to run. It is a coarse distinction between "fix the input or the options" and "the data do not support this model", although some `ComputationError` codes also suggest a change to the input, such as removing a collinear column or rescaling a variable. For anything finer, branch on the `code`: a code always has the same class. Cases close to the boundary are listed below under their class. For example, a regressor with no variation left after the within transformation is a `ValidationError` (a simple statistic of a column), while a singular design matrix found by the factorization is a `ComputationError`.

### Wrong argument types

A wrong argument *type* raises the built-in `TypeError`, following the Python convention. The message names the argument, the type it expected and the type it got. Passing a pandas DataFrame or a `polars.LazyFrame` as `data`, passing `x="x1"` instead of `x=["x1"]`, a `bool` or a non-integer for an integer option such as `max_iter`, an options object of the wrong class and an unknown option name are all `TypeError`. The types each argument accepts are listed in [Accepted data](accepted-data.md#argument-types).

## Design philosophy

### Reject instead of repair

Where the data or the options cannot be used as given, the package stops with an error rather than quietly fixing the problem. It never changes the estimation sample or the model on its own:

- **Missing values are never dropped.** A null, a NaN or an infinite value in any column used by the model raises an error. There is no listwise deletion. Nulls are expected in two places: in DID, where `treatment_time` must be null on the rows of control units, and in Heckman, where the outcome of a row that is not selected does not exist (see Heckman under [Method-specific](#method-specific)). An empty or whitespace-only label in a group or time column (`effects`, `cluster`, `dk_time`, and in DID `entity`, `time` and `treatment_time`) is rejected too, so that missing labels written as `""` are not pooled into one group.
- **Collinear columns are never removed.** A perfectly collinear design raises an error instead of estimating on a reduced set of regressors. The one exception is RE's internal regressions that only estimate variance components or run the Hausman test (the between regression and the Hausman auxiliary regression), which drop aliased columns like R `lm` so that a correlated-random-effects specification (a regressor together with its entity mean) can be estimated; the final regression keeps every column. A column counts as aliased when its residual after regressing on the earlier columns is below `1e-7` of its size. That is a separate test from the condition-number limit in [Near-singular matrices](#when-computationerror-is-raised): a design with two almost identical time-varying slopes (a relative difference of about `4e-8` to `3e-7`, measured after the quasi-demeaning; a smaller one is stopped by the condition-number limit) is accepted, but the Hausman regression drops one of them, so `hausman_df` is smaller than the number of time-varying regressors and the variance components are estimated without it.
- **Small groups are never discarded.** FE, FEIV and RE reject a group (a level of a column of `effects`) with a single observation with a `ValidationError` instead of dropping it.
- **DID uses only part of the data in some comparisons, by definition.** Each ATT(g,t) uses the units observed in both of its periods, a (g,t) without control units is left out of the averages, and with `covariates`, control units with a propensity score of 0.995 or more get no weight. No error is raised; `n_treated`, `n_control` and `n_trimmed` report the numbers.
- **Options that would have no effect are rejected.** For example, passing `cluster` while `cov_type` is not `"cluster"` raises an error instead of being ignored.

### Why missing values are not dropped automatically

Dropping the rows with missing values is a modeling decision, not a technicality. If the values are missing for a reason related to the outcome or to the regressors, the remaining rows are a selected sample, and the estimates describe that selected sample rather than the population you care about (sample selection bias). When rows disappear silently, the number of observations changes without anyone choosing it, and the person running the analysis may not notice, especially in scripts and applications where nobody looks at the intermediate data.

Making the error explicit puts the decision where it belongs. You decide whether to drop the rows, impute the values, or model the missingness (for an outcome that is missing because of selection, see [Heckman](../usage/heckman.md)), and your code records the choice. With polars this is a few lines:

```python
import polars as pl
from econometricsmodels import OLS

cols = ["y", "x1", "x2"]
clean = df.drop_nulls(cols).filter(pl.all_horizontal(pl.col(cols).is_finite()))
result = OLS(clean, y="y", x=["x1", "x2"]).fit()
print(result.n_obs)  # the sample you chose
```

Null (no value) and NaN (a value that is not a number) are different things in polars, and both are rejected.

### Fail early, at `fit()`

Constructing a model object checks nothing. All validation happens when you call `fit()`, and again in `predict()` and the other methods that take new data. An unknown column name, for example, raises at `fit()`, not when the object is created. The options objects check the *type* of their numeric fields when they are created or assigned (see [Accepted data](accepted-data.md#argument-types)), while the *values* (ranges, NaN) are checked at `fit()`.

### Errors rather than warnings

The package does not emit Python warnings. Conditions that make a result unusable raise an exception. Non-fatal diagnostics are reported as fields of the result object, such as `converged` and `n_iter` for iterative estimators, and statistics that are `None` when they are not available (for example the overidentification test for a just-identified IV model).

### Not a model checker

The checks cover whether the input and the numerical computation are well defined. They do not judge whether the model is appropriate. See [What is not checked](#what-is-not-checked).

## When `ValidationError` is raised

### Order in which errors are reported

A call is checked in a fixed order, the same for every method, and the **first** problem found is the one reported. If an input has several problems, fixing the error you see can reveal the next one. The order is:

1. **Argument types.** A wrong type raises `TypeError` (see [Wrong argument types](#wrong-argument-types)), before anything else.
2. **Option values.** An unknown string for `estimator`, `cov_type`, `gmm_type`, `gmm_weight_type`, `solver`, `variance_method`, `hac_kernel` or `dk_kernel`, checked in this order (a method without the option skips it). DID checks `cov_type`, then `control_group`, then `relative_time`, and then a negative `anticipation`. An unknown value is reported even if the option would not be used, for example `gmm_type="bogus"` with `estimator="2sls"`.
3. **Option combinations.** An option that would have no effect with the chosen `cov_type`, estimator or columns (for example `cluster` with `cov_type="classical"`, or `null_model=True` in RE with a non-empty `x`), and then a required option that is missing (for example `hac_time` with `cov_type="hac"`, `dk_time` with `cov_type="dk"`, or `cluster` with `cov_type="cluster"`). In IV and FEIV the options that `cov_type` requires come before the ones that `gmm_weight_type` requires. The last checks of this step reject a finite non-integer `hac_bandwidth` (OLS, WLS and IV) or `dk_bandwidth` (FE, FEIV and RE) with `"bartlett"` (also when the kernel option is omitted) or `"parzen"` (NaN and infinity are reported as out of range in step 8), and then, in IV and FEIV with `windmeijer=True`, a `cov_type` that does not match the weight matrix. In DID the unused options are `repeated_cross_section=True` with an `entity` column and then `cluster` with `cov_type="robust"`, and the missing ones `repeated_cross_section=True` for `entity=None` and then `cluster`.
4. **The number of columns in `effects`** (FE, FEIV and RE). An empty list, more than five columns in FE or FEIV, or more than two in RE. This comes before the checks of an empty `x` or an empty role in step 5.
5. **Roles.** In this order: an empty `x` (allowed in RE with `null_model=True`); in IV and FEIV, which take no `x`, an empty `x_endog` and then an empty `instruments` (`x_exog` may be empty); the same column used in two roles (`y`, `weight` in WLS and IV, `effects` and `x`; in IV and FEIV, `x_exog`, `x_endog` and `instruments` take the place of `x`); a column named twice in `x` (in IV and FEIV, in any of `x_exog`, `x_endog` and `instruments`); a column named twice in `effects`; and, for `dk_time`, the roles it may not share. Then, when an intercept is added, `"const"` in `x` (in IV, in any of `x_exog`, `x_endog` and `instruments`); or, in FE, FEIV and RE, a column of `effects` with the name of the value column of the result tables (`"effect"` in FE and FEIV, `"theta"` in RE). Heckman checks an empty `x` and then an empty `x_select`; `y` against `x`, `x_select` and `selected`; `selected` against `x` and `x_select`; a column named twice in `x` or in `x_select`; and then `"const"` in either. DID rejects the same column in two of `y`, `treated`, `treatment_time`, `time`, `entity` and `covariates`, and then a column named twice in `covariates` (a column called `"const"` is an ordinary covariate).
6. **The `y`, `x` and other model columns.** A column that does not exist, has an unsupported dtype, contains missing values, or has a largest absolute value outside the supported range (`COLUMN_MAGNITUDE_OUT_OF_RANGE`). The order is `y`, then `x` (in IV and FEIV, `x_exog`, `x_endog` and `instruments`), then `effects`. Heckman reads `y`, then `x`, then `selected`, then checks the rows of `y` and of `x` against `selected`, and then reads `x_select`. DID reads `y`, then `treated`, then `time`, then `treatment_time` (including its dtype, which must be that of `time`), then `entity`, and then `covariates`.
7. **The columns named by options.** `cluster`, `hac_time` and `dk_time`, with the same checks as in step 6.
8. **The estimation itself.** Checks of the settings that do not look at the data come first, then the checks that need the sizes of the problem. The order is: `confidence_level`; `max_iter` and then `tol` (in FE, FEIV and RE, the settings of the alternating projections; in IV and FEIV with `estimator="gmm"` and `gmm_type="iterated"`, `gmm_max_iter` and then `gmm_tol` come after them; in IV with `estimator="liml"` or `"kclass"`, `fuller_alpha` and `kappa` come after `confidence_level`); the values of `y` and the censoring bounds (Logit, Probit, Tobit, MultinomialLogit, OrderedLogit and OrderedProbit; in MultinomialLogit followed by `base_category`, in OrderedLogit and OrderedProbit by a column of `x` named like a cutpoint), and in Heckman the exclusion restriction and then the values of `selected`; in DID the checks of the values of `treated` and `treatment_time` and of repeated rows of an entity, followed by the clusters and the checks of the comparisons (base periods and control units); the number of observations or degrees of freedom; the number of clusters or periods; a constant `y`; and singular matrices. The checks that read the data, such as singleton groups or a column with the same value in every row, keep their own order among the later checks, but never come before a setting. In FE and FEIV, a column with the same value in every row, including a constant `y`, is therefore reported before the degrees of freedom and before the number of clusters or periods. In RE this applies to a constant `y`; a constant column of `x` is treated as a regressor that does not vary over time, and is reported later as a singular matrix. In these models the range of `dk_bandwidth` is checked together with the number of periods. The range of `hac_bandwidth` is checked when the covariance matrix or the GMM weight matrix is computed, so a constant `y` or a singular design matrix is reported first. The upper limit of a `"qs"` bandwidth for the slope coefficients is checked with the number of clusters or periods (in RE, the limit of the Hausman auxiliary regression is checked later, when the test is computed). The limit for the GMM weight matrix is checked when that matrix is computed, together with the range of `hac_bandwidth`, so a constant `y` or a singular first stage is reported first.

Steps 2 to 5 look only at the arguments and options, never at the data. So a typo in `cov_type` is reported even if a column name is also wrong, and an option that the chosen `cov_type` ignores is reported before a column it names is looked up. `ComputationError` can only come from step 8. For example, `confidence_level=2.0` together with too few rows reports `CONFIDENCE_LEVEL_OUT_OF_RANGE` in every method, not the sample size error.

### In every method

Each bullet is a situation that raises a `ValidationError`.

**Columns**

- A named column does not exist.
- The same column is used in two roles (for example `y` also in `x`, or the weight column as `y`). A column used as both the weight (WLS, IV) and a regressor is allowed.
- For the Driscoll-Kraay `dk_time` column only `y` and the first column of `effects` are checked: it may also be one of the regressors, or the same column as the second column of `effects`.
- `x` is empty, or names a column twice. The one model without regressors is RE with `null_model=True`, which requires `x=[]`.
- In FE, FEIV and RE, `effects` is empty (`ROLE_EMPTY`) or has more columns than the model supports (`EFFECTS_TOO_MANY`: five in FE and FEIV, two in RE), both checked first (step 4); or it names a column twice; or a column of `effects` is also `y` or one of the regressors.
- With an intercept, `x` contains a column called `"const"`.
- In FE and FEIV, a column of `effects` is called `"effect"`, or in RE, `"theta"` (`EFFECTS_NAME_COLLISION`): those are the names of the value column of the tables `fixed_effects`, `theta_entity` and `theta_time`.
- A column has a dtype that its role does not accept, such as a string, date or categorical column used as a number (see [Accepted data](accepted-data.md#column-types-by-role)).
- The `hac_time` column has the same value in two or more rows, including a constant column, so the observations have no time order (see [Order of observations](accepted-data.md#order-of-observations-for-hac)).

**Outcome**

- In OLS, WLS, IV, Logit, Probit and Tobit with an intercept, `y` has the same value in every row, up to rounding (`OUTCOME_CONSTANT`: there is nothing to explain; the test is the same relative one as for a regressor with no within-variation in FE). A model without an intercept may have a constant `y`. In Logit and Probit the constant `y` is 0 or 1 in every row, which would otherwise surface as complete separation (`SEPARATION_DETECTED`); in Tobit it is reported before the optimizer, which would otherwise fail to converge (`NOT_CONVERGED`). A Tobit `y` that equals a censoring bound in every row keeps its own error (`NO_UNCENSORED_OBSERVATIONS`).
- MultinomialLogit always rejects a `y` with a single distinct value as `OUTCOME_CONSTANT`, with or without an intercept, counting the distinct codes in the same way as the ordered models.
- OrderedLogit and OrderedProbit, whose cutpoints take the place of an intercept, always reject a `y` with a single distinct value as `OUTCOME_CONSTANT`, rather than as too few categories (`OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE`). Their `y` holds whole-number codes, so the test counts the distinct values instead of using the relative one.
- FE, FEIV and RE report a `y` with the same value in every row as `OUTCOME_CONSTANT`, and a `y` that has no variation left after the fixed effects are removed as `OUTCOME_CONSTANT_WITHIN_ENTITY` (see below).

**Missing values**

- A null in any used column, or a NaN or infinite value in a numeric column or in a float column of `effects`, a float cluster column or a float time column. Heckman allows nulls on the rows that are not selected, in `y` (where they are required) and in `x`, and DID requires them in `treatment_time` on control rows (see [Method-specific](#method-specific)).
- A column of the `Null` dtype counts as all missing.
- An empty or whitespace-only label (`""`, `" "`) in a `String`, `Categorical` or `Enum` column of `effects`, `cluster`, `dk_time`, or, in DID, `entity`, `time` or `treatment_time` (`COLUMN_BLANK_LABEL`). Labels such as `"NA"` or `"null"` and labels with whitespace around other characters are valid labels; see [Accepted data](accepted-data.md).

**Extreme scales**

- A numeric column used in estimation (`y`, `x`, `x_select`, `covariates`, a weight, an instrument, or the `variables` of a post-estimation test) whose largest absolute value is below `1e-70` or above `1e70` (`COLUMN_MAGNITUDE_OUT_OF_RANGE`; the error gives the value and the limits). An all-zero column is not rejected here. Squares of such values overflow or underflow in double precision, which would otherwise give wrong standard errors without an error. The bound is the same for every column because the variance of a coefficient depends on the ratio of the scales of `y` and `x`. Change the unit of the column. The `new_data` of `predict()` is not checked.

**Sample size**

- There are not enough observations: `n <= k`.
- There are no regressors (except in RE with `null_model=True`).
- In IV the structural equation is checked first (`n` must exceed its number of coefficients, including the intercept), then the first stage (`n` must exceed the number of instruments including the intercept and the exogenous regressors).
- At `n` equal to that number the first stage fits perfectly and the 2SLS estimate equals OLS; below it the instruments are singular.

**Options**

- `confidence_level` is outside (0, 1) or NaN.
- An unknown `cov_type` or other option value.
- `hac_bandwidth` is outside `[0, n - 1]`, including NaN and infinity, or is not a whole number with the Bartlett (default) or Parzen kernel.
- `tol` or `gmm_tol` is not a positive finite number.
- An option is set that would have no effect with the chosen `cov_type`, estimator or columns.
- `cov_type="hac"` (or IV's `gmm_weight_type="hac"`) without `hac_time`.

**Clustering**

- `cov_type="cluster"` without a `cluster` column.
- Fewer than two clusters, or a number of clusters `G` that is at most the number of slope coefficients. The score contributions that enter the cluster covariance sum to zero over the clusters, except in a maximum likelihood fit that did not converge, in IV with `estimator="liml"` or `"kclass"` and a `kappa` other than 1, and in overidentified GMM with `gmm_type="cue"` (see [Rank-deficient covariance matrix](#rank-deficient-covariance-matrix)). When they do, the cluster covariance of the slopes has rank at most `G - 1`, so it is singular when `G` is at most the number of slopes, and the overall test statistic reported with the fit would not be defined. In the three exceptions the bound is `G`. The error is raised under the same condition, although with `G` equal to the number of slopes the covariance need not be singular.
- In IV the slope coefficients of the structural equation are counted.
- A first-stage regression with more slope coefficients than clusters does not fail: its overall F statistic is `None` (see [Inference conventions](inference-conventions.md#weak-instruments)).

`fit()` accepts `G` clusters for `q` slope coefficients when `G > q`, which can still be too few for all `p` parameters: see [Rank-deficient covariance matrix](#rank-deficient-covariance-matrix).

**Quadratic spectral kernel (OLS, WLS and IV)**

- With `hac_kernel="qs"`, `1.2 * n / hac_bandwidth` does not exceed the number of slope coefficients, or, with `gmm_weight_type="hac"`, the number of instruments including the exogenous regressors and the constant (`HAC_QS_BANDWIDTH_TOO_LARGE`). The covariance has an effective rank of only about that ratio, so it would be close to singular and the test statistics meaningless. See [the definition](../methods/ols.md#hac-kernel-hac); the diagnostics with their own limits are listed for [IV](../methods/iv.md#limits-of-the-qs-bandwidth).

**Prediction**

- Columns of `new_data` are missing, null or non-finite.
- `augment(interval=...)` of OLS or WLS is called with an `interval` other than `"confidence"` or `"prediction"` (`OPTION_UNKNOWN_VALUE`), or with a `confidence_level` that is not strictly between 0 and 1 (`CONFIDENCE_LEVEL_OUT_OF_RANGE`). Both are checked only when `interval` is given.
- `augment(interval="prediction")` is called on an OLS or WLS result fitted with a `cov_type` other than `"classical"` (`PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL`).
- `augment(interval="prediction")` is called on a WLS result with `new_data` that lacks the weight column (`COLUMN_NOT_FOUND`), has a missing or non-finite weight (`COLUMN_CONTAINS_NULL`, `COLUMN_NON_FINITE`) or a weight that is not positive (`WEIGHT_NOT_POSITIVE`).
- `augment()` is called on data that already has the column it would add (`AUGMENT_COLUMN_EXISTS`: `"predicted"`, `"residuals"` (OLS and WLS, training data only), `"lower"` and `"upper"` when `interval` is given, `"predicted_probability"`, `"predicted_{target}"` or, in MultinomialLogit, OrderedLogit and OrderedProbit, `"predicted_probability_<code>"`), instead of overwriting it.
- A pickle written with a different format version is restored (`PICKLE_FORMAT_MISMATCH`, see [Pickling and copying](pickling.md#versions-and-trust)).

### Method-specific

These are in addition to the situations above.

**DID**

- `entity=None` without `repeated_cross_section=True` (`REPEATED_CROSS_SECTION_REQUIRED`), or `repeated_cross_section=True` with an `entity` column.
- `anticipation` is negative (`ANTICIPATION_NEGATIVE`), or `control_group` or `relative_time` is unknown.
- A value of `treated` is neither 0 nor 1 (`TREATMENT_INDICATOR_NOT_BINARY`), or no row is treated (`TREATED_GROUP_EMPTY`; this is also what empty data report, instead of a sample size error).
- `treated`, `treatment_time` or `cluster` takes more than one value within an entity (`COLUMN_VARIES_WITHIN_ENTITY`), or an entity has two rows for one period (`TIME_DUPLICATED_WITHIN_ENTITY`).
- `treatment_time` is null on a treated row (`COLUMN_NULL_ON_SELECTED_ROWS`) or not null on a control row (`COLUMN_NOT_NULL_ON_UNSELECTED_ROWS`).
- `treatment_time` has a dtype other than that of `time` (`TREATMENT_TIME_DTYPE_MISMATCH`), or a value after the last period (`TREATMENT_TIME_AFTER_LAST_PERIOD`).
- `relative_time="values"` with a `time` column that is not an integer column (`RELATIVE_TIME_VALUES_UNSUPPORTED`).
- A cohort starts its treatment within the first `1 + anticipation` periods of the data, so it has no base period (`TREATED_OBSERVATIONS_WITHOUT_BASE_PERIOD`). These rows are not dropped. In an unbalanced panel, a unit that is merely not observed before its treatment is accepted: it enters no comparison, but counts in the size of its cohort.
- `control_group="never_treated"` and every unit is treated (`NEVER_TREATED_GROUP_EMPTY`).
- No effect after the treatment can be estimated (`POST_TREATMENT_EFFECTS_NOT_ESTIMABLE`). A single (g,t) without control units is not an error: its effect is `None`.
- With `covariates`, a logit model and one or more regressions are fitted for every (g,t). An error from one of them names the cohort and the period, with `stage` `PROPENSITY_SCORE_MODEL` or `OUTCOME_REGRESSION`. Too few units for the coefficients (`INSUFFICIENT_OBSERVATIONS`) is a `ValidationError`; the other failures of these models are `ComputationError`s (see [the table below](#when-computationerror-is-raised)).
- `pre_trend_test()` has no coefficient before the treatment to test (`PRE_TREND_PERIODS_EMPTY`).

**WLS**

- A weight is zero, negative, null or NaN.
- The weight column is missing.

**OLS and WLS (`breusch_godfrey_test()`)**

- `statistic` is not `"lm"` or `"f"`.
- `nlags` is below 1, or too large for the number of observations (`n <= k + nlags`).
- The `time` column does not exist, has an unsupported dtype, or contains missing values, NaN, infinity or duplicates (the row order is never used as the time order).
- `time` or `statistic` that is not a `str`, or `nlags` that is not an `int` (a `bool` or `float` too), raises `TypeError`.

**OLS and WLS (`breusch_pagan_test()`)**

- `statistic` is not `"lm"` or `"f"`.
- `variables` is empty, names a column twice, or names a column that does not exist, has an unsupported dtype or contains missing values, NaN or infinity (a column that is not in the model is checked too).
- Every variable is constant.
- Too few observations for the auxiliary regression.
- `variables` that is not a `list` of `str`, or `statistic` or `studentize` that is not a `str` or `bool` respectively, raises `TypeError`.

**OLS and WLS (`durbin_watson_test()`)**

- `alternative` is not `"greater"`, `"less"` or `"two-sided"`, or `method` is not `"exact"` or `"normal"`.
- `time` does not exist, has an unsupported dtype, or contains missing, non-finite or duplicate values.
- A `time`, `alternative` or `method` that is not a `str` raises the builtin `TypeError`, not a `ValidationError`.

**OLS and WLS (`reset_test()`)**

- `powers` is empty, repeats a value or has a value below 2 (`RESET_POWERS_INVALID`).
- `statistic` is not `"lm"` or `"f"`.
- There are not more observations than the model's columns plus the number of `powers`.
- A `powers` that is not a tuple or list of `int` (a `bool` or `float` element counts), or a `statistic` that is not a `str`, raises the builtin `TypeError`, not a `ValidationError`.

**OLS and WLS (`jarque_bera_test()`)**

- `jarque_bera_test()` takes no arguments, so it has no validation errors of its own.

**OLS and WLS (`white_test()`)**

- `statistic` is not `"lm"` or `"f"`.
- Every regressor is constant.
- Too few observations for the auxiliary regression, which has far more columns than the model (all squares and products of the regressors).

**Logit, Probit**

- `y` is not coded exactly 0 or 1.
- `max_iter` is not an integer from 1 to 10,000, or `tol` is not a positive finite number.

**Tobit**

- `max_iter` is not an integer from 1 to 10,000, or `tol` is not a positive finite number.
- Both censoring bounds are `None`, or the lower bound is not below the upper bound.
- `y` lies outside the bounds.
- There is no uncensored observation.
- There are not more observations than coefficients in `x` (including the intercept): `n <= k` (`INSUFFICIENT_OBSERVATIONS`), because the design is then square and `sigma` can shrink to zero without bound. With `cov_type="hc1"`, `"opg"` or `"cluster"` the count includes `sigma`: `n <= k + 1`, because the small-sample factor and the inverse of the score outer product are then undefined. With `n = k + 1` and another `cov_type`, the count alone does not decide whether the likelihood is bounded: it depends on the uncensored observations. If some coefficients fit every uncensored observation exactly and the censored observations agree with that fit, `fit()` raises `LIKELIHOOD_UNBOUNDED` before the optimizer runs (with `raise_on_non_convergence=False` it continues and returns `converged=False`).
- `x` contains a column named `"sigma"`.
- A censoring bound is NaN or infinite (`CENSORING_BOUND_NOT_FINITE`); use `None` for a side that is not censored.

**Heckman**

- A value of `selected` is neither 0 nor 1 (`OUTCOME_NOT_BINARY`), or `selected` has the same value in every row (`SELECTION_INDICATOR_CONSTANT`).
- Every column of `x_select` is also in `x` (`EXCLUSION_RESTRICTION_MISSING`).
- `y` is null on a selected row (`COLUMN_NULL_ON_SELECTED_ROWS`) or not null on a row that is not selected (`COLUMN_NOT_NULL_ON_UNSELECTED_ROWS`; `NaN` is not null).
- A column of `x` is null on a selected row (`COLUMN_NULL_ON_SELECTED_ROWS`). On the other rows it may be null, unless it is also in `x_select`.
- `selected`, `x_select` or `cluster` has a null on any row.
- A column of `x` or `x_select` has a NaN or infinite value on any row, selected or not.
- `x` or `x_select` is empty, or names a column twice; `y` is also in `x`, `x_select` or `selected`; or `selected` is also in `x` or `x_select`. A column may be in both `x` and `x_select`.
- With an intercept, `y` has the same value on every selected row (`OUTCOME_CONSTANT`, with `stage` `OUTCOME_EQUATION`).
- There are not more selected rows than the coefficients of the outcome equation plus one, for the inverse Mills ratio (`INSUFFICIENT_OBSERVATIONS`, with `stage` `OUTCOME_EQUATION`).
- With `cov_type="hc1"` or `"cluster"`, there are not more rows than parameters of both equations. With `"cluster"`, there are fewer than two clusters or not more clusters than slope coefficients of the outcome equation.
- There are not more rows than coefficients of the selection equation (`INSUFFICIENT_OBSERVATIONS`, with `stage` `SELECTION_EQUATION`). Unlike the other sample size checks, this one comes after the check for a constant `y`.
- `max_iter` is not an integer from 1 to 10,000, or `tol` is not a positive finite number.
- `cov_type="opg"` with `estimator="two_step"` (`OPTION_UNKNOWN_VALUE`).
- With `estimator="mle"`, there are not more rows than parameters, `rho` and `sigma` included (`INSUFFICIENT_OBSERVATIONS`).

**MultinomialLogit**

- `max_iter` is not an integer from 1 to 10,000 (`MAX_ITER_OUT_OF_RANGE`), or `tol` is not a positive finite number (`TOLERANCE_NOT_POSITIVE_FINITE`).
- A value of `y` is not a whole number, or is larger in absolute value than 2^53 - 1 (`OUTCOME_NOT_INTEGER`, with the first such row and its value).
- `y` has fewer than 3 or more than 10 distinct values (`OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE`). With two categories, use Logit or Probit. A `y` with a single value is reported as `OUTCOME_CONSTANT` instead.
- The codes of `y` are not consecutive integers (`OUTCOME_CATEGORIES_NOT_CONSECUTIVE`, with the smallest missing code).
- `base_category` is not one of the codes of `y` (`BASE_CATEGORY_NOT_IN_OUTCOME`).
- There are not more observations than coefficients of one category: `n <= k` (`INSUFFICIENT_OBSERVATIONS`). With `cov_type="hc1"`, `"opg"` or `"cluster"`, there are not more observations than coefficients in total: `n <= (J - 1) * k`.
- With `cov_type="cluster"`, there are fewer than two clusters (`CLUSTER_COUNT_TOO_SMALL`) or not more clusters than slope coefficients, counting those of every category (`CLUSTER_COUNT_NOT_ABOVE_SLOPES`).

**OrderedLogit and OrderedProbit**

- `max_iter` is not an integer from 1 to 10,000 (`MAX_ITER_OUT_OF_RANGE`), or `tol` is not a positive finite number (`TOLERANCE_NOT_POSITIVE_FINITE`).
- A value of `y` is not a whole number, or is larger in absolute value than 2^53 - 1, beyond which the code cannot be represented exactly (`OUTCOME_NOT_INTEGER`, with the first such row and its value).
- `y` has fewer than 3 or more than 30 distinct values (`OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE`). With two categories, use Logit or Probit; with more than 30, merge adjacent categories. A `y` with a single value is reported as `OUTCOME_CONSTANT` instead. A `Boolean` `y` is accepted as a number but has at most two categories.
- The codes of `y` are not consecutive integers: a code between the lowest and the highest does not occur (`OUTCOME_CATEGORIES_NOT_CONSECUTIVE`, with the smallest missing code). The codes are not renumbered automatically, because a gap may be an empty category or an error in the data.
- A column of `x` has the same name as a cutpoint, such as `"1|2"` (`CUTPOINT_NAME_COLLISION`). The cutpoint names come from the codes of `y`, so the error names the column.
- There are not more observations than slope coefficients: `n <= k` (`INSUFFICIENT_OBSERVATIONS`), because the design with the implicit intercept, `n` by `k + 1`, is then rank deficient. With `cov_type="hc1"`, `"opg"` or `"cluster"`, there are not more observations than parameters, counting the slope coefficients and the `K - 1` cutpoints: `n <= k + K - 1` (`INSUFFICIENT_OBSERVATIONS`), because the small-sample factor and the inverse of the score outer product are then undefined. With `"classical"` or `"hc0"` there is no further check on `n` alone: a finite maximum-likelihood estimate can exist at `n <= k + K - 1` (it depends on how `y` is ordered against `x`), and data without one are reported by the separation and rank checks below (`SEPARATION_DETECTED`, `SINGULAR_DESIGN_MATRIX`).
- With `cov_type="cluster"`, there are fewer than two clusters (`CLUSTER_COUNT_TOO_SMALL`) or not more clusters than slope coefficients; the cutpoints are not counted (`CLUSTER_COUNT_NOT_ABOVE_SLOPES`).
- A column of `x` has the same value in every row, up to rounding (`REGRESSOR_CONSTANT_WITH_CUTPOINTS`, listing every such column in `columns`). It is collinear with the cutpoints, which take the place of an intercept, so it can never be estimated. A column called `"const"` is an ordinary column here.

In step 8 these are checked in the order of this list, after `confidence_level` (as in every method), with a constant `y` (`OUTCOME_CONSTANT`) between the number of clusters and the constant columns. The number of categories is checked before the gaps between the codes: it does not depend on how the categories are coded, so `{1, 3}` is reported as two categories rather than as a missing code.

**IV**

- Fewer instruments than endogenous regressors (the order condition).
- `x_endog` or `instruments` is empty (`ROLE_EMPTY`).
- `estimator="kclass"` is set without `kappa` (`KAPPA_REQUIRED`), `kappa` is negative or not finite (`KAPPA_OUT_OF_RANGE`), or `fuller_alpha` is not positive and finite (`FULLER_ALPHA_NOT_POSITIVE_FINITE`). `kappa` with an estimator other than `"kclass"`, and `fuller_alpha` with an estimator other than `"liml"`, are `OPTION_UNUSED`.
- GMM options are set for an estimator that does not use them, or are out of range (`gmm_max_iter` outside 3 to 10,000, or `gmm_tol` not a positive finite number).
- `windmeijer=True` is set where the correction is not defined (`OPTION_UNUSED`: anything but `estimator="gmm"` with `gmm_type="two_step"` and a robust, cluster or hac `gmm_weight_type`), or `cov_type` does not match the weight (`WINDMEIJER_COV_TYPE_MISMATCH`: `"hc0"` or `"hc1"` for a robust weight, `"cluster"` for a cluster weight, `"hac"` for a hac weight).
- With `gmm_weight_type="cluster"`, there are too few clusters for the weight matrix.
- `weight` is given with `estimator="gmm"` (`OPTION_UNUSED`; observation weights are not supported with GMM, whose weight matrix is set by `gmm_weight_type`), is the same column as `y`, or contains a value that is not strictly positive (`WEIGHT_NOT_POSITIVE`) or not finite. A weight column may also be one of `x_exog`, `x_endog` and `instruments`.

**IV (`effective_f()`)**

- `alpha` is not strictly between 0 and 1 (`ALPHA_OUT_OF_RANGE`), including NaN.
- The model does not have exactly one endogenous variable (`EFFECTIVE_F_ENDOGENOUS_COUNT`); use `cragg_donald()` or `kleibergen_paap()` for several.
- `alpha` that is not a number raises `TypeError`.

**IV, FEIV (`c_stat()`)**

- `c_stat()` on an IV result fitted with `weight` (`C_STATISTIC_WEIGHT_NOT_SUPPORTED`). The arguments are checked first.
- `c_stat()` on a FEIV result fitted with `estimator="2sls"` and `cov_type="dk"`, which has no weight matrix (`C_STATISTIC_COV_TYPE_NOT_SUPPORTED`). The arguments are checked first, so a missing or wrong `variables` or `instruments` is reported before this.
- Neither `variables` nor `instruments` is given (`C_STATISTIC_NOTHING_TO_TEST`).
- A list is empty (`ROLE_EMPTY`) or names a column twice (`ROLE_DUPLICATE_COLUMN`). An empty list is reported this way even when the other argument is `None`.
- A name in `variables` is not one of the model's `x_endog`, or a name in `instruments` is not one of its excluded instruments (`C_STATISTIC_UNKNOWN_VARIABLE`).
- Testing the listed instruments would leave fewer excluded instruments than endogenous variables, so the model without them is not identified (`C_STATISTIC_TOO_MANY_TESTED_INSTRUMENTS`).
- A `variables` or `instruments` argument that is not a `list` of `str` raises `TypeError`.

**FE, FEIV**

- A group (a level of a column of `effects`) with a single observation: a singleton entity or, when `effects` has more columns, a singleton group in any of its columns (`SINGLETON_GROUP`). Singleton groups are never dropped automatically; the error gives `n_dropped_rows`, the number of rows that removing singleton groups repeatedly would drop (with more than one column, dropping one can leave another group with a single row).
- `tol` not a positive finite number, or `max_iter` outside 1 to 10,000.
- `cov_type="hc2"` or `"hc3"` when the effects do not form a balanced two-way grid (an unbalanced two-way panel, or three or more effects) and the columns of `effects` other than the one with the most groups have more than 3,000 groups in total (`LEVERAGE_DIMENSION_TOO_LARGE`).
- A regressor with the same value in every row (`REGRESSOR_CONSTANT`), or one that has no variation left after the fixed effects are removed, for example one that is constant within every entity or within the groups of another column of `effects` (`REGRESSOR_NO_WITHIN_VARIATION`). Both errors list every such column of the argument in `columns`; in FEIV the columns of `x_exog`, `x_endog` and `instruments` are checked in that order, and the error lists the columns of the first of them that has any.
- The outcome has the same value in every row (`OUTCOME_CONSTANT`), or has no variation left after the fixed effects are removed (constant within every entity, or fully explained by the effects together, `OUTCOME_CONSTANT_WITHIN_ENTITY`).
- Too few degrees of freedom. In FEIV there are two conditions: more observations than the slope coefficients plus the absorbed fixed-effect parameters, and more than the exogenous variables plus instruments plus those parameters (see [Definitions: FEIV](../methods/fe_iv.md#degrees-of-freedom) and [the GMM fit](../methods/fe_iv.md#degrees-of-freedom-of-the-gmm-fit)).

**FEIV**

- `x_endog` or `instruments` is empty (`ROLE_EMPTY`), or there are fewer instruments than endogenous variables (`INSUFFICIENT_INSTRUMENTS`).
- A regressor or instrument (`x_exog`, `x_endog` or `instruments`) that is constant, or that has no variation left after the fixed effects are removed, is reported with its role, for example an instrument that is constant within every entity.
- `cov_type="hc0"` is rejected (`COV_TYPE_NOT_AVAILABLE_FOR_MODEL`, with `model="FEIV"`).

**FEIV with `estimator="gmm"`, and the options of the GMM estimator**

- GMM options are set where nothing uses them: `gmm_type`, `gmm_weight_type`, `gmm_max_iter`, `gmm_tol` or `raise_on_non_convergence` with an `estimator` other than `"gmm"`, `gmm_weight_type` with `"one_step"`, or `gmm_max_iter`, `gmm_tol` or `raise_on_non_convergence` unless `gmm_type` is `"iterated"` or `"cue"`.
- A GMM option is out of range (`gmm_max_iter` outside 3 to 10,000, or `gmm_tol` not a positive finite number), or names a weight that does not exist (`gmm_weight_type="hac"` is an unknown value).
- `cluster` is set although neither `cov_type` nor (with `estimator="gmm"`) `gmm_weight_type` uses it. Neither does with the defaults.
- `cov_type="cluster"` or `gmm_weight_type="cluster"` is set without `cluster`; no column of `effects` is used instead.
- With the cluster weight, there are too few clusters for the weight matrix: `fit()` needs at least as many clusters as the columns of the exogenous regressors and instruments when overidentified with `gmm_type="two_step"`, and one more than that when just identified or with `gmm_type="iterated"` or `"cue"`.
- `windmeijer=True` is set where the correction is not defined (`OPTION_UNUSED`: anything but `estimator="gmm"` with `gmm_type="two_step"` and a robust or cluster `gmm_weight_type`), or `cov_type` does not match the weight (`WINDMEIJER_COV_TYPE_MISMATCH`: `"hc1"` for a robust weight, `"cluster"` for a cluster weight).

**RE**

- The outcome is constant within every entity.
- A group with a single observation: a singleton entity or, in a two-way model (two columns in `effects`), a singleton time period (`SINGLETON_GROUP`, with `n_dropped_rows` as in FE).
- Only one entity, or in a two-way model only one time period: the variance of that effect is not identified (`EFFECT_GROUPS_TOO_FEW`, for every `variance_method`). This is checked before singleton groups, the degrees of freedom and a constant `y`.
- With `variance_method="swamy_arora"` (the default), not more entities (or, in a two-way model, periods) than the between regression on their means has coefficients, counting the intercept (`EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS`, with `stage` `BETWEEN_REGRESSION_ENTITY` or `BETWEEN_REGRESSION_TIME`). A regressor whose mean is the same for every entity (or period), or repeats the mean of an earlier regressor, is not counted.
- `x=[]` without `null_model=True` (`NULL_MODEL_REQUIRED`), or `null_model=True` with a non-empty `x` (`OPTION_UNUSED`).
- `y` has the same value in every row (`OUTCOME_CONSTANT`).
- A two-way model on an unbalanced panel whose effect with fewer levels has more than 3,000 of them (`TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE`).
- `max_iter` or `tol` out of range. On an unbalanced two-way panel, removing the effects may also fail to converge (`ABSORPTION_NOT_CONVERGED`, a `ComputationError`), and an effect variance may be too large for the GLS transformation (`TWO_WAY_TRANSFORM_SINGULAR`, a `ComputationError`).
- With `cov_type="cluster"`, too few clusters for the Hausman auxiliary regression (counting only the identified columns).
- An unknown `variance_method`, or `variance_method="amemiya"` with a regressor that has no within variation (time-invariant; in a two-way model, varying in at most one dimension): use `"swamy_arora"` or `"wallace_hussain"`.

Not an error: unlike FE, RE accepts a time-invariant regressor, and a regressor together with its entity or time mean (correlated random effects, Mundlak). The aliased columns of the between and Hausman auxiliary regressions are dropped, and `hausman_df` counts the identified ones.

**FE, FEIV, RE**

- `cov_type="dk"` without `dk_time` (neither borrows a column of `effects` for it), with an unknown `dk_kernel`, with an invalid `dk_bandwidth` (outside 0 to the number of periods minus 1, or not a whole number with the Bartlett or Parzen kernel), or with a degenerate two-period structure.
- `cov_type="dk"` with fewer than two distinct `dk_time` periods (`DK_PERIODS_TOO_FEW`).
- `cov_type="dk"` with no more distinct `dk_time` periods `T` than slope coefficients (`DK_PERIODS_NOT_ABOVE_COEFFICIENTS`). The period scores sum to zero, except in an overidentified FEIV model with `gmm_type="cue"`. When they do, the Driscoll-Kraay covariance of the slopes has rank at most `T - 1` for every kernel and bandwidth, so it is singular when `T` is at most the number of slopes, and the overall test statistic reported with the fit would not be defined. In the exception the bound is `T`. The error is raised under the same condition, although with `T` equal to the number of slopes the covariance need not be singular.
- `dk_kernel="qs"` with `1.2 * T / dk_bandwidth` not larger than the number of slope coefficients, where `T` is the number of distinct `dk_time` periods (`DK_QS_BANDWIDTH_TOO_LARGE`), for the same reason as with `hac_kernel="qs"` (see [the definition](../methods/fe.md#driscoll-kraay-dk)). RE also applies the limit to the Hausman auxiliary regression, which has up to twice as many slope coefficients as there are regressors. `stage` is `OVERALL_F_TEST` when the limit of the RE coefficients is exceeded, and `HAUSMAN_REGRESSION` when only the limit of the auxiliary regression is.
- `cov_type="cluster"` with two clusters in which every entity (and, with two-way effects, every period) is observed exactly once in each: the covariance is identically zero (`CLUSTER_TWO_GROUPS_DEGENERATE`).

## Rank-deficient covariance matrix

With `cov_type="cluster"` the covariance matrix is built from one score sum per cluster, so its rank is limited by the number of clusters `G`. These sums add to zero, which limits the rank to `G - 1`. With `cov_type="dk"` the same holds for the number of periods `T`. When `G` (or `T`) is at most the number of parameters `p`, `cov_params` is therefore singular. This is not an error: the individual standard errors can all be positive, but some linear combinations of the parameters have an estimated variance of zero, and a Wald test or delta method built from `cov_params` can silently use one of them.

The result says so: `cov_params_rank_deficient` is `True`, and printing the result adds a line that states the bound, for example

```text
cov_params is rank-deficient: rank at most 4 for 7 parameters (5 clusters)
```

The score sums do not add to zero for a maximum likelihood fit that did not converge (`converged` is `False`), for IV with `estimator="liml"` or `"kclass"` and a `kappa` other than 1, and for overidentified GMM with `gmm_type="cue"`. The bound is then `G`, and the flag is `True` only when `G < p`. For the maximum likelihood methods, a converged fit is close to the maximum (an estimated distance of at most 0.01 classical standard errors) but not exactly there, so the score sums are only approximately zero: with a `tol` looser than the default, `cov_params` can have full rank although `cov_params_rank_deficient` is `True`.

Where it can happen:

- OLS, WLS, IV, Logit and Probit: with an intercept, when `G` equals the number of parameters and the bound is `G - 1`.
- Tobit, the ordered models, MultinomialLogit and Heckman, which have more parameters besides the slopes: when `q < G <= p`, where `q` is the number of slope coefficients that the cluster requirement counts.
- RE: with `cov_type="dk"` when `T` equals `p`; with `cov_type="cluster"` only when the Hausman test has no coefficient to compare.
- The first stages of IV and FEIV, for which `fit()` does not require `G > q`. Check the flag of each result of `first_stage`.
- Never for the structural equation of FE and FEIV.

`False` does not guarantee full rank: a dummy that is non-zero in one cluster only, for example, also loses rank. Standard errors are unreliable with few clusters or periods even when `cov_params` has full rank.

## When `ComputationError` is raised

| Cause | Where | What it means |
|---|---|---|
| Perfect multicollinearity | All methods | The design matrix is singular and the error names the columns that take part in one dependency (`columns`; only the first dependency is reported, see [Error codes](error-codes.md#collinear-columns)). Details by method are under the table. |
| Near-singular matrices | All methods | A matrix needed for the estimate, the covariance or a joint test is numerically singular (`MATRIX_NEAR_SINGULAR`), typically because of an almost perfect linear dependence between regressors. Remove or combine the nearly collinear regressors. The limits are described [below](#near-singular-matrices). |
| Non-convergence | Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman | The optimizer did not converge within `max_iter` (`NOT_CONVERGED`), or the solver met its stopping criterion at a point that is still [far from the maximum](../methods/logit.md#solvers-and-convergence) (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`, usually caused by a loose `tol`; pass a smaller one). In Heckman with `estimator="mle"`, `NOT_CONVERGED` is also raised for a stop at a point that is not a maximum (a saddle point). |
| Singular Hessian or OPG matrix | Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman | The information matrix cannot be inverted. |
| Uncensored interval too narrow | Tobit (`predict()`, `augment()`, `marginal_effects()` with `target="expected_uncensored"`) | With two-sided censoring, the interval between the bounds is narrower than 1% of the estimated `sigma`, so the model puts almost no probability on uncensored values and the expected value among them cannot be computed reliably. Use another `target`. |
| Separation | Logit, Probit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman (selection equation) | Some combination of the regressors perfectly predicts the outcome. In Logit and Probit it predicts the binary outcome, either for all observations (complete separation) or for a subset (quasi-complete separation, for example a dummy variable that equals 1 only when the outcome is 1). In OrderedLogit and OrderedProbit it orders the categories, either strictly (complete separation) or with ties between adjacent categories (quasi-complete separation, for example a dummy variable that equals 1 only in the highest category) (see [Definitions: OrderedLogit](../methods/ordered_logit.md#separation); the condition does not depend on the link). In MultinomialLogit it predicts, for some or all observations, which categories the outcome can take (for example a dummy variable that equals 1 only in one category). No finite maximum likelihood estimate exists, so the coefficients would diverge. It is checked after the optimizer converges (in Heckman with `estimator="mle"`, before the joint optimization), whatever the sample size, up to numerical tolerances, so data extremely close to separation are also reported. Remove or combine the offending regressors, or add observations that break the separation. |
| k-class matrix not positive definite | IV (`estimator="kclass"`) | `kappa` is so large that `X'(I - kappa M_Z)X` is not positive definite (`KAPPA_TOO_LARGE_FOR_DATA`), so the estimator is not computed. Use a smaller `kappa`. |
| Fuller's `kappa` negative | IV (`estimator="liml"` with `fuller_alpha`) | `fuller_alpha` is larger than the LIML `kappa` times `n - l`, where `l` counts the exogenous regressors (including the constant) and the excluded instruments, so `kappa` would be negative (`FULLER_ALPHA_TOO_LARGE_FOR_DATA`; the error gives the largest value for the data). Pass a smaller `fuller_alpha`. |
| Non-convergence | IV (GMM with `gmm_type="iterated"` or `"cue"`), FEIV (`estimator="gmm"` with `gmm_type="iterated"` or `"cue"`) | The iterated GMM did not converge, or the optimizer of the continuously updated GMM stopped before the coefficients and the gradient of the objective met the tolerance (including when the weight matrix became singular at a trial value). |
| Non-convergence of the alternating projections | FE, FEIV (two-way model on an unbalanced panel, or three or more effects), RE (two-way model on an unbalanced panel) | The passes that remove the effects did not converge within `max_iter` (`ABSORPTION_NOT_CONVERGED`). Groups that are only thinly connected (for example a chain in which each entity is seen in two neighboring periods) need a number of passes that grows with the square of the chain length. Increase `tol`, or `max_iter` if it is below 10,000. |
| Correlation at its bound | Heckman (`estimator="mle"`) | The optimizer, started from the two-step estimates, found the likelihood still increasing as `rho` approaches -1 or 1, so no estimate is returned (`SELECTION_CORRELATION_AT_BOUND`). This does not show that there is no maximum inside the range: there can be a local one that another `solver` reaches. It happens mostly in small samples. Use `estimator="two_step"`, try another `solver`, or change the regressors of the two equations (see [Definitions: Heckman](../methods/heckman.md#rho-running-to-1-or-1)). |
| Line search failed | Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman | The optimizer's line search did not find an acceptable step within its limits (`LINE_SEARCH_FAILED`), typically with `solver="bfgs"` or `"lbfgs"` on a badly scaled or degenerate problem. Rescale the regressors, or try another solver. |
| Separation check not completed | Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman (selection equation) | The check for separation (in Tobit, also the check for an unbounded likelihood) could not be completed numerically (`SEPARATION_CHECK_FAILED`), so the absence of the problem is not confirmed. Rescale the regressors or remove nearly collinear ones. MultinomialLogit retries with a second method only when it has at most 150 coefficients (see [Definitions: separation](../methods/multinomial_logit.md#separation)). With `raise_on_non_convergence=False` the fit continues, and a result that can be computed is returned with `converged=False`. If it cannot be computed, Heckman with `estimator="mle"` raises `SEPARATION_CHECK_FAILED`, or `SELECTION_CORRELATION_AT_BOUND` when the covariance matrix cannot be computed at a point where `rho` has run to -1 or 1. Tobit raises `SEPARATION_CHECK_FAILED` when the covariance matrix cannot be computed, unless the other check found a problem, which is then reported. Other failures raise the error of the step that failed. |
| Perfect fit | OLS, WLS, FE, RE, IV, FEIV, Heckman (outcome equation) | The residuals are zero up to rounding, so the standard errors and the test statistics are not defined. Details are under the table. |
| Observation with leverage 1 | OLS, WLS, FE, RE, IV, FEIV (`cov_type="hc2"` or `"hc3"`) | The model fits at least one observation exactly, so its HC2 and HC3 weights are not defined (`UNIT_LEVERAGE_OBSERVATION`). Details are under the table. |
| Slope covariance of zero from a leverage-1 observation | OLS, WLS, FE, RE, IV, FEIV (robust `cov_type` other than `"hc2"` and `"hc3"`) | The overall F or Wald test (or the Hausman auxiliary regression of RE) is not defined because a combination of the slopes has a robust covariance of zero (`UNIT_LEVERAGE_SLOPE_COVARIANCE`). Details are under the table. |
| Singular pooled regression, non-positive idiosyncratic variance | RE (`variance_method="wallace_hussain"` or `"amemiya"`) | The first-stage pooled regression of Wallace-Hussain is singular (for example a time-invariant regressor and a multiple of it), the estimated `σ_ε²` is not positive so the quasi-demeaning weights are undefined (`plm` 2.6.7 sets it to 0 and continues). |
| Singular variance component equations | RE (unbalanced panels) | The moment equations that estimate the variance components are singular (`VARIANCE_COMPONENTS_MOMENTS_SINGULAR`). In a two-way model this happens with every `variance_method` when the two columns in `effects` define the same groups. In a one-way model it concerns `variance_method="wallace_hussain"` and `"amemiya"`. |
| A model of a (g,t) cannot be estimated | DID with `covariates` | The covariates separate the cohort from the controls, or are collinear among the rows that the logit model or a regression uses. The error names the cohort and the period. Use fewer covariates. |
| Non-convergence of the propensity score model | DID with `covariates` | The logit model of a (g,t) did not converge (`PROPENSITY_SCORE_NOT_CONVERGED`). Remove covariates that almost separate the cohort from the controls. |
| All control units trimmed | DID with `covariates` | Every control unit of a (g,t) (in repeated cross sections, of either period) has a propensity score of 0.995 or more (`PROPENSITY_SCORE_CONTROLS_ALL_TRIMMED`). |
| Pre-trend test not defined | DID (`pre_trend_test()`) | Every coefficient before the treatment is left out (`PRE_TREND_COEFFICIENTS_ALL_EXCLUDED`), or the covariance matrix of the tested coefficients is singular (`PRE_TREND_COVARIANCE_SINGULAR`), which it always is with no more sampling units (clusters, entities or rows) than coefficients. `fit()` itself succeeds. |
| Auxiliary matrix too large | OLS and WLS (`breusch_godfrey_test()`) | The auxiliary regression matrix (`n` rows by the number of regressors plus `nlags` columns) cannot be allocated, which happens only when `nlags` is close to `n` and `n` is large. Use a smaller `nlags`. |
| Durbin-Watson matrix too large | OLS and WLS (`durbin_watson_test()`) | With `method="exact"`, the `n x n` matrices of the eigendecomposition cannot be allocated (`DURBIN_WATSON_MATRIX_TOO_LARGE`), which happens only for a very large `n`. Use `method="normal"`. |
| Degenerate diagnostic variable | OLS and WLS (`white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `reset_test()`) | Values in the auxiliary regression are too large or too small to scale; in `breusch_godfrey_test()`, only too large, when a column of the auxiliary matrix has a non-finite norm (`DIAGNOSTIC_VARIABLE_DEGENERATE`). Rescale the variables. |
| Weak-instrument statistic not defined | IV, FEIV (`cragg_donald()`, `kleibergen_paap()`, `effective_f()`) | A matrix the statistic needs is singular (`WEAK_INSTRUMENT_STATISTIC_UNDEFINED`). Typical causes are instruments that are collinear with the exogenous regressors or with each other, a first stage that fits perfectly, and a covariance of the first-stage scores that is rank deficient because there are too few observations or clusters. The message names the statistic. `kleibergen_paap()` raises only when neither statistic is defined; `effective_f()` also needs the covariance of the reduced-form coefficients to be positive definite. With `cov_type="cluster"` (IV and FEIV) or `"dk"` (FEIV), both Kleibergen-Paap statistics are also undefined when the number of clusters, or of `dk_time` periods, is at most the number of excluded instruments minus the number of endogenous variables plus one; with `"dk"`, `effective_f()` raises then too. `fit()` does not call these methods and is not affected. |
| C statistic not defined | IV, FEIV (`c_stat()`) | A matrix the statistic needs is singular (`C_STATISTIC_UNDEFINED`). The usual cause is a covariance of the moment conditions that is rank deficient because there are too few clusters or observations: with a cluster weight, the number of clusters must be at least the number of columns of the full instrument set: the exogenous regressors, the tested endogenous variables and all excluded instruments. With `gmm_type="cue"` it must be larger than that number. That can be more than `fit()` itself needed. Collinear instruments or a structural equation that fits perfectly also make the statistic undefined. With `gmm_type="cue"` it is also undefined when either of the two minimizations (with and without the tested moment conditions) does not converge within `gmm_max_iter` and `gmm_tol`. `fit()` does not call this method and is not affected. |
| Singular auxiliary regression | OLS and WLS (`white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`) | The auxiliary design stays linearly dependent after constant and duplicate terms are dropped (for example a full set of dummies in a model fitted with `include_intercept=False`), or the auxiliary R² is undefined. For `breusch_godfrey_test()` it also covers residuals that are all zero or fitted exactly by the auxiliary regression. Only columns identical to a constant or to an earlier column are dropped; a column that is a multiple of another (for example `2 * x1`) is not, and makes the auxiliary regression singular. The message names the test (`White test`, `Breusch-Pagan test` or `Breusch-Godfrey test`), so it is not confused with the model's own collinearity. |
| Undefined diagnostic statistic | OLS and WLS (`jarque_bera_test()`, `reset_test()`, `durbin_watson_test()`) | In `jarque_bera_test()`, the residuals are (numerically) constant, for example all zero or a constant left by a model without an intercept, or they are not finite. In `reset_test()`, no added power adds rank (the fitted values take so few distinct values that every power is a combination of the model's columns, as in a model of one 0/1 dummy), the residuals are all zero or not finite, or the added columns fit the residuals exactly (`DIAGNOSTIC_STATISTIC_UNDEFINED` in both cases). In `durbin_watson_test()`, the residuals are all zero or not finite, or the moments of the statistic for `method="normal"` are not valid. |

### Perfect multicollinearity

- **OLS, WLS:** one regressor is a multiple of another, or a constant column is combined with an intercept.
- **OrderedLogit and OrderedProbit:** the columns of `x`, together with the cutpoints, are collinear. The cutpoints act as an intercept that is not a column, so the error lists only columns of `x`: a full set of dummies for one categorical variable (the dummy-variable trap) is reported as those dummies, without `const`. The `hint` of `DESIGN_MATRIX_SINGULAR` mentions a constant column together with the intercept; that case does not arise here, because a constant column is rejected earlier (`REGRESSOR_CONSTANT_WITH_CUTPOINTS`). Drop one dummy per categorical variable instead.
- **IV:** the first stage fails (collinear instruments, an instrument collinear with an exogenous regressor, or a constant instrument). When the first stages succeed but the endogenous variables are collinear with each other or with an exogenous regressor, the second stage fails (2SLS, LIML and k-class) or `X'ZWZ'X` cannot be inverted (GMM).
- **Heckman:** the columns of `x_select` are collinear over all rows (`stage` `SELECTION_EQUATION`), or the columns of `x` and the inverse Mills ratio are collinear over the selected rows (`stage` `OUTCOME_EQUATION`).
- **FE, FEIV, RE:** the within transformation leaves a singular design. With an estimated robust or cluster weight, an observation with leverage 1 can raise the same error (see [Slope covariance of zero from a leverage-1 observation](#slope-covariance-of-zero-from-a-leverage-1-observation)). In RE, a time-invariant regressor that is constant across entities (collinear with the intercept) or collinear with another time-invariant regressor also gives a singular design.

### Near-singular matrices

OLS, WLS, IV, FE, RE, FEIV (2SLS and GMM), Tobit, the outcome equation of Heckman and, with `estimator="mle"`, its selection equation reject a design when the condition number of the design matrix, with every column scaled to unit length, exceeds about `5e7` (`matrix` is `DESIGN_GRAM`). For FE and RE the design is the one after the within or quasi-demeaning transformation; for the outcome equation of Heckman it holds the columns of `x` and the inverse Mills ratio on the selected rows (`"mle"` checks this design too, because it starts from the two-step estimates). When the selection equation has an intercept, `"mle"` checks its columns after centering them, so a large mean alone does not trigger this. For two regressors this limit corresponds to a correlation of roughly `1 - 1e-15`.

- **Rescaling does not help.** Because the columns are scaled first, measuring one regressor in other units (for example `1e9` times larger) does not change the outcome. Remove or combine the nearly collinear regressors.
- **Within the limit.** The overall F or Wald statistic is computed in orthogonal coordinates, so it works with the covariances of every method even for highly correlated slopes. It can still stop when the covariance of the moment conditions or of the clusters is itself singular (for example, when the residuals are concentrated in fewer clusters than there are slopes, so that the cluster scores are linearly dependent).
- **Far beyond the limit.** A design with a condition number above about `1e12`, where double precision leaves no significant digits in the coefficients, is treated as perfectly collinear and reported as `DESIGN_MATRIX_SINGULAR`, with the columns. This includes exactly collinear designs such as the dummy-variable trap or a duplicated column, whose condition number is about `1e14` to `1e16`. The rank check that reports `DESIGN_MATRIX_SINGULAR` uses the same scaled columns, so it does not depend on the unit of a column either.
- **Tobit** fits in the orthogonal coordinates of the standardized design matrix, so it accepts the same range as the linear methods, whatever `cov_type` is used.
- **Logit, Probit, MultinomialLogit, OrderedLogit, OrderedProbit and the selection equation of Heckman with `estimator="two_step"`** also report an exactly collinear design as `DESIGN_MATRIX_SINGULAR`, but they have no condition-number check: a nearly collinear design is rejected when the Hessian is singular (`matrix` is `HESSIAN`).
- **GMM estimators.** The matrices checked are the weighted matrix of the moment conditions with its columns scaled (`GMM_BREAD`) and the matrix of the instruments (`GMM_WEIGHT`).
- **LIML (including Fuller's modification).** `matrix` is `K_CLASS_MOMENT` when `y` and the `x_endog` columns, after each is regressed on `x_exog`, leave numerically collinear residuals, as when the structural equation fits almost perfectly, although 2SLS can still be computed. A structural equation that fits exactly up to rounding is reported as `PERFECT_FIT`, as for the other estimators.
- **Cluster weight of GMM.** With `gmm_weight_type="cluster"` the matrix of cluster scores has a condition number of its own, and with few clusters it can exceed the limit before the design does (`GMM_WEIGHT`).
- **HAC weight of GMM.** With `gmm_weight_type="hac"` the two-step estimate of almost collinear slopes is sensitive to the rounding of the inputs: at a correlation of `1 - 5e-13` the Wald statistic changes by about `1e-6` when the data are perturbed in the last digit. The robust and classical weights show neither this effect nor that of the cluster weight.

How accurate the results are up to these limits is checked as described in [Verification: almost collinear designs](verification.md#almost-collinear-designs).

### Observation with leverage 1

`cov_type="hc2"` and `"hc3"` weight each observation by `1 / (1 - h)` and `1 / (1 - h)²`, where `h` is its leverage. An observation with `h = 1` is fitted exactly, so its residual is zero and the weight is `0 / 0`. Rounding puts `h` just below or above 1, and the rounding noise in the residual is then amplified into a value that depends on the units of the regressors. The fit stops instead, with `UNIT_LEVERAGE_OBSERVATION`; `n_affected` is the number of such observations and `first_row` the first one (0-based). An observation counts when `1 - h` is at most `1e-10` (rounding leaves `1 - h` near `2e-16`).

It happens when a regressor, or an instrument, takes a distinct value in only one observation (a dummy for a single row), and in FE, FEIV and RE when it varies within only one entity that has two periods. The leverage includes the absorbed effects in FE and FEIV. `"hc0"`, `"hc1"` and `"classical"` do not use the leverage and are not affected by this error (see the next section for a related error that `"hc0"` and `"hc1"` can raise). In IV and FEIV (both estimators), `wu_hausman_statistic` and `wu_hausman_p_value` are `None` instead when only the auxiliary regression of that test has such an observation; the first stages and the structural covariance stop the fit (two-step and iterated GMM with an estimated robust or cluster weight stop earlier; see [the next section](#slope-covariance-of-zero-from-a-leverage-1-observation)).

### Slope covariance of zero from a leverage-1 observation

An observation with leverage 1 has a residual of zero, so its score is zero in every covariance that is built from the residuals row by row (`"hc0"`, `"hc1"`, `"cluster"`, `"dk"`, `"hac"`). If a combination of the slope coefficients is nonzero only on such observations, the robust variance of that combination is zero, and the overall F or Wald statistic cannot be computed. `fit()` stops with `UNIT_LEVERAGE_SLOPE_COVARIANCE` (`n_affected` and `first_row` as above) instead of `MATRIX_NEAR_SINGULAR`, which would point at collinear regressors. In RE the same error comes from the auxiliary regression of the Hausman test (`stage` is `HAUSMAN_REGRESSION`).

The error is raised only when the overall test fails; a fit whose overall test can be computed is not affected. It happens when a regressor takes a distinct value in only one observation and the model has no intercept (the dummy then lies in the space of the slopes), and in FE and FEIV (no intercept) when a regressor varies within only one entity that has two periods. With an intercept and a single such observation, the combination that picks out the observation includes the intercept, which is not part of the test, so OLS, WLS and IV are estimated even though the leverage is 1 (the standard error of the dummy is then about that of the intercept). With two or more such observations the combination that is nonzero only on them can avoid the intercept, and the error is raised in models with an intercept too (this is how RE reaches it in the Hausman auxiliary regression).

`cov_type="classical"` does not use the residuals row by row and is estimated. `"hc2"` and `"hc3"` report `UNIT_LEVERAGE_OBSERVATION` first. Remove the regressor or instrument, or use `cov_type="classical"`. For GMM with an estimated robust or cluster weight, none of this applies (see below).

**GMM.** In FEIV with `estimator="gmm"`, one-step GMM and the classical weight raise the error above (`stage` is `OVERALL_WALD_TEST`). Two-step and iterated GMM with a robust or cluster `gmm_weight_type` can stop earlier, while estimating: the first-step residuals of such observations are zero, so the weight matrix is singular up to rounding in their direction. The error is then `MATRIX_NEAR_SINGULAR` (`matrix` is `GMM_WEIGHT` or `GMM_BREAD`, depending on the rounding). In FEIV this happens with every `cov_type`, including `"classical"`, `"hc2"` and `"hc3"`. In IV the first stage runs before the GMM estimate, so it reports the observations itself where it can (with `"hc2"` and `"hc3"`, and with the other robust types when the model has no intercept), and the GMM estimate stops with `MATRIX_NEAR_SINGULAR` otherwise. Use `gmm_type="one_step"` with `cov_type="classical"`, or remove the regressor.

In FEIV, iterated GMM with these weights can also stop this way when such a column is only an excluded instrument. In an overidentified model this depends on the data: the iterations can drive the residuals of those observations to zero (two-step GMM does not). In a just-identified model those residuals are zero by construction, so the column behaves like a regressor.

### Perfect fit

The residual sum of squares is at most `k · ε` times the total sum of squares (`k` coefficients, `ε` the machine epsilon). This is equivalent to `1 - R² ≤ k · ε`, that is a residual standard deviation below about `1e-8` of the standard deviation of `y`. It happens when `y` is an exact function of the regressors, typically in synthetic data built without noise, or with an accounting identity. The result does not depend on `cov_type`. Check that `y` is not an exact function of the regressors, and add noise to simulated data.

- **OLS, WLS:** the regression.
- **Heckman:** the second step (`stage` `OUTCOME_EQUATION`).
- **FE:** the within regression.
- **FEIV, `estimator="2sls"`:** the structural residuals of the within-transformed data and each first stage. `wu_hausman_statistic` is `None` instead when only its auxiliary regression is exact.
- **FEIV, `estimator="gmm"`:** the structural residuals of the within-transformed data (the initial estimate, for the GMM steps) and each first stage, which is checked before the GMM estimate. `wu_hausman_statistic` is `None` instead when only its auxiliary regression is exact.
- **RE:** the within regression that estimates the idiosyncratic variance. Just above the threshold RE still estimates: the weights in `theta_entity` are then almost 1, so the slopes are almost the within (FE) slopes.
- **IV:** the structural residuals (GMM: the initial estimate) and each first stage (an instrument that predicts an endogenous regressor exactly). `wu_hausman_statistic` is `None` instead when only its augmented regression is exact.

How the cause is reported can depend on the estimator and on the solver. For instance, separated data in a binary-choice model may surface as detected separation, as non-convergence or as a singular Hessian, because the optimizer can fail before the separation check runs.

For Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman and IV (GMM), `raise_on_non_convergence=False` returns the result of the last iteration with `converged=False` instead of raising when the optimizer does not converge. Other failures, such as a singular Hessian, are still raised, so inspect `converged` before using a result obtained this way. Detected separation is treated like non-convergence: with `raise_on_non_convergence=False` the result is returned with `converged=False`. In Heckman with `estimator="two_step"` the second step must still be computable from the last iterate of the selection probit: when the selection equation is separated, the inverse Mills ratio can become collinear with the constant or with `x`, and `fit()` then raises an error with `stage` `OUTCOME_EQUATION` even with `raise_on_non_convergence=False`. With `estimator="mle"`, a `rho` that runs to -1 or 1 is also treated like non-convergence. If the covariance matrix cannot be computed at that point, `SELECTION_CORRELATION_AT_BOUND` is still raised. If the results of a separated fit cannot be computed at the last iterate, `fit()` raises `SEPARATION_DETECTED` with `stage` `SELECTION_EQUATION`.

## What is not checked

The absence of an error says nothing about the following. They are your responsibility.

- **Model specification.** Functional form, omitted variables, and the choice of regressors are not assessed.
- **Heteroskedasticity, autocorrelation and clustering structure.** The package computes the standard errors you ask for through `cov_type`. It does not test which one is appropriate.
- **Exclusion restriction.** In Heckman only the column names are compared. Whether the extra column affects selection, and has no effect of its own on the outcome, is not checked.
- **Global maximum.** With `estimator="mle"`, Heckman returns the maximum reached from the two-step estimates; whether the likelihood is higher elsewhere is not checked (see [Definitions: Heckman](../methods/heckman.md#more-than-one-maximum)).
- **Endogeneity.** For OLS, FE and RE nothing tests whether regressors are correlated with the error term. The Hausman test for RE and the Wu-Hausman test for IV and FEIV are reported as statistics, not used to stop the estimation (both estimators report the Wu-Hausman test, which follows `cov_type`; `c_stat(variables=...)` tests exogeneity with the GMM weight).
- **Instrument validity and strength.** In IV and FEIV only the order condition (at least as many instruments as endogenous regressors) is checked up front. The rank condition is not, so irrelevant instruments may surface later as a singular first stage (IV and FEIV). The weak-instrument F statistic (IV and FEIV) is reported without a verdict, and the overidentification test is `None` when the model is just identified.
- **Stationarity, outliers and influential observations.**
- **Near-separation.** Data that are close to separation have a finite estimate and are not rejected for being close. The exception is data so close to separation that the separation check cannot tell them apart within its numerical tolerances: these are reported as separated (`SEPARATION_DETECTED`). Data that pass the check can still have very large standard errors, and the optimizer may need more iterations (`"bfgs"` in particular can stop with `NOT_CONVERGED` at the default `max_iter`; increase `max_iter` or use `"newton"`).
- **Panel structure beyond what the estimator needs.** FE, FEIV and RE accept unbalanced panels (FE and FEIV with one to five columns in `effects`, RE with one or two), and also accept groups that form several disconnected sets; a combination of `effects` values may appear in more than one row, and nothing checks for it.
- **Numeric precision.** Numeric columns are converted to 64-bit floating point without a warning, so integers beyond 2^53 and decimals with many digits can lose precision. See [Accepted data](accepted-data.md#how-values-are-converted).

## Where to look next

- [Errors](../api/errors.md): the reference for `ValidationError`, `ComputationError` and `ErrorCode`.
- [Error codes](error-codes.md): every `code`, its parameters and the English message and hint templates.
- [Accepted data](accepted-data.md): the input type, the column types accepted in each role, and the argument types.
- [Inference conventions](inference-conventions.md): the distributions and degrees of freedom behind the reported statistics.
- [Verification](verification.md): which reference implementations the results are compared with, including the error paths.
- The [API reference](../api/ols.md) for the options of each method.
