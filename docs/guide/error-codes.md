# Error codes

Every `ValidationError` and `ComputationError` raised by econometricsmodels carries a stable `code` and the values that appear in its text, so that applications can show their own message (for example in another language) instead of the English one.

```python
from econometricsmodels import ErrorCode, ValidationError

try:
    ...
except ValidationError as e:
    if e.code == ErrorCode.COLUMN_NOT_FOUND:
        print(e.params["column"])
```

An exception has these attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `code` | `str` | Stable identifier of the situation (UPPER_SNAKE_CASE). |
| `message` | `str` | What is wrong. |
| `hint` | `str` or `None` | What to do next. |
| `params` | `dict` | The values that appear in `message` and `hint`, keyed by name. |

`str(e)` is `message` and `hint` joined by a space.

## What is stable

- The `code`, the class (`ValidationError` or `ComputationError`) of a `code`, and the keys and types of its `params` are the stable interface: a change to them is listed as breaking in the changelog. New codes can be added, so keep a fallback for an unknown `code` (for example, show `str(e)`).
- `params` can always be serialized with `json.dumps`. A `float` value that is not finite is given as the string `"nan"`, `"inf"` or `"-inf"` (a plain `float('nan')` would become the invalid JSON token `NaN`), so a `float` parameter is a `float` when the value is finite and one of these strings otherwise.
- The wording of `message` and `hint` can be improved at any time. Do not parse it.
- `ErrorCode` (exported at the top level) is a `StrEnum` of all codes, so `e.code == ErrorCode.COLUMN_NOT_FOUND` and `e.code == "COLUMN_NOT_FOUND"` are both true.
- The exceptions can be constructed (`ValidationError(code, message, hint=None, params=None)`), copied and pickled, so an application can raise the same kind of exception from its own checks and pass it between processes.
- A wrong argument or option *type* raises the built-in `TypeError`, which has no `code`. See [Validation and errors](validation.md#reading-an-error).

The catalog below lists, for every `code`, the exception class, the keys and types of `params`, and the English templates of `message` and `hint` (`{name}` is replaced by the value of the parameter `name`).

## Collinear columns

`DESIGN_MATRIX_SINGULAR` carries `columns`, the names of the columns that take part in one linear dependency of the design matrix, in the order of the design (the intercept is called `const`). It does not decide which column to drop: removing any one of them resolves that dependency. If the design has more than one dependency, only the first one is reported (the first column, in the design order, that can be written with the columns before it, together with those columns); fix it and run again to see the next. A column that is zero in every observation is reported on its own. In a nested regression, the names are those of that regression (see `stage`).

## Which column an error is about

A code about a problem in the values of a column of your data names the column in the same way, so one piece of code can highlight it: `column` (or `columns`, a list, when one error covers several columns of one argument), `argument` (the argument you gave it to, such as `y`, `x`, `weight` or `effects`) and `data_argument` (the data it is in, such as `data`). A code that gives a row number has these keys too and uses `row` (0-based). `count` is the number of offending values in the column, and `row` and `value` describe the first one. The codes about the outcome (`OUTCOME_NOT_BINARY`, `OUTCOME_NOT_INTEGER`, `OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE`, `OUTCOME_CATEGORIES_NOT_CONSECUTIVE`, `OUTCOME_OUTSIDE_CENSORING_BOUNDS`, `OUTCOME_CONSTANT` and `OUTCOME_CONSTANT_WITHIN_ENTITY`) name the column of `y` this way. In the first stage regression of an instrumental variables model the outcome is the endogenous variable, so `OUTCOME_CONSTANT` with `stage` `FIRST_STAGE` has `argument` `x_endog`. Codes about the argument itself rather than the data (a column named twice, a column used in two arguments, the name of a new column that already exists) carry no `data_argument`. `CUTPOINT_NAME_COLLISION` does carry `data_argument`, because the cutpoint names come from the categories in the data.

## Columns without variation

`REGRESSOR_CONSTANT`, `REGRESSOR_CONSTANT_WITH_CUTPOINTS` and `REGRESSOR_NO_WITHIN_VARIATION` carry `columns`, the names of **all** the columns of one argument (`argument`) that have the problem, in the order in which you passed them. Every column of that argument is checked, so one run shows all of them. In FEIV the arguments are checked one at a time (`x_exog`, `x_endog`, then `instruments`) and the first one with such a column is reported. `COLUMN_NON_FINITE` and `COLUMN_CONTAINS_NULL` name one column; they carry `count`, the number of non-finite or missing values in that column, and `COLUMN_NON_FINITE` also gives the row and the value of the first non-finite value.

## Constant outcome

Every estimator can raise `OUTCOME_CONSTANT`. OLS, WLS, IV, Logit, Probit, Tobit and Heckman raise it only for a model with an intercept (for Heckman, when `y` is constant on the selected rows). FE, FEIV and RE raise it when `y` has the same value in every row, and the ordered and multinomial models when `y` has a single distinct value, whether or not there is an intercept.

## Internal errors

`INTERNAL_ERROR` means that the package itself failed, not your input. It is raised as a `ComputationError`, including when the Rust code panics: a panic does not escape as a `pyo3_runtime.PanicException` (which is not an `Exception` and is not caught by `except Exception`). The `detail` parameter starts with `panic: ` and then gives the panic message. The location of the panic is printed to standard error by Rust's default hook. If you get this error, please report it as a bug with the data or a minimal example that reproduces it.

## Rendering the templates yourself

To build a message in your own language, keep one template per `code` and replace each `{name}` with the value of `params["name"]` written as follows:

| Type of the value | Written as |
|---|---|
| `int`, `str` | As is. |
| `float` | Like Rust's debug format: `1.0`, `0.25`, `1e-7`. A value that is not finite is already a string in `params`: `nan`, `inf` or `-inf`, written as is. |
| `float or None` | The same as `float`, or `None`. |
| `bool` | `True` or `False`. |
| list of `str` (option values) | Each item in double quotes, joined by `, `: `"a", "b"`. |
| list of `str` (column names) | Each item in single quotes, joined by `, `: `'a', 'b'`. |

Quotation marks around single values (such as `'{column}'`) are part of the template. The placeholder `{test_label}` is not a key of `params`: it is the name for `params["test"]` in the Test names table. Parameters marked "not shown in the text" are supplementary values for your own use and do not appear in any template.

## Catalog

<!-- BEGIN GENERATED CATALOG (tools/render_error_catalog.py) -->

### ValidationError

| Code | Parameters | Message | Hint |
|---|---|---|---|
| `COLUMN_NOT_FOUND` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | Column '{column}' (given as {argument}) does not exist in {data_argument}. | Check the spelling against {data_argument}.columns. |
| `COLUMN_CONTAINS_NULL` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`count` (int) | Column '{column}' (given as {argument}) in {data_argument} contains {count} missing value(s) (null), and missing values are never dropped automatically. | Check why column '{column}' has missing values, then handle them, for example by removing the rows or imputing the values. |
| `COLUMN_NULL_ON_SELECTED_ROWS` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`selected` (str)<br>`count` (int) | Column '{column}' (given as {argument}) in {data_argument} contains {count} missing value(s) (null) on rows that column '{selected}' marks as selected. | Check why column '{column}' has missing values, then handle those rows, for example by filling in or removing them. |
| `COLUMN_NOT_NULL_ON_UNSELECTED_ROWS` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`selected` (str)<br>`count` (int)<br>`row` (int) | Column '{column}' (given as {argument}) in {data_argument} has {count} value(s) that are not null on rows that column '{selected}' marks as not selected, the first at row {row} (0-based). | Set those values to null, for example with fill_nan(None) when they are NaN. |
| `COLUMN_NON_FINITE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int)<br>`value` (float)<br>`count` (int) | Column '{column}' (given as {argument}) in {data_argument} contains {count} non-finite value(s), the first being {value} at row {row} (0-based), and non-finite values are never dropped automatically. | Check how column '{column}' got NaN or infinite values, then handle them, for example by removing or replacing them. |
| `COLUMN_MAGNITUDE_OUT_OF_RANGE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`value` (float)<br>`lower` (float)<br>`upper` (float) | Column '{column}' (given as {argument}) in {data_argument} has a largest absolute value of {value}, outside the supported range from {lower} to {upper}, so the squares of its values overflow or underflow. | Rescale the column, for example by changing its unit, to fit the range. |
| `COLUMN_BLANK_LABEL` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`count` (int)<br>`row` (int) | Column '{column}' (given as {argument}) in {data_argument} contains {count} empty or whitespace-only label(s), the first at row {row} (0-based), and blank labels are never treated as missing automatically. | Remove the rows with blank labels, or correct the labels first. |
| `COLUMN_UNSUPPORTED_DTYPE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`dtype` (str)<br>`allowed` (list of str) | Column '{column}' (given as {argument}) in {data_argument} has dtype {dtype}, which cannot be used for {argument}. | Use a column with one of these dtypes: {allowed}, or cast the column first. |
| `COLUMN_TIMEZONE_NOT_SUPPORTED` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`time_zone` (str) | Column '{column}' (given as {argument}) in {data_argument} is a Datetime with time zone '{time_zone}', which cannot be used for {argument}. | Remove the time zone first, for example with .dt.replace_time_zone(None) after converting to the zone you want to keep. |
| `COLUMN_VALUES_TIED` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`first_row` (int)<br>`second_row` (int) | Column '{column}' (given as {argument}) in {data_argument} has the same value at rows {first_row} and {second_row} (0-based), so the observations cannot be put in time order. | Make the values distinct, or add an index column such as df.with_row_index("t") if the rows are already in time order. |
| `ROLE_EMPTY` | `argument` (str) | {argument} must contain at least one column name. | Pass a non-empty list, for example {argument}=["x1"]. |
| `ROLE_DUPLICATE_COLUMN` | `column` (str)<br>`argument` (str) | Column '{column}' is listed more than once in {argument}. | List each column once. |
| `ROLE_COLUMN_OVERLAP` | `column` (str)<br>`argument` (str)<br>`other_argument` (str) | Column '{column}' is used both as {argument} and as {other_argument}. | Use a different column for each role, or remove the column from one of them. |
| `INTERCEPT_NAME_COLLISION` | `argument` (str) | {argument} contains a column named "const", which collides with the intercept that is added automatically. | Rename the column, or set include_intercept=False if it already is your constant. |
| `TOBIT_SIGMA_NAME_COLLISION` | - | x contains a column named "sigma", which collides with the error standard deviation that the result reports as "sigma". | Rename the column. |
| `EFFECTS_NAME_COLLISION` | `argument` (str)<br>`column` (str) | {argument} contains a column named "{column}", which collides with the value column of the tables that the result reports for each level. | Rename the column. |
| `AUGMENT_COLUMN_EXISTS` | `column` (str) | The data already has a column named '{column}', and augment() would overwrite it. | Rename or drop that column before calling augment(). |
| `OPTION_UNKNOWN_VALUE` | `option` (str)<br>`value` (str)<br>`allowed` (list of str) | Unknown value "{value}" for {option}. | Use one of: {allowed}. |
| `OPTION_UNUSED` | `option` (str)<br>`condition` (str) | {option} is only used when {condition}, so it would be silently ignored. | Set {condition}, or remove {option}. |
| `KAPPA_REQUIRED` | - | estimator="kclass" requires the kappa option. | Pass kappa, or use estimator="liml" to estimate it from the data. |
| `KAPPA_OUT_OF_RANGE` | `value` (float) | kappa must be a non-negative finite number, got {value}. | Pass 0 for the OLS coefficients, 1 for the 2SLS estimator, or a value near 1. |
| `FULLER_ALPHA_NOT_POSITIVE_FINITE` | `value` (float) | fuller_alpha must be a positive finite number, got {value}. | Omit fuller_alpha for plain LIML, or pass a value such as 1 or 4. |
| `HAC_TIME_REQUIRED` | `setting` (str) | {setting}="hac" requires the hac_time option, the column that gives the time order of the observations; the row order of the data is never assumed to be the time order. | Pass hac_time, using an index column such as df.with_row_index("t") if the rows are already in time order. |
| `DK_TIME_REQUIRED` | - | cov_type="dk" requires the dk_time option, the column that defines the time periods of the Driscoll-Kraay estimator; it is not taken from the columns in effects. | Pass dk_time explicitly. |
| `CLUSTER_REQUIRED` | `setting` (str)<br>`example` (str) | {setting}="cluster" requires the cluster option, the column that identifies the clusters. | Pass the column name, for example cluster="{example}". |
| `NULL_MODEL_REQUIRED` | - | x is empty, and a model without regressors is fitted only with null_model=True. | Pass a non-empty list, for example x=["x1"], or set null_model=True. |
| `CONFIDENCE_LEVEL_OUT_OF_RANGE` | `value` (float) | confidence_level must be strictly between 0 and 1, got {value}. | Use a value such as 0.95. |
| `ALPHA_OUT_OF_RANGE` | `value` (float) | alpha must be strictly between 0 and 1, got {value}. | Use a value such as 0.05. |
| `EFFECTIVE_F_ENDOGENOUS_COUNT` | `n_endog` (int) | The effective F statistic is defined for one endogenous variable, but the model has {n_endog}. | Use cragg_donald() or kleibergen_paap(), which allow several endogenous variables. |
| `C_STATISTIC_NOTHING_TO_TEST` | - | The C statistic needs at least one endogenous variable or instrument to test, but none was given. | Pass the endogenous variables or the instruments whose exogeneity you want to test. |
| `C_STATISTIC_TOO_MANY_TESTED_INSTRUMENTS` | `n_tested` (int)<br>`n_instruments` (int)<br>`n_endog` (int) | Testing {n_tested} of the {n_instruments} excluded instruments leaves fewer than the {n_endog} needed to identify the {n_endog} endogenous variable(s) (order condition). | Remove some instruments from the test, or add instruments to the model. |
| `C_STATISTIC_UNKNOWN_VARIABLE` | `name` (str)<br>`argument` (str)<br>`role` (str) | '{name}' (given as {argument}) is not in {role} of this model. | Use a name from {role}, as passed to the model. |
| `C_STATISTIC_COV_TYPE_NOT_SUPPORTED` | `cov_type` (str)<br>`allowed` (list of str) | The C statistic of a model fitted with estimator="2sls" takes its weight matrix from cov_type, and cov_type="{cov_type}" has no weight matrix. | Use one of these cov_type values: {allowed}, or fit with estimator="gmm". |
| `C_STATISTIC_WEIGHT_NOT_SUPPORTED` | - | The C statistic is not available for a model fitted with a weight column, because its weight matrix is not defined for weighted data. | Omit the weight option when fitting the model to compute the C statistic. |
| `PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL` | `cov_type` (str) | A prediction interval adds the error variance of a new observation, which assumes errors with a constant variance, but the model was fitted with cov_type="{cov_type}". | Use interval="confidence", or fit the model with cov_type="classical". |
| `WINDMEIJER_COV_TYPE_MISMATCH` | `cov_type` (str)<br>`weight_type` (str)<br>`allowed` (list of str) | The Windmeijer correction applies to the covariance that matches the weight matrix, and cov_type="{cov_type}" does not match gmm_weight_type="{weight_type}". | Use one of these cov_type values: {allowed}, or set windmeijer to False. |
| `TOLERANCE_NOT_POSITIVE_FINITE` | `option` (str)<br>`value` (float) | {option} must be a positive finite number, got {value}. | Omit the option to use the default, or pass a small positive number. |
| `MAX_ITER_OUT_OF_RANGE` | `value` (int)<br>`min` (int)<br>`max` (int) | max_iter must be an integer from {min} to {max}, got {value}. | Pass a value from {min} to {max}. |
| `GMM_MAX_ITER_OUT_OF_RANGE` | `value` (int)<br>`min` (int)<br>`max` (int) | gmm_max_iter must be an integer from {min} to {max} (the initial estimate counts as one iteration), got {value}. | Pass a value from {min} to {max}, or use gmm_type="two_step" for a two-step estimate without iteration. |
| `HAC_BANDWIDTH_OUT_OF_RANGE` | `value` (float)<br>`n_obs` (int)<br>`max` (int) | hac_bandwidth must be from 0 to {max}, one less than the number of observations ({n_obs}), got {value}. | Pass a value from 0 to {max}, or omit hac_bandwidth to use the default. |
| `HAC_BANDWIDTH_NOT_INTEGER` | `value` (float) | hac_bandwidth must be a whole number unless hac_kernel is "qs", got {value}. | Pass a whole number, or omit hac_bandwidth to use the default. |
| `HAC_QS_BANDWIDTH_TOO_LARGE` | `value` (float)<br>`n_obs` (int)<br>`n_coefficients` (int)<br>`max_bandwidth` (float)<br>`stage` (optional, see Stages) | hac_bandwidth {value} is too large for the "qs" kernel with {n_obs} observations and {n_coefficients} coefficient(s) or moment condition(s): the HAC covariance would be close to singular. | Pass a hac_bandwidth below {max_bandwidth}, or use the "bartlett" or "parzen" kernel. |
| `DK_BANDWIDTH_OUT_OF_RANGE` | `value` (float)<br>`n_periods` (int)<br>`max` (int) | dk_bandwidth must be from 0 to {max}, one less than the number of unique time periods in dk_time ({n_periods}), got {value}. | Pass a value from 0 to {max}, or omit dk_bandwidth to use the default. |
| `DK_BANDWIDTH_NOT_INTEGER` | `value` (float) | dk_bandwidth must be a whole number unless dk_kernel is "qs", got {value}. | Pass a whole number, or omit dk_bandwidth to use the default. |
| `DK_QS_BANDWIDTH_TOO_LARGE` | `value` (float)<br>`n_periods` (int)<br>`n_coefficients` (int)<br>`max_bandwidth` (float)<br>`stage` (optional, see Stages) | dk_bandwidth {value} is too large for the "qs" kernel with {n_periods} time periods and {n_coefficients} slope coefficient(s): the Driscoll-Kraay covariance would be close to singular. | Pass a dk_bandwidth below {max_bandwidth}, or use the "bartlett" or "parzen" kernel. |
| `NLAGS_NOT_POSITIVE` | `value` (int) | nlags must be a positive integer, got {value}. | Pass nlags of 1 or more. |
| `RESET_POWERS_INVALID` | `value` (str) | powers must be a non-empty list of distinct integers, each 2 or more, got {value}. | Pass distinct integers of 2 or more, for example powers=(2, 3). |
| `COV_TYPE_NOT_AVAILABLE_FOR_MODEL` | `value` (str)<br>`model` (str)<br>`allowed` (list of str) | cov_type="{value}" is not available for {model}. | Use one of: {allowed}. |
| `INSUFFICIENT_OBSERVATIONS` | `n_obs` (int)<br>`n_params` (int)<br>`min_obs` (int)<br>`stage` (optional, see Stages) | Not enough observations: {n_obs} observation(s) for {n_params} parameter(s); at least {min_obs} are needed. | Add observations or remove regressors. |
| `CLUSTER_COUNT_TOO_SMALL` | `setting` (str)<br>`n_clusters` (int)<br>`min_clusters` (int)<br>`stage` (optional, see Stages) | {setting}="cluster" needs at least {min_clusters} clusters, but the cluster column has {n_clusters}. | Use a cluster column with more distinct values, or set a different {setting}. |
| `CLUSTER_COUNT_NOT_ABOVE_SLOPES` | `setting` (str)<br>`n_clusters` (int)<br>`n_slopes` (int)<br>`min_clusters` (int)<br>`stage` (optional, see Stages) | {setting}="cluster" needs more clusters than slope coefficients: with {n_clusters} clusters for {n_slopes} slope coefficient(s), the cluster covariance of the slopes can be singular. At least {min_clusters} clusters are needed. | Use a cluster column with more distinct values, remove regressors, or set a different {setting}. |
| `WEIGHT_NOT_POSITIVE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int)<br>`value` (float) | The weight at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be positive, got {value}. | Drop or correct the rows with zero or negative weights. |
| `INSUFFICIENT_OBSERVATIONS_FOR_DIAGNOSTIC` | `test` (str)<br>`n_obs` (int)<br>`n_params` (int)<br>`min_obs` (int) | The {test_label} needs at least {min_obs} observations for its auxiliary regression ({n_params} coefficient(s)), but there are {n_obs}. | Add observations, or reduce the number of variables or lags. |
| `DIAGNOSTIC_VARIABLES_CONSTANT` | `test` (str) | The {test_label} cannot be computed: all of its variables are constant. | Use variables that vary across observations. |
| `PICKLE_FORMAT_MISMATCH` | `object` (str) | The pickled {object} was written by an incompatible version of econometricsmodels and cannot be restored. | Use the version of econometricsmodels that wrote the pickle, or create the object again. |
| `OUTCOME_CONSTANT` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`stage` (optional, see Stages) | The outcome in column '{column}' (given as {argument}) in {data_argument} has the same value in every row up to rounding, so a model with an intercept, or an ordered or multinomial model, has nothing to explain. | Use an outcome that varies across observations. |
| `OUTCOME_NOT_BINARY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int)<br>`value` (float) | The outcome at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be 0 or 1, got {value}. | Code the outcome as 0 and 1, for example by casting a boolean column to an integer. |
| `SELECTION_INDICATOR_CONSTANT` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | The selection indicator in column '{column}' (given as {argument}) in {data_argument} has the same value in every row, so there is no selection to model. | Use data that contain both selected (1) and unselected (0) rows. |
| `EXCLUSION_RESTRICTION_MISSING` | `argument` (str)<br>`other_argument` (str) | {argument} has no column that is not also in {other_argument}, so there is no exclusion restriction. | Add to {argument} a variable that affects selection but does not belong in {other_argument}. |
| `CENSORING_BOUNDS_MISSING` | - | Both censoring bounds are None. | Set lower, upper, or both. |
| `CENSORING_BOUNDS_NOT_ORDERED` | `lower` (float)<br>`upper` (float) | lower ({lower}) must be less than upper ({upper}). | Swap or correct the bounds. |
| `CENSORING_BOUND_NOT_FINITE` | `lower` (float or None)<br>`upper` (float or None) | The censoring bounds must be finite numbers or None, got lower={lower}, upper={upper}. | Pass finite numbers, or None for a side that is not censored. |
| `OUTCOME_OUTSIDE_CENSORING_BOUNDS` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int)<br>`value` (float)<br>`lower` (float or None)<br>`upper` (float or None) | The outcome at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} is {value}, outside the censoring bounds (lower={lower}, upper={upper}). | Correct the outcome, or set lower and upper to the actual censoring points. |
| `NO_UNCENSORED_OBSERVATIONS` | `lower` (float or None)<br>`upper` (float or None) | No observation lies strictly between the censoring bounds (lower={lower}, upper={upper}), so the model cannot be identified. | Check the bounds: at least one y must be strictly between them. |
| `OUTCOME_NOT_INTEGER` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int)<br>`value` (float) | The outcome at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be a whole number small enough to code a category exactly, got {value}. | Code the outcome as integers, one per category, for example 0, 1 and 2. |
| `OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`n_categories` (int)<br>`min_categories` (int)<br>`max_categories` (int) | Column '{column}' (given as {argument}) in {data_argument} has {n_categories} categories (distinct values), but this model needs from {min_categories} to {max_categories}. | Use Logit or Probit if the outcome has only 2 categories, or combine categories so that at most {max_categories} remain. |
| `OUTCOME_CATEGORIES_NOT_CONSECUTIVE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`missing` (int)<br>`lowest` (int)<br>`highest` (int) | The categories in column '{column}' (given as {argument}) in {data_argument} must be consecutive integers from {lowest} to {highest}, but {missing}, the smallest missing code, does not occur. | Code the outcome as consecutive integers, for example by replacing each value with its rank among the distinct values. |
| `CUTPOINT_NAME_COLLISION` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | Column '{column}' (given as {argument}) in {data_argument} has the same name as a cutpoint; cutpoints are named after the 2 categories they separate, for example 1\|2. | Rename the column. |
| `REGRESSOR_CONSTANT_WITH_CUTPOINTS` | `argument` (str)<br>`data_argument` (str)<br>`columns` (list of str (column names)) | These columns of {argument} in {data_argument} have the same value in every row up to rounding: {columns}. Their coefficients cannot be told apart from a shift of the cutpoints, which take the place of an intercept. | Remove these columns from {argument}. |
| `BASE_CATEGORY_NOT_IN_OUTCOME` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`base_category` (int)<br>`lowest` (int)<br>`highest` (int) | base_category is {base_category}, which does not occur in column '{column}' (given as {argument}) in {data_argument}; its categories are the integers from {lowest} to {highest}. | Set base_category to a code that occurs in the outcome, or leave it as None to use the smallest code. |
| `INSUFFICIENT_INSTRUMENTS` | `n_instruments` (int)<br>`n_endog` (int) | The model has {n_endog} endogenous regressor(s) but only {n_instruments} instrument(s); it needs at least as many instruments as endogenous regressors (order condition). | Add instruments, or reduce the number of endogenous regressors. |
| `INSUFFICIENT_OBSERVATIONS_FOR_FIRST_STAGE` | `n_obs` (int)<br>`n_params` (int)<br>`min_obs` (int) | The first stage needs more observations than its {n_params} coefficient(s) (instruments, exogenous regressors and the intercept): {n_obs} observation(s), at least {min_obs} needed. | Add observations, or remove instruments or exogenous regressors. |
| `GMM_WEIGHT_CLUSTER_COUNT_TOO_SMALL` | `n_clusters` (int)<br>`n_instruments` (int)<br>`min_clusters` (int) | gmm_weight_type="cluster" needs at least {min_clusters} clusters for {n_instruments} instrument(s) (including exogenous regressors), but the cluster column has {n_clusters}. | Use a cluster column with more distinct values, or set a different gmm_weight_type. |
| `INSUFFICIENT_DEGREES_OF_FREEDOM` | `n_obs` (int)<br>`n_params` (int)<br>`n_effects` (int)<br>`min_obs` (int)<br>`stage` (optional, see Stages) | Not enough observations for the panel model: {n_obs} observation(s), but {n_params} coefficient(s) and {n_effects} fixed-effect parameter(s) (the groups of every column in effects, less one for each column after the first) must be estimated; at least {min_obs} are needed. | Add observations, or remove regressors. |
| `SINGLETON_GROUP` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`group` (str)<br>`n_dropped_rows` (int) | The group '{group}' of column '{column}' (given as {argument}) in {data_argument} has only one observation, and singleton groups are not dropped automatically; removing them repeatedly would drop {n_dropped_rows} row(s). | Remove its rows from the input, and repeat while removing rows leaves new singleton groups. |
| `EFFECT_GROUPS_TOO_FEW` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | Column '{column}' (given as {argument}) in {data_argument} has only 1 distinct value, so the variance of its effect cannot be estimated. | Use data with at least 2 distinct values in column '{column}', or use a different column in {argument}. |
| `EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`n_groups` (int)<br>`stage` (optional, see Stages) | Column '{column}' (given as {argument}) in {data_argument} has {n_groups} distinct value(s), too few for the between regression, which needs more distinct values than coefficients. | Use data with more distinct values in column '{column}', or remove regressors. |
| `EFFECTS_TOO_MANY` | `model` (str)<br>`n_columns` (int)<br>`max_columns` (int) | {model} supports at most {max_columns} columns in effects, but {n_columns} were given. | Pass at most {max_columns} columns in effects. |
| `TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`n_levels` (int)<br>`max_levels` (int) | Column '{column}' (given as {argument}) in {data_argument} has {n_levels} levels, but two-way random effects on an unbalanced panel support at most {max_levels} in the smaller effect. | Pass a single column in effects, or reduce the levels of that column. |
| `LEVERAGE_DIMENSION_TOO_LARGE` | `n_levels` (int)<br>`max_levels` (int) | The HC2 and HC3 covariances need a dense matrix over the levels of all effects except the largest, which have {n_levels} levels in total, but at most {max_levels} are supported. | Use another cov_type, or reduce the number of levels of the effects other than the largest. |
| `REGRESSOR_CONSTANT` | `argument` (str)<br>`data_argument` (str)<br>`columns` (list of str (column names)) | These columns of {argument} in {data_argument} have the same value in every row up to rounding, so they are collinear with the fixed effects: {columns}. | Remove these columns from {argument}. |
| `REGRESSOR_NO_WITHIN_VARIATION` | `argument` (str)<br>`data_argument` (str)<br>`columns` (list of str (column names)) | These columns of {argument} in {data_argument} have no variation left after the within transformation, because each is time-invariant or collinear with the fixed effects: {columns}. Fixed effects absorb time-invariant variables, and Hausman-Taylor estimation is not available. | Remove these columns from {argument}. |
| `OUTCOME_CONSTANT_WITHIN_ENTITY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | The outcome in column '{column}' (given as {argument}) in {data_argument} has no variation left after the fixed effects are removed: it is constant within every entity, or fully explained by the effects together. | Use an outcome that varies within entities. |
| `DK_PERIODS_TOO_FEW` | `n_periods` (int)<br>`min_periods` (int) | cov_type="dk" needs at least {min_periods} unique time periods in dk_time, but there are {n_periods}. | Use a dk_time column with more distinct periods, or set a different cov_type. |
| `DK_PERIODS_NOT_ABOVE_COEFFICIENTS` | `n_periods` (int)<br>`n_coefficients` (int)<br>`min_periods` (int)<br>`stage` (optional, see Stages) | cov_type="dk" needs more time periods than slope coefficients: with {n_periods} periods for {n_coefficients} slope coefficient(s), the Driscoll-Kraay covariance of the slopes can be singular. At least {min_periods} periods are needed. | Use a dk_time column with more distinct periods, remove regressors, or set a different cov_type. |
| `DK_TWO_PERIODS_DEGENERATE` | - | With 2 time periods, every entity (and with two-way effects every period) is observed exactly once in each, so the within transformation cancels the two per-period scores and the Driscoll-Kraay covariance is zero. | Use more time periods or another cov_type. |
| `CLUSTER_TWO_GROUPS_DEGENERATE` | - | With 2 clusters, every entity (and with two-way effects every period) is observed exactly once in each, so the within transformation cancels the two cluster scores and the cluster-robust covariance is zero. | Use more clusters or another cov_type. |
| `AMEMIYA_REQUIRES_WITHIN_VARIATION` | `argument` (str)<br>`data_argument` (str)<br>`columns` (list of str (column names)) | variance_method="amemiya" needs every regressor to vary within the effects, but these columns of {argument} in {data_argument} do not: {columns}. | Use variance_method="swamy_arora" or "wallace_hussain", which accept such regressors. |
| `TREATMENT_INDICATOR_NOT_BINARY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int)<br>`value` (float) | The treatment indicator at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be 0 or 1, got {value}. | Code the treatment indicator as 0 and 1, for example by casting a boolean column to an integer. |
| `TREATED_GROUP_EMPTY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | Column '{column}' (given as {argument}) in {data_argument} marks no observation as treated, so there is no treatment effect to estimate. | Use data that contain treated observations. |
| `COLUMN_VARIES_WITHIN_ENTITY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int) | Column '{column}' (given as {argument}) in {data_argument} must have one value within each entity, but the value changes at row {row} (0-based). | Make column '{column}' constant within each entity. |
| `TREATMENT_TIME_AFTER_LAST_PERIOD` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`selected` (str)<br>`count` (int)<br>`row` (int) | Column '{column}' (given as {argument}) in {data_argument} has {count} value(s) after the last time period in the data, the first at row {row} (0-based). | Set column '{selected}' to 0 and leave column '{column}' missing for observations not treated within the data. |
| `TIME_DUPLICATED_WITHIN_ENTITY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`row` (int) | Column '{column}' (given as {argument}) in {data_argument} repeats a time period within an entity at row {row} (0-based). | Remove rows until each entity has one row per time period. |
| `TREATED_OBSERVATIONS_WITHOUT_BASE_PERIOD` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`count` (int)<br>`row` (int)<br>`anticipation` (int) | Column '{column}' (given as {argument}) in {data_argument} has {count} treated observation(s) that start treatment too early, the first at row {row} (0-based): no time period comes before the treatment and its {anticipation} anticipation period(s). | Remove those rows. |
| `NEVER_TREATED_GROUP_EMPTY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | Column '{column}' (given as {argument}) in {data_argument} marks every observation as treated, so there are no never treated observations to use as controls with control_group="never_treated". | Add observations that are never treated to the data. |
| `POST_TREATMENT_EFFECTS_NOT_ESTIMABLE` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | No group in column '{column}' (given as {argument}) in {data_argument} has a time period after the start of treatment in which it can be compared with controls, so no treatment effect can be estimated. | Use data in which a treated group and controls are both observed before and after the treatment starts. |
| `PRE_TREND_PERIODS_EMPTY` | - | The pre-trend test has nothing to test: no treated group can be compared with controls in a time period before its base period. | Use data with more time periods before the treatment starts, or set a smaller anticipation. |
| `REPEATED_CROSS_SECTION_REQUIRED` | - | entity is None, and data without an entity column are estimated only with repeated_cross_section=True. | Pass the entity column as entity, or set repeated_cross_section=True. |
| `TREATMENT_TIME_DTYPE_MISMATCH` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`dtype` (str)<br>`time_column` (str)<br>`time_dtype` (str) | Column '{column}' (given as {argument}) in {data_argument} has dtype {dtype}, but the time column '{time_column}' has dtype {time_dtype}. These columns are compared, so they need the same dtype, including the time unit of a Datetime and the categories of an Enum. | Make the dtypes match, for example by casting one column. |
| `RELATIVE_TIME_VALUES_UNSUPPORTED` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`dtype` (str) | relative_time="values" counts time from the values of column '{column}' (given as {argument}) in {data_argument}, which needs integers whose differences fit in a signed 64-bit integer. The column has dtype {dtype}. | Use an integer time column, or set relative_time="periods". |
| `ANTICIPATION_NEGATIVE` | `value` (int) | anticipation is a number of periods and must be 0 or more, got {value}. | Use 0, or a positive number of periods. |
| `BANDWIDTH_NOT_POSITIVE_FINITE` | `option` (str)<br>`value` (float) | {option} must be a positive finite number, got {value}. | Pass a positive finite number as {option}. |
| `BANDWIDTH_PAIR_INCOMPLETE` | `given` (str)<br>`missing` (str) | {given} was set without {missing}, and the two bandwidths are set together. | Set {missing}, or remove {given}. |
| `CUTOFF_NOT_FINITE` | `value` (float) | cutoff must be a finite number, got {value}. | Pass the threshold value of the running variable as cutoff. |
| `CUTOFF_SIDE_EMPTY` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`side` (str)<br>`cutoff` (float) | Column '{column}' (given as {argument}) in {data_argument} has no observation on the {side} side of the cutoff {cutoff}. | Set cutoff to a value inside the range of the running variable. |
| `WINDOW_OBSERVATIONS_INSUFFICIENT` | `side` (str)<br>`option` (str)<br>`n_obs` (int)<br>`min_obs` (int) | The {side} side of the cutoff has {n_obs} observations within {option}, and at least {min_obs} are needed. | Increase {option}. |
| `WINDOW_DISTINCT_VALUES_INSUFFICIENT` | `side` (str)<br>`option` (str)<br>`n_unique` (int)<br>`min_unique` (int) | The {side} side of the cutoff has {n_unique} distinct values of the running variable within {option}, and at least {min_unique} are needed. | Increase {option}. |
| `WINDOW_CLUSTER_COUNT_TOO_SMALL` | `side` (str)<br>`option` (str)<br>`n_clusters` (int)<br>`min_clusters` (int) | The {side} side of the cutoff has {n_clusters} cluster(s) within {option}, and at least {min_clusters} are needed. | Increase {option}, or use a cluster column with more distinct values. |

### ComputationError

| Code | Parameters | Message | Hint |
|---|---|---|---|
| `FULLER_ALPHA_TOO_LARGE_FOR_DATA` | `value` (float)<br>`upper` (float) | fuller_alpha={value} makes kappa negative for this data; fuller_alpha can be at most {upper}. | Pass a smaller fuller_alpha, or omit it for plain LIML. |
| `KAPPA_TOO_LARGE_FOR_DATA` | `kappa` (float) | The k-class matrix is not positive definite at kappa={kappa}, so the estimator is not computed for this data. | Use a smaller kappa. |
| `WEAK_INSTRUMENT_STATISTIC_UNDEFINED` | `statistic` (str) | The {statistic} statistic is undefined for these data: a matrix it needs is singular (collinear instruments, a first stage that fits perfectly, an observation with leverage one, or too few clusters). | Check the instruments for collinearity and the covariance settings (cov_type, cluster, hac_bandwidth, hac_time). |
| `C_STATISTIC_UNDEFINED` | - | The C statistic is undefined for these data: a matrix it needs is singular (collinear instruments, a perfect fit, or too few clusters or observations for the covariance of the moment conditions). | Check the instruments for collinearity and the covariance options (cov_type, gmm_weight_type, cluster). |
| `DESIGN_MATRIX_SINGULAR` | `columns` (list of str (column names))<br>`stage` (optional, see Stages) | The design matrix is singular: the columns {columns} are perfectly collinear. | Remove or combine the collinear columns, for example duplicated columns or a constant column together with the intercept. |
| `MATRIX_NEAR_SINGULAR` | `matrix` (str, not shown in the text)<br>`stage` (optional, see Stages) | A matrix needed to compute the estimates or their covariance is numerically singular. | Remove or combine nearly collinear regressors, or rescale the variables so that they are on similar scales. |
| `PERFECT_FIT` | `stage` (optional, see Stages) | The model fits the data perfectly: the residuals are zero up to rounding, so standard errors and test statistics are not defined. | Check that the outcome is not an exact function of the regressors. |
| `UNIT_LEVERAGE_OBSERVATION` | `n_affected` (int)<br>`first_row` (int)<br>`stage` (optional, see Stages) | cov_type="hc2" and "hc3" are not defined: {n_affected} observation(s) have leverage 1 up to rounding, the first at row {first_row} (0-based), so the model fits them exactly. | Check for a regressor or instrument that takes a distinct value in only one observation, or set a different cov_type. |
| `UNIT_LEVERAGE_SLOPE_COVARIANCE` | `n_affected` (int)<br>`first_row` (int)<br>`stage` (optional, see Stages) | A combination of the slope coefficients has a covariance of zero: {n_affected} observation(s) have leverage 1 up to rounding, the first at row {first_row} (0-based), so the model fits them exactly. | Remove a regressor or instrument that takes a distinct value in only one observation, or set cov_type="classical". |
| `NOT_CONVERGED` | `n_iter` (int)<br>`iter_option` (str)<br>`stage` (optional, see Stages) | The optimizer did not converge after {n_iter} iteration(s). | Increase {iter_option}, or pass raise_on_non_convergence=False to receive the last iteration (check converged before using it). |
| `ABSORPTION_NOT_CONVERGED` | `n_sweeps` (int)<br>`relative_change` (float)<br>`stage` (optional, see Stages) | Removing the fixed effects did not converge after {n_sweeps} pass(es); the last pass still changed the data by {relative_change} relative to its scale. | Increase tol, or max_iter if it is below its maximum. |
| `LINE_SEARCH_FAILED` | `n_evaluations` (int, not shown in the text)<br>`stage` (optional, see Stages) | The optimizer's line search did not converge. | Try a different solver, or rescale the regressors. |
| `SEPARATION_DETECTED` | `stage` (optional, see Stages) | The outcome is perfectly predicted by some combination of the regressors (complete or quasi-complete separation), so no finite maximum likelihood estimate exists. | Remove or combine the offending regressors, or add observations that break the separation. |
| `CENSORING_SEPARATION_DETECTED` | - | Whether an observation is censored is perfectly predicted by some combination of the regressors (quasi-complete separation), so no finite maximum likelihood estimate exists. | Remove or combine the offending regressors, or add observations that break the separation. |
| `LIKELIHOOD_UNBOUNDED` | - | The likelihood is unbounded: the uncensored observations can be fitted exactly, consistently with the censored ones, so sigma would shrink to zero and no finite maximum likelihood estimate exists. | Add uncensored observations that the regressors cannot fit exactly, or remove regressors. |
| `SELECTION_CORRELATION_AT_BOUND` | `rho` (float, not shown in the text) | The correlation between the errors of the selection and outcome equations reached -1 or 1 during the optimization, so no estimate is returned. | Use estimator="two_step", try another solver, or change the regressors of the two equations. |
| `SEPARATION_CHECK_FAILED` | `stage` (optional, see Stages) | The check for separation in the data could not be completed. | Rescale the regressors so that they are on similar scales, or remove nearly collinear regressors. |
| `UNCENSORED_INTERVAL_TOO_NARROW` | `lower` (float)<br>`upper` (float)<br>`sigma` (float) | The uncensored interval [{lower}, {upper}] is narrower than 1% of the estimated sigma ({sigma}), so the expected value among uncensored observations cannot be computed reliably. | Use another target. |
| `INTERNAL_ERROR` | `detail` (str) | An internal error occurred: {detail}. This should not happen. | Report it as a bug, with the data or a minimal example that reproduces it. |
| `DIAGNOSTIC_VARIABLE_DEGENERATE` | `test` (str) | The {test_label} cannot be computed: values in the auxiliary regression are too large or too small to scale. | Rescale the variables so that they are on similar scales. |
| `DIAGNOSTIC_STATISTIC_UNDEFINED` | `test` (str) | The {test_label} statistic is undefined: the residuals or the auxiliary regression are degenerate (zero or constant residuals, a perfect fit or non-finite values). | Check the model for a perfect fit, constant residuals or non-finite values. |
| `BREUSCH_GODFREY_MATRIX_TOO_LARGE` | `n_obs` (int)<br>`n_columns` (int) | The auxiliary regression matrix of the Breusch-Godfrey test ({n_obs} rows by {n_columns} columns) is too large to allocate. | Use a smaller nlags. |
| `DURBIN_WATSON_MATRIX_TOO_LARGE` | `n_obs` (int) | The matrices of the exact Durbin-Watson test ({n_obs} rows by {n_obs} columns) are too large to allocate. | Use method normal. |
| `TWO_WAY_TRANSFORM_SINGULAR` | `variance_ratio` (float) | The two-way GLS transformation cannot be computed: an estimated effect variance is {variance_ratio} times the idiosyncratic variance, too large for double precision. | Check whether the outcome is almost entirely determined by the effects, or estimate fixed effects instead. |
| `NON_POSITIVE_IDIOSYNCRATIC_VARIANCE` | `sigma2_eps` (float)<br>`variance_method` (str) | The estimated idiosyncratic variance is not positive ({sigma2_eps}) with variance_method="{variance_method}", so the random-effects weights are undefined. | Try a different variance_method. |
| `VARIANCE_COMPONENTS_MOMENTS_SINGULAR` | `variance_method` (str) | The moment equations that estimate the variance components are singular with variance_method="{variance_method}". | Check the effects columns, for example whether two of them define the same groups. |
| `PRE_TREND_COEFFICIENTS_ALL_EXCLUDED` | `relative_times` (list of str)<br>`mixed_relative_times` (list of str, not shown in the text)<br>`zero_std_error_relative_times` (list of str, not shown in the text) | Every pre-treatment coefficient of the event study was left out of the pre-trend test: each of relative time(s) {relative_times} either averages anticipation periods or has a standard error of zero. | Check these relative times in event_study. |
| `PRE_TREND_COVARIANCE_SINGULAR` | `n_coefficients` (int)<br>`n_units` (int) | The covariance matrix of the pre-trend test is singular for {n_coefficients} coefficient(s) with {n_units} sampling unit(s), which are clusters with cov_type="cluster" and otherwise entities or observations. | Use data with more clusters, entities, or observations, or check for time periods with repeated outcomes. |
| `PROPENSITY_SCORE_CONTROLS_ALL_TRIMMED` | `cohort` (str)<br>`time` (str) | The effect of cohort '{cohort}' at time '{time}' cannot be estimated: in at least one of the two periods compared, every control unit has a propensity score of at least 0.995 and is trimmed. | Add control units that resemble the treated units, or remove covariates that almost separate the two groups. |
| `PROPENSITY_SCORE_NOT_CONVERGED` | `cohort` (str)<br>`time` (str)<br>`n_iter` (int) | The propensity score model for cohort '{cohort}' at time '{time}' did not converge after {n_iter} iteration(s). | Remove covariates that almost separate the treated units from the control units. |
| `WINDOW_VALUES_NEARLY_TIED` | `side` (str)<br>`option` (str) | The values of the running variable within {option} on the {side} side of the cutoff are too close to each other to fit the local polynomial. | Increase {option}. |
| `BANDWIDTH_SELECTION_FAILED` | `side` (str)<br>`n_obs` (int)<br>`n_unique` (int) | The bandwidths cannot be selected: a fit on the {side} side of the cutoff cannot be estimated from {n_obs} observation(s) with {n_unique} distinct value(s) of the running variable. | Set bandwidth and bias_bandwidth. |
| `FIRST_STAGE_JUMP_ZERO` | `column` (str)<br>`argument` (str)<br>`data_argument` (str) | The first stage has no jump at the cutoff: the probability of treatment estimated from column '{column}' (given as {argument}) in {data_argument} is the same on both sides of the cutoff, so the fuzzy estimate is not defined. | - |
| `BANDWIDTH_SELECTION_TREATMENT_VARIATION_INSUFFICIENT` | `column` (str)<br>`argument` (str)<br>`data_argument` (str)<br>`side` (str) | The bandwidths cannot be selected: column '{column}' (given as {argument}) in {data_argument} does not vary enough near the cutoff on the {side} side. | Set bandwidth and bias_bandwidth. |
| `BANDWIDTH_SELECTION_CLUSTER_COUNT_TOO_SMALL` | `side` (str)<br>`n_clusters` (int)<br>`min_clusters` (int) | The bandwidths cannot be selected: the {side} side of the cutoff has {n_clusters} cluster(s) within a window of the selection, and at least {min_clusters} are needed. | Set bandwidth and bias_bandwidth, or use a cluster column with more distinct values. |

### Stages

When an error happens inside a nested regression, `params` also holds `stage` (one of the identifiers below, plus the extra parameters listed) and the message starts with the phrase shown.

| Stage | Extra parameters | Phrase |
|---|---|---|
| `FIRST_STAGE` | `endog_name` | In the first stage regression for '{endog_name}' |
| `SECOND_STAGE` | - | In the second stage regression |
| `WU_HAUSMAN_REGRESSION` | - | In the Wu-Hausman test regression |
| `WITHIN_REGRESSION` | - | In the within-transformed regression |
| `VARIANCE_COMPONENT_WITHIN_REGRESSION` | - | In the within regression used to estimate a variance component |
| `OVERALL_F_TEST` | - | In the overall F test of the slope coefficients |
| `OVERALL_WALD_TEST` | - | In the overall Wald test of the slope coefficients |
| `BETWEEN_REGRESSION_ENTITY` | - | In the between regression on entity means used to estimate a variance component |
| `BETWEEN_REGRESSION_TIME` | - | In the between regression on time means used to estimate a variance component |
| `POOLED_REGRESSION` | - | In the pooled regression used to estimate a variance component |
| `QUASI_DEMEANED_REGRESSION` | - | In the quasi-demeaned regression |
| `HAUSMAN_REGRESSION` | - | In the Hausman test auxiliary regression |
| `DIAGNOSTIC_AUXILIARY_REGRESSION` | `test` | In the auxiliary regression of the {test_label} |
| `SELECTION_EQUATION` | - | In the selection equation |
| `OUTCOME_EQUATION` | - | In the outcome equation |
| `PROPENSITY_SCORE_MODEL` | `cohort`<br>`time` | In the propensity score model for cohort '{cohort}' at time '{time}' |
| `OUTCOME_REGRESSION` | `group`<br>`cohort`<br>`time` | In the outcome regression of the {group} units for cohort '{cohort}' at time '{time}' |

### Test names

| `test` | Name used in the message |
|---|---|
| `WHITE` | White test |
| `BREUSCH_PAGAN` | Breusch-Pagan test |
| `BREUSCH_GODFREY` | Breusch-Godfrey test |
| `JARQUE_BERA` | Jarque-Bera test |
| `RESET` | RESET test |
| `DURBIN_WATSON` | Durbin-Watson test |

<!-- END GENERATED CATALOG -->
