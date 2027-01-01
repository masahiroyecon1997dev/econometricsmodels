# Accepted data

This page describes what kind of data and arguments the estimators accept: the input type, the column types (dtypes) that can be used in each role, how values are converted, and what happens with anything else. For what is checked once the data is accepted, such as missing values and sample size, see [Validation and errors](validation.md).

## Input type

The data must be an eager `polars.DataFrame`. Nothing else is accepted: not pandas, not a `polars.LazyFrame`, not a `polars.Series`, not a dictionary or a NumPy array.

- Anything else raises `TypeError` (see [Argument types](#argument-types)). The message for a pandas DataFrame shows how to convert it with `polars.from_pandas(df)`, and the message for a `LazyFrame` tells you to call `.collect()` first.
- Only the columns you name are read. Every other column is ignored, whatever its dtype, including nested columns (`List`, `Array`, `Struct`, `Map`) and columns of types the estimators cannot use (for example `UInt128` or `Extension`). `augment()` returns the data you passed with the prediction column added, so the columns that were not read are kept. Results keep a copy of the data as it was at `fit()` (see [Data kept by results](#data-kept-by-results)).

## Data kept by results

A result that reads the data again after `fit()` keeps a shallow copy of your DataFrame: a new DataFrame object that shares the column buffers with yours. It is made when you call `fit()`. The results that keep it, and what they read it for, are listed in [Pickling](pickling.md#what-a-pickle-contains). They read it in `augment()` and in the post-estimation methods, such as the tests of OLS and WLS (`white_test()` and the others), the IV and FEIV diagnostics (`cragg_donald()`, `c_stat()` and the others). The tables of `FEResults.fixed_effects`, `FEIVResults.fixed_effects`, `REResults.theta_entity` and `REResults.theta_time` also take their level column from it, when they are first read.

- **Later changes to your DataFrame are not seen.** Assigning to a cell, `replace_column`, `drop_in_place`, `extend` and `vstack(..., in_place=True)` change your DataFrame only. `augment()` and the diagnostics keep using the data as it was at `fit()`. To use changed data, fit again. The package does not detect that the data changed.
- **Exception: writing into a buffer that the DataFrame shares.** If a column shares memory with another object, writing into that object also changes the column that the result reads, and so changes what the result computes and what `augment()` returns.

    ```python
    # `y` and `x` are NumPy arrays
    arr = np.asarray(x)                      # a float64 array
    df = pl.DataFrame({"y": y, "x": arr})    # shares memory with arr
    result = OLS(df, "y", ["x"]).fit()
    arr[0] = 0.0                             # the result now reads the new value
    ```

    Polars builds a column from a NumPy array, an Arrow array or a pandas DataFrame (`polars.from_pandas`) without a copy when the layout allows it, so any of them can share memory. Copy the source before you build the DataFrame (for a NumPy array, `arr.copy()`), or do not write into it after `fit()`.

- **Memory.** The copy adds almost no memory, but it keeps the buffers of every column of your DataFrame, including the columns the model does not use, alive for as long as the result exists, even after you delete your own DataFrame. Select the columns you need before `fit()` if the others are large.
- **What each call costs.** Only the calls described below as estimating the model again do so.
    - OLS and WLS: the tests use the residuals stored by `fit()` and do not estimate the model again. White, Breusch-Pagan, Breusch-Godfrey and RESET fit an auxiliary regression, which can take longer than `fit()`; the White test with many regressors is the usual example. Jarque-Bera and Durbin-Watson fit none.
    - IV: `cragg_donald()`, `kleibergen_paap()`, `effective_f()` and `c_stat()` rebuild the inputs from the kept data and compute their statistic again on every call (`c_stat()` estimates the model twice, by two-step GMM). Each takes up to about as long as `fit()`.
    - FEIV: `cragg_donald()`, `kleibergen_paap()` and `effective_f()` estimate the model again on every call, and so does the first read of `fixed_effects`, so each costs about as much as `fit()`. `c_stat()` also estimates it again (twice, by two-step GMM) and costs at most about as much as `fit()`.

`FEResults`, `REResults`, `LogitResults`, `ProbitResults`, `TobitResults`, `MultinomialLogitResults`, `OrderedLogitResults`, `OrderedProbitResults` and `HeckmanResults` keep the data in the same way and read it in `augment()` (FE and RE also for the tables above). All of them except `FEResults` and `REResults` also read it to rebuild the design matrix when a pickle is restored. The first-stage results of an `IVResults` or a `FEIVResults` share the copy that the parent result keeps.

## Column types by role

A column is read in one of four roles, and each role accepts different dtypes. The outcome `y` of MultinomialLogit, OrderedLogit and OrderedProbit, `selected` of Heckman and `treated` of DID are numeric values with an extra condition on their values, each listed in its own row of the table. A dtype that is not accepted in a role raises a `ValidationError` that names the column and its dtype. Nothing is converted behind your back: in particular, a string column is never parsed as numbers, and a date column is never turned into a count of days.

| Role | Arguments | Accepted dtypes |
|---|---|---|
| Numeric value | `y`, `x`, `weight`, `x_exog`, `x_endog`, `instruments`, `x_select`, `covariates` | Integers (`Int8` to `Int128`, `UInt8` to `UInt64`; `UInt128` is not accepted in any role), floats (`Float16`, `Float32`, `Float64`), `Boolean`, `Decimal` |
| Numeric value, 0/1 indicator | `selected` in Heckman, `treated` in DID | The dtypes of a numeric value. The values must be 0 or 1 (`False` or `True`) |
| Numeric value, unordered category codes | `y` in MultinomialLogit | The dtypes of a numeric value. The values must also be whole numbers that code the categories as consecutive integers, from 3 to 10 categories (see [Validation and errors](validation.md#method-specific)). The order of the codes has no meaning. `Boolean` passes the dtype check but has at most two categories, so it is rejected |
| Numeric value, ordered category codes | `y` in OrderedLogit and OrderedProbit | The dtypes of a numeric value. The values must also be whole numbers that code the categories as consecutive integers, from 3 to 30 categories (see [Validation and errors](validation.md#method-specific)). `Boolean` passes the dtype check but has at most two categories, so it is rejected |
| Group identity | the first column of `effects` (FE, FEIV, RE), the third and later columns of `effects` (FE, FEIV), `entity` in DID, `cluster` | Integers, floats, `String`, `Categorical`, `Enum`, `Boolean`, `Date`, `Datetime` (no time zone) |
| Time period (panel) | the second column of `effects` (FE, FEIV, RE, two-way), `dk_time`, `time` and `treatment_time` in DID | Integers, floats, `String`, `Categorical`, `Enum`, `Date`, `Datetime` (no time zone) |
| Time order (HAC) | `hac_time` | Integers, floats, `Decimal`, `Date`, `Datetime` (with or without a time zone). Not `Boolean`, which has at most two distinct values |

In `DID`, `treatment_time` holds values of `time`, so it must have the same dtype as `time` (a column of the `Null` dtype, which has no values at all, is also accepted, and is then reported as missing on the treated rows). With `relative_time="values"`, `time` must be an integer column.

In `FE`, `FEIV` and `RE`, the role of a column in `effects` follows its position, not its content: the first column is read as a group identity (an entity) and the second as a time period, and the order is not checked. A *group* is one level of a column of `effects`, for example one entity. If you pass the time column first, it is treated as the entity.

Not accepted in a numeric role: `String`, `Categorical`, `Enum`, `Date`, `Datetime`, `Time`, `Duration`, `Binary`, `List`, `Array`, `Struct`, `Map`, `Extension`. Also not accepted as a group identity or a time period: `Time`, `Duration`, `Decimal`, `Binary`, `List`, `Array`, `Struct`, `Map`, `Extension`; nor, as a time period, `Boolean`. A `Datetime` with a time zone is rejected as a group identity or a time period, with a message that says how to remove the zone: convert it to the zone you want to keep, then call `.dt.replace_time_zone(None)`. (`hac_time` accepts a time zone, and is compared in its own dtype rather than converted to a float; see [Order of observations for HAC](#order-of-observations-for-hac).) A column of the `Null` dtype (every value is missing) is reported as containing missing values, not as a dtype problem.

If the numbers you want to use are stored as strings or as dates, convert them yourself so that the intent is explicit:

```python
import polars as pl

df = df.with_columns(
    pl.col("price").cast(pl.Float64),  # "12.5" -> 12.5
    pl.col("date").dt.year().alias("year"),  # a number you chose
)
```

Booleans are accepted as numbers (`True` is 1 and `False` is 0). This is convenient for dummy variables and binary outcomes built from comparisons, for example `(pl.col("wage") > 20).alias("high_wage")`. The columns returned by `DataFrame.to_dummies()` (`UInt8`) are accepted as regressors; with an intercept, drop one level per categorical column. To build dummies that stay consistent between the estimation data and `new_data` for `predict()`, see [Categorical regressors](../usage/ols.md#categorical-regressors-dummy-variables).

The order of an ordered outcome comes from its integer codes only. An `Enum` column is not accepted as `y`, even though its categories have an order. Convert it with `df.with_columns(pl.col("rating").to_physical())`, which replaces each value by its position in the categories of the `Enum` (0, 1, 2, ...) and so keeps that order. A `String` or `Categorical` column does not carry the order of your categories (a `Categorical` sorts its labels as text, and its `to_physical()` codes follow the order in which the values first appear), so map its labels to integer codes yourself.

## How values are converted

Numeric values are converted to 64-bit floating point before the estimation. Float16, Float32, integers up to 2^53 in absolute value, and booleans convert exactly. Other values can lose precision:

- **Integers beyond 2^53** (`Int64`, `UInt64`, `Int128`) are rounded to the nearest representable float. Large identifiers stored as integers are safe as the first column of `effects` or as `cluster`, which compare their text form, but not as numeric values.
- **Decimals** are converted to the nearest float, so a decimal with more than about 15 significant digits is rounded.

The conversion is silent. If the exact value matters, check the range of your data before estimating.

The magnitude of a numeric column is limited as well. The largest absolute value of each column used in estimation (`y`, `x`, `x_select`, `covariates`, weights and instruments) must be between `1e-70` and `1e70`, except that a column of zeros is not rejected here. In Heckman, only the selected rows of `y` and `x` count, but a column of `x` that is also in `x_select` is checked on every row. Outside that range the squares that the standard errors need would overflow or underflow, so the column is rejected with `COLUMN_MAGNITUDE_OUT_OF_RANGE` instead. Change the unit of the column, for example from yen to million yen. The `new_data` of `predict()` is not limited this way.

Group identity and time period columns are compared by their text form, so only equality matters for a group identity. A time period also has an order, which comes from the values of the column rather than from the text (see the next section). Floats are accepted but must be finite: a NaN or an infinite value in a float column of any of these roles is an error, as it is for numeric values. Because the comparison is on the text form, `0.0` and `-0.0` are different groups. If such values can occur in a float key, convert the column to an integer or a string first.

A label of a `String`, `Categorical` or `Enum` column that is empty or only whitespace (`""`, `" "`, a tab, a no-break space or any other character with the Unicode White_Space property) is rejected in these roles with a `ValidationError`. The message names the column, the number of such rows and the first of them. A missing value that was written as an empty string would otherwise become a group of its own, and the entities, periods or clusters that have no label would be pooled without any sign of it. Fix the labels or remove those rows before the call. Whitespace around other characters is not touched: `"A "` and `"A"` are different labels, and both are used as given. If they should be the same, strip the column yourself (`pl.col("id").str.strip_chars()`).

Tokens such as `"NA"`, `"NaN"`, `"null"` and `"None"` are not treated as missing values. They can be real labels (`"NA"` is the ISO code of Namibia), and nothing is converted behind your back. If such a token stands for a missing value in your data, turn it into a null before the call, for example with `null_values=` in `pl.read_csv` or with `replace`, and then drop or fill those rows, because a null in a key column is an error as well.

## Order of time periods

For `cov_type="dk"` (Driscoll-Kraay) in FE, FEIV and RE, the package puts the periods of the `dk_time` column in time order. The same order applies to the second column of `effects` in FE, FEIV and RE, which defines the time effects, and to `time` in DID (where `treatment_time` is ordered together with it). You do not need to sort the data: the order comes from the values of the column, not from the text of the labels, so integers with different numbers of digits (`1, 2, ..., 12`), negative numbers and decimals are ordered correctly:

| Dtype of the time column (`dk_time`, the second `effects` column, or `time` in DID) | Order of the periods |
|---|---|
| Integers, floats | Numeric, ascending |
| `Date`, `Datetime` (no time zone) | Chronological |
| `Enum` | The order of the categories in the type, not alphabetical |
| `String`, `Categorical` | Alphabetical (by the bytes of the text) |

A string or a `Categorical` has no time order of its own, so its labels are sorted as text: `"9"` comes after `"10"`, and `"Q10"` comes right after `"Q1"`. If your periods are strings, use labels whose text order is the time order (ISO 8601 dates, zero-padded numbers), or use an `Enum` with the categories listed in time order. The row order of the data does not matter.

The same order applies to the rows of the tables of `fixed_effects`, `theta_entity` and `theta_time`: each is in ascending order of the values of its column (numeric for numbers, chronological for `Date` and `Datetime`, the category order for `Enum`, alphabetical for strings and `Categorical`). So the table of the second `effects` column lists the periods in time order, and its first period is the reference with an effect of 0. The third and later columns of `effects` are group identities, not time periods. Their reference group, with an effect of 0, is the first one in the order of the labels written as text (so `10` comes before `2`, even for an integer column), of each connected set of groups when the groups are not all connected; it need not be the first row of the table.

## Order of observations for HAC

For `cov_type="hac"` in OLS, WLS and IV, and for `gmm_weight_type="hac"` in IV, the autocovariances are computed in time order, and `hac_time` names the column that gives it. It is required: the row order of the data is never assumed to be the time order, because data that are not sorted by time would otherwise give a wrong estimate that looks time-ordered. The observations are sorted by that column, and only the order of its values is used, not the gaps between them. If the rows are already in time order, add an index column (for example `df.with_row_index("t")`) and pass its name. (statsmodels uses the row order and takes no time column; R's `sandwich` (`NeweyWest`, `kernHAC`) uses the row order unless you pass `order.by`. This package has no row-order default on purpose.)

Every value of `hac_time` must be different. If two rows share a value, their order is undefined, so the call raises a `ValidationError` that names the first two such rows. It does so for a constant column and for a column where only one pair repeats, instead of resolving the tie by row order and returning an estimate that looks time-ordered. If your data has several observations per time point, as in a panel, use FE, FEIV or RE with `cov_type="dk"` (where observations at the same time are expected); otherwise make the values distinct.

The column is compared in its own dtype, so the conversion to a 64-bit float described above does not apply to it: large integers and nanosecond `Datetime` values keep their exact order.

## Argument types

Arguments that name columns must have the expected Python type. A mistake in the type, as opposed to the value, raises the built-in `TypeError`, and the message names the argument.

| Argument | Type |
|---|---|
| `data`, `new_data` | `polars.DataFrame` |
| `y`, `weight`, `selected`, `treated`, `treatment_time`, `time` | `str` |
| `entity` | `str`, or `None` |
| `x`, `x_exog`, `x_endog`, `instruments`, `effects`, `x_select` | `list` of `str` (not a `str`, a tuple, or a `polars.Series`) |
| `options` | The options class of the method (for example `OLSOptions`), or omitted |
| `cluster`, `hac_time`, `dk_time` (fields of the options) | `str`, or `None` |
| `covariates` (a field of `DIDOptions`) | `list` of `str` |

```python
# TypeError at fit(): x must be a list of column names, got str. Pass a list, for example x=["x1"].
OLS(df, y="y", x="x1").fit()

OLS(df, y="y", x=["x1"]).fit()  # correct
```

Numeric options are checked the same way, both when the options object is created and when an attribute is assigned. An integer option (`max_iter`, `gmm_max_iter`, `base_category`, `anticipation`) must be an `int` (or `None` where that is a default), and a real-valued option (`confidence_level`, `tol`, `gmm_tol`, `kappa`, `fuller_alpha`, `lower`, `upper`, `hac_bandwidth`, `dk_bandwidth`) must be an `int` or a `float`. A `bool`, a string, or `None` where a number is required raises `TypeError`: `OLSOptions(hac_bandwidth=True)` is an error, not a bandwidth of 1. Whether the value is acceptable (a range, NaN, a very large integer, or a fractional `hac_bandwidth` or `dk_bandwidth` with the Bartlett or Parzen kernel) is checked at `fit()` and raises `ValidationError`. The iteration limits are `max_iter` (Logit, Probit, Tobit, MultinomialLogit, OrderedLogit, OrderedProbit, Heckman), which must be between 1 and 10,000, and `gmm_max_iter` (IV), which must be between 3 and 10,000: a larger value is rejected, because a problem that does not converge would run for an unbounded time and cannot be interrupted.

A flag option (`include_intercept`, `raise_on_non_convergence`, `windmeijer`, `repeated_cross_section`) must be a `bool` or a NumPy boolean, again both when the options object is created and when an attribute is assigned. Other values that Python treats as true or false, such as `1`, `0` or a string, raise `TypeError`. `raise_on_non_convergence` of `IVOptions` and `FEIVOptions` also accepts `None`, its default.

## Where to look next

- [Validation and errors](validation.md): the errors raised for missing values, sample size and options, and what is not checked.
- [Inference conventions](inference-conventions.md): the distributions and degrees of freedom behind the reported statistics.
