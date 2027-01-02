# MultinomialLogit: options and results

**MultinomialLogit**: [Usage](../usage/multinomial_logit.md) · **Options and results** · [Definitions](../methods/multinomial_logit.md)

`MultinomialLogit` estimates a multinomial logistic regression model by maximum likelihood, for an outcome with 3 to 10 unordered categories. It shares the general API shape with [OLS](ols.md) (`data`/`y`/`x`/`options` constructor, `.fit()`) and the options of [Logit](logit.md), to which it adds `base_category`. Its coefficient-level results (`params`, `std_errors`, `test_stats`, `p_values`, `conf_int`) are dictionaries nested by category, then by coefficient name, and `cov_params` is nested by category and name on both axes. Its results also have `categories` and `base_category`, `predict()` and `augment()` with the probability of every category, a classification table with one row and one column per category (`pred_table()`), and marginal effects on the probability of each category (`marginal_effects()` and `marginal_effects_cov()`, the covariance matrix of the effects).

The model, the estimator, the `cov_type` options (`classical`, `opg`, `hc0`, `hc1`, `cluster`), the solvers, separation, the z tests, the likelihood-ratio test, the predictions and the marginal effects are defined in [Definitions: MultinomialLogit](../methods/multinomial_logit.md).

## Options at a glance

Pass a `MultinomialLogitOptions` as `options=`.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `cov_type` | Standard error type: `"classical"`, `"opg"`, `"hc0"`, `"hc1"`, `"cluster"` | `"classical"` | `"cluster"` needs `cluster`. `"hc1"` and `"cluster"` count the coefficients of all categories in their small-sample factors |
| `include_intercept` | Add the constant column `const` to every equation | `True` | With `False` the likelihood-ratio test and the pseudo R-squared are meaningful only if the columns of `x` can form a constant |
| `base_category` | Code of the category whose coefficients are zero | `None` (the smallest code) | A code that does not occur in `y` raises a `ValidationError` |
| `cluster` | Column that defines the clusters | `None` | Only with `cov_type="cluster"`. There must be more clusters than slope coefficients, counted over all categories |
| `solver` | `"newton"`, `"bfgs"` or `"lbfgs"` | `"newton"` | In the verification scenarios, `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `4e-6` in relative terms; see [Solvers and convergence](../methods/multinomial_logit.md#solvers-and-convergence) |
| `max_iter` | Iteration limit, 1 to 10,000 | `35` | |
| `tol` | Convergence tolerance on the gradient | `1e-6` for `"newton"`, `1e-8` for the others | The meaning depends on the solver; see the docstring. A stop more than 0.01 standard errors [from the maximum](../methods/logit.md#solvers-and-convergence) counts as not converged (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`); pass a smaller `tol` then |
| `raise_on_non_convergence` | Raise an error if the solver does not converge | `True` | With `False` the last iterate is returned with `converged=False` |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.MultinomialLogit
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.MultinomialLogitOptions

::: econometricsmodels.MultinomialLogitResults
