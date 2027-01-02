# OrderedProbit: options and results

**OrderedProbit**: [Usage](../usage/ordered_probit.md) · **Options and results** · [Definitions](../methods/ordered_probit.md)

`OrderedProbit` estimates an ordered probit regression model by maximum likelihood. It shares the general API shape with [OLS](ols.md) (`data`/`y`/`x`/`options` constructor, `.fit()`) and the options of [Probit](probit.md) except `include_intercept`: the cutpoints take the place of the intercept. Its results add the cutpoints (`categories`, `cutpoints`, `cutpoint_names`), `predict()` and `augment()` with the probability of every category, a classification table with one row and one column per category (`pred_table()`), marginal effects on the probability of each category (`marginal_effects()` and `marginal_effects_cov()`, the covariance matrix of the effects), and a post-estimation check that the data determine the cutpoints (`cutpoint_identification_check()`, which returns a `CutpointIdentificationResult`: `se_ratio`, `max_se_ratio`, `threshold`, `flagged`, `is_flagged`). Its options and results have the same fields as those of [OrderedLogit](ordered_logit.md).

The model, the estimator, the `cov_type` options (`classical`, `opg`, `hc0`, `hc1`, `cluster`), the solvers, separation, the z tests, the likelihood-ratio test, the predictions and the marginal effects are defined in [Definitions: OrderedProbit](../methods/ordered_probit.md).

## Options at a glance

Pass an `OrderedProbitOptions` as `options=`.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `cov_type` | Standard error type: `"classical"`, `"opg"`, `"hc0"`, `"hc1"`, `"cluster"` | `"classical"` | `"cluster"` needs `cluster`. `"hc1"` and `"cluster"` count the slope coefficients and the cutpoints in their small-sample factors |
| `cluster` | Column that defines the clusters | `None` | Only with `cov_type="cluster"`. There must be more clusters than slope coefficients |
| `solver` | `"newton"`, `"bfgs"` or `"lbfgs"` | `"newton"` | In the verification scenarios, `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `2e-7` in relative terms; see [Solvers and convergence](../methods/ordered_probit.md#solvers-and-convergence) |
| `max_iter` | Iteration limit, 1 to 10,000 | `35` | |
| `tol` | Convergence tolerance on the gradient | `1e-6` for `"newton"`, `1e-8` for the others | The meaning depends on the solver; see the docstring. A stop more than 0.01 standard errors [from the maximum](../methods/logit.md#solvers-and-convergence) counts as not converged (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`); pass a smaller `tol` then |
| `raise_on_non_convergence` | Raise an error if the solver does not converge | `True` | With `False` the last iterate is returned with `converged=False` |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.OrderedProbit
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.OrderedProbitOptions

::: econometricsmodels.OrderedProbitResults
