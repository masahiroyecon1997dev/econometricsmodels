# Tobit: options and results

**Tobit**: [Usage](../usage/tobit.md) · **Options and results** · [Definitions](../methods/tobit.md)

`Tobit` estimates a censored normal regression model by maximum likelihood. It shares the general API shape with [OLS](ols.md) (`data`/`y`/`x`/`options` constructor, `.fit()`). Its results provide `predict()` and `augment()`, as OLS results do, and add `marginal_effects()`, `marginal_effects_cov()` and `censoring_fit_check()`. The tests of individual parameters are z tests (the overall Wald test is chi-squared), and `sigma` is reported as an estimated parameter (`param_names` is `["const", <x…>, "sigma"]`).

`TobitOptions.lower` (default `0.0`) and `upper` (default `None`) set the censoring bounds; `None` means that side is not censored. For a right-censored-only model pass `lower=None` explicitly. The likelihood, the bounds the data must satisfy, the Wald overall test, the four prediction `target` values and the censoring fit check are defined in [Definitions: Tobit](../methods/tobit.md).

## Options at a glance

Pass a `TobitOptions` as `options=`.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `lower` | Lower censoring bound | `0.0` | `None` means not censored from below |
| `upper` | Upper censoring bound | `None` | `None` means not censored from above; at least one bound must be set |
| `cov_type` | Standard error type: `"classical"`, `"opg"`, `"hc0"`, `"hc1"`, `"cluster"` | `"classical"` | `"cluster"` needs `cluster` |
| `cluster` | Column that defines the clusters | `None` | Only with `cov_type="cluster"` |
| `solver` | `"newton"`, `"bfgs"` or `"lbfgs"` | `"newton"` | In the verification scenarios, `"bfgs"` and `"lbfgs"` agree with `"newton"` to about `2e-7` in relative terms; see [Solvers and convergence](../methods/logit.md#solvers-and-convergence) |
| `max_iter` | Iteration limit, 1 to 10,000 | `35` | |
| `tol` | Convergence tolerance on the gradient | `1e-6` for `"newton"`, `1e-8` for the others | The meaning depends on the solver; see the docstring. A stop more than 0.01 standard errors [from the maximum](../methods/logit.md#solvers-and-convergence) counts as not converged (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`); pass a smaller `tol` then |
| `raise_on_non_convergence` | Raise an error if the solver does not converge | `True` | With `False` the last iterate is returned with `converged=False` |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |
| `include_intercept` | Add a constant column (`const`) | `True` | |

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.Tobit
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.TobitOptions

::: econometricsmodels.TobitResults
