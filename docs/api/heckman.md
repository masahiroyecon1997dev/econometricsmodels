# Heckman: options and results

**Heckman**: [Usage](../usage/heckman.md) · **Options and results** · [Definitions](../methods/heckman.md)

`Heckman` estimates a sample selection model (Tobit type II) with Heckman's two-step estimator. Besides `data`, `y` and `x`, its constructor takes `selected`, the selection indicator, and `x_select`, the explanatory variables of the selection equation. Its coefficient-level results (`params`, `std_errors`, `test_stats`, `p_values`, `conf_int`) are dictionaries nested by equation (`"outcome"`, `"selection"`, `"auxiliary"`), then by coefficient name, and `cov_params` is nested the same way on both sides. Its results also have `sigma`, `rho`, a test of no selection bias, `predict()` and `augment()` with a `target`, a classification table of the selection equation (`pred_table()`), and marginal effects (`marginal_effects()` and `marginal_effects_cov()`, the covariance matrix of the effects).

The model, the estimator, the `cov_type` options (`classical`, `hc0`, `hc1`, `cluster`), the tests, the three prediction `target` values and the marginal effects are defined in [Definitions: Heckman](../methods/heckman.md).

## Options at a glance

Pass a `HeckmanOptions` as `options=`.

| Option | Purpose | Default | Notes |
|---|---|---|---|
| `estimator` | Estimation method | `"two_step"` | The only value available |
| `cov_type` | Standard error type: `"classical"`, `"hc0"`, `"hc1"`, `"cluster"` | `"classical"` | All account for both steps. `"cluster"` needs `cluster` |
| `include_intercept` | Add a constant column (`const`) to both equations | `True` | |
| `cluster` | Column that defines the clusters | `None` | Only with `cov_type="cluster"`. It must have no nulls on any row |
| `solver` | Solver of the selection probit: `"newton"`, `"bfgs"` or `"lbfgs"` | `"newton"` | See [Solvers and convergence](../methods/logit.md#solvers-and-convergence) |
| `max_iter` | Iteration limit of the selection probit, 1 to 10,000 | `35` | |
| `tol` | Convergence tolerance of the selection probit | `1e-6` for `"newton"`, `1e-8` for the others | The meaning depends on the solver; see [Solvers and convergence](../methods/logit.md#solvers-and-convergence) |
| `raise_on_non_convergence` | Raise an error if the selection probit does not converge | `True` | With `False` the second step uses the last iterate and the result has `converged=False` (the second step can still fail, for example when the selection equation is separated) |
| `confidence_level` | Level of `conf_int`, in (0, 1) | `0.95` | |

The fields of the results are listed by purpose at the top of the results class below.

::: econometricsmodels.Heckman
    options:
      members:
        - __init__
        - fit

::: econometricsmodels.HeckmanOptions

::: econometricsmodels.HeckmanResults
