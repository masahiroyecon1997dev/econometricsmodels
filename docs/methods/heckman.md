# Heckman: definitions

**Heckman**: [Usage](../usage/heckman.md) · [Options and results](../api/heckman.md) · **Definitions**

This page defines what `Heckman` computes: the two estimators (two-step and maximum likelihood), the covariance estimators behind `cov_type`, the test distributions, the tests, the three prediction targets and the marginal effects. For the arguments and return values see the [Heckman API reference](../api/heckman.md).

## Model

The selection indicator \(s_i\) and the outcome \(y_i\) follow

\[
s_i = 1\big(z_i'\gamma + u_i > 0\big), \qquad
y_i = x_i'\beta + \varepsilon_i \quad \text{(observed only when } s_i = 1\text{)}
\]

where the errors \((u_i, \varepsilon_i)\) are independent of \((x_i, z_i)\) and across observations (across clusters with `"cluster"`), and bivariate normal with mean zero, \(\operatorname{Var}(u_i) = 1\), \(\operatorname{Var}(\varepsilon_i) = \sigma^2\) and correlation \(\rho\). The row \(x_i'\) holds the columns of `x` and \(z_i'\) those of `x_select`, each with a constant if `include_intercept=True`. Among the selected rows,

\[
E[y_i \mid x_i, z_i, s_i = 1] = x_i'\beta + \rho\sigma\,\lambda(z_i'\gamma), \qquad
\lambda(a) = \frac{\phi(a)}{\Phi(a)}
\]

with \(\lambda\) the inverse Mills ratio, \(\phi\) the standard normal density and \(\Phi\) its CDF. Least squares of \(y\) on \(x\) alone omits the second term. `HeckmanOptions.estimator` chooses between two ways of estimating the model.

## Two-step estimator

With `estimator="two_step"` (the default), an estimate of this term is added to the regression:

1. A [probit](probit.md) of \(s\) on \(z\), using all \(n\) rows, gives \(\hat\gamma\).
2. With \(\lambda_i = \lambda(z_i'\hat\gamma)\) on the \(n_1\) selected rows, least squares of \(y\) on \(w_i = (x_i, \lambda_i)\) gives \(b = (\hat\beta, \hat\beta_\lambda)\). The coefficient \(\hat\beta_\lambda\), reported as `inverse_mills_ratio`, estimates \(\rho\sigma\).

With \(e_i\) the residuals of the second step and \(\delta_i = \lambda_i(\lambda_i + z_i'\hat\gamma)\), which lies between 0 and 1,

\[
\hat\sigma^2 = \frac{e'e}{n_1} + \hat\beta_\lambda^2\,\frac{1}{n_1}\sum_{i} \delta_i, \qquad
\hat\rho = \frac{\hat\beta_\lambda}{\hat\sigma}
\]

reported as `sigma` and `rho`. The two-step estimator gives no standard error for them. Its coefficients are ordered \((\beta, \gamma, \beta_\lambda)\), by equation: `"outcome"`, `"selection"` and `"auxiliary"`.

### `rho` outside `[-1, 1]`

\(\hat\rho\) is not restricted by the construction above and can exceed 1 in absolute value. It is then set to \(\pm 1\) (the sign of \(\hat\beta_\lambda\)) and \(\hat\sigma\) to \(|\hat\beta_\lambda|\), so that \(\hat\beta_\lambda = \hat\rho\hat\sigma\) still holds, and `rho_truncated` is `True`. The coefficients do not change. The `"classical"` covariance below uses the adjusted values, which keeps the variance \(\hat\sigma^2 - \hat\beta_\lambda^2\delta_i\) of every selected observation non-negative.

### The selection probit

The first step is the maximum-likelihood probit of [Probit](probit.md), with the solvers and the meaning of `solver`, `max_iter`, `tol` and `raise_on_non_convergence` described in [Solvers and convergence](logit.md#solvers-and-convergence), and the [separation](logit.md#separation) check of Logit and Probit. `converged` and `n_iter` report the outcome of this step, and the [distance to the maximum](logit.md#solvers-and-convergence) is that of the selection probit only. With `raise_on_non_convergence=False` the second step uses the last iterate, and it can still fail, for example when separation makes \(\lambda_i\) collinear with the constant.

## Maximum likelihood estimator

With `estimator="mle"`, \((\beta, \gamma, \rho, \sigma)\) are estimated together by maximizing the log-likelihood of the two equations. Writing \(v_i = (y_i - x_i'\beta)/\sigma\),

\[
\ln L = \sum_{i:\,s_i = 0} \ln \Phi(-z_i'\gamma)
      + \sum_{i:\,s_i = 1} \Big[ \ln \phi(v_i) - \ln \sigma
      + \ln \Phi\Big(\frac{z_i'\gamma + \rho\, v_i}{\sqrt{1 - \rho^2}}\Big) \Big]
\]

The coefficients are ordered \((\beta, \gamma, \rho, \sigma)\): `params["auxiliary"]` holds `"rho"` and `"sigma"`, which have standard errors like the other coefficients.

The optimizer works with \(\operatorname{atanh}\rho\) and \(\ln\sigma\), so that every step stays in the valid range, and starts from the two-step estimates (with \(\hat\rho\) limited to \([-0.99, 0.99]\)). `solver`, `max_iter`, `tol` and `raise_on_non_convergence` apply to this optimization; the two-step starting values are computed with default settings. The solvers are described in [Solvers and convergence](logit.md#solvers-and-convergence). The gradient that `tol` applies to is taken in an internal parameterization: the outcome is divided by a power of two close to its standard deviation, the columns of each equation are standardized and orthogonalized, and \(\rho\) and \(\sigma\) enter as \(\operatorname{atanh}\rho\) and \(\ln\sigma\). The selection equation is checked for [separation](logit.md#separation) before the optimization. `converged` and `n_iter` report the joint optimization, and the [distance to the maximum](logit.md#solvers-and-convergence) is that of the joint likelihood; a stop at a point that is not a maximum is reported as `NOT_CONVERGED`.

### Saddle points

The log-likelihood is not concave, and its gradient is also zero at a saddle point. A result is therefore accepted only if the Hessian at it is negative definite, as at a maximum; otherwise it counts as non-convergence. With `"newton"`, if the first run does not end at a maximum with \(\rho\) inside \((-1, 1)\) (it stops at a saddle point, runs to \(\pm 1\) as described below, does not converge or fails), a second run starts from the same values and modifies the Hessian wherever it is not negative definite, so that every step goes uphill. Its result is used if it is such a maximum, or if the first run stopped at a saddle point; otherwise the result of the first run is used. `n_iter` is that of the run whose result is used. There is no second run when the selection equation is separated.

### `rho` running to -1 or 1

In some samples the optimizer, started from the two-step estimates, finds the likelihood still increasing as \(\rho\) approaches \(\pm 1\). This is not rare in small samples with strongly correlated errors. If the final point has \(|\operatorname{atanh}\hat\rho| > 8\) (that is, \(|\hat\rho| > 0.9999998\)), `fit()` raises `SELECTION_CORRELATION_AT_BOUND`, whether or not the solver reported convergence. With `raise_on_non_convergence=False` it returns the point with `converged=False`, unless the covariance matrix cannot be computed there, in which case the same error is raised.

The error describes where the optimizer went from the starting values. It does not prove that there is no maximum inside the range: there can be a local maximum inside the range that another `solver` reaches (see [More than one maximum](#more-than-one-maximum)). On the way to the bound a solver can also stop with `NOT_CONVERGED` or, with `"bfgs"` and `"lbfgs"`, with `LINE_SEARCH_FAILED`.

### More than one maximum

The log-likelihood can have more than one local maximum in small samples, and it can be higher near \(\rho = \pm 1\) than at the maximum inside the range. `fit()` returns the maximum that the chosen `solver` reaches from the two-step estimates. It is not guaranteed to be the global one, and different solvers can end at different points. Such samples become rare as the sample size grows. An estimate of \(\rho\) close to \(\pm 1\), or one that is far from the two-step estimate, is a reason for caution, but even when neither applies, the likelihood can be higher elsewhere.

## Exclusion restriction

`x_select` needs at least one column that is not in `x` (the constant does not count); otherwise `fit()` raises `EXCLUSION_RESTRICTION_MISSING`. Without it, \(\beta\) is identified only through the nonlinearity of \(\lambda\), which is close to linear over much of its range, so that \(\lambda_i\) is nearly collinear with \(x_i\). The check compares column names only. It does not verify that the additional column affects selection, or that it has no effect of its own on the outcome.

## What `fit()` rejects

`fit()` raises an error if:

- a value of `selected` is neither 0 nor 1 (`OUTCOME_NOT_BINARY`), or all values are the same (`SELECTION_INDICATOR_CONSTANT`);
- `y` or a column of `x` is null on a selected row (`COLUMN_NULL_ON_SELECTED_ROWS`), `y` is not null on a row that is not selected (`COLUMN_NOT_NULL_ON_UNSELECTED_ROWS`), or `selected`, `x_select` or `cluster` has a null;
- the number of selected rows is not larger than the number of columns of the second step (\(x\) and \(\lambda\));
- with an intercept, `y` has the same value on every selected row (`OUTCOME_CONSTANT`);
- the second step fits the selected rows exactly (`PERFECT_FIT`);
- the columns of `x_select` are collinear over all rows, or those of \((x, \lambda)\) over the selected rows (`DESIGN_MATRIX_SINGULAR`; see also [near-singular matrices](../guide/validation.md#near-singular-matrices)).

The checks on the second step apply to `"mle"` too, because it starts from the two-step estimates. With `"mle"`, `fit()` also raises an error if the number of rows is not larger than the number of parameters, and if `rho` runs to \(\pm 1\) (above). Errors from the joint optimization, such as non-convergence or `rho` at the bound, have no `stage`.

An error raised while one of the two equations is checked or estimated says which in the exception's `e.params["stage"]`: `SELECTION_EQUATION` or `OUTCOME_EQUATION`. Errors about an input column, such as a value of `selected` other than 0 and 1, have no `stage` and name the column and the argument instead.

## Covariance of the coefficients: `cov_type`

`cov_params` covers all coefficients, including the covariances between the two equations.

| `cov_type` | `"two_step"` | `"mle"` |
|---|---|---|
| `"classical"` (default) | Heckman's analytical correction | Inverse of the observed information |
| `"opg"` | not available | Inverse of the outer product of the scores |
| `"hc0"`, `"hc1"` | Sandwich over the moment conditions of both steps | Sandwich of the likelihood |
| `"cluster"` | Same, with the scores summed by cluster | Same, with the scores summed by cluster |

`"hc2"`, `"hc3"` and `"hac"` are not available. `"cluster"` needs at least two clusters and more clusters than slope coefficients of the outcome equation.

### Covariance of the two-step estimator

All types account for \(\gamma\) being estimated in the first step. The least squares standard errors of the second step are not offered, because they are wrong when \(\rho \neq 0\).

Write \(W\) and \(Z\) for the matrices of the rows \(w_i'\) and \(z_i'\) over the selected rows, \(\Delta = \operatorname{diag}(\delta_i)\), and \(V_\gamma\) for the inverse of the observed information matrix of the probit (computed over all rows).

#### `"classical"`

Heckman's analytical correction, which relies on the model, including the joint normality and homoskedasticity of the errors:

\[
\hat V_b = \hat\sigma^2 (W'W)^{-1}
\Big[ W'(I - \hat\rho^2\Delta)W + \hat\rho^2\, (W'\Delta Z)\, V_\gamma\, (Z'\Delta W) \Big] (W'W)^{-1}
\]

The first term in the brackets is the heteroskedasticity caused by selection, the second the estimation error of \(\hat\gamma\). The covariance of \(\hat\gamma\) is \(V_\gamma\), and

\[
\widehat{\operatorname{Cov}}(b, \hat\gamma) = \hat\beta_\lambda\, (W'W)^{-1} (W'\Delta Z)\, V_\gamma
\]

#### `"hc0"`, `"hc1"`, `"cluster"`

A sandwich estimator of both steps taken as one system of moment conditions. For each of the \(n\) rows,

\[
g_i(\theta) = \begin{pmatrix} r_i(\gamma)\, z_i \\ s_i\, w_i(\gamma)\,\big(y_i - w_i(\gamma)'b\big) \end{pmatrix}, \qquad \theta = (\gamma, b)
\]

where the first block is the score of the probit (\(r_i = a_i\,\phi(a_i z_i'\gamma)/\Phi(a_i z_i'\gamma)\) with \(a_i = 2s_i - 1\)) and the second the normal equations of the second step. Then

\[
\hat V_\theta = A^{-1} B\, A^{-1\prime}, \qquad A = \sum_i \frac{\partial g_i}{\partial \theta'}, \qquad B = \sum_i g_i g_i'
\]

\(A\) is the exact derivative of the moment conditions at the estimates. Its block of the second step with respect to \(\gamma\) is \(\hat\beta_\lambda W'\Delta Z\) minus a term that contains the residuals (the derivative of the regressor \(\lambda_i\), multiplied by \(e_i\)). That term has expectation zero under the model. It is nevertheless kept, so that the sandwich estimator does not rely on the model for it to vanish.

| `cov_type` | Definition |
|---|---|
| `"hc0"` | \(\hat V_\theta\) |
| `"hc1"` | \(\hat V_\theta \cdot \dfrac{n}{n - p}\) |
| `"cluster"` | \(B = \sum_{c} \big(\sum_{i \in c} g_i\big)\big(\sum_{i \in c} g_i\big)'\) over the clusters \(c\), and \(\hat V_\theta \cdot \dfrac{G}{G-1}\cdot\dfrac{n-1}{n-p}\) |

Here \(n\) counts all rows, selected or not, \(p\) counts all parameters of both equations, including \(\beta_\lambda\), and \(G\) is the number of clusters, formed over all rows. One factor multiplies the whole matrix. Two consequences:

- The `"hc0"` standard errors of the selection equation equal those of [Probit](probit.md) on the same data. With `"hc1"` and `"cluster"` they differ slightly, because the factor counts the parameters of both equations.
- The small-sample factor of the outcome equation is close to 1 when \(n\) is large, even if few rows are selected.

### Covariance of the maximum likelihood estimator

Write \(\ell_i\) for the log-likelihood of row \(i\), \(\theta = (\beta, \gamma, \rho, \sigma)\), \(\psi_i = \partial \ell_i / \partial \theta\) and \(H = \sum_i \partial^2 \ell_i / \partial\theta\,\partial\theta'\), all at the estimates.

| `cov_type` | Definition |
|---|---|
| `"classical"` | \((-H)^{-1}\) |
| `"opg"` | \(\big(\sum_i \psi_i \psi_i'\big)^{-1}\) |
| `"hc0"` | \((-H)^{-1} \big(\sum_i \psi_i \psi_i'\big) (-H)^{-1}\) |
| `"hc1"` | `"hc0"` times \(\dfrac{n}{n - p}\) |
| `"cluster"` | \((-H)^{-1} \big(\sum_c \Psi_c \Psi_c'\big) (-H)^{-1} \cdot \dfrac{G}{G-1}\cdot\dfrac{n-1}{n-p}\), with \(\Psi_c = \sum_{i \in c} \psi_i\) |

Here \(n\) counts all rows, \(p\) counts all parameters, including \(\rho\) and \(\sigma\), and \(G\) is the number of clusters.

## Test distributions and confidence intervals

Every `cov_type` and both estimators use the standard normal distribution (`stat_dist` is `"normal"`, `stat_df` is `None`): their justification is asymptotic. The confidence intervals are the estimate plus or minus the normal quantile times the standard error, including those for `rho` and `sigma` in the maximum likelihood estimator, so an interval can reach outside \([-1, 1]\) or below zero.

## Tests and fit statistics

**Test of no selection bias.** \(H_0: \rho = 0\). The result is in `selection_bias_statistic` and `selection_bias_p_value` (two-sided), with the standard error of the chosen `cov_type`.

- Two-step: \(\rho = 0\) is equivalent to \(\beta_\lambda = 0\), tested with \(z = \hat\beta_\lambda \big/ \widehat{\operatorname{se}}(\hat\beta_\lambda)\).
- Maximum likelihood: a Wald test on \(\operatorname{atanh}\rho\), \(z = \operatorname{atanh}\hat\rho \big/ \widehat{\operatorname{se}}(\operatorname{atanh}\hat\rho)\), where \(\widehat{\operatorname{se}}(\operatorname{atanh}\hat\rho) = \widehat{\operatorname{se}}(\hat\rho)/(1 - \hat\rho^2)\). The `"rho"` row of the coefficient table tests the same hypothesis on the scale of \(\rho\), so its p-value differs. A likelihood-ratio test is not reported.

**Overall test.** A Wald test that all \(q\) slope coefficients of the outcome equation are zero, with \(\hat\beta_s\) those coefficients and \(\hat\Sigma_s\) the corresponding block of the covariance matrix:

\[
\hat\beta_s' \hat\Sigma_s^{-1} \hat\beta_s \sim \chi^2(q)
\]

reported as `wald_statistic`, `wald_p_value` and `wald_df`. It follows `cov_type`. The intercept, the auxiliary parameters and the selection equation are not part of it.

**Sample and model size.** `n_obs` is \(n\), `n_selected` is \(n_1\) and `df_model` is \(q\). No R² is reported.

**Likelihood statistics.** Maximum likelihood reports `log_likelihood`, `aic` \(= -2\ln L + 2p\), `bic` \(= -2\ln L + p \ln n\) and `df_resid` \(= n - p\). The two-step estimator has no likelihood, so these are `None`; its two steps use different numbers of rows and coefficients, so it has no single `df_resid` either.

## Predictions and marginal effects: `target`

`predict()` and `marginal_effects()` take a `target`. Write \(\eta_i = z_i'\hat\gamma\). For maximum likelihood, \(\hat\beta_\lambda\) below stands for \(\hat\rho\hat\sigma\).

| `target` | Quantity | Expression | Columns used |
|---|---|---|---|
| `"expected_latent"` (default) | \(E[y \mid x]\) in the whole population | \(x_i'\hat\beta\) | `x` |
| `"expected_selected"` | \(E[y \mid x, z, s = 1]\) | \(x_i'\hat\beta + \hat\beta_\lambda\,\lambda(\eta_i)\) | `x`, `x_select` |
| `"prob_selected"` | \(P(s = 1 \mid z)\) | \(\Phi(\eta_i)\) | `x_select` |

If `rho` was set to a bound, \(\hat\beta_\lambda = \hat\rho\hat\sigma\) still holds, so the predictions do not depend on the truncation.

On the training data, `predict()` and `augment()` give a value for every row, selected or not, and null only where a column used by the `target` is null. In `new_data` such a null is an error. `augment()` appends the predictions as a column named `"predicted_{target}"`.

### Marginal effects

`marginal_effects()` returns \(\partial\,\text{target}/\partial v\) for each explanatory variable \(v\) (the constant is excluded). Let \(\delta(\eta) = \lambda(\eta)\,(\lambda(\eta) + \eta)\), so that \(\lambda'(\eta) = -\delta(\eta)\), and take \(\beta_v\) or \(\gamma_v\) as zero if \(v\) is not in that equation.

| `target` | Effect of \(v\) | Rows |
|---|---|---|
| `"expected_latent"` | \(\hat\beta_v\) | the columns of `x` |
| `"expected_selected"` | \(\hat\beta_v - \hat\beta_\lambda\,\delta(\eta)\,\hat\gamma_v\) | the columns of `x`, then those only in `x_select` |
| `"prob_selected"` | \(\phi(\eta)\,\hat\gamma_v\) | the columns of `x_select` |

A variable is identified by its column name, so one that is in both equations has a single row in `"expected_selected"`, which adds the direct effect and the effect through selection.

The point of evaluation is chosen by `at`: `"overall"` (the default) averages the effect over all rows, selected or not, and `"mean"` and `"median"` evaluate it at the mean or median of the columns of `x_select`, taken over all rows. The values of `x` do not enter any of the effects, so missing values of `x` on rows that are not selected do not matter. Every column is treated as continuous, including 0/1 columns.

Standard errors use the delta method, \(J \hat V J'\), with \(\hat V\) the covariance matrix of the coefficients under the fit's `cov_type`, including the covariances between the equations. `marginal_effects_cov()` returns the full matrix.

## Classification table of the selection equation

`pred_table(threshold=0.5)` counts the rows of the training data, selected or not, by actual and predicted selection. A row is predicted as selected when \(\Phi(\eta_i)\) exceeds `threshold`.

## Reference

Heckman, J. J. (1979). Sample selection bias as a specification error. *Econometrica*, 47(1), 153-161.
