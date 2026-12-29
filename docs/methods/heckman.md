# Heckman: definitions

**Heckman**: [Usage](../usage/heckman.md) · [Options and results](../api/heckman.md) · **Definitions**

This page defines what `Heckman` computes: the two-step estimator, the covariance estimators behind `cov_type`, the test distributions, the tests, the three prediction targets and the marginal effects. For the arguments and return values see the [Heckman API reference](../api/heckman.md).

## Model and estimator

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

with \(\lambda\) the inverse Mills ratio, \(\phi\) the standard normal density and \(\Phi\) its CDF. Least squares of \(y\) on \(x\) alone omits the second term. Heckman's two-step estimator adds an estimate of this term to the regression:

1. A [probit](probit.md) of \(s\) on \(z\), using all \(n\) rows, gives \(\hat\gamma\).
2. With \(\lambda_i = \lambda(z_i'\hat\gamma)\) on the \(n_1\) selected rows, least squares of \(y\) on \(w_i = (x_i, \lambda_i)\) gives \(b = (\hat\beta, \hat\beta_\lambda)\). The coefficient \(\hat\beta_\lambda\), reported as `inverse_mills_ratio`, estimates \(\rho\sigma\).

With \(e_i\) the residuals of the second step and \(\delta_i = \lambda_i(\lambda_i + z_i'\hat\gamma)\), which lies between 0 and 1,

\[
\hat\sigma^2 = \frac{e'e}{n_1} + \hat\beta_\lambda^2\,\frac{1}{n_1}\sum_{i} \delta_i, \qquad
\hat\rho = \frac{\hat\beta_\lambda}{\hat\sigma}
\]

reported as `sigma` and `rho`. The two-step estimator gives no standard error for them.

### `rho` outside `[-1, 1]`

\(\hat\rho\) is not restricted by the construction above and can exceed 1 in absolute value. It is then set to \(\pm 1\) (the sign of \(\hat\beta_\lambda\)) and \(\hat\sigma\) to \(|\hat\beta_\lambda|\), so that \(\hat\beta_\lambda = \hat\rho\hat\sigma\) still holds, and `rho_truncated` is `True`. The coefficients do not change. The `"classical"` covariance below uses the adjusted values, which keeps the variance \(\hat\sigma^2 - \hat\beta_\lambda^2\delta_i\) of every selected observation non-negative.

### Exclusion restriction

`x_select` needs at least one column that is not in `x` (the constant does not count); otherwise `fit()` raises `EXCLUSION_RESTRICTION_MISSING`. Without it, \(\beta\) is identified only through the nonlinearity of \(\lambda\), which is close to linear over much of its range, so that \(\lambda_i\) is nearly collinear with \(x_i\). The check compares column names only. It does not verify that the additional column affects selection, or that it has no effect of its own on the outcome.

### The selection probit

The first step is the maximum-likelihood probit of [Probit](probit.md), with the solvers and the meaning of `solver`, `max_iter`, `tol` and `raise_on_non_convergence` described in [Solvers and convergence](logit.md#solvers-and-convergence), and the [separation](logit.md#separation) check of Logit and Probit. `converged` and `n_iter` report the outcome of this step. With `raise_on_non_convergence=False` the second step uses the last iterate, and it can still fail, for example when separation makes \(\lambda_i\) collinear with the constant.

### What `fit()` rejects

`fit()` raises an error if:

- a value of `selected` is neither 0 nor 1 (`OUTCOME_NOT_BINARY`), or all values are the same (`SELECTION_INDICATOR_CONSTANT`);
- `y` or a column of `x` is null on a selected row (`COLUMN_NULL_ON_SELECTED_ROWS`), `y` is not null on a row that is not selected (`COLUMN_NOT_NULL_ON_UNSELECTED_ROWS`), or `selected`, `x_select` or `cluster` has a null;
- the number of selected rows is not larger than the number of columns of the second step (\(x\) and \(\lambda\));
- with an intercept, `y` has the same value on every selected row (`OUTCOME_CONSTANT`);
- the second step fits the selected rows exactly (`PERFECT_FIT`);
- the columns of `x_select` are collinear over all rows, or those of \((x, \lambda)\) over the selected rows (`DESIGN_MATRIX_SINGULAR`; see also [near-singular matrices](../guide/validation.md#near-singular-matrices)).

An error raised while one of the two equations is checked or estimated says which in the exception's `e.params["stage"]`: `SELECTION_EQUATION` or `OUTCOME_EQUATION`. Errors about an input column, such as a value of `selected` other than 0 and 1, have no `stage` and name the column and the argument instead.

## Covariance of the coefficients: `cov_type`

The coefficients are ordered \((\beta, \gamma, \beta_\lambda)\) by equation: `"outcome"`, `"selection"` and `"auxiliary"`. `cov_params` covers all of them, including the covariances between the two equations. All types account for \(\gamma\) being estimated in the first step. The least squares standard errors of the second step are not offered, because they are wrong when \(\rho \neq 0\).

Write \(W\) and \(Z\) for the matrices of the rows \(w_i'\) and \(z_i'\) over the selected rows, \(\Delta = \operatorname{diag}(\delta_i)\), and \(V_\gamma\) for the inverse of the observed information matrix of the probit (computed over all rows).

### `"classical"`

Heckman's analytical correction, which relies on the model, including the joint normality and homoskedasticity of the errors:

\[
\hat V_b = \hat\sigma^2 (W'W)^{-1}
\Big[ W'(I - \hat\rho^2\Delta)W + \hat\rho^2\, (W'\Delta Z)\, V_\gamma\, (Z'\Delta W) \Big] (W'W)^{-1}
\]

The first term in the brackets is the heteroskedasticity caused by selection, the second the estimation error of \(\hat\gamma\). The covariance of \(\hat\gamma\) is \(V_\gamma\), and

\[
\widehat{\operatorname{Cov}}(b, \hat\gamma) = \hat\beta_\lambda\, (W'W)^{-1} (W'\Delta Z)\, V_\gamma
\]

### `"hc0"`, `"hc1"`, `"cluster"`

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

`"cluster"` needs at least two clusters and more clusters than slope coefficients of the outcome equation. `"opg"`, `"hc2"`, `"hc3"` and `"hac"` are not available.

## Test distributions and confidence intervals

Every `cov_type` uses the standard normal distribution (`stat_dist` is `"normal"`, `stat_df` is `None`): the justification of the two-step estimator is asymptotic.

## Tests and fit statistics

**Test of no selection bias.** \(H_0: \rho = 0\), equivalently \(\beta_\lambda = 0\), is tested with the z statistic of the inverse Mills ratio,

\[
z = \hat\beta_\lambda \big/ \widehat{\operatorname{se}}(\hat\beta_\lambda)
\]

with the standard error of the chosen `cov_type` (`selection_bias_statistic`, `selection_bias_p_value`, two-sided).

**Overall test.** A Wald test that all \(q\) slope coefficients of the outcome equation are zero, with \(\hat\beta_s\) those coefficients and \(\hat\Sigma_s\) the corresponding block of the covariance matrix:

\[
\hat\beta_s' \hat\Sigma_s^{-1} \hat\beta_s \sim \chi^2(q)
\]

reported as `wald_statistic`, `wald_p_value` and `wald_df`. It follows `cov_type`. The intercept, \(\beta_\lambda\) and the selection equation are not part of it.

**Sample and model size.** `n_obs` is \(n\), `n_selected` is \(n_1\) and `df_model` is \(q\). The two-step estimator has no likelihood, so `log_likelihood`, `aic` and `bic` are `None`. `df_resid` is `None` too: the two steps use different numbers of rows and coefficients. No R² is reported.

## Predictions and marginal effects: `target`

`predict()` and `marginal_effects()` take a `target`. Write \(\eta_i = z_i'\hat\gamma\).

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

Standard errors use the delta method, \(J \hat V J'\), with \(\hat V\) the covariance matrix of \((\hat\beta, \hat\gamma, \hat\beta_\lambda)\) under the fit's `cov_type`, including the covariances between the equations. `marginal_effects_cov()` returns the full matrix.

## Classification table of the selection equation

`pred_table(threshold=0.5)` counts the rows of the training data, selected or not, by actual and predicted selection. A row is predicted as selected when \(\Phi(\eta_i)\) exceeds `threshold`.

## Reference

Heckman, J. J. (1979). Sample selection bias as a specification error. *Econometrica*, 47(1), 153-161.
