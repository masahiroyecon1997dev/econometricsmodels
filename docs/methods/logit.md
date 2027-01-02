# Logit: definitions

**Logit**: [Usage](../usage/logit.md) · [Options and results](../api/logit.md) · **Definitions**

This page defines what `Logit` computes: the estimator, the covariance estimators behind `cov_type`, the test distributions, the fit statistics, marginal effects and predictions. For the arguments and return values see the [Logit API reference](../api/logit.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md). [Probit](probit.md) differs only in the link function.

## Model and estimator

The dependent variable \(y_i\) is coded 0 or 1 (anything else raises an error), and

\[
P(y_i = 1 \mid x_i) = \Lambda(x_i'\theta) = \frac{1}{1 + e^{-x_i'\theta}}
\]

with \(n\) observations and \(k\) coefficients \(\theta\). \(X\) holds the columns listed in `x`; with `include_intercept=True` (the default) a constant column named `const` is added in front of them. The estimate \(\hat\theta\) maximizes the log-likelihood

\[
\ell(\theta) = \sum_i \big[\, y_i\, x_i'\theta - \ln\big(1 + e^{x_i'\theta}\big) \big]
\]

with score \(s_i = (y_i - p_i)\,x_i\) and Hessian \(H = -X'WX\), where \(p_i = \Lambda(x_i'\hat\theta)\) and \(W = \mathrm{diag}\big(p_i(1-p_i)\big)\). The log-likelihood is globally concave, and strictly concave when the columns of \(X\) are not perfectly collinear, so a maximum is unique if it exists; under separation (below) it does not exist. A design with perfectly collinear columns raises an error instead of being estimated on a reduced set of columns (see [Validation and errors](../guide/validation.md)).

### Solvers and convergence

`solver` selects the algorithm: `"newton"` (default, Newton-Raphson), `"bfgs"` or `"lbfgs"`. All three target the same maximum-likelihood estimate; they differ in the cost of an iteration and in how they behave on ill-conditioned problems. The optimization is run on standardized columns and the results are transformed back, so the scale of the regressors does not affect convergence.

`tol` is a threshold on the gradient norm. The gradient is that of the log-likelihood with respect to the coefficients of the standardized columns (with an intercept, each column is centered and divided by its standard deviation). For `"newton"` it applies to the total gradient; for `"bfgs"` and `"lbfgs"` it applies to the total gradient divided by `n`. The default depends on the solver (`1e-6` for `"newton"`, `1e-8` for the others), and an explicit `tol` is used as given. When the solver has not converged after `max_iter` iterations, `fit()` raises an error unless `raise_on_non_convergence=False`, in which case the last iterate is returned with `converged=False`. A stop that meets `tol` but is far from the maximum also counts as not converged (see "Distance to the maximum" below). `n_iter` is the number of iterations used.

**How close the solvers stop to the exact maximum.** Every solver stops at a convergence criterion, so none of them returns the exact maximum. `"newton"` converges quadratically, so its gradient is usually far below `tol` when it stops, but on ill-conditioned problems (for example near separation) its default `tol` can still leave it off by about `1e-6` in relative terms.

`"bfgs"` and `"lbfgs"` stop when the gradient criterion is met, when the line search can make no further progress near the target, or when the log-likelihood no longer changes within floating-point precision. Their estimate is then off by about the Newton step \(H^{-1}g\) at the stopping point, where \(g\) and \(H\) are the gradient and the Hessian of the log-likelihood in the standardized parameterization.

In the [verification scenarios](../guide/verification.md) their coefficients and standard errors agree with those of `"newton"` to about `2e-7` in relative terms (about `2e-6` near separation), which is far smaller than the standard error of a typical coefficient. A smaller `tol` often brings them closer, but not always, because of the last stopping rule; use `"newton"`, with a smaller `tol` on ill-conditioned problems, when the closest agreement is needed.

**Distance to the maximum.** The same `tol` can leave the estimate close to the maximum or far from it, depending on the number of observations and the curvature of the log-likelihood. Therefore, after a solver stops by one of the rules above, `fit()` also computes the Newton decrement at the stopping point,

\[
d = \sqrt{g' (-H)^{-1} g},
\]

where \(g\) and \(H\) are the gradient and the Hessian of the log-likelihood. \(d\) is measured in classical standard errors, whatever `cov_type` is: near the maximum, each coefficient differs from its maximum-likelihood estimate by at most \(d\) times its classical standard error (robust or cluster standard errors can be smaller, and in their units the difference can be larger). Because the unit is a standard error, the limit on \(d\) has the same meaning whatever the number of observations and the `solver`, and rescaling a column does not change \(d\).

If \(d > 0.01\), the fit counts as not converged: `fit()` raises an error (`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`), or returns `converged=False` with `raise_on_non_convergence=False`. If you get this error, pass a smaller `tol` or leave it at the default; increasing `max_iter` does not help. If \(-H\) is not positive definite in floating-point arithmetic, or \(d > 0.01\) and \(H\) is numerically singular, \(d\) is not meaningful, and the error is that of a singular matrix (`MATRIX_NEAR_SINGULAR`) instead. The check runs after the [separation](#separation) check, so separated data are still reported as separated. With the default `tol`, \(d\) is normally far below the limit.

### Separation

If some combination of the regressors perfectly predicts the outcome, for all observations (complete separation) or for a subset (quasi-complete separation, for example a dummy variable that equals 1 only when \(y = 1\)), no finite maximum-likelihood estimate exists and the coefficients would diverge. This is checked after the optimizer converges, by a linear program, whatever the sample size, and detected separation raises an error (`SEPARATION_DETECTED`). With `raise_on_non_convergence=False`, detected separation does not raise: the result is returned with `converged=False` instead. A \(y\) that has the same value in every row is not treated as separation: with an intercept it is rejected before the optimizer runs as a `ValidationError` (`OUTCOME_CONSTANT`), also with `raise_on_non_convergence=False`, and without an intercept it is estimated. The linear program is solved in floating point, so it decides up to numerical tolerances: data extremely close to separation are reported as separated even though a finite estimate exists. Data that are close to separation but outside these tolerances have a finite estimate and are not rejected by the separation check. Their standard errors can still be very large, and the optimizer may need more iterations than usual: `"bfgs"` in particular can stop with `NOT_CONVERGED` at the default `max_iter` (35); if it does, increase `max_iter` or use `"newton"`.

## Covariance of the coefficients: `cov_type`

Let \(s_i\) be the score of observation \(i\) and \(H\) the Hessian of \(\ell\), both at \(\hat\theta\). Standard errors are the square roots of the diagonal of the covariance matrix, and the covariance matrix of the coefficients is available as `cov_params` on the results.

| `cov_type` | Covariance |
|---|---|
| `"classical"` (default) | \(-H^{-1}\) (observed information) |
| `"opg"` | \(\big(\sum_i s_i s_i'\big)^{-1}\) (outer product of gradients) |
| `"hc0"` | \(H^{-1}\big(\sum_i s_i s_i'\big)H^{-1}\) |
| `"hc1"` | `"hc0"` multiplied by \(n/(n-k)\) |
| `"cluster"` | \(c\; H^{-1}\big(\sum_g S_g S_g'\big)H^{-1}\), with \(S_g = \sum_{i \in g} s_i\) and \(c = \dfrac{G}{G-1}\cdot\dfrac{n-1}{n-k}\) |

For `"cluster"`, observations are grouped by the column named in `cluster` (\(G\) groups) and the small-sample factor \(c\) is always applied. `fit()` raises an error with fewer than two clusters, and also when there are not more clusters than slope coefficients, because the cluster-robust covariance is then degenerate. HC2, HC3 and HAC are not available: the first two depend on the hat matrix of a linear regression, and HAC is not implemented for maximum-likelihood models.

## Test distributions and confidence intervals

Every `cov_type` uses the **standard normal distribution**. For coefficient \(j\), the z statistic is \(\hat\theta_j / \mathrm{se}(\hat\theta_j)\), the p-value is two-sided, and the confidence interval is \(\hat\theta_j \pm z_{1-\alpha/2}\,\mathrm{se}(\hat\theta_j)\) with \(1-\alpha =\) `confidence_level`. The theory behind maximum likelihood is asymptotic and has no finite-sample degrees of freedom, so `stat_dist` is `"normal"` and `stat_df` is `None`.

## Overall test and fit statistics

Let \(\ell_0\) be the log-likelihood of the model with only an intercept. It has a closed form that does not need a second optimization:

\[
\ell_0 = n_1 \ln\bar y + n_0 \ln(1-\bar y)
\]

where \(n_1\) and \(n_0\) are the numbers of observations with \(y=1\) and \(y=0\), and \(\bar y = n_1/n\). Let \(q = k-1\), which is the number of slope coefficients when the model has an intercept (the case `include_intercept=False` is described below).

\[
\mathrm{LR} = 2(\ell - \ell_0) \sim \chi^2(q), \qquad
R^2_{\mathrm{McFadden}} = 1 - \frac{\ell}{\ell_0}
\]

\[
\mathrm{AIC} = -2\ell + 2k, \qquad \mathrm{BIC} = -2\ell + k \ln n
\]

\(q\) is reported as `lr_df`. The overall test is the likelihood-ratio test whatever `cov_type` is used: it does not follow `cov_type`.

With `include_intercept=False`, \(\ell_0\) is still the log-likelihood of the intercept-only model, and \(q = k-1\) is used all the same (the convention of statsmodels). The intercept-only model is nested in the fitted model only if a linear combination of the columns of `x` is constant, as with one dummy for every level of a categorical variable; the test is then the same as with an intercept. Otherwise the LR statistic can be negative, and the test and the pseudo R-squared are not meaningful. If \(q = 0\) (`include_intercept=False` with a single regressor), `lr_df` is `None` and `lr_p_value` is `NaN`, while `lr_statistic` and `pseudo_r_squared` are still computed.

## Predictions

`predict()` returns the fitted probabilities \(\hat p_i = \Lambda(x_i'\hat\theta)\), not a 0/1 class. Without `new_data` it is evaluated on the estimation data. With `new_data` the frame must contain the columns of `x` (matched by name, in any order); do not include `const`: it is added automatically when the model has an intercept. `augment()` returns the same values as a `"predicted_probability"` column attached to the source data.

`pred_table(threshold=0.5)` is a 2×2 classification table for the estimation data only. The rows are the actual outcome, and the columns count the observations whose predicted probability is above or not above `threshold`. The actual outcome is always the observed 0/1 value, whatever the threshold.

## Marginal effects

`marginal_effects(at=...)` returns \(\partial P(y=1)/\partial x_j\) for each explanatory variable (the constant is excluded), with delta-method standard errors and z statistics. For Logit

\[
\frac{\partial p_i}{\partial x_{ij}} = p_i(1-p_i)\,\hat\theta_j
\]

The point of evaluation is chosen by `at`:

| `at` | Meaning |
|---|---|
| `"overall"` (default) | The average of the effect over all observations (average marginal effects). |
| `"mean"` | The effect at the mean of each explanatory variable. |
| `"median"` | The effect at the median of each explanatory variable. |

The effect is the derivative for every column, including a 0/1 dummy variable; it is not the discrete change from 0 to 1. The standard error is \(\sqrt{J \hat\Sigma J'}\), where \(J\) is the gradient of the effect with respect to \(\theta\) and \(\hat\Sigma\) is the covariance matrix chosen by `cov_type`. The confidence level of `marginal_effects()` is its own argument and need not equal the one used in `fit()`. `marginal_effects_cov()` returns the whole matrix \(J \hat\Sigma J'\) (rows and columns in the order of the effects, without the constant); the square roots of its diagonal are the standard errors, and it does not depend on a confidence level.
