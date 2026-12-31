# OrderedLogit: definitions

**OrderedLogit**: [Usage](../usage/ordered_logit.md) · [Options and results](../api/ordered_logit.md) · **Definitions**

This page defines what `OrderedLogit` computes: the model and its parameters, the estimator, the covariance estimators behind `cov_type`, the test distributions, the fit statistics, separation, the predictions and the marginal effects. For the arguments and return values see the [OrderedLogit API reference](../api/ordered_logit.md); for how the test distributions differ from R and statsmodels see [Inference conventions](../guide/inference-conventions.md). Most of the machinery is shared with [Logit](logit.md); this page states where it differs. [OrderedProbit](ordered_probit.md) uses the same definitions with a normal link; its page defines the parts that depend on the link.

## Model and parameters

The outcome \(y_i\) takes one of \(K\) ordered categories, coded as consecutive integers \(c_1 < c_2 < \dots < c_K\) (\(3 \le K \le 30\); any starting value is allowed). The model has a latent variable

\[
y_i^* = x_i'\beta + \varepsilon_i ,
\]

where \(\varepsilon_i\) follows the standard logistic distribution with CDF \(\Lambda(u) = 1/(1+e^{-u})\), and the observed category is \(c_j\) when \(y_i^*\) falls between two cutpoints:

\[
y_i = c_j \iff \tau_{j-1} < y_i^* \le \tau_j , \qquad \tau_0 = -\infty,\ \tau_K = +\infty,\ \tau_1 < \tau_2 < \dots < \tau_{K-1} .
\]

The probability of each category is therefore

\[
P(y_i = c_j \mid x_i) = \Lambda(\tau_j - x_i'\beta) - \Lambda(\tau_{j-1} - x_i'\beta), \qquad j = 1, \dots, K ,
\]

with \(\Lambda(-\infty) = 0\) and \(\Lambda(+\infty) = 1\). \(x_i\) holds the values of the \(k\) columns listed in `x` for observation \(i\) (\(i = 1, \dots, n\)), and the model has \(k + K - 1\) parameters: the slope coefficients \(\beta\) and the \(K-1\) cutpoints \(\tau\). A positive coefficient moves probability towards the higher categories.

There is no intercept. A constant added to every \(x_i'\beta\) can be offset by shifting every cutpoint by the same amount, so an intercept and the cutpoints cannot be identified together; the cutpoints take its place. For the same reason a column of `x` that has the same value in every row cannot be estimated, and is rejected before the fit (see [Validation and errors](../guide/validation.md#method-specific)).

The cutpoint \(\tau_j\) lies between categories \(c_j\) and \(c_{j+1}\) and is named after them: with codes 1 to 4 the cutpoints are `"1|2"`, `"2|3"` and `"3|4"`. In the results they follow the slope coefficients in `params` and the other parameter-level fields, and `categories`, `cutpoints` and `cutpoint_names` give the same structure without parsing the names.

### Proportional odds

Equivalently, every cumulative probability follows a logit model with its own intercept and a common slope:

\[
\ln \frac{P(y_i \le c_j \mid x_i)}{P(y_i > c_j \mid x_i)} = \tau_j - x_i'\beta , \qquad j = 1, \dots, K-1 .
\]

The same \(\beta\) applies at every cutpoint, so the odds of being above any given category are multiplied by \(e^{\beta_m}\) when \(x_m\) increases by one unit (the proportional-odds or parallel-lines assumption). A test of this assumption, such as the Brant test, is not implemented.

## Estimator

The estimate \((\hat\beta, \hat\tau)\) maximizes the log-likelihood

\[
\ell(\beta, \tau) = \sum_i \ln\big[\Lambda(\tau_{j(i)} - x_i'\beta) - \Lambda(\tau_{j(i)-1} - x_i'\beta)\big] ,
\]

where \(j(i)\) is the category index of observation \(i\) (\(y_i = c_{j(i)}\)). Write \(a_i = \tau_{j(i)} - x_i'\beta\), \(b_i = \tau_{j(i)-1} - x_i'\beta\), \(P_i = \Lambda(a_i) - \Lambda(b_i)\), and \(\lambda(u) = \Lambda(u)\big(1-\Lambda(u)\big)\) for the logistic density, with \(\lambda(\pm\infty) = 0\). The score of observation \(i\) is

\[
\frac{\partial \ell_i}{\partial \beta} = -\frac{\lambda(a_i) - \lambda(b_i)}{P_i}\, x_i , \qquad
\frac{\partial \ell_i}{\partial \tau_{j(i)}} = \frac{\lambda(a_i)}{P_i} , \qquad
\frac{\partial \ell_i}{\partial \tau_{j(i)-1}} = -\frac{\lambda(b_i)}{P_i} ,
\]

and zero for the other cutpoints (a term with \(\tau_0\) or \(\tau_K\) does not exist). The Hessian \(H\) of \(\ell\) is computed analytically. The log-likelihood is concave in \((\beta, \tau)\) over the region where the cutpoints are increasing, so a local maximum is a global one; under separation (below) no maximum exists. A design whose columns are perfectly collinear with each other, or with a constant that the cutpoints absorb, raises an error instead of being estimated on a reduced set of columns (see [Validation and errors](../guide/validation.md#perfect-multicollinearity)).

Each probability \(P_i\) is a difference of two logistic CDF values, which loses precision in the tails when both are close to 0 or to 1. The implementation evaluates it in log space, using the symmetry of the logistic distribution, so the log-likelihood and the score stay accurate for observations far in the tails.

### Solvers and convergence

`solver`, `max_iter`, `tol` and `raise_on_non_convergence` work as for [Logit](logit.md#solvers-and-convergence), with these differences:

- The optimization is run on centered and standardized columns of `x`. Centering shifts every cutpoint by the same amount, \(\tilde\tau_j = \tau_j - \bar x'\beta\), and the results are transformed back. `tol` applies to the gradient of the log-likelihood with respect to the standardized coefficients and the shifted cutpoints.
- The cutpoints are optimized directly, not through a transformation such as the logarithms of their differences, because the log-likelihood is concave in the cutpoints themselves. The solvers keep them in increasing order: `"bfgs"` and `"lbfgs"` limit the length of each step so that it stays inside that region, and `"newton"` rejects a step that leaves it.
- The starting values are \(\beta = 0\) and the cutpoints of the model without regressors, \(\tau_j = \Lambda^{-1}\big(\sum_{m \le j} n_m / n\big)\), where \(n_m\) is the number of observations in category \(c_m\).

In the [verification scenarios](../guide/verification.md) the coefficients and cutpoints from `"bfgs"` and `"lbfgs"` agree with those of `"newton"` to about `5e-7` in relative terms.

### Separation

The maximum-likelihood estimate does not exist when some combination of the regressors orders the categories perfectly, either strictly (complete separation) or with ties between adjacent categories (quasi-complete separation). Formally, given that the columns of `x` are not collinear with each other or with a constant (which is checked before the fit), separation means that there is a nonzero \((\delta, \eta)\), with \(\eta_0 = -\infty\) and \(\eta_K = +\infty\), such that

\[
\eta_{j(i)-1} \le x_i'\delta \le \eta_{j(i)} \quad \text{for every observation } i .
\]

Moving the parameters in the direction \((\delta, \eta)\) then never lowers the probability of any observed category, so the log-likelihood keeps increasing and the coefficients diverge. A common case is a dummy variable that equals 1 only in the highest (or only in the lowest) category. With \(K = 2\) the condition is the separation condition of [Logit](logit.md#separation). It is checked after the optimizer converges, by a linear program, whatever the sample size, and detected separation raises an error (`SEPARATION_DETECTED`). With `raise_on_non_convergence=False` the result is returned with `converged=False` instead. A small category is not separation by itself: a category with a single observation is estimated if no combination of the regressors orders the categories as above. The linear program is solved in floating point, so it decides up to numerical tolerances: data extremely close to separation are reported as separated even though a finite estimate exists. Data that are close to separation but outside these tolerances have a finite estimate and are not rejected by the separation check. Their standard errors can still be very large, and the optimizer may need more iterations than usual: `"bfgs"` in particular can stop with `NOT_CONVERGED` at the default `max_iter` (35); if it does, increase `max_iter` or use `"newton"`.

### Flat likelihood in a cutpoint

A finite maximum-likelihood estimate can still be very poorly determined in a cutpoint. Suppose one category lies far from the others in the linear index \(x'\beta\), and the remaining categories overlap only slightly, so that the data are not separated. The upper cutpoint next to the far category is then bounded on both sides, but the log-likelihood is almost flat in it: its gradient falls like \(e^{-d}\) in the distance \(d\) from the maximum, so it is below `tol` long before the maximum is reached. The fit reports `converged=True`, yet that cutpoint and its standard error change with `tol` and with `solver` (in a small example, from 43 to 58 as `tol` goes from `1e-6` to `1e-14`), and a quasi-Newton solver can fail with `MATRIX_NEAR_SINGULAR` where `"newton"` returns a result. The slopes, the other cutpoints and the log-likelihood (to about `1e-6`) do not depend on this. The point is not a failure to find a maximum: the estimate is within a small fraction of its own standard error of the maximum, and that standard error is huge. The data simply do not determine the cutpoint.

`cutpoint_identification_check()` reports it. For each cutpoint it divides the standard error by the range of the fitted linear index, \(\max_i x_i'\hat\beta - \min_i x_i'\hat\beta\), and flags the cutpoints for which the ratio is at least 1, that is, those whose standard error is as wide as the whole spread of the index. In simulations of ordinary data the ratio was at most 0.26 at the 99th percentile; for the flagged cutpoint in the example above it was between 7 and \(6 \cdot 10^4\), depending on `tol` and `solver`. Treat a flagged cutpoint, its standard error and its test as uninformative. Binary Logit and Probit are not affected in this way, because their log-likelihood has a finite maximum with non-vanishing curvature even close to separation, and their estimates do not change with `tol`.

## Covariance of the parameters: `cov_type`

The covariance estimators are those of [Logit](logit.md#covariance-of-the-coefficients-cov_type), with the score \(s_i\) and the Hessian \(H\) of the ordered logit log-likelihood, at \((\hat\beta, \hat\tau)\), and with \(p = k + K - 1\) parameters in place of Logit's \(k\):

| `cov_type` | Covariance |
|---|---|
| `"classical"` (default) | \(-H^{-1}\) (observed information) |
| `"opg"` | \(\big(\sum_i s_i s_i'\big)^{-1}\) (outer product of gradients) |
| `"hc0"` | \(H^{-1}\big(\sum_i s_i s_i'\big)H^{-1}\) |
| `"hc1"` | `"hc0"` multiplied by \(n/(n-p)\) |
| `"cluster"` | \(c\; H^{-1}\big(\sum_g S_g S_g'\big)H^{-1}\), with \(S_g = \sum_{i \in g} s_i\) and \(c = \dfrac{G}{G-1}\cdot\dfrac{n-1}{n-p}\) |

The covariance matrix covers the slope coefficients and the cutpoints, in that order, and is available as `cov_params` on the results; `std_errors`, `test_stats`, `p_values` and `conf_int` have an entry for every cutpoint. For `"cluster"`, `fit()` raises an error with fewer than two clusters, and also when there are not more clusters than slope coefficients \(k\) (the cutpoints are not counted). HC2, HC3 and HAC are not available.

## Test distributions and confidence intervals

Every `cov_type` uses the **standard normal distribution**, for the coefficients and the cutpoints alike: the z statistic is the estimate divided by its standard error, the p-value is two-sided, and the confidence interval is the estimate \(\pm z_{1-\alpha/2}\) times the standard error, with \(1-\alpha =\) `confidence_level`. `stat_dist` is `"normal"` and `stat_df` is `None`. The z test of a cutpoint tests \(\tau_j = 0\), which depends on where the regressors are zero and is rarely of interest.

## Overall test and fit statistics

Let \(\ell_0\) be the log-likelihood of the model with the cutpoints only (\(\beta = 0\)). That model is always nested in the fitted one, and its maximum has a closed form:

\[
\ell_0 = \sum_{j=1}^{K} n_j \ln \frac{n_j}{n} ,
\]

where \(n_j\) is the number of observations in category \(c_j\). With \(p = k + K - 1\) parameters,

\[
\mathrm{LR} = 2(\ell - \ell_0) \overset{a}{\sim} \chi^2(k), \qquad
R^2_{\mathrm{McFadden}} = 1 - \frac{\ell}{\ell_0}
\]

\[
\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \ln n
\]

The LR statistic has this distribution asymptotically, under the null hypothesis that every slope coefficient is zero. Its degrees of freedom are the number of slope coefficients \(k\), because the null model keeps the cutpoints; \(k\) is reported as `lr_df` and as `df_model`, and `df_resid` is \(n - p\) (negative when \(n < p\); it is reported only and is not used in any test). The overall test is the likelihood-ratio test whatever `cov_type` is used.

## Predictions

`predict()` returns the fitted probability of every category, \(\hat P(y_i = c_j \mid x_i)\) from the formula above, as a dictionary keyed by the category code (`str(c_j)`) whose values list the probabilities in row order; for each observation they sum to 1. Without `new_data` it is evaluated on the estimation data. With `new_data` the frame must contain the columns of `x` (matched by name, in any order); the outcome is not needed, and the categories are those of the estimation data. `augment()` returns the same values as `K` columns named `"predicted_probability_<code>"`, attached to the source data.

`pred_table()` is a \(K \times K\) classification table for the estimation data only. The rows are the actual categories, and observation \(i\) is counted in the column of its predicted category

\[
\hat y_i = c_{\hat j}, \qquad \hat j = \arg\max_j \hat P(y_i = c_j \mid x_i) ,
\]

with ties going to the lower code. Every category has a row and a column, even when no observation is predicted in it. Classifying by the highest probability rarely predicts a category that has a small share of the sample, or a narrow interval between its cutpoints, so a column of zeros does not by itself mean that the model fits badly.

## Marginal effects

`marginal_effects(at=...)` returns the effect of each column of `x` on the probability of each category, with delta-method standard errors and z statistics: one row per (column, category), ordered by the columns of `x` and, within a column, by increasing category code. Differentiating the category probabilities gives

\[
\frac{\partial P(y_i = c_j \mid x_i)}{\partial x_{im}} = w_{ij}\,\hat\beta_m , \qquad
w_{ij} = \lambda(\hat\tau_{j-1} - x_i'\hat\beta) - \lambda(\hat\tau_j - x_i'\hat\beta) ,
\]

where \(\lambda(u) = \Lambda(u)\{1-\Lambda(u)\}\) is the logistic density and \(\lambda(\pm\infty) = 0\). The effect on the lowest category has the opposite sign of \(\hat\beta_m\), the effect on the highest category has its sign, and an intermediate category can move either way. Because the probabilities of the \(K\) categories sum to 1, the effects of a column sum to zero over the categories.

The point of evaluation is chosen by `at`, as for [Logit](logit.md#marginal-effects): `"overall"` (default) averages the effect over the estimation data (average marginal effects), and `"mean"` and `"median"` evaluate it once, with \(x_i\) replaced by the vector of column means or medians of `x`.

The effect is the derivative for every column, including a 0/1 dummy variable; it is not the discrete change from 0 to 1. The standard error is \(\sqrt{J \hat\Sigma J'}\), where \(J\) is the gradient of the effect with respect to all \(k + K - 1\) parameters (the slope coefficients and the cutpoints) and \(\hat\Sigma\) is the covariance matrix chosen by `cov_type`. With \(u_{ij} = \hat\tau_j - x_i'\hat\beta\), the gradient of \(w_{ij}\) is

\[
\frac{\partial w_{ij}}{\partial \beta} = \{\lambda'(u_{ij}) - \lambda'(u_{i,j-1})\}\,x_i , \qquad
\frac{\partial w_{ij}}{\partial \tau_j} = -\lambda'(u_{ij}) , \qquad
\frac{\partial w_{ij}}{\partial \tau_{j-1}} = \lambda'(u_{i,j-1}) ,
\]

and zero for the other cutpoints, where \(\lambda'(u) = \lambda(u)\{1 - 2\Lambda(u)\}\) is the derivative of the logistic density. As in the score, a term with \(\tau_0\) or \(\tau_K\) does not exist. The gradient of the effect \(w_{ij}\hat\beta_m\) follows by the product rule: \(\hat\beta_m\) times the gradient of \(w_{ij}\), plus \(w_{ij}\) in the element of \(\beta_m\). For `"overall"`, both the effect and its gradient are averaged over the observations. The confidence level of `marginal_effects()` is its own argument and need not equal the one used in `fit()`. `marginal_effects_cov()` returns the whole matrix \(J \hat\Sigma J'\), with one row and column per (column of `x`, category) in the row order of `marginal_effects()`. It therefore contains the covariance between the effects on different categories, and it does not depend on a confidence level.

The matrix is singular, with rank at most \(k+K-2\). The effects of a column sum to zero over the categories, and the \(kK\) effects are functions of only \(k + K - 1\) parameters, with one direction of the parameters changing no effect to first order: the effect of column \(m\) on category \(j\) is \(\hat\beta_m w_j\), so multiplying every \(\hat\beta_m\) by \(a\) and every \(w_j\) by \(1/a\) leaves the effects unchanged.
