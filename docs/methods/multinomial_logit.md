# MultinomialLogit: definitions

**MultinomialLogit**: [Usage](../usage/multinomial_logit.md) · [Options and results](../api/multinomial_logit.md) · **Definitions**

This page defines what `MultinomialLogit` computes: the model and its parameters, the estimator, the covariance estimators behind `cov_type`, the test distributions, the fit statistics, separation, the predictions and the marginal effects. For the arguments and return values see the [MultinomialLogit API reference](../api/multinomial_logit.md); for how the test distributions differ from R and statsmodels see [Inference conventions](../guide/inference-conventions.md). Most of the machinery is shared with [Logit](logit.md); this page states where it differs.

## Model and parameters

The outcome \(y_i\) takes one of \(J\) unordered categories, coded as consecutive integers \(c_1 < c_2 < \dots < c_J\) (\(3 \le J \le 10\); any starting value is allowed). The order of the codes has no meaning. The probability of each category is

\[
P_{ij} = P(y_i = c_j \mid x_i) = \frac{\exp(x_i'\beta_j)}{\sum_{l=1}^{J} \exp(x_i'\beta_l)} , \qquad j = 1, \dots, J ,
\]

where \(x_i\) holds the values for observation \(i\) (\(i = 1, \dots, n\)) of the columns listed in `x`, with a constant in front of them when `include_intercept=True` (the default); \(k\) is its length; \(\beta_j\) is the vector of coefficients of category \(c_j\). Adding the same vector to every \(\beta_j\) leaves the probabilities unchanged, so the coefficients of one category, the **base category** \(b\), are fixed at zero: \(\beta_b = 0\). The base category is the smallest code unless `base_category` names another one. The model has \(p = (J-1)k\) parameters \(\beta = (\beta_j)_{j \ne b}\).

In the results the categories other than the base category are the outer keys (`str(c_j)`, in increasing order of the codes), and `param_names` are the inner keys.

### Interpreting the coefficients

The model is linear in the log odds of each category against the base category:

\[
\ln \frac{P_{ij}}{P_{ib}} = x_i'\beta_j , \qquad j \ne b .
\]

\(e^{\beta_{jm}}\), often called the relative risk ratio, is the factor by which the odds of category \(c_j\) against the base category change when \(x_m\) increases by one unit. The sign of \(\beta_{jm}\) does not determine the sign of the effect of \(x_m\) on \(P_{ij}\), which depends on the coefficients of all categories (see [Marginal effects](#marginal-effects)).

With another base category \(b'\) the coefficients are \(\beta_j - \beta_{b'}\). The fitted probabilities, the log-likelihood, the fit statistics, the predictions and the marginal effects do not change; the coefficients and their standard errors and tests do, because they compare different pairs of categories.

### Independence of irrelevant alternatives

The ratio \(P_{ij}/P_{il} = \exp\{x_i'(\beta_j - \beta_l)\}\) involves only the categories \(c_j\) and \(c_l\). The model therefore assumes that the odds between two categories do not depend on which other categories are available (independence of irrelevant alternatives, IIA). This is restrictive when some categories are close substitutes for each other. A test of this assumption, such as the Hausman-McFadden test, is not implemented.

## Estimator

The estimate \(\hat\beta\) maximizes the log-likelihood

\[
\ell(\beta) = \sum_i \ln P_{i, j(i)} ,
\]

where \(j(i)\) is the category index of observation \(i\) (\(y_i = c_{j(i)}\)). With \(d_{ij} = 1\) if \(j(i) = j\) and \(0\) otherwise, the score \(s_i = \partial \ell_i / \partial \beta\) of observation \(i\) has the blocks

\[
\frac{\partial \ell_i}{\partial \beta_q} = (d_{iq} - P_{iq})\, x_i , \qquad q \ne b ,
\]

and the Hessian \(H\) of \(\ell\) has the blocks

\[
\frac{\partial^2 \ell}{\partial \beta_q \, \partial \beta_r'} = -\sum_i P_{iq}\,(\mathbb{1}[q = r] - P_{ir})\, x_i x_i' , \qquad q, r \ne b .
\]

The log-likelihood is globally concave, and strictly concave when the columns of \(x\) are not perfectly collinear, so a maximum is unique if it exists; under separation (below) it does not exist. A design with perfectly collinear columns raises an error instead of being estimated on a reduced set of columns (see [Validation and errors](../guide/validation.md#perfect-multicollinearity)). The probabilities are computed on the log scale, so they stay accurate far in the tails.

### Solvers and convergence

`solver`, `max_iter`, `tol` and `raise_on_non_convergence` work as for [Logit](logit.md#solvers-and-convergence), with these differences:

- The optimization is run on standardized columns (centered and scaled with an intercept, only scaled without one), in the same way for every category, and the results are transformed back. `tol` applies to the gradient of the log-likelihood with respect to the coefficients of the standardized columns.
- The starting values are zero slopes and, with an intercept, the intercepts \(\ln(n_j / n_b)\) of the model without regressors, where \(n_j\) is the number of observations in category \(c_j\).

In the [verification scenarios](../guide/verification.md) the coefficients and standard errors from `"bfgs"` and `"lbfgs"` agree with those of `"newton"` to about `4e-6` in relative terms. With strongly correlated regressors or many coefficients, `"newton"` with its default `tol` can leave the estimate slightly off the maximum while still counting as converged; a smaller `tol` brings it closer.

### Separation

The maximum-likelihood estimate does not exist when some combination of the regressors perfectly rules out one or more categories for some or all observations (complete or quasi-complete separation). Formally, given that the columns of \(x\) are not collinear, separation means that there are vectors \(\delta_1, \dots, \delta_J\), not all zero, with \(\delta_b = 0\), such that

\[
x_i'(\delta_{j(i)} - \delta_l) \ge 0 \quad \text{for every observation } i \text{ and every category } l .
\]

Moving the coefficients in the direction \(\delta\) then never lowers the probability of any observed category, so the log-likelihood keeps increasing and the coefficients diverge. The condition does not depend on the base category. A common case is a dummy variable that equals 1 only in one category. A small category is not separation by itself.

Separation is checked after the optimizer converges, by a linear program, whatever the sample size, and detected separation raises an error (`SEPARATION_DETECTED`). With `raise_on_non_convergence=False` the result is returned with `converged=False` instead, unless the matrix needed for the covariance is singular at the stopping point, which raises `MATRIX_NEAR_SINGULAR`. The linear program is solved in floating point, so it decides up to numerical tolerances: data extremely close to separation are reported as separated even though a finite estimate exists.

The linear program has \(p = (J-1)k\) variables, and its cost grows quickly with \(p\). When some columns are almost identical to each other, the linear program can fail to complete numerically. It is then solved again with a second, slower method if \(p \le 150\). If that also fails, or if \(p > 150\), `fit()` raises `SEPARATION_CHECK_FAILED`: the absence of separation is not confirmed (with `raise_on_non_convergence=False` the result is returned with `converged=False`, unless, as above, the covariance matrix cannot be computed). Remove or combine the nearly collinear columns.

## Covariance of the coefficients: `cov_type`

The covariance estimators are those of [Logit](logit.md#covariance-of-the-coefficients-cov_type), with the score \(s_i\) and the Hessian \(H\) of the multinomial logit log-likelihood, at \(\hat\beta\), and with \(p = (J-1)k\) parameters in place of Logit's \(k\):

| `cov_type` | Covariance |
|---|---|
| `"classical"` (default) | \(-H^{-1}\) (observed information) |
| `"opg"` | \(\big(\sum_i s_i s_i'\big)^{-1}\) (outer product of gradients) |
| `"hc0"` | \(H^{-1}\big(\sum_i s_i s_i'\big)H^{-1}\) |
| `"hc1"` | `"hc0"` multiplied by \(n/(n-p)\) |
| `"cluster"` | \(c\; H^{-1}\big(\sum_g S_g S_g'\big)H^{-1}\), with \(S_g = \sum_{i \in g} s_i\) and \(c = \dfrac{G}{G-1}\cdot\dfrac{n-1}{n-p}\) |

Here \(G\) is the number of clusters. The covariance matrix is available as `cov_params` on the results. `"hc1"`, `"opg"` and `"cluster"` need \(n > p\). For `"cluster"`, `fit()` raises an error with fewer than two clusters, and also when there are not more clusters than slope coefficients, counted over all categories (\((J-1)(k-1)\) with an intercept, \((J-1)k\) without). HC2, HC3 and HAC are not available.

## Test distributions and confidence intervals

Every `cov_type` uses the **standard normal distribution**: the z statistic is the estimate divided by its standard error, the p-value is two-sided, and the confidence interval is the estimate \(\pm z_{1-\alpha/2}\) times the standard error, with \(1-\alpha =\) `confidence_level`. `stat_dist` is `"normal"` and `stat_df` is `None`.

## Overall test and fit statistics

Let \(\ell_0\) be the log-likelihood of the model with intercepts only. Its maximum has a closed form:

\[
\ell_0 = \sum_{j=1}^{J} n_j \ln \frac{n_j}{n} .
\]

With \(p = (J-1)k\) parameters and \(\nu = (J-1)(k-1)\), the number of slope coefficients when the model has an intercept,

\[
\mathrm{LR} = 2(\ell - \ell_0) \overset{a}{\sim} \chi^2(\nu), \qquad
R^2_{\mathrm{McFadden}} = 1 - \frac{\ell}{\ell_0}
\]

\[
\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \ln n
\]

The LR statistic has this distribution asymptotically, under the null hypothesis that every slope coefficient of every category is zero. \(\nu\) is reported as `lr_df` and as `df_model`, and `df_resid` is \(n - p\) (negative when \(n < p\); it is reported only and is not used in any test). The overall test is the likelihood-ratio test whatever `cov_type` is used.

With `include_intercept=False`, \(\ell_0\) is still the log-likelihood of the model with intercepts only, and \(\nu = (J-1)(k-1)\) is used all the same (the convention of statsmodels). The model with intercepts only is nested in the fitted model only if a linear combination of the columns of `x` is constant, as with one dummy for every level of a categorical variable; the test is then the same as with an intercept. Otherwise the LR statistic can be negative, and the test and the pseudo R-squared are not meaningful. If \(\nu = 0\) (`include_intercept=False` with a single regressor), `lr_df` is `None` and `lr_p_value` is `NaN`, while `lr_statistic` and `pseudo_r_squared` are still computed.

## Predictions

`predict()` returns the fitted probability \(\hat P_{ij}\) of every category, including the base category, as a dictionary keyed by the category code (`str(c_j)`) whose values list the probabilities in row order; for each observation they sum to 1. Without `new_data` it is evaluated on the estimation data. With `new_data` the frame must contain the columns of `x` (matched by name, in any order; do not include `const`); the outcome is not needed, and the categories are those of the estimation data. `augment()` returns the same values as \(J\) columns named `"predicted_probability_<code>"`, attached to the source data.

`pred_table()` is a \(J \times J\) classification table for the estimation data only. The rows are the actual categories, and observation \(i\) is counted in the column of the category with the highest \(\hat P_{ij}\), with ties going to the lower code. Every category has a row and a column, even when no observation is predicted in it.

## Marginal effects

`marginal_effects(at=...)` returns the effect of each column of `x` on the probability of each category, with delta-method standard errors and z statistics: one row per (column, category), ordered by the columns of `x` and, within a column, by increasing category code. The constant has no row. Differentiating the probabilities gives

\[
\frac{\partial P_{ij}}{\partial x_{im}} = P_{ij}\, g_{ijm} , \qquad
g_{ijm} = \hat\beta_{jm} - \sum_{l=1}^{J} P_{il}\, \hat\beta_{lm} ,
\]

with \(\hat\beta_b = 0\). The effect is defined for the base category too, and it does not depend on which category is the base. Because the probabilities sum to 1, the effects of a column sum to zero over the categories.

The point of evaluation is chosen by `at`, as for [Logit](logit.md#marginal-effects): `"overall"` (default) averages the effect over the estimation data (average marginal effects), and `"mean"` and `"median"` evaluate it once, with \(x_i\) replaced by the vector of column means or medians of `x`.

The effect is the derivative for every column, including a 0/1 dummy variable; it is not the discrete change from 0 to 1. The standard error is \(\sqrt{D \hat\Sigma D'}\), where \(D\) is the gradient of the effect with respect to all \(p\) parameters and \(\hat\Sigma\) is the covariance matrix chosen by `cov_type`. For the coefficient \(\beta_{qh}\) of column \(h\) in category \(q \ne b\),

\[
\frac{\partial (P_{ij}\, g_{ijm})}{\partial \beta_{qh}}
= x_{ih}\, P_{ij}\big[(\mathbb{1}[j=q] - P_{iq})\, g_{ijm} - P_{iq}\, g_{iqm}\big]
+ \mathbb{1}[h=m]\, P_{ij}\,(\mathbb{1}[j=q] - P_{iq}) .
\]

For `"overall"`, both the effect and its gradient are averaged over the observations. The confidence level of `marginal_effects()` is its own argument and need not equal the one used in `fit()`. `marginal_effects_cov()` returns the whole matrix \(D \hat\Sigma D'\), with one row and column per (column of `x`, category) in the row order of `marginal_effects()`. It therefore contains the covariance between the effects on different categories, and it does not depend on a confidence level.

The matrix is singular: the effects of a column sum to zero over the categories, so its rank is at most \((J-1)\) times the number of columns in `x`.
