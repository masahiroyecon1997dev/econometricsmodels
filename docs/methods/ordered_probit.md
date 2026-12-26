# OrderedProbit: definitions

**OrderedProbit**: [Usage](../usage/ordered_probit.md) · [Options and results](../api/ordered_probit.md) · **Definitions**

This page defines what `OrderedProbit` computes. OrderedProbit is the same maximum-likelihood model as [OrderedLogit](ordered_logit.md) with a standard normal latent error in place of a standard logistic one. Everything that the distribution changes is defined in full here: the probabilities, the log-likelihood with its score and Hessian, the starting values, the evaluation of the probabilities in the tails and the scale of the coefficients. The parts that do not depend on the distribution (the cutpoint names, separation, the covariance estimators behind `cov_type`, the test distribution, the likelihood-ratio test and the classification table) are summarized and linked to their definitions on the [OrderedLogit page](ordered_logit.md). The marginal effects are defined here with the normal density; their layout and standard errors follow the OrderedLogit page. For the arguments and return values see the [OrderedProbit API reference](../api/ordered_probit.md); for how the test distributions differ from R and statsmodels see [Inference conventions](../guide/inference-conventions.md).

## Model and parameters

The outcome \(y_i\) takes one of \(K\) ordered categories, coded as consecutive integers \(c_1 < c_2 < \dots < c_K\) (\(3 \le K \le 30\); any starting value is allowed). The model has a latent variable

\[
y_i^* = x_i'\beta + \varepsilon_i , \qquad \varepsilon_i \sim N(0, 1) ,
\]

and the observed category is \(c_j\) when \(y_i^*\) falls between two cutpoints:

\[
y_i = c_j \iff \tau_{j-1} < y_i^* \le \tau_j , \qquad \tau_0 = -\infty,\ \tau_K = +\infty,\ \tau_1 < \tau_2 < \dots < \tau_{K-1} .
\]

With \(\Phi\) the standard normal CDF and \(\phi\) its density, the probability of each category is

\[
P(y_i = c_j \mid x_i) = \Phi(\tau_j - x_i'\beta) - \Phi(\tau_{j-1} - x_i'\beta), \qquad j = 1, \dots, K ,
\]

with \(\Phi(-\infty) = 0\) and \(\Phi(+\infty) = 1\). \(x_i\) holds the values of the \(k\) columns listed in `x` for observation \(i\) (\(i = 1, \dots, n\)), and the model has \(k + K - 1\) parameters: the slope coefficients \(\beta\) and the \(K-1\) cutpoints \(\tau\). A positive coefficient moves probability towards the higher categories.

As in OrderedLogit, there is no intercept (the cutpoints take its place, and a column of `x` with the same value in every row is rejected before the fit), and the cutpoint \(\tau_j\) between categories \(c_j\) and \(c_{j+1}\) is named after them, such as `"1|2"`. See [OrderedLogit: model and parameters](ordered_logit.md#model-and-parameters).

### Parallel lines

Equivalently, every cumulative probability follows a probit model with its own intercept and a common slope:

\[
\Phi^{-1}\big(P(y_i \le c_j \mid x_i)\big) = \tau_j - x_i'\beta , \qquad j = 1, \dots, K-1 .
\]

The same \(\beta\) applies at every cutpoint (the parallel-lines assumption). A one-unit increase in \(x_m\) shifts the latent \(y_i^*\) by \(\beta_m\) standard deviations of \(\varepsilon_i\); unlike the logit link, the probit link gives \(e^{\beta_m}\) no odds-ratio meaning. A test of this assumption is not implemented.

### Scale of the coefficients

The latent error has variance 1 here, and \(\pi^2/3\) (standard deviation \(\pi/\sqrt3 \approx 1.81\)) in OrderedLogit. Both models fix the scale of \(y_i^*\) through the variance of the error, so their coefficients and cutpoints are on different scales: ordered logit estimates are usually about 1.6 to 1.8 times the ordered probit ones on the same data, while the predicted probabilities are usually close. Coefficients from the two models should not be compared directly.

## Estimator

The estimate \((\hat\beta, \hat\tau)\) maximizes the log-likelihood

\[
\ell(\beta, \tau) = \sum_i \ln\big[\Phi(a_i) - \Phi(b_i)\big] , \qquad a_i = \tau_{j(i)} - x_i'\beta ,\quad b_i = \tau_{j(i)-1} - x_i'\beta ,
\]

where \(j(i)\) is the category index of observation \(i\) (\(y_i = c_{j(i)}\)). Write \(P_i = \Phi(a_i) - \Phi(b_i)\), with \(\phi(\pm\infty) = 0\). The score of observation \(i\) is

\[
\frac{\partial \ell_i}{\partial \beta} = -\frac{\phi(a_i) - \phi(b_i)}{P_i}\, x_i , \qquad
\frac{\partial \ell_i}{\partial \tau_{j(i)}} = \frac{\phi(a_i)}{P_i} , \qquad
\frac{\partial \ell_i}{\partial \tau_{j(i)-1}} = -\frac{\phi(b_i)}{P_i} ,
\]

and zero for the other cutpoints (a term with \(\tau_0\) or \(\tau_K\) does not exist); \(s_i\) stacks these derivatives over \(\beta\) and \(\tau\).

The Hessian \(H\) of \(\ell\) is computed analytically. With \(A_i = \phi(a_i)/P_i\) and \(B_i = -\phi(b_i)/P_i\), and using \(\phi'(z) = -z\,\phi(z)\), the second derivatives of \(\ell_i\) with respect to the ends of its interval are

\[
\frac{\partial^2 \ell_i}{\partial a_i^2} = -a_i A_i - A_i^2 , \qquad
\frac{\partial^2 \ell_i}{\partial b_i^2} = -b_i B_i - B_i^2 , \qquad
\frac{\partial^2 \ell_i}{\partial a_i\,\partial b_i} = -A_i B_i ,
\]

where a term with an infinite end (\(a_i = +\infty\) or \(b_i = -\infty\)) is zero. \(H\) follows by the chain rule, with \(\partial a_i/\partial\beta = \partial b_i/\partial\beta = -x_i\), \(\partial a_i/\partial\tau_{j(i)} = 1\) and \(\partial b_i/\partial\tau_{j(i)-1} = 1\). The normal density is log-concave, so the log-likelihood is concave in \((\beta, \tau)\) over the region where the cutpoints are increasing, and a local maximum is a global one; under separation (below) no maximum exists. A design whose columns are perfectly collinear with each other, or with a constant that the cutpoints absorb, raises an error instead of being estimated on a reduced set of columns (see [Validation and errors](../guide/validation.md#perfect-multicollinearity)).

### Probabilities in the tails

The log-likelihood and the score stay finite and accurate for every observation, however far its interval lies in the tails, and no argument is bounded. Binary [Probit](probit.md) clamps the argument of \(\Phi\) to \(\pm 8.1259\); the ordered model cannot, because if \(a_i\) and \(b_i\) were both clamped to the same value, \(P_i\) would become zero.

Each probability \(P_i\) is a difference of two values of \(\Phi\), which raises two problems. When \(a_i\) and \(b_i\) lie far in the upper tail, both values are close to 1, so their difference loses precision. Far in the lower tail, both values underflow to zero. The probability is therefore computed in log space:

1. If \(a_i + b_i > 0\), the interval is reflected using the symmetry \(\Phi(-z) = 1 - \Phi(z)\): \(P_i = \Phi(-b_i) - \Phi(-a_i)\). Write \((u_i, v_i)\) for the upper and lower ends after this step: \((a_i, b_i)\), or \((-b_i, -a_i)\) when the interval was reflected. Then \(u_i + v_i \le 0\), so the difference is never taken between two values of \(\Phi\) close to 1.
2. \(\ln P_i = \ln\Phi(u_i) + \ln\big(1 - e^{t_i}\big)\), where \(t_i = \ln\Phi(v_i) - \ln\Phi(u_i) < 0\), and \(\ln(1 - e^{t_i})\) is evaluated without cancellation whether \(t_i\) is close to 0 or very negative.
3. The ratios in the score are formed as \(\phi(a_i)/P_i = \exp\big(\ln\phi(a_i) - \ln P_i\big)\), where \(\ln\phi(z) = -z^2/2 - \tfrac12\ln 2\pi\), so they stay finite even when \(P_i\) itself would underflow.

\(\ln\Phi\) is evaluated with the complementary error function for \(z > -20\), and with an asymptotic series below:

\[
\ln\Phi(z) =
\begin{cases}
\operatorname{ln1p}\big(-\tfrac12\operatorname{erfc}(z/\sqrt2)\big) & z > 0 \\[4pt]
\ln\big(\tfrac12\operatorname{erfc}(-z/\sqrt2)\big) & -20 < z \le 0 \\[4pt]
-\dfrac{z^2}{2} - \ln(-z) - \dfrac12\ln 2\pi + \operatorname{ln1p}\Big(\displaystyle\sum_{m=1}^{12} (-1)^m \frac{(2m-1)!!}{z^{2m}}\Big) & z \le -20
\end{cases}
\]

Here \(\operatorname{ln1p}(w) = \ln(1 + w)\), evaluated accurately for small \(w\), and \((2m-1)!! = 1 \cdot 3 \cdots (2m-1)\). The unit tests check \(\ln\Phi\) against high-precision reference values from \(z = 10\) far into the lower tail, and check that the erfc expression and the asymptotic series agree at \(z = -20\).

### Solvers and convergence

`solver`, `max_iter`, `tol` and `raise_on_non_convergence` work as for [OrderedLogit](ordered_logit.md#solvers-and-convergence): the optimization runs on centered and standardized columns of `x`, the cutpoints are optimized directly and kept in increasing order, and the results are transformed back. Only the starting values depend on the distribution. They are \(\beta = 0\) and the cutpoints of the model without regressors,

\[
\tau_j = \Phi^{-1}\Big(\sum_{m \le j} \frac{n_m}{n}\Big) ,
\]

where \(n_m\) is the number of observations in category \(c_m\). For a cumulative share \(q > \tfrac12\) the value is computed as \(-\Phi^{-1}(1 - q)\), with \(1 - q\) computed from the counts of the categories above \(c_j\), so that a share close to 1 does not lose precision.

In the [verification scenarios](../guide/verification.md) the coefficients and cutpoints from `"bfgs"` and `"lbfgs"` agree with those of `"newton"` to about `2e-7` in relative terms.

### Separation

Separation does not depend on the distribution of the error. The maximum-likelihood estimate does not exist when some combination of the regressors orders the categories perfectly, either strictly or with ties between adjacent categories, for example with a dummy variable that equals 1 only in the highest category. It is checked after the optimizer converges, up to numerical tolerances. Detected separation raises a `ComputationError` (`SEPARATION_DETECTED`); with `raise_on_non_convergence=False` the result is returned with `converged=False` instead. The condition, and what the tolerances mean for data close to separation, are described in [OrderedLogit: separation](ordered_logit.md#separation).

### Flat likelihood in a cutpoint

A cutpoint next to a category that is far from the others in the linear index can be almost undetermined even when a finite estimate exists, with the same consequences as for OrderedLogit: the cutpoint and its standard error depend on `tol` and on `solver`, and `"bfgs"` and `"lbfgs"` can fail with `MATRIX_NEAR_SINGULAR`. `cutpoint_identification_check()` flags these cutpoints; see [OrderedLogit: flat likelihood in a cutpoint](ordered_logit.md#flat-likelihood-in-a-cutpoint).

## Covariance of the parameters: `cov_type`

`cov_type` is `"classical"`, `"opg"`, `"hc0"`, `"hc1"` or `"cluster"`, with the formulas of [OrderedLogit](ordered_logit.md#covariance-of-the-parameters-cov_type) evaluated with the ordered probit score \(s_i\) and Hessian \(H\) above, at \((\hat\beta, \hat\tau)\). The small-sample factors of `"hc1"` and `"cluster"` count \(p = k + K - 1\) parameters; `"cluster"` needs more clusters than slope coefficients \(k\). The covariance matrix covers the slope coefficients and the cutpoints, in that order, and is available as `cov_params`. HC2, HC3 and HAC are not available.

## Test distributions and confidence intervals

Every `cov_type` uses the standard normal distribution, for the coefficients and the cutpoints alike (`stat_dist` is `"normal"` and `stat_df` is `None`), as for [OrderedLogit](ordered_logit.md#test-distributions-and-confidence-intervals).

## Overall test and fit statistics

The model with the cutpoints only reproduces the sample share of every category whatever the distribution, so its log-likelihood has the same closed form as in OrderedLogit, \(\ell_0 = \sum_{j} n_j \ln(n_j/n)\). The likelihood-ratio statistic \(2(\ell - \ell_0)\) is compared with \(\chi^2(k)\) (`lr_df` and `df_model` are \(k\), and `df_resid` is \(n - p\) (negative when \(n < p\); it is reported only and is not used in any test)); McFadden's pseudo R², AIC and BIC (with \(p = k + K - 1\) parameters) are defined as in [OrderedLogit](ordered_logit.md#overall-test-and-fit-statistics).

## Predictions

`predict()` returns the fitted probability of every category, \(\hat P(y_i = c_j \mid x_i) = \Phi(\hat\tau_j - x_i'\hat\beta) - \Phi(\hat\tau_{j-1} - x_i'\hat\beta)\), as a dictionary keyed by the category code (`str(c_j)`); for each observation the probabilities sum to 1. `augment()` returns them as `K` columns named `"predicted_probability_<code>"`, and `pred_table()` classifies each observation into the category with the highest predicted probability (ties go to the lower code). The handling of `new_data` and the classification table are as for [OrderedLogit](ordered_logit.md#predictions).

## Marginal effects

`marginal_effects(at=...)` returns the effect of each column of `x` on the probability of each category, defined as for [OrderedLogit](ordered_logit.md#marginal-effects) with the normal density in place of the logistic one:

\[
\frac{\partial P(y_i = c_j \mid x_i)}{\partial x_{im}} = \{\phi(\hat\tau_{j-1} - x_i'\hat\beta) - \phi(\hat\tau_j - x_i'\hat\beta)\}\,\hat\beta_m ,
\]

with \(\phi(\pm\infty) = 0\) and \(\phi'(u) = -u\,\phi(u)\) in the gradient of the delta method. The rows, the choice of `at`, the treatment of 0/1 columns and the standard errors are as for OrderedLogit.
