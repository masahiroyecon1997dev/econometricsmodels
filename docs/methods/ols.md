# OLS: definitions

**OLS**: [Usage](../usage/ols.md) · [Options and results](../api/ols.md) · **Definitions**

This page defines what `OLS` computes: the estimator, the covariance estimators behind `cov_type`, the test distributions, the fit statistics and the post-estimation diagnostics. For the arguments and return values see the [OLS API reference](../api/ols.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md).

## Model and estimator

The model is \(y = X\beta + \varepsilon\), with \(n\) observations and \(k\) coefficients. \(X\) holds the columns listed in `x`. With `include_intercept=True` (the default) a constant column named `const` is added in front of them.

\[
\hat\beta = (X'X)^{-1} X'y, \qquad \hat\varepsilon = y - X\hat\beta, \qquad \hat\sigma^2 = \frac{\mathrm{SSR}}{n-k}
\]

where \(\mathrm{SSR} = \sum_i \hat\varepsilon_i^2\). A design with perfectly collinear columns has no unique solution. Such a design, and one whose columns are so nearly collinear that they cannot be separated numerically, raises an error instead of being estimated on a reduced set of columns (see [Validation and errors](../guide/validation.md)).

## Covariance of the coefficients: `cov_type`

Every option below is a sandwich estimator \((X'X)^{-1} \hat S (X'X)^{-1}\) for the covariance of \(\hat\beta\), except `"classical"`. Standard errors are the square roots of its diagonal, and the covariance matrix of the coefficients is available as `cov_params` on the results.

### `"classical"` (default)

\[
\widehat{\mathrm{Var}}(\hat\beta) = \hat\sigma^2 (X'X)^{-1}
\]

This assumes homoskedastic, uncorrelated errors.

### `"hc0"` to `"hc3"`: heteroskedasticity-robust

\(\hat S = \sum_i c_i \hat\varepsilon_i^2 x_i x_i'\), where \(x_i\) is the \(i\)-th row of \(X\) and the weight \(c_i\) depends on the type:

| `cov_type` | \(c_i\) |
|---|---|
| `"hc0"` | \(1\) |
| `"hc1"` | \(n / (n - k)\) |
| `"hc2"` | \(1 / (1 - h_{ii})\) |
| `"hc3"` | \(1 / (1 - h_{ii})^2\) |

\(h_{ii} = x_i'(X'X)^{-1}x_i\) is the leverage of observation \(i\). HC2 and HC3 grow without bound as a leverage approaches 1, so a single extreme observation can dominate them. An observation with \(h_{ii} = 1\) (for example a dummy that is nonzero in one row) is fitted exactly and its weight is not defined; the fit raises `ComputationError` (`UNIT_LEVERAGE_OBSERVATION`) instead of returning a number that depends on rounding (see [Validation](../guide/validation.md#observation-with-leverage-1)).

### `"hac"`: kernel HAC

Heteroskedasticity- and autocorrelation-consistent standard errors:

\[
\hat S = \hat S_0 + \sum_{l \ge 1} w_l \big(\hat S_l + \hat S_l'\big), \qquad \hat S_l = \sum_{t=l+1}^{n} \hat\varepsilon_t \hat\varepsilon_{t-l}\, x_t x_{t-l}'
\]

where the kernel `hac_kernel` and the bandwidth \(L\) give the weights \(w_l\) and the lags that are summed:

| `hac_kernel` | Lags | Weight \(w_l\) |
|---|---|---|
| `"bartlett"` (default; Newey-West) | \(1\) to \(L\) | \(1 - z\), with \(z = l/(L+1)\) |
| `"parzen"` | \(1\) to \(L\) | with \(z = l/(L+1)\): \(1 - 6z^2 + 6z^3\) if \(z \le 1/2\), otherwise \(2(1-z)^3\) |
| `"qs"` (quadratic spectral) | \(1\) to \(n - 1\) (all) | \(\frac{3}{z^2}\big(\frac{\sin z}{z} - \cos z\big)\), with \(z = 6\pi l/(5L)\) |

The observations are put in time order by the column named in `hac_time` (required: row order is never assumed to be time order, and the values must all differ). The bandwidth \(L\) is `hac_bandwidth` when given, with \(0 \le L \le n - 1\): a whole number for `"bartlett"` and `"parzen"`, any real number in that range for `"qs"`. Otherwise it is chosen as

\[
L = \left\lfloor 4\,(n/100)^{2/9} \right\rfloor
\]

This rule depends only on `n`, not on the data. It is the common rule of thumb for the Bartlett kernel and is used for every kernel; it is not tuned to the other two. The kernel and the bandwidth used are returned as `hac_kernel_used` and `hac_bandwidth_used`.

For `"bartlett"` and `"parzen"`, \(L\) is the last lag with a weight. For `"qs"`, \(L\) only scales the weights, which can be negative, and every lag is used; `hac_bandwidth=0` uses lag 0 only, as with the other kernels. With `"qs"` the computing time grows with \(n^2\). A bandwidth that is large relative to \(n\) puts substantial weight on long lags and, because the scores sum to zero, biases the covariance towards zero (with every kernel): keep the bandwidth small relative to \(n\).

**With `"qs"`, the bandwidth must also be below \(1.2\,n/q\)**, where \(q\) is the number of slope coefficients. The matrix of weights between observations has an effective rank of only about \(1.2\,n/L\). When that does not exceed \(q\), the covariance of the slopes is close to singular and the overall F test can be very large for data with no effect, so `fit()` raises `ValidationError` (`HAC_QS_BANDWIDTH_TOO_LARGE`). The default bandwidth is rejected too when \(q\) is large relative to \(n\) (for example with 16 or more slopes and \(n = 40\)). A first-stage regression of IV that is over its limit does not make `fit()` fail: only its overall F test is `None` (see [IV](iv.md#limits-of-the-qs-bandwidth)). `"bartlett"` and `"parzen"` have no such limit. A bandwidth within the limit does not make the test accurate: with every kernel, tests of many coefficients reject too often when the bandwidth is large, so keep \(L\) well below the limit.

### `"cluster"`: cluster-robust

With observations grouped by the column named in `cluster` (\(G\) groups):

\[
\hat S = \sum_g s_g s_g', \qquad s_g = \sum_{i \in g} \hat\varepsilon_i x_i
\]

and the covariance is multiplied by the small-sample factor \(\dfrac{G}{G-1}\cdot\dfrac{n-1}{n-k}\). The factor is always applied. `fit()` raises an error with fewer than two clusters, and also when \(G\) does not exceed the number of slope coefficients. In the latter case the covariance of the slopes would be singular: the \(s_g\) sum to zero, so its rank is at most \(G-1\).

## Test distributions and confidence intervals

Every `cov_type` uses the **t distribution**: OLS never switches to the normal distribution for robust standard errors. (The maximum-likelihood models Logit, Probit, Tobit, MultinomialLogit, OrderedLogit and OrderedProbit use the normal distribution; see [Inference conventions](../guide/inference-conventions.md).)

| | degrees of freedom |
|---|---|
| all `cov_type` except `"cluster"` | \(n-k\) |
| `"cluster"` | \(G-1\) |

For coefficient \(j\), the t statistic is \(\hat\beta_j / \mathrm{se}(\hat\beta_j)\), the p-value is two-sided, and the confidence interval is

\[
\hat\beta_j \pm t_{1-\alpha/2,\,\mathrm{df}} \cdot \mathrm{se}(\hat\beta_j), \qquad 1-\alpha = \texttt{confidence\_level}
\]

The degrees of freedom actually used are returned as `stat_df`; use it, not `df_resid`, to recompute a p-value. `df_resid` is \(n-k\) regardless of `cov_type`.

## Overall test and fit statistics

### Overall F test

Let \(\hat\beta_s\) be the \(q\) estimated slope coefficients (all except the constant; with `include_intercept=False`, all \(k\) coefficients, so \(q = k\)) and \(\hat\Sigma_s\) the corresponding block of the estimated covariance matrix chosen by `cov_type`:

\[
F = \frac{\hat\beta_s' \hat\Sigma_s^{-1} \hat\beta_s}{q} \sim F(q, \mathrm{df})
\]

\(\mathrm{df}\) is the t degrees of freedom above (\(G-1\) for `"cluster"`). With `"classical"` this is the textbook F test; with the other `cov_type` values it is a robust Wald test.

### Fit statistics

With an intercept, \(\mathrm{SST} = \sum_i (y_i - \bar y)^2\); without one, \(\mathrm{SST} = \sum_i y_i^2\).

\[
R^2 = 1 - \frac{\mathrm{SSR}}{\mathrm{SST}}, \qquad
\bar R^2 = 1 - \frac{n-d}{n-k}\,(1-R^2)
\]

where \(d = 1\) with an intercept and \(d = 0\) without.

\[
\ell = -\frac{n}{2}\Big(\ln(2\pi) + \ln\frac{\mathrm{SSR}}{n} + 1\Big), \qquad
\mathrm{AIC} = -2\ell + 2k, \qquad
\mathrm{BIC} = -2\ell + k\ln n
\]

The log-likelihood \(\ell\) uses the maximum-likelihood variance \(\mathrm{SSR}/n\), not \(\hat\sigma^2\). In AIC and BIC, \(k\) counts the regression coefficients only; the error variance is not counted as a parameter.

Two situations in which these statistics are undefined are rejected rather than reported: an outcome that is constant in a model with an intercept (\(\mathrm{SST} = 0\)), and a perfect fit, where the residuals are zero up to rounding (\(\mathrm{SSR} \le k\,\epsilon_{\mathrm{mach}}\,\mathrm{SST}\), \(\epsilon_{\mathrm{mach}}\) the machine epsilon). See [Validation and errors](../guide/validation.md).

## Predictions

`predict()` returns \(\hat y = x'\hat\beta\). Without `new_data` it is evaluated on the estimation data. With `new_data` the frame must contain the columns of `x` (matched by name, in any order); do not include `const`: it is added automatically when the model has an intercept. `augment()` returns the same values as a `"predicted"` column attached to the source data.

### Confidence and prediction intervals

`augment(interval=...)` also attaches the columns `"lower"` and `"upper"`. For a row \(x_0\) (extended with a constant when the model has an intercept), let \(V\) be the covariance matrix of the coefficients (`cov_params`) and \(\hat y_0 = x_0'\hat\beta\). The limits are \(\hat y_0 \pm t_{1-\alpha/2,\,\mathrm{df}}\, s\), where \(1-\alpha\) is `confidence_level` (by default the level used in `fit()`) and the standard error \(s\) depends on `interval`:

\[
\texttt{"confidence"}: \; s = \sqrt{x_0' V x_0}, \qquad
\texttt{"prediction"}: \; s = \sqrt{\hat\sigma^2 + x_0' V x_0}
\]

The confidence interval is for the mean of \(y\) at \(x_0\); the prediction interval is for a new observation at \(x_0\), and adds the error variance \(\hat\sigma^2 = \mathrm{SSR}/(n-k)\). The confidence interval uses \(V\) of the chosen `cov_type` and the same degrees of freedom as the t-tests of the coefficients (\(G-1\) for `"cluster"`, \(n-k\) otherwise). The prediction interval is available only with `cov_type="classical"`, because the term \(\hat\sigma^2\) assumes errors with a constant variance; with any other `cov_type` it raises a `ValidationError`.

## Post-estimation diagnostics

The diagnostics are never computed by `fit()`; call them on the results. None of them depends on `cov_type`, and each returns a result with `statistic`, `p_value` and `distribution`, and, except for the Durbin-Watson test, `df` and `df_denom` (the Jarque-Bera result also has `skewness` and `kurtosis`, the RESET result has `powers` and `dropped_powers`, and the Durbin-Watson result has `nobs`, `method` and `alternative`).

The Jarque-Bera test (see below) uses only the residuals and has no auxiliary regression or `statistic` argument. The White, Breusch-Pagan and Breusch-Godfrey tests each regress a residual-based quantity on a set of auxiliary columns, and offer two versions chosen by `statistic`: `"lm"` (\(n R^2\) of the auxiliary regression, chi-squared) and `"f"` (the F test that the auxiliary coefficients are all zero). For the White and Breusch-Pagan tests the auxiliary regression always has a constant, \(q\) is the number of auxiliary columns excluding the constant, and the LM version has \(q\) degrees of freedom. The Breusch-Godfrey test differs in both respects: its degrees of freedom are \(m\), the number of lags, and its auxiliary regression adds no constant of its own (see below). The RESET test also has a `statistic` argument, but its two versions are defined from the residual sums of squares of two regressions (see below).

### `white_test()`

Tests the null of homoskedastic errors with the \(n R^2\) form of the statistic, which does not assume normal errors. The auxiliary regression is of \(\hat\varepsilon^2\) on the regressors, their squares and their pairwise products. The F version is \(F(q,\, n-q-1)\).

- The auxiliary regression always has a constant, even for a model fitted with `include_intercept=False`; `aux_terms` lists the terms, starting with `const`.
- Terms that are constant, or numerically identical to an earlier term (for example the square of a dummy variable), are dropped and listed in `dropped_terms`. So is a term that is nearly a linear combination of the constant and the terms before it, for example the square of a variable next to a stored column of its squares that was rounded when saved. Terms are checked in order (the regressors, then their squares, then the products), and the later term of a near-dependent pair is the one dropped. A term is dropped when the norm of its residual from regressing on the constant and the earlier terms is at most \(10^{-7}\) of its own norm, the tolerance that R's `lm` uses for aliasing. The columns are standardized before the check, whereas R applies the tolerance to the raw columns, so the two can differ for a column whose variation is below \(10^{-7}\) of its mean. `df` counts the terms that remain.
- Which term of a near-dependent pair is dropped changes the statistic. R's `lmtest::bptest(studentize = TRUE)`, given the White terms as its auxiliary formula, drops the same terms in the usual case and gives the same values. statsmodels' `het_white` keeps all of them, so its statistic and `df` differ.
- The check that there are more observations than auxiliary terms counts the terms before near-dependent ones are dropped.

### `breusch_pagan_test(variables=None, studentize=True)`

The auxiliary regression of \(\hat\varepsilon^2\) is on `variables` (a list of column names) instead of the regressors, their squares and products. By default `variables` is the model's regressors; it can also name columns that are not in the model. The constant is always included, and constant, duplicate and nearly dependent columns are dropped as for the White test. The F version is \(F(q,\, n-q-1)\).

By default (`studentize=True`) the LM statistic is Koenker's \(n R^2\), which does not assume normal errors. With `studentize=False` it is the original Breusch-Pagan statistic, which assumes normal errors:

\[
LM = \tfrac12\, \mathrm{ESS}, \qquad \mathrm{ESS} = \sum_i \big(\hat g_i - \bar g\big)^2,
\]

where \(\hat g_i\) are the fitted values of the auxiliary regression of \(g_i = \hat\varepsilon_i^2 / \hat\sigma^2\) on the constant and `variables`, \(\hat\sigma^2 = \frac1n \sum_i \hat\varepsilon_i^2\) and \(\bar g = 1\). It is chi-squared with \(q\) degrees of freedom. Equivalently \(LM = R^2 \sum_i (\hat\varepsilon_i^2 - \hat\sigma^2)^2 / (2\hat\sigma^4)\). The F version does not depend on `studentize`, because \(R^2\) is unchanged by rescaling the dependent variable.

### `breusch_godfrey_test(time, nlags)`

Tests the null of no autocorrelation of order up to `nlags`. The residuals are put in the order of the column `time`, and the auxiliary regression is of \(\hat\varepsilon_t\) on the model's own \(X\) and its `nlags` lags (\(\hat\varepsilon_{t-1}, \dots, \hat\varepsilon_{t-m}\), \(m\) = `nlags`). Lags before the start of the sample are set to zero, so the auxiliary regression always uses all \(n\) observations.

\[
\mathrm{LM} = n R^2 \sim \chi^2(m), \quad R^2 = 1 - \frac{\mathrm{SSR}_{\mathrm{aux}}}{\sum_t \hat\varepsilon_t^2}, \qquad
F = \frac{\big(\sum_t \hat\varepsilon_t^2 - \mathrm{SSR}_{\mathrm{aux}}\big)/m}{\mathrm{SSR}_{\mathrm{aux}}/(n-k-m)} \sim F(m,\, n-k-m)
\]

`time` and `nlags` have no defaults. The auxiliary regression uses `X` exactly as in the model, so no constant is added when the model has none.

Here \(R^2\) is measured against \(\sum_t \hat\varepsilon_t^2\), not against the variation of \(\hat\varepsilon\) around its mean (an uncentered \(R^2\)). With an intercept the residuals have mean zero and the two coincide. Without one they differ, and the definition used here is that of R's `lmtest::bgtest`; statsmodels adds a constant to the auxiliary regression in that case, so its value differs.

### `jarque_bera_test()`

Tests the null that the errors are normally distributed, from the skewness and the kurtosis of the residuals \(\hat\varepsilon_i\):

\[
JB = \frac{n}{6}\left(S^2 + \frac{(K-3)^2}{4}\right), \qquad
S = \frac{m_3}{m_2^{3/2}}, \quad K = \frac{m_4}{m_2^2}, \quad
m_j = \frac1n \sum_i \big(\hat\varepsilon_i - \bar{\hat\varepsilon}\big)^j .
\]

\(n\) is the number of observations and \(K\) is the kurtosis itself (3 for a normal distribution), not the excess kurtosis. Under the null \(JB\) is asymptotically chi-squared with 2 degrees of freedom, so `df = 2` and the p-value is \(e^{-JB/2}\). There is no adjustment for the number of estimated coefficients, so the p-value is only approximate in small samples. The residuals are centered at their mean, which matters for a model fitted with `include_intercept=False`, whose residuals need not average to zero. The statistic is undefined if the residuals are (numerically) constant.

### `reset_test(powers=(2, 3))`

Ramsey's RESET tests the null that the functional form of the model is correct. It adds powers of the fitted values \(\hat y_i = x_i'\hat\beta\) to the regressors and tests that their coefficients are all zero:

\[
y_i = x_i'\beta + \sum_{p \in P} \gamma_p\, \hat y_i^{\,p} + u_i, \qquad H_0:\ \gamma_p = 0 \ \text{for all } p \in P ,
\]

where \(P\) is `powers`. Let \(SSR_r\) and \(SSR_u\) be the residual sums of squares of the model and of the model with the added columns, \(k\) the number of columns of \(X\) (with the constant) and \(q\) the number of added columns. The F version is

\[
F = \frac{(SSR_r - SSR_u)/q}{SSR_u/(n-k-q)} \sim F(q,\, n-k-q),
\]

and the LM version is \(LM = n\,(SSR_r - SSR_u)/SSR_r\), chi-squared with \(q\) degrees of freedom. Both are `statistic="f"` and `statistic="lm"`.

- `powers` is a tuple or list of distinct integers, each 2 or more. A power of 1 is already in the model, a power of 0 is a constant, and negative or fractional powers are not defined for zero or negative fitted values. The default `(2, 3)` is the default of R and statsmodels.
- \(q\) is the rank of the added columns. Usually it is the number of powers. When the fitted values take only a few distinct values (for example when the model has a single 3-level regressor), a power can be a linear combination of the model's columns or of an earlier power: it is dropped, listed in `dropped_powers`, and `df` is smaller than `len(powers)`. If no power adds rank (a model of one 0/1 dummy), the statistic is undefined.
- The model's regressors are used as they are, so the test also applies to a model fitted with `include_intercept=False`. The fitted values are scaled by their largest absolute value before taking powers, which does not change the result.

### `durbin_watson_test(time)`

Tests the null of no first-order serial correlation of the errors. With the residuals \(\hat\varepsilon_t\) in the order of the `time` column,

\[
d = \frac{\sum_{t=2}^{n} (\hat\varepsilon_t - \hat\varepsilon_{t-1})^2}{\sum_{t=1}^{n} \hat\varepsilon_t^2} \approx 2(1 - \hat\rho) .
\]

\(d\) is near 2 without serial correlation, below 2 for positive and above 2 for negative autocorrelation. The test assumes fixed regressors (no lagged dependent variable) and normal errors. Its distribution depends on \(X\): with \(A\) the first-difference matrix (diagonal \(1, 2, \dots, 2, 1\), first sub- and super-diagonals \(-1\), all other entries 0), \(k\) the number of columns of \(X\) and \(M = I - X(X'X)^{-1}X'\), \(d = \varepsilon' M A M \varepsilon / \varepsilon' M \varepsilon\), which has the distribution of \(\sum_i \lambda_i z_i^2 / \sum_i z_i^2\) with \(z_i\) independent standard normal and \(\lambda_i\) the \(n-k\) largest eigenvalues of \(MAM\).

- `method="exact"` (default) computes \(P(d \le c) = P(\sum_i (\lambda_i - c) z_i^2 < 0)\) by numerical inversion of the characteristic function (Imhof's formula). It needs an \(n \times n\) eigendecomposition, \(O(n^3)\) time and \(O(n^2)\) memory; there is no automatic switch by sample size. All \(n-k\) eigenvalues are used. R's `dwtest()` discards eigenvalues not larger than its `tol` (default \(10^{-10}\)), so the two differ only when an eigenvalue is that close to zero.
- `method="normal"` uses a normal distribution with mean \(\mu = P/(n-k)\) and variance \(2(Q - P\mu)/((n-k)(n-k+2))\), where \(P = \operatorname{tr}(MA)\) and \(Q = \operatorname{tr}((MA)^2)\). It costs \(O(nk^2)\); use it for a large \(n\).

`alternative="greater"` (default, positive autocorrelation) gives \(P(d \le d_{\mathrm{obs}})\), `"less"` gives \(P(d \ge d_{\mathrm{obs}})\), and `"two-sided"` gives twice the smaller of the two. The result has no `df` or `df_denom`, and `distribution` is `"dw_exact"` or `"normal"`. The statistic is undefined if the residuals are all zero.
