# IV: definitions

**IV**: [Usage](../usage/iv.md) · [Options and results](../api/iv.md) · **Definitions**

This page defines what `IV` computes: the 2SLS, GMM, LIML and k-class estimators, the covariance estimators behind `cov_type`, the test distributions, and the diagnostics (weak instruments, overidentification, endogeneity, and the C statistic for exogeneity and instrument validity). For the arguments and return values see the [IV API reference](../api/iv.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md).

## Model and notation

The structural equation is \(y = X\beta + \varepsilon\) with \(n\) observations and \(k\) coefficients. \(X = [X_1, X_2]\) holds the exogenous regressors \(X_1\) (`x_exog`, plus the constant `const` when `include_intercept=True`) and the endogenous regressors \(X_2\) (`x_endog`), of which there are \(k_{\text{endog}}\). The instruments are \(Z = [X_1, Z_2]\), where \(Z_2\) are the excluded instruments (`instruments`), so \(Z\) has \(l\) columns. Identification needs the order condition \(l \ge k\), that is, at least as many excluded instruments as endogenous regressors; `fit()` checks it, but not the rank condition (see [What is not checked](../guide/validation.md#what-is-not-checked)).

Residuals are always the **structural residuals** \(\hat\varepsilon = y - X\hat\beta\), computed with the actual endogenous variables rather than their first-stage fitted values. `residuals` returns them.

## Weights: `weight`

`weight` turns every formula on this page into its weighted version by scaling each row by \(\sqrt{w_i}\).

With `weight` (every estimator except `"gmm"`), the weights \(w_i > 0\) are **analytic weights**: the error variance is proportional to \(1 / w_i\), as in [WLS](wls.md). Frequency and probability (sampling) weights are not supported. The estimate is that of the unweighted estimator applied to the data multiplied row by row by \(\sqrt{w_i}\): \(\tilde y_i = \sqrt{w_i}\,y_i\), \(\tilde X_i = \sqrt{w_i}\,X_i\) and \(\tilde Z_i = \sqrt{w_i}\,Z_i\), **including the constant column**, which becomes \(\sqrt{w_i}\). Every formula of this page then applies to the scaled data, with \(\tilde\varepsilon_i = \sqrt{w_i}\,\hat\varepsilon_i\) in place of \(\hat\varepsilon_i\): the covariance estimators, the first-stage statistics, the overidentification test, the Wu-Hausman test and the post-estimation diagnostics (`cragg_donald()`, `kleibergen_paap()` and `effective_f()`). The number of observations, the degrees of freedom and the small-sample corrections depend on \(n\), \(k\) and the number of clusters, not on the weights.

- Multiplying all weights by a constant changes no result: the weights are not normalized.
- `residuals` are on the original scale, \(y_i - x_i'\hat\beta\), not the weighted residuals \(\tilde\varepsilon_i\).
- \(R^2\) and the adjusted \(R^2\) use the weighted total sum of squares \(\sum_i w_i (y_i - \bar y_w)^2\), where \(\bar y_w\) is the weighted mean, centered when there is a constant.
- `first_stage` holds a [`WLSResults`](../api/wls.md) per endogenous variable (the first stage is the WLS regression with the same weight).
- `c_stat()` is not available for a weighted fit, and `estimator="gmm"` does not accept `weight`.
- In Fuller's modification (`fuller_alpha`), \(n\) is the number of observations, not the sum of the weights.

## Estimators: `estimator`

### `"2sls"` (default)

With the projection \(P_Z = Z(Z'Z)^{-1}Z'\) and \(\hat X = P_Z X\) (the fitted values of the first stages),

\[
\hat\beta = (X'P_Z X)^{-1} X'P_Z y
\]

### `"gmm"`

The moment conditions are \(E[z_i \varepsilon_i] = 0\). For a weight matrix \(W\),

\[
\hat\beta(W) = (X'Z W Z'X)^{-1} X'Z W Z'y
\]

`gmm_type` selects how \(W\) is obtained:

| `gmm_type` | Procedure |
|---|---|
| `"one_step"` | \(W = (Z'Z)^{-1}\) only. The point estimate is the 2SLS estimate. |
| `"two_step"` (default) | Estimate with \(W_0 = (Z'Z)^{-1}\), build \(S\) from its residuals, and re-estimate with \(W = S^{-1}\). |
| `"iterated"` | Repeat the second step, rebuilding \(S\) from the latest residuals, until every coefficient satisfies \(|\hat\beta_j - \hat\beta_j^{\text{prev}}| \le \max\big(\texttt{gmm\_tol}\cdot|\hat\beta_j^{\text{prev}}|,\ 10^{-8}\big)\), or until `gmm_max_iter` estimations (counting the first) have been run. |
| `"cue"` | Continuously updated GMM: minimize the Hansen J statistic over the coefficients, \(S\) being rebuilt at every trial value (below). |

\(S\) is the estimated covariance of the moments \(\sum_i z_i\hat\varepsilon_i\), chosen by `gmm_weight_type`:

| `gmm_weight_type` | \(S\) |
|---|---|
| `"classical"` | \(\hat\sigma^2 Z'Z\), with \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon / n\). With `"two_step"` this reproduces 2SLS, and the Hansen J statistic equals the Sargan statistic. |
| `"robust"` | \(\sum_i \hat\varepsilon_i^2 z_i z_i'\) |
| `"cluster"` | \(\sum_g \big(\sum_{i\in g} z_i\hat\varepsilon_i\big)\big(\sum_{i\in g} z_i\hat\varepsilon_i\big)'\), over the \(G\) groups of the column named in `cluster` |
| `"hac"` | The [OLS HAC estimator](ols.md#hac-kernel-hac) applied to \(z_i\hat\varepsilon_i\), with the kernel `hac_kernel` and the bandwidth `hac_bandwidth` |

With `hac_kernel="qs"`, the bandwidth has an upper limit: see [Limits of the `"qs"` bandwidth](#limits-of-the-qs-bandwidth).

The weight type determines the point estimate and the Hansen J statistic. The type of standard error is chosen independently by `cov_type` (except with [`windmeijer=True`](#windmeijer-correction-windmeijertrue)), but its value depends on the weight matrix, which enters the covariance formula. `gmm_type="one_step"` does not use a weight type; its Hansen J statistic (below) is computed with \(S = \hat\sigma^2 Z'Z\), \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon/n\), so it equals the Sargan statistic. A positive scalar multiple of \(S\) does not change \(\hat\beta\), so no small-sample factor is applied to \(S\).

`converged` and `n_iter` report the outcome: 2SLS has `n_iter = 1`, `"one_step"` and `"two_step"` are always converged with 1 and 2 estimations, and only `"iterated"` and `"cue"` can fail to converge. In that case `fit()` raises an error unless `raise_on_non_convergence=False`.

#### Continuously updated GMM: `gmm_type="cue"`

Use `gmm_type="cue"` to check whether a two-step result, or its Hansen J test, depends on the first-step estimate. It is the LIML estimator for the classical weight and a local minimum of the Hansen J statistic for the other weights; the details follow.

Two-step GMM builds \(S\) from the first-step residuals and then treats it as fixed. The continuously updated estimator (CUE; Hansen, Heaton and Yaron, 1996) lets \(S\) depend on the coefficients and minimizes the Hansen J statistic itself:

\[
\hat\beta_{\text{CUE}} = \arg\min_\beta\ J(\beta),\qquad
J(\beta) = m(\beta)'\,S(\beta)^{-1}\,m(\beta),\qquad m(\beta) = Z'(y - X\beta),
\]

where \(S(\beta)\) is the covariance of the moments \(z_i(y_i - x_i'\beta)\) of the chosen `gmm_weight_type`, built as above (no centering, no small-sample factor, and for `"hac"` the kernel, the bandwidth and the time order fixed beforehand). \(J\) is a sum, not divided by \(n\), like the Hansen J statistic. With the classical weight, \(S(\beta) = \hat\sigma^2(\beta) Z'Z\) and the CUE equals the LIML estimator.

- **What it is for.** Two-step GMM can be biased in finite samples when there are many moment conditions (Newey and Windmeijer, 2009), and its Hansen J test can reject a valid model too often in finite samples, in particular with many instruments or a robust weight matrix. The CUE does not use a first-step estimate of \(S\). If the J test of a two-step fit rejects, it is worth comparing it with the J test of a fit with `gmm_type="cue"`.
- **Computation.** The minimization starts from the two-step estimate with the same weight type, and uses an analytic gradient. \(J\) is not convex, so the result is a local minimum found from that starting point; no global search is made.
- **Covariance and diagnostics.** `cov_params` is the general sandwich of [GMM covariance](#gmm), evaluated at \(\hat\beta_{\text{CUE}}\) with \(W = S(\hat\beta_{\text{CUE}})^{-1}\); `cov_type` works as for the other types. The Hansen J statistic is \(J(\hat\beta_{\text{CUE}})\), with \(l - k\) degrees of freedom. `windmeijer=True` is not allowed, because the CUE does not have the dependence on a first-step estimate that the correction accounts for.
- **Convergence.** `gmm_max_iter` is the maximum number of optimizer iterations and `gmm_tol` the tolerance. The fit has converged when the optimizer stops on its own, not at the `gmm_max_iter` limit, **and** the Newton step from the final point is shorter than `gmm_tol` in units of the standard errors. Let \(\hat S\) be the weight matrix of the two-step fit and \(R\) a matrix with \(R'R = X'Z\hat S^{-1}Z'X\) (for example its Cholesky factor). The step length is \(\tfrac12\|R^{-\prime}\nabla_\beta J\|\), which does not depend on \(n\) or on the units of \(y\) and \(X\). Unlike `"iterated"`, the change in the coefficients is not a criterion: \(J\) is flat near its minimum, where a small step does not mean that the minimum has been reached. If the line search cannot make progress (for example because \(S(\beta)\) is singular at a trial value), the optimizer restarts from the best point found while that still lowers \(J\), and the result is judged by the same step length; `n_iter` is the number of optimizer iterations.
- **Fixed effects.** `FEIV` applies the same estimator to the within-transformed data: see [FEIV](fe_iv.md#continuously-updated-gmm-gmm_typecue).
- **Exactly identified models.** The moments can then be set to zero, so the estimate is the 2SLS estimate whatever the weight. No optimization is run: `n_iter = 2`, `converged=True`, and there is no Hansen J statistic.

References: Hansen, Heaton and Yaron (1996), "Finite-sample properties of some alternative GMM estimators", Journal of Business & Economic Statistics 14(3); Newey and Windmeijer (2009), "Generalized method of moments with many weak moment conditions", Econometrica 77(3).

### `"liml"` and `"kclass"`: the k-class

With \(M_Z = I - P_Z\), the **k-class** estimator with constant \(\kappa\) is

\[
\hat\beta(\kappa) = H^{-1} X'(I - \kappa M_Z) y, \qquad H = X'(I - \kappa M_Z) X = \hat X'\hat X - (\kappa - 1)\, V'V,
\]

where \(\hat X = P_Z X\) and \(V = M_Z X\) holds the first-stage residuals (its columns for \(X_1\) are zero). \(\kappa = 0\) gives the OLS coefficients and \(\kappa = 1\) the 2SLS ones. `kappa` in the results is the \(\kappa\) that was used.

- **`"kclass"`** takes \(\kappa\) from `kappa`, a finite number of at least 0. `fit()` raises an error if \(H\) is not positive definite, which can only happen with \(\kappa > 1\).
- **`"liml"`** is limited-information maximum likelihood (Anderson and Rubin, 1949). With \(Y = [y, X_2]\) and \(M_1 = I - X_1(X_1'X_1)^{-1}X_1'\) (the identity when there is no exogenous regressor),

\[
\kappa_{\mathrm{LIML}} = \lambda_{\min}\Big( (Y'M_Z Y)^{-1} (Y'M_1 Y) \Big) \ge 1 .
\]

  Equivalently, it is the minimum over \(b\) of \((y - X_2 b)'M_1(y - X_2 b) / (y - X_2 b)'M_Z(y - X_2 b)\), which also defines it when \(Y'M_Z Y\) is singular, for example when an endogenous variable, an instrument and other regressors satisfy an exact linear identity. When the model is exactly identified, \(\kappa_{\mathrm{LIML}} = 1\) and the estimate is the 2SLS estimate.
- **Fuller's modification** (`fuller_alpha`, Fuller 1977) uses \(\kappa = \kappa_{\mathrm{LIML}} - \alpha/(n - l)\), with \(\alpha > 0\). Unlike LIML, it has finite moments; \(\alpha = 1\) and \(\alpha = 4\) are the usual choices. \(\kappa\) would be negative for \(\alpha > \kappa_{\mathrm{LIML}}(n - l)\), and `fit()` raises a `ComputationError` there; with the usual choices this can only happen in very small samples.

With a classical weight, the CUE of the GMM estimator has the same coefficients as LIML; the standard errors and test distributions differ.

References: Anderson and Rubin (1949), "Estimation of the parameters of a single equation in a complete system of stochastic equations", Annals of Mathematical Statistics 20; Fuller (1977), "Some properties of a modification of the limited information estimator", Econometrica 45.

## Covariance of the coefficients: `cov_type`

The covariance matrix of the coefficients, for every estimator, is available as `cov_params` on the results; the standard errors are the square roots of its diagonal.

### 2SLS

Every option is a sandwich \((\hat X'\hat X)^{-1}\hat S(\hat X'\hat X)^{-1}\) built on \(\hat X\) and the structural residuals, except `"classical"`. Here \(\hat S\) is the middle term of the sandwich, as in [OLS](ols.md#covariance-of-the-coefficients-cov_type); it is not the moment covariance \(S\) of the GMM weight matrix. Note that \(\hat X'\hat X = X'P_ZX\).

| `cov_type` | Covariance |
|---|---|
| `"classical"` (default) | \(\hat\sigma^2 (X'P_ZX)^{-1}\), \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon/(n-k)\) |
| `"hc0"` to `"hc3"` | \(\hat S = \sum_i c_i \hat\varepsilon_i^2 \hat x_i\hat x_i'\), with the same \(c_i\) as in [OLS](ols.md#hc0-to-hc3-heteroskedasticity-robust) and the leverage \(h_{ii} = \hat x_i'(X'P_ZX)^{-1}\hat x_i\) |
| `"hac"` | The HAC estimator of [OLS](ols.md#hac-kernel-hac) on \(\hat x_i\hat\varepsilon_i\); `hac_time` is required |
| `"cluster"` | The cluster estimator of [OLS](ols.md#cluster-cluster-robust) on \(\hat x_i\hat\varepsilon_i\), with the factor \(\frac{G}{G-1}\cdot\frac{n-1}{n-k}\) |

The small-sample factors use \(k\), the number of coefficients of the structural equation, not the number of instruments \(l\).

### LIML and k-class

`"classical"` is \(\hat\sigma^2 H^{-1}\), with \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon/(n-k)\). Every other option is \(H^{-1}\hat S H^{-1}\), where \(\hat S\) is the middle term of the 2SLS table above: the scores are \(\hat x_i\hat\varepsilon_i\), with \(\hat X = P_Z X\) and the structural residuals of the estimate, and the leverage of `"hc2"` and `"hc3"` is that of 2SLS, \(\hat x_i'(\hat X'\hat X)^{-1}\hat x_i\). Only \(H\) differs from 2SLS.

!!! note "The robust standard errors are built for \(\kappa\) close to 1"
    The scores \(\hat x_i\hat\varepsilon_i\) are justified when \(\sqrt n(\kappa - 1) \to 0\), which holds for LIML, and for Fuller's modification when \(\alpha\) is small relative to \(n - l\). A \(\kappa\) fixed away from 1 has no such justification: when the regressors in `x_endog` are in fact endogenous, such a k-class estimator is not consistent for \(\beta\), so its standard errors (the classical ones included), tests and confidence intervals are not valid inference about \(\beta\). In particular, at \(\kappa = 0\) the coefficients and the classical standard errors equal those of OLS, but the robust, cluster and HAC standard errors do **not**: use [`OLS`](ols.md) for OLS.

### GMM

Except with [`windmeijer=True`](#windmeijer-correction-windmeijertrue), the covariance is the general sandwich

\[
\widehat{\mathrm{Var}}(\hat\beta) = B^{-1}\big(X'Z\,W\hat\Omega W\,Z'X\big)B^{-1}, \qquad B = X'ZWZ'X
\]

where \(W = S^{-1}\) is the weight matrix actually used for the point estimate and \(\hat\Omega\) is the covariance of the moments \(z_i\hat\varepsilon_i\) for `cov_type` (the counterpart of \(S\), with the small-sample factors below). The simplification to \(B^{-1}\) for an efficient weight matrix is not taken, so without `windmeijer=True` `gmm_weight_type` and `cov_type` can differ freely.

| `cov_type` | \(\hat\Omega\) |
|---|---|
| `"classical"` | \(\hat\sigma^2 Z'Z\), with \(\hat\sigma^2 = \sum_i(\hat\varepsilon_i - \bar\varepsilon)^2/(n-k)\) (centered residuals) |
| `"hc0"` | \(\sum_i \hat\varepsilon_i^2 z_i z_i'\) |
| `"hc1"` | `"hc0"` multiplied by \(n/(n-k)\) |
| `"hc2"`, `"hc3"` | \(\sum_i c_i \hat\varepsilon_i^2 z_i z_i'\) with \(c_i = 1/(1-h_{ii})\) or \(1/(1-h_{ii})^2\), \(h_{ii} = z_i'(Z'Z)^{-1}z_i\) |
| `"cluster"` | the cluster form of \(S\) above, multiplied by \(\dfrac{G}{G-1}\cdot\dfrac{n-1}{n-k}\) |
| `"hac"` | the HAC form of \(S\) above, with no small-sample factor |

As for 2SLS, the factors use \(k\), the number of coefficients of the structural equation, not \(l\). The weight matrix \(S\) used for the point estimate has no small-sample factor.

### Windmeijer correction: `windmeijer=True`

The covariance of two-step GMM above treats the weight matrix \(S(\hat\beta_1)^{-1}\) as known, although it is built from the first-step estimate \(\hat\beta_1\). In small samples, and with many instruments, this makes the standard errors too small. Windmeijer (2005) corrects the covariance for the estimation of \(\hat\beta_1\). The point estimate and the Hansen J statistic are not changed; only `cov_params` is, and with it the standard errors, test statistics, p-values, confidence intervals and the overall Wald test.

With \(W = S(\hat\beta_1)^{-1}\), \(G = Z'X\), \(\hat\varepsilon_2 = y - X\hat\beta_2\) and \(W_0 = (Z'Z)^{-1}\), the first-step weight matrix:

\[
V_2 = (G'WG)^{-1}, \qquad
V_1 = (G'W_0G)^{-1}G'W_0\,S(\hat\beta_1)\,W_0G(G'W_0G)^{-1},
\]

\[
D_j = -V_2\,G'W\,\frac{\partial S(\hat\beta_1)}{\partial\beta_j}\,W\,Z'\hat\varepsilon_2 \quad (j = 1,\dots,k), \qquad D = [D_1\ \cdots\ D_k],
\]

\[
\widehat{\mathrm{Var}}_W(\hat\beta_2) = c\,\big(V_2 + D V_2 + V_2 D' + D V_1 D'\big).
\]

\(V_2\) is the variance of efficient GMM, \(V_1\) is the variance of the first-step estimator, and \(D = \partial\hat\beta_2/\partial\hat\beta_1'\) measures how the first-step estimate moves the second-step estimate (it uses \(\partial W/\partial\beta_j = -W(\partial S/\partial\beta_j)W\)). \(S\) is a quadratic form in the scores \(z_i\hat\varepsilon_i\), so \(\partial S/\partial\beta_j\) follows from \(\partial\hat\varepsilon_i/\partial\beta_j = -x_{ij}\) for the robust, cluster and HAC weights. The small-sample factor \(c\) is the one of `cov_type` in the table above (\(n/(n-k)\) for `"hc1"`, \(\frac{G}{G-1}\cdot\frac{n-1}{n-k}\) for `"cluster"`, 1 for `"hc0"` and `"hac"`).

The leading term \(V_2\) is built from \(S(\hat\beta_1)\), whereas the uncorrected sandwich above uses \(\hat\Omega\) from the second-step residuals, so the two differ even apart from the correction terms when the model is overidentified. When it is just identified, \(D = 0\) and the corrected covariance equals the uncorrected one.

`windmeijer=True` requires `estimator="gmm"`, `gmm_type="two_step"`, and `gmm_weight_type` of `"robust"`, `"cluster"` or `"hac"`. With `"classical"`, \(S(\beta)\) changes only by a scalar and the correction is identically zero. `cov_type` has to match the weight: `"hc0"` or `"hc1"` for `"robust"`, `"cluster"` for `"cluster"`, `"hac"` for `"hac"`, with the same `cluster`, `hac_kernel`, `hac_bandwidth` and `hac_time`. `"hc2"`, `"hc3"` and `"classical"` are not a weight matrix of this form. `"one_step"` has no second step, and `"iterated"` and `"cue"` do not have the dependence on a single first-step estimate that the correction accounts for. Otherwise `fit()` raises a `ValidationError`.

Reference: Windmeijer (2005), "A finite sample correction for the variance of linear efficient two-step GMM estimators", Journal of Econometrics 126(1).

### Clusters

With `cov_type="cluster"`, `fit()` raises an error with fewer than two clusters, and also when the number of clusters \(G\) does not exceed the number of slope coefficients of the structural equation.

The second condition comes from the rank of the covariance of the slopes, which is built from one sum per cluster: of \(\hat x_i\hat\varepsilon_i\) for 2SLS, LIML and the k-class, and of \(X'ZW z_i\hat\varepsilon_i\) for GMM. With 2SLS (and any k-class estimate with \(\kappa = 1\)) and with GMM, these sums add up to zero over the clusters, so the rank is at most \(G-1\) and the covariance is singular when the condition fails. The exceptions are LIML and the k-class when \(\kappa \ne 1\), and an overidentified model with `gmm_type="cue"`: there the sums do not add up to zero and the bound is \(G\). `fit()` requires the same number of clusters, although with \(G\) equal to the number of slope coefficients the covariance need not be singular.

For `gmm_weight_type="cluster"` the weight matrix \(S\) is \(l \times l\) and has rank at most \(G\) (at most \(G-1\) when just identified, because the moments then sum to zero), so `fit()` raises an error unless \(G \ge l\) when overidentified with `gmm_type="two_step"`, or \(G > l\) when just identified or with `gmm_type="iterated"` or `"cue"`.

The stricter condition for `"iterated"` and `"cue"` is needed because, when \(G = l\) and \(S(\beta)\) is invertible, \(m(\beta)' S(\beta)^{-1} m(\beta) = G\) for every \(\beta\), with \(m(\beta) = Z'(y - X\beta)\). The objective of the CUE is then constant, and the iterated estimator either reports that same value or drifts towards coefficients where \(S\) is singular.

### Limits of the `"qs"` bandwidth

With `hac_kernel="qs"`, the bandwidth \(L\) (`hac_bandwidth`, or the automatic value when omitted) has an upper limit that depends on the result: \(1.2\,n/L\) has to exceed the number in the table, where \(n\) is the number of observations. The matrix of weights between observations has an effective rank of only about that ratio (see [OLS](ols.md#hac-kernel-hac)). The automatic bandwidth can be above the limit too, when that number is large relative to \(n\). A row applies when the setting that the result uses is `"hac"`: `gmm_weight_type` for the GMM weight matrix and for `c_stat()` after `estimator="gmm"`, and `cov_type` for everything else. Below, \(l\) is the number of instruments including the exogenous regressors and the constant, \(m\) the number of excluded instruments and \(k_2\) the number of endogenous variables.

| Result | \(1.2\,n/L\) has to exceed | Otherwise |
|---|---|---|
| Covariance of the structural equation | the number of slope coefficients | `fit()` raises `ValidationError` (`HAC_QS_BANDWIDTH_TOO_LARGE`) |
| GMM weight matrix | \(l\) | `fit()` raises `ValidationError` (`HAC_QS_BANDWIDTH_TOO_LARGE`) |
| Overall F test of a first stage | the number of its slope coefficients | that test is `None` |
| Overidentification test of 2SLS and LIML | \(l\) | `None` |
| Wu-Hausman test | the number of slope coefficients of its augmented regression | `None` |
| `kleibergen_paap()` | \(m - k_2 + 1\) | `ComputationError` |
| `effective_f()` | \(m\) | `ComputationError` |
| [`c_stat()`](#exogeneity-and-instrument-validity-post-estimation-c_stat) | the number of columns of \(Z_{\mathrm{full}}\) | `ComputationError` |

## Test distributions and confidence intervals

| | Coefficient statistics | Overall test | Degrees of freedom |
|---|---|---|---|
| `"2sls"`, `"liml"`, `"kclass"` | t | F | \(n-k\); \(G-1\) with `cov_type="cluster"` |
| `"gmm"` | normal | chi-squared | none |

GMM is an asymptotic estimator with no finite-sample degrees of freedom, so it uses the normal distribution; 2SLS, LIML and the k-class use the t and F distributions in the same way as [OLS](ols.md#test-distributions-and-confidence-intervals). `stat_dist` and `wald_dist` report which was used, and `stat_df` is `None` for GMM.

## Overall test and fit statistics

### Overall test

The overall test, `wald_statistic`, is the Wald test that all \(q\) slope coefficients are zero, using the covariance chosen by `cov_type` (\(\hat\Sigma_s\) is the block of the covariance matrix of the slopes \(\hat\beta_s\)):

\[
\mathrm{Wald} = \hat\beta_s'\hat\Sigma_s^{-1}\hat\beta_s, \qquad
\text{2SLS, LIML, k-class: } F = \mathrm{Wald}/q \sim F(q, \mathrm{df}), \qquad \text{GMM: } \mathrm{Wald} \sim \chi^2(q)
\]

### Fit statistics

\(R^2 = 1 - \mathrm{SSR}/\mathrm{SST}\) and the adjusted \(R^2\) are computed from the structural residuals, with \(\mathrm{SST}\) as in [OLS](ols.md#fit-statistics). Because the structural residuals are not least-squares residuals, \(R^2\) can be low or even negative, and it is not the share of variance explained by the instruments. A perfect fit (residuals zero up to rounding) is rejected, because the standard errors are then not defined.

## Diagnostics

The three diagnostics of this section are fields computed by `fit()`. [Post-estimation diagnostics](#post-estimation-diagnostics) lists the methods.

### Weak instruments: `weak_instrument_f_statistics`

For each endogenous variable \(x_{2j}\), the first-stage regression is \(x_{2j} \sim X_1 + Z_2\). The statistic is the partial F test that the coefficients of the \(m\) excluded instruments are jointly zero after partialling out \(X_1\):

\[
F_j = \frac{(\mathrm{SSR}_r - \mathrm{SSR}_u)/m}{\mathrm{SSR}_u/(n-l)} \sim F(m, n-l)
\]

where \(\mathrm{SSR}_r\) is the residual sum of squares of the restricted regression on \(X_1\) alone and \(\mathrm{SSR}_u\) of the first stage. It is always computed under homoskedasticity and does not depend on `cov_type`. Unlike the post-estimation methods below, it comes with no critical values and no weak/strong verdict; a commonly quoted rule of thumb is a value above about 10. For joint statistics and critical values, and for statistics that are robust to heteroskedasticity, clustering and autocorrelation, use the post-estimation methods below.

### Overidentification: `overid_statistic`

Chi-squared with \(l - k\) degrees of freedom (`overid_df`); `None` when just identified, with `estimator="kclass"`, and in the cases listed in the last detail below. `overid_test` says which test the statistic is: `"sargan"` or `"hansen_j"`, as in the table. It names the formula, not the value, so `estimator="gmm"` is always `"hansen_j"`, even where the value equals the Sargan statistic (a classical weight, or `gmm_type="one_step"`). It is `None` exactly when `overid_statistic` is `None`.

| `estimator` | Statistic |
|---|---|
| `"2sls"`, `cov_type="classical"` | Sargan: \(\hat\varepsilon' Z (Z'Z)^{-1} Z'\hat\varepsilon / \hat\sigma^2\), with \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon/n\). Assumes homoskedastic errors. |
| `"2sls"`, any other `cov_type` | Hansen J with the weight matrix of the covariance, evaluated at the GMM estimate that uses this weight matrix (below). Robust to the heteroskedasticity, clustering or autocorrelation that `cov_type` allows for. |
| `"gmm"` | Hansen J: \((Z'\hat\varepsilon)' S^{-1} (Z'\hat\varepsilon)\), with the weight matrix used for the point estimate, so it follows `gmm_weight_type`. |
| `"liml"` | The two 2SLS statistics above, with the residuals of the LIML (or Fuller) estimate wherever the 2SLS residuals are used (the Sargan formula, or step 1 below). |
| `"kclass"` | `None`: for an arbitrary \(\kappa\) the statistic has no chi-squared distribution. |

For 2SLS with a `cov_type` other than `"classical"`, the statistic is computed in three steps.

1. Take the 2SLS residuals \(\tilde\varepsilon = y - X\hat\beta_{\text{2SLS}}\).
2. Build the weight matrix \(S\) from \(\tilde\varepsilon\), as in [the weight types of the GMM estimator](#gmm):
    - `"hc0"` to `"hc3"`: \(\sum_i \tilde\varepsilon_i^2 z_i z_i'\);
    - `"cluster"`: the sum over clusters of the outer products of the cluster score sums \(\sum_{i \in g}\tilde\varepsilon_i z_i\);
    - `"hac"`: the kernel sum \(\Gamma_0 + \sum_{h \ge 1} w_h(\Gamma_h + \Gamma_h')\), where \(\Gamma_h = \sum_{t=h+1}^{n}\tilde\varepsilon_t\tilde\varepsilon_{t-h}z_tz_{t-h}'\), the observations are in the order of `hac_time`, and the weights \(w_h\), the lags and the bandwidth (`hac_kernel`, `hac_bandwidth`) are those of [the OLS definition](ols.md#hac-kernel-hac).
3. Compute the GMM estimate \(\hat\beta_S = (X'Z S^{-1} Z'X)^{-1} X'Z S^{-1} Z'y\), its residuals \(\hat\varepsilon = y - X\hat\beta_S\), and the statistic \(J = (Z'\hat\varepsilon)' S^{-1} (Z'\hat\varepsilon)\), not divided by \(n\).

The result equals the Hansen J of the two-step GMM estimator with the same weight type.

The Hansen J test of a two-step fit can reject a valid model too often when there are many instruments or a robust weight matrix; `gmm_type="cue"` is [an alternative](#continuously-updated-gmm-gmm_typecue) that does not estimate \(S\) at a first-step estimate.

Three details:

- **It is not \((Z'\tilde\varepsilon)' S^{-1} (Z'\tilde\varepsilon)\), the quadratic form at the 2SLS residuals.** 2SLS does not use \(S^{-1}\) as its weight. When the errors are not homoskedastic, \(Z'\tilde\varepsilon\) has a singular asymptotic variance of rank \(l - k\) that is not \(S\), and \(S^{-1}\) is not its generalized inverse, so that statistic is not chi-squared in large samples. Evaluating \(J\) at \(\hat\beta_S\) restores the chi-squared limit with \(l - k\) degrees of freedom.
- **`"hc0"`, `"hc1"`, `"hc2"` and `"hc3"` give the same value.** \(S\) has no small-sample factor and no leverage adjustment, as with `gmm_weight_type="robust"`; the statistic depends on the scale of \(S\), so a factor such as \(n/(n-k)\) would change it. The same holds for the cluster factor \((G/(G-1))((n-1)/(n-k))\).
- **The statistic is `None` when \(S\) is singular.** With `cov_type="cluster"` this always happens when there are fewer clusters \(G\) than columns \(l\) of \(Z\) (the exogenous regressors, including the constant, and the excluded instruments): \(S\) is a sum of \(G\) rank-one matrices. With any covariance it can also happen because \(S\), or the matrix \(Z'X\) weighted by it, is numerically close to singular, for example with nearly collinear regressors; this is rare. For 2SLS and LIML with `cov_type="hac"` and `hac_kernel="qs"`, it is also `None` when \(1.2\,n/L\) does not exceed \(l\) (see [Limits of the `"qs"` bandwidth](#limits-of-the-qs-bandwidth)). The fit itself still succeeds and the other results are reported. `gmm_weight_type="cluster"` with too few clusters raises an error instead, because the weight is needed for the point estimate.

### Endogeneity: `wu_hausman_statistic`

The regression-based (control function) version: the first-stage residuals \(\hat v\) are added to the structural equation, \(y \sim X + \hat V\), and the F test that the coefficients of \(\hat V\) are jointly zero is reported, with the covariance given by the `cov_type` of the fit (the formulation of linearmodels' `wooldridge_regression`).

linearmodels reports the Wald statistic of this regression with a chi-squared reference. Here that statistic is divided by the number of endogenous variables and compared with an F distribution. The degrees of freedom are the number of endogenous variables and the residual degrees of freedom of the augmented regression, \(n - k - k_{\text{endog}}\) (\(G - 1\) with `cov_type="cluster"`).

It is computed with every estimator, and the reference distribution is F for all of them (unlike the z and chi-squared tests of the GMM coefficients, this is the Wald test of a least-squares regression). The augmented regression is a least-squares regression that uses neither the second-stage coefficients nor the GMM weight, so for the same data and `cov_type` the value is the same with every `estimator`; [`c_stat()`](#exogeneity-and-instrument-validity-post-estimation-c_stat) is the test that uses the GMM weight. It is `None` when the augmented regression cannot be estimated: it has \(k_{\text{endog}}\) more columns than the structural equation, so there may be too few observations or clusters, or it may fit perfectly. With `cov_type="hac"` and `hac_kernel="qs"`, it is also `None` when \(1.2\,n/L\) does not exceed the number of slope coefficients of the augmented regression (see [Limits of the `"qs"` bandwidth](#limits-of-the-qs-bandwidth)); `fit()` itself still succeeds.

## Post-estimation diagnostics

The diagnostics of this section are methods: `fit()` never computes them.

### Weak instruments, post-estimation

`cragg_donald()`, `kleibergen_paap()` and `effective_f()` are methods, not fields: they are never computed by `fit()`. Each re-reads the variables from the copy of the data kept at `fit()` and recomputes the statistic on every call, and each works the same for every estimator (except for the critical values, below). For GMM, `kleibergen_paap()` and `effective_f()` follow `cov_type` (with `cluster`, `hac_kernel`, `hac_bandwidth` and `hac_time`), not `gmm_weight_type`, and `cragg_donald()` follows neither.

Partial out the exogenous regressors \(X_1\) (\(k_1\) columns, including the constant if there is one) from the endogenous variables \(X_2\) (\(k_2\) columns) and from the excluded instruments \(Z_2\) (\(m\) columns), giving \(\tilde X_2\) and \(\tilde Z_2\). Write \(l = k_1 + m\).

#### Cragg-Donald: `cragg_donald()`

With \(A_{\mathrm{CD}} = \tilde X_2' P_{\tilde Z_2} \tilde X_2\), \(S_{\mathrm{CD}} = \tilde X_2' M_{\tilde Z_2} \tilde X_2\) and \(G_{\mathrm{CD}} = S_{\mathrm{CD}}^{-1/2\prime} A_{\mathrm{CD}}\, S_{\mathrm{CD}}^{-1/2}\),

\[
\mathrm{CD} = \lambda_{\min}(G_{\mathrm{CD}})\,\frac{n - k_1 - m}{m}
\]

(Cragg and Donald, 1993). It assumes homoskedastic errors, does not depend on `cov_type`, has no p-value, and with one endogenous variable equals the partial F statistic above.

It is compared with the Stock-Yogo critical values (Stock and Yogo, 2005). They are tabulated for the 2SLS relative bias (1 to 3 endogenous variables, \(m\) from \(k_2 + 2\) to 30) and for the size distortion of the 5% Wald test of 2SLS (1 or 2 endogenous variables, \(m\) from \(k_2\) to 30). A statistic above the critical value for a level rejects, at the 5% significance level, the null that the instruments are weak at that level. Outside the tables the statistic is valid and the critical values are `None`. They are also `None` for `estimator="liml"` and `"kclass"`: the tables are for 2SLS, and Stock and Yogo give separate tables for LIML and Fuller, which this package does not include.

With more than 30 excluded instruments (\(m > 30\)) the critical values are `None` and are not extrapolated. The values are taken from Tables 1 and 2 of the working-paper version of Stock and Yogo (2005), NBER Technical Working Paper 284 (see the references), which stop at 30. This package provides no values beyond 30.

The values also assume a fixed number of instruments as the sample size grows, so they are not reliable when the number of instruments is large relative to the sample size.

#### Kleibergen-Paap: `kleibergen_paap()`

Both statistics (Kleibergen and Paap, 2006) are built from the first-stage coefficient matrix after scaling the columns of \(\tilde X_2\) and \(\tilde Z_2\) to mean square one (the statistics do not depend on the scale). With \(\hat Q_{ZZ} = \tilde Z_2'\tilde Z_2/n = C_Z C_Z'\), \(\hat Q_{XX} = \tilde X_2'\tilde X_2/n = C_X C_X'\) (lower-triangular Cholesky factors) and \(\hat Q_{ZX} = \tilde Z_2'\tilde X_2/n\), let \(\hat\Theta = C_Z^{-1}\hat Q_{ZX}C_X^{-1\prime}\) (\(m \times k_2\)) have the singular value decomposition \(\hat\Theta = U D V'\). Take \(V_\perp\), the right singular vector of the smallest singular value, and \(U_\perp\), the \(m - k_2 + 1\) left singular vectors from the \(k_2\)-th on, and set \(\hat\lambda = U_\perp'\hat\Theta V_\perp\), a vector of length \(m - k_2 + 1\). The observation scores in the direction of \(\hat\lambda\) are

\[
\psi_i = \bigl(V_\perp' C_X^{-1} u_i\bigr)\,\bigl(U_\perp' C_Z^{-1}\tilde z_i\bigr),
\]

and \(\hat V_\lambda\) is their covariance, chosen by `cov_type` (with `cluster`, `hac_kernel`, `hac_bandwidth`, `hac_time`).

- The **rk LM statistic** takes \(u_i = \tilde x_i\) and is \(n\,\hat\lambda'\hat V_\lambda^{-1}\hat\lambda\). It tests that the first-stage coefficient matrix has less than full column rank (underidentification); under the null it is chi-squared with \(m - k_2 + 1\) degrees of freedom. It has no further small-sample factor.
- The **rk Wald F statistic** takes \(u_i = \hat e_i\), the residual of the first stage \(\tilde X_2 \sim \tilde Z_2\). With \(W_{\mathrm{rk}} = n\,\hat\lambda'\hat V_\lambda^{-1}\hat\lambda\) for these scores, \(F = \kappa\,W_{\mathrm{rk}}/m\), where the factor \(\kappa\) is the small-sample convention of `cov_type`:

| `cov_type` | \(\kappa\) |
|---|---|
| `"classical"`, `"hac"` | \((n - l)/n\) |
| `"cluster"` | \((n - l)(G - 1)/(G(n - 1))\), with \(G\) clusters |
| `"hc0"`, `"hc2"`, `"hc3"` | 1 |
| `"hc1"` | 1 (see below) |

`"hc2"` and `"hc3"` scale each score by the leverage of \([X_1, Z_2]\). `"hc1"` multiplies \(\hat V_\lambda\) by \(n/(n - l)\), in the rk LM statistic as well as in the rk Wald F, so the LM statistic under `"hc1"` is the `"hc0"` value times \((n - l)/n\). With `cov_type="classical"` the rk Wald F equals the Cragg-Donald statistic. With `"cluster"` both statistics need more clusters than the degrees of freedom of the LM statistic, \(G > m - k_2 + 1\): the cluster scores of the Wald F sum to zero, so their covariance is singular otherwise, and with \(G = m - k_2 + 1\) the LM statistic equals \(G\) whatever the data. The two statistics are still computed independently, and either can be `None`. Rejecting the LM test does not show that the instruments are strong, because its null is underidentification. The rk Wald F has no p-value or critical values here: it is the robust counterpart of the Cragg-Donald statistic, and comparing it with the Stock-Yogo values is only a heuristic.

#### Effective F: `effective_f(alpha=0.05)`

For one endogenous variable (\(k_2 = 1\), \(\tilde x_2\) is the endogenous variable after partialling out \(X_1\)), with the instruments normalized so that \(\tilde Z_2'\tilde Z_2/n = I\), \(\hat\pi = \tilde Z_2'\tilde x_2/n\) and \(\hat V_2\) the covariance of \(\hat\pi\) under `cov_type` (\(\hat W_2 = n \hat V_2\)), the statistic of Montiel Olea and Pflueger (2013) is

\[
F_{\mathrm{eff}} = \frac{\hat\pi'\hat\pi}{\mathrm{tr}(\hat V_2)}.
\]

The null hypothesis is that the instruments are weak: that the worst-case Nagar bias of 2SLS exceeds a fraction \(\tau\) of a benchmark. The benchmark is the bias when the instruments are completely uninformative and the errors of the two equations are perfectly correlated; with homoskedastic errors it is the OLS bias, as in Stock and Yogo (2005). The critical value for \(\tau\) is the upper \(\alpha\) point of a non-central chi-squared distribution with \(K_{\mathrm{eff}}\) degrees of freedom and non-centrality \(c K_{\mathrm{eff}}\), divided by \(K_{\mathrm{eff}}\) (the Patnaik approximation), where

\[
K_{\mathrm{eff}} = \frac{\mathrm{tr}(\hat W_2)^2 (1 + 2c)}{\mathrm{tr}(\hat W_2^2) + 2c\, \mathrm{tr}(\hat W_2)\lambda_{\max}(\hat W_2)},
\]

with \(c = 1/\tau\) for `simplified_critical_values` and \(c = B_{\max}/\tau\) for `critical_values`. The bound \(B_{\max} \le 1\) (`bias_bound`) is the supremum, over the structural coefficient and the direction of the first-stage coefficients, of the Nagar bias relative to the benchmark; it uses the joint covariance of the reduced-form coefficients of `y` and of the endogenous variable, so `critical_values` depends on `y`. If `statistic` exceeds the critical value for \(\tau\), the null is rejected at level `alpha`; the thresholds are \(\tau\) = 5%, 10%, 20% and 30%. With a classical covariance the statistic equals the Cragg-Donald statistic. `critical_values` and `bias_bound` are `None` when the bound is not defined, which includes the case where the reduced-form errors of `y` and of the endogenous variable are almost proportional. The covariance \(\hat W_2\) must be positive definite, which needs enough observations or clusters.

With one excluded instrument the 2SLS estimator has no finite mean, and with two it has a finite mean but no finite variance (the moments of 2SLS exist up to the degree of overidentification; Kinal, 1980). A bias-based critical value then rests on the Nagar approximation alone and is a weaker guide. The values are still computed. Prefer `simplified_critical_values`, which are the more conservative set (with one excluded instrument the two sets are identical). Under a classical covariance with two excluded instruments the Nagar bias is zero, so `bias_bound` is 0 and `critical_values` take the same value for every \(\tau\).

The critical values and `bias_bound` of `effective_f()` concern the bias of 2SLS, so they are `None` for `estimator="liml"` and `"kclass"`; the statistic is the same. Montiel Olea and Pflueger also derive critical values for LIML, which this package does not include.

#### When a diagnostic cannot be computed

If no statistic can be computed for the data (for example the instruments are collinear with the exogenous regressors, or the covariance of the scores is singular), the method raises a `ComputationError` instead of returning a missing value. Some fields can still be `None` when the statistic itself is defined: one of the two Kleibergen-Paap statistics, the Stock-Yogo critical values outside the published tables, and the `critical_values` and `bias_bound` of `effective_f()`. With `estimator="liml"` or `"kclass"`, all critical values of `cragg_donald()` and `effective_f()`, and `bias_bound`, are `None`. In addition, `effective_f()` raises a `ValidationError` unless the model has exactly one endogenous variable and `alpha` is strictly between 0 and 1.

References: Kinal (1980), "The existence of moments of k-class estimators", Econometrica 48; Cragg and Donald (1993), "Testing identifiability and specification in instrumental variable models", Econometric Theory 9; Stock and Yogo (2005), "Testing for weak instruments in linear IV regression", in Andrews and Stock (eds.), *Identification and Inference for Econometric Models*, Cambridge University Press (the tables are transcribed from the working-paper version, NBER Technical Working Paper 284, <https://www.nber.org/papers/t0284>); Kleibergen and Paap (2006), "Generalized reduced rank tests using the singular value decomposition", Journal of Econometrics 133; Montiel Olea and Pflueger (2013), "A robust test for weak instruments", Journal of Business & Economic Statistics 31.

With `hac_kernel="qs"`, `kleibergen_paap()`, `effective_f()` and `c_stat()` also raise it above [the limit of the bandwidth](#limits-of-the-qs-bandwidth).

### Exogeneity and instrument validity, post-estimation: `c_stat()`

`c_stat()` is a method, not a field: it is never computed by `fit()`. It re-reads the variables from the copy of the data kept at `fit()` and works for every estimator. It tests the validity of a set \(\mathcal{T}\) of moment conditions with the C statistic, also called the difference-in-Hansen or GMM distance test (Eichenbaum, Hansen and Singleton, 1988). The null hypothesis is that all moment conditions in \(\mathcal{T}\) are valid: the endogenous variables in `variables` are exogenous, and the excluded instruments in `instruments` are uncorrelated with the error. Either list may be given, or both. The test is conditional: the moment conditions that remain in \(Z_c\) below (the exogenous regressors and the excluded instruments that are not tested) are maintained as valid, so a rejection points to the tested moment conditions only if the remaining ones are valid. With only `variables` it is an alternative to the Wu-Hausman test that is based on a GMM weight matrix; with only `instruments` it tests a subset of the instruments that the overall Hansen J or Sargan statistic of `fit()` tests jointly.

With \(X_1\) the exogenous regressors (the constant included, \(k_1\) columns), \(X_{2B}\) the \(k_{2B}\) tested endogenous variables and \(Z_2\) all \(m\) excluded instruments, the model is estimated by two-step GMM twice, with the instruments

\[
Z_{\mathrm{full}} = [X_1,\ X_{2B},\ Z_2], \qquad
Z_c = [X_1,\ Z_2 \setminus Z_{2B}],
\]

where \(Z_{2B}\) are the \(m_B\) tested instruments. The structural equation is the same in both. In \(Z_{\mathrm{full}}\) the tested endogenous variables are used as their own instruments, which is valid if they are exogenous; \(Z_c\) leaves out all tested moment conditions.

1. With \(Z_{\mathrm{full}}\), the first step uses the weight \((Z_{\mathrm{full}}'Z_{\mathrm{full}})^{-1}\). The first-step residuals \(\hat\varepsilon^{(1)} = y - X\hat\beta^{(1)}\) give the covariance of the moment conditions \(S_e\) (formulas below), and the second step uses \(S_e^{-1}\). The Hansen statistic of this fit is \(J_e = (Z_{\mathrm{full}}'\hat\varepsilon)'S_e^{-1}(Z_{\mathrm{full}}'\hat\varepsilon)\), with \(\hat\varepsilon\) the final residuals. It is not divided by \(n\), because \(S_e\) is a sum over observations.
2. With \(Z_c\), the weight is the inverse of the sub-matrix \(S_c\) of \(S_e\) that belongs to \(Z_c\) (not the sub-matrix of \(S_e^{-1}\)). The Hansen statistic of this fit is \(J_c\). It is exactly 0 when \(Z_c\) is just identified.
3. The statistic is \(C = J_e - J_c \sim \chi^2(k_{2B} + m_B)\), the number of tested endogenous variables plus the number of tested instruments. Both \(J\) statistics use the same \(S_e\), so \(C\) is never negative.

\(S_e\) is the sum over observations of the outer products of \(\hat\varepsilon^{(1)}_i z_i\), without any small-sample correction: \(\sum_i (\hat\varepsilon^{(1)}_i)^2 z_i z_i'\) for a robust weight, the cluster sums for a cluster weight, the kernel sum (with `hac_kernel` and `hac_bandwidth`) for a HAC weight, and \(\hat\sigma^2 Z_{\mathrm{full}}'Z_{\mathrm{full}}\) with \(\hat\sigma^2 = \hat\varepsilon^{(1)\prime}\hat\varepsilon^{(1)}/n\) for a classical weight. The kind of weight comes from the fit:

| Fit | Weight of \(S_e\) |
|---|---|
| `estimator="gmm"`, `gmm_type` `"two_step"`, `"iterated"` or `"cue"` | `gmm_weight_type` (with `cluster`, `hac_kernel`, `hac_bandwidth`, `hac_time`) |
| `estimator="2sls"`, `"liml"` or `"kclass"`, or `gmm_type="one_step"` (which has no weight matrix) | the weight of the same kind as `cov_type`: classical for `"classical"`, robust for `"hc0"` to `"hc3"` (without a small-sample correction), HAC for `"hac"`, cluster for `"cluster"` |

The statistic does not depend on `gmm_max_iter` or `gmm_tol`, except with `gmm_type="cue"`. A fit with `gmm_type="two_step"` or `"iterated"` does not depend on `cov_type` either. With `gmm_type="cue"`, \(J_e\) is the CUE minimum with all instruments (the continuously updated estimator above, with `gmm_max_iter` and `gmm_tol` of the fit) and \(J_c\) is the CUE minimum without the tested ones, capped at the value of the restricted objective at the full-model estimate because the minimization is local. \(S_c(\beta)\) is the sub-matrix of \(S_e(\beta)\) at every \(\beta\), so \(J_e(\beta) \ge J_c(\beta)\) everywhere and \(C\) is still never negative. If a minimization does not converge, the statistic is not defined and `c_stat()` raises an error. A model fitted with `gmm_type="one_step"` gets the two-step statistic, with the weight taken from `cov_type` as in the table. With a classical weight, \(C\) is a difference of Sargan statistics that share one error variance estimate. The residuals are never centered when estimating \(\hat\sigma^2\) (as in the Hansen J statistic of `fit()`); with a constant in the model their mean is zero anyway.

The tested moment conditions must leave the model identified: at least as many excluded instruments as endogenous variables must remain in \(Z_c\). The statistic is not defined when a matrix it needs is singular: the instruments are collinear, the structural equation fits perfectly, or \(S_e\) has too little rank. An example of the last case is a cluster weight with fewer clusters than the \(k_1 + k_{2B} + m\) columns of \(Z_{\mathrm{full}}\), or, with `gmm_type="cue"`, with as many clusters as columns (\(J_e\) would then equal \(G\) whatever the data, as in [Clusters](#clusters)). This can happen although the fit itself succeeds.

References: Eichenbaum, Hansen and Singleton (1988), "A time-series analysis of representative agent models of consumption and leisure choice under uncertainty", Quarterly Journal of Economics 103; Hayashi (2000), *Econometrics*, Princeton University Press, Section 3.6 (pp. 217-221) and the subset test from p. 232; Baum, Schaffer and Stillman (2003), "Instrumental variables and GMM: estimation and testing", Stata Journal 3.

## First stage: `first_stage`

Returns, per endogenous variable, the plain OLS regression of `x_endog[i]` on `x_exog` and `instruments` as an `OLSResults` (a `WLSResults` with the same weight when `weight` is given; see [Weights](#weights-weight)). Its standard errors and overall F test follow the `cov_type` of the fit, for every estimator, whereas `weak_instrument_f_statistics` is always classical. Its `f_statistic` tests all slope coefficients including those of `x_exog`, so it is not the partial F statistic above. With `cov_type="cluster"` and as many clusters as, or fewer than, the slope coefficients of a first stage (but more than the structural equation's), that regression's overall F statistic is `None`. Each result shares the copy of the data kept at `fit()`, so `augment()` and the post-estimation tests of [OLS](ols.md#post-estimation-diagnostics) (of [WLS](wls.md#post-estimation-diagnostics) when `weight` is given) apply to it.

With `hac_kernel="qs"`, its overall F test is `None` above [the limit of the bandwidth](#limits-of-the-qs-bandwidth), counted for that regression.
