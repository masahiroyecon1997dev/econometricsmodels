# FEIV: definitions

**FEIV**: [Usage](../usage/fe_iv.md) · [Options and results](../api/fe_iv.md) · **Definitions**

This page defines what `FEIV` computes: fixed effects two-stage least squares (FE-2SLS, `estimator="2sls"`) and fixed effects GMM (`estimator="gmm"`), that is, the [FE](fe.md) within transformation followed by the [IV](iv.md) 2SLS or GMM estimator. The sections up to the first-stage regressions and the fixed effects define 2SLS; [GMM estimator](#gmm-estimator-estimatorgmm) gives what is different for GMM. Where a definition is the same as in `FE` or `IV`, this page links to it and gives only what is different: the degrees of freedom that the absorbed fixed effects take away, the leverage of HC2 and HC3, the diagnostics, the fit statistics, the first-stage regressions and the recovery of the fixed effects. Where the results differ from `fixest`, see [Verification details: FEIV](../guide/verification-details.md#feiv). For the arguments and return values see the [FEIV API reference](../api/fe_iv.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md).

The GMM sections that correspond to those of 2SLS are: [model and weight matrix](#model-and-weight-matrix), [degrees of freedom](#degrees-of-freedom-of-the-gmm-fit), [covariance](#gmm-covariance-of-the-coefficients), [test distributions](#gmm-test-distributions-and-confidence-intervals), [overall test and fit statistics](#gmm-overall-test-and-fit-statistics) and [diagnostics](#gmm-diagnostics). The [Windmeijer correction](#windmeijer-correction-windmeijertrue) applies to GMM only.

## Model and estimator

The structural equation is, with \(D\) columns in `effects` as in [FE](fe.md#model-and-estimator),

\[
y_{it} = x_{1,it}'\beta_1 + x_{2,it}'\beta_2 + \sum_{d=1}^{D} \alpha^{(d)}_{g_d(it)} + \varepsilon_{it}
\]

where \(x_1\) are the exogenous regressors (`x_exog`, \(k_1\) columns) and \(x_2\) the endogenous regressors (`x_endog`, \(k_2\) columns), \(k = k_1 + k_2\), and the excluded instruments (`instruments`) are \(z\) (\(m \ge k_2\) columns). There is no intercept. \(n\) is the number of observations.

Every variable (\(y\), \(x_1\), \(x_2\) and \(z\)) is transformed once with the within transformation of [FE](fe.md#model-and-estimator) (closed form for one-way effects and for a balanced two-way panel, alternating projections otherwise, controlled by `tol` and `max_iter`); a tilde marks a transformed variable. Then:

1. **First stage**, for each endogenous variable \(j\): the regression of \(\tilde x_{2j}\) on \([\tilde x_1, \tilde z]\), with the `cov_type` of the fit. The fitted values are \(\hat{\tilde x}_{2j}\), and \(\hat X = [\tilde x_1, \hat{\tilde x}_2]\).
2. **Second stage**: \(\hat\beta = (\hat X'\hat X)^{-1}\hat X'\tilde y\).

This equals 2SLS with a dummy variable for every group of every column of `effects` (Frisch-Waugh-Lovell). The residuals are the **structural residuals** \(\hat\varepsilon = \tilde y - \tilde X\hat\beta\) of the within-transformed data, computed with the actual endogenous variables \(\tilde X = [\tilde x_1, \tilde x_2]\) rather than the fitted values, as in [IV](iv.md#model-and-notation). `residuals` returns them.

A group with a single observation in any column of `effects`, a variable with no variation left after the transformation, an outcome with no variation left, and too few instruments (\(m < k_2\)) are rejected rather than handled; see [Validation and errors](../guide/validation.md).

## Degrees of freedom

As in [FE](fe.md#degrees-of-freedom). With \(n_{\text{abs}} = \sum_{d=1}^{D} G_d - (D-1)\) the number of absorbed fixed-effect parameters (\(G_d\) is the value of column \(d\) in `n_groups`),

\[
\mathrm{df}_{\text{model}} = k + n_{\text{abs}}, \qquad
\mathrm{df}_{\text{resid}} = n - \mathrm{df}_{\text{model}}
\]

`fit()` raises a `ValidationError` when \(n \le k + n_{\text{abs}}\) (the structural equation) or \(n \le l + n_{\text{abs}}\), with \(l = k_1 + m\) (the first stage). \(n_{\text{abs}}\) is counted as `fixest` counts it: disconnected sets of groups and effects nested in one another do not reduce it, although the rank of the dummy-variable matrix is then smaller.

## Covariance of the coefficients: `cov_type`

The same estimators as in [FE](fe.md#covariance-of-the-coefficients-cov_type) (`"classical"`, `"hc1"` to `"hc3"`, `"cluster"`, `"dk"`; the default is `"classical"`, `"cluster"` requires `cluster`, and `"hc0"` is not available), computed as in [IV](iv.md#covariance-of-the-coefficients-cov_type) for 2SLS: the regressor matrix of the sandwich is \(\hat X\), the bread is \((\hat X'\hat X)^{-1}\), and the residuals are the structural residuals \(\hat\varepsilon\). The small-sample factors, the clusters, the Driscoll-Kraay kernel (`dk_kernel`) and its bandwidth are those of FE, with \(\mathrm{df}_{\text{resid}}\) and \(\mathrm{df}_{\text{model}}\) from above. Below, \(G\) is the number of clusters and \(T_d\) the number of periods of `dk_time`.

- `"hc2"`, `"hc3"`: the leverage is \(h_{it} = h^{\text{dummy}}_{it} + \hat h_{it}\), the leverage of the effects alone plus the leverage \(\hat X(\hat X'\hat X)^{-1}\hat X'\) of the second stage. It equals the diagonal of the hat matrix of the second stage with a dummy variable for every group. The same limit on the number of groups as in FE applies.
- `"cluster"`: with an effect nested in the clusters, the small-sample correction treats it as not estimated, as in [FE](fe.md#cluster-robust-small-sample-factor).

## Test distributions and confidence intervals

As in [FE](fe.md#test-distributions-and-confidence-intervals): the t distribution for every `cov_type`, with \(\mathrm{df}_{\text{resid}}\) (`"classical"`, `"hc1"` to `"hc3"`), \(G-1\) (`"cluster"`) or \(T_d-1\) (`"dk"`) degrees of freedom, returned as `stat_df`. `stat_dist` is `"t"`.

## Overall test and fit statistics

### Overall test

`wald_statistic` is the F form of the test that all \(k\) slope coefficients are zero: the Wald statistic with the covariance chosen by `cov_type`, divided by \(k\), as in [IV](iv.md#overall-test): \(F = \hat\beta'\hat\Sigma^{-1}\hat\beta / k \sim F(k, \mathrm{df})\), with the same degrees of freedom as the t tests (`wald_df_denom` equals `stat_df`). `wald_dist` is `"f"`.

### Fit statistics

`r_squared_within`, `r_squared_between` and `r_squared_overall` are defined as in [FE](fe.md#fit-statistics), with \(\hat\beta\) the structural coefficients and \(\tilde X\), \(X\) the actual endogenous variables, so the residuals are the structural residuals. Because those are not least-squares residuals, an R² can be low or negative, and it is not the share of the variance explained by the instruments. The log-likelihood, AIC and BIC are not reported.

## Diagnostics

All the diagnostics use the within-transformed variables. How they count the absorbed fixed-effect parameters in their degrees of freedom is listed below; the Hansen J statistic with the cluster weight is not adjusted for them. The statistics follow the definitions of the [IV diagnostics](iv.md#diagnostics) and [post-estimation diagnostics](iv.md#post-estimation-diagnostics), with the changes below.

### Degrees of freedom of the diagnostics

The number of absorbed parameters \(n_{\text{abs}}\) that a diagnostic subtracts depends on the diagnostic and, for the covariance-based ones, on `cov_type`:

| Diagnostic | Absorbed parameters subtracted |
|---|---|
| Sargan, Hansen J (classical and robust weights), weak-instrument partial F, Cragg-Donald | \(n_{\text{abs}}\) (all the fixed effects) |
| Hansen J (cluster weight) | none |
| Kleibergen-Paap, effective F, with `"classical"`, `"hc1"` to `"hc3"`, `"dk"` | \(n_{\text{abs}}\) |
| Kleibergen-Paap, effective F, with `"cluster"` | the \(K\) of the cluster small-sample correction of [FE](fe.md#cluster-robust-small-sample-factor) for the first stage, less its \(l\) slope coefficients; effects nested in the clusters are not counted |
| Wu-Hausman | the degrees of freedom of its own auxiliary fixed-effects regression (below) |

### Weak instruments: `weak_instrument_f_statistics`

For each endogenous variable, the partial F test that the coefficients of the \(m\) excluded instruments are jointly zero in its first stage, after partialling out \(\tilde x_1\), always under homoskedasticity (it does not depend on `cov_type`). \(\mathrm{SSR}_u\) is the residual sum of squares of the first-stage regression of \(\tilde x_{2j}\) on \([\tilde x_1, \tilde z]\), and \(\mathrm{SSR}_r\) that of the regression on \(\tilde x_1\) alone:

\[
F_j = \frac{(\mathrm{SSR}_r - \mathrm{SSR}_u)/m}{\mathrm{SSR}_u/(n-l-n_{\text{abs}})} \sim F(m, n-l-n_{\text{abs}})
\]

`weak_instrument_f_df_num` is \(m\) and `weak_instrument_f_df_denom` is \(n-l-n_{\text{abs}}\). Without the absorbed parameters in the denominator the statistic would be too large.

### Weak instruments, post-estimation

`cragg_donald()`, `kleibergen_paap()` and `effective_f()` are defined as in [IV](iv.md#weak-instruments-post-estimation), on the first-stage design \([\tilde x_1, \tilde z]\), with \(n_{\text{abs}}\) from the table above, and are never computed by `fit()`. Each statistic equals the corresponding [IV](iv.md#weak-instruments-post-estimation) statistic with a dummy variable for every group as an exogenous regressor, so the Stock-Yogo and effective F critical values are applied as tabulated (the Stock-Yogo values are `None` with more than 30 excluded instruments, as for [IV](iv.md#weak-instruments-post-estimation)). This package has not checked those critical values against simulations with fixed effects.

- `kleibergen_paap()` and `effective_f()` follow `cov_type` and its options (`cluster`, `dk_time`, `dk_bandwidth`, `dk_kernel`). With `"dk"` the scores are summed over each period of `dk_time` and the kernel of `dk_kernel` is applied to those sums, as in the covariance of the coefficients, with the small-sample factor of the Driscoll-Kraay covariance. With `"hc2"` and `"hc3"` the scores are weighted by the leverage that includes the absorbed fixed effects, as above.
- With `"dk"`, `kleibergen_paap()` and `effective_f()` need more periods than \(r = m - k_2 + 1\), that is \(T_d > r\). With \(T_d \le r\) the period scores do not span the \(r\) dimensions that the statistics need: the rk LM statistic is a constant that does not depend on the data (with \(T_d = r\) and a bandwidth of 0 it equals \(T_d\)), and the period scores of the rk Wald F, which sum to zero, have rank at most \(T_d - 1 < r\), so their covariance is singular. Neither Kleibergen-Paap statistic is defined, and the method raises a `ComputationError`. With `"cluster"`, the number of clusters has to exceed \(r\) for the same reason, as in [IV](iv.md#kleibergen-paap-kleibergen_paap). With `dk_kernel="qs"`, the [limit of the bandwidth](fe.md#driscoll-kraay-dk) also applies here: `kleibergen_paap()` needs \(1.2\,T_d/L > r\) and `effective_f()` needs \(1.2\,T_d/L > m\), and both raise a `ComputationError` otherwise.
- A statistic that cannot be computed raises `ComputationError`; see [When a diagnostic cannot be computed](iv.md#when-a-diagnostic-cannot-be-computed).

### Overidentification: `overid_statistic`

The statistic is computed from the within-transformed data and is chi-squared with \(m - k_2\) degrees of freedom (`overid_df`); it is `None` when just identified. `overid_test` says which test the statistic is (`"sargan"` or `"hansen_j"`, as in the table below; `estimator="gmm"` is always `"hansen_j"`) and is `None` exactly when `overid_statistic` is `None`. With `estimator="2sls"` the statistic follows `cov_type`:

| `cov_type` | `overid_statistic` |
|---|---|
| `"classical"` | the Sargan statistic |
| `"hc1"`, `"hc2"`, `"hc3"` | the Hansen J statistic with the robust weight (one value for the three) |
| `"cluster"` | the Hansen J statistic with the cluster weight |
| `"dk"` | `None`: there is no Driscoll-Kraay weight matrix |

The Sargan statistic is

\[
\mathrm{Sargan} = \frac{\hat\varepsilon' \tilde Z(\tilde Z'\tilde Z)^{-1}\tilde Z'\hat\varepsilon}{\hat\sigma^2}, \qquad
\hat\sigma^2 = \frac{\hat\varepsilon'\hat\varepsilon}{n - n_{\text{abs}}}, \qquad \tilde Z = [\tilde x_1, \tilde z]
\]

It assumes homoskedastic and uncorrelated errors. The variance uses \(n - n_{\text{abs}}\), not \(n\): the within residuals have an expected sum of squares of about \(\sigma^2(n - n_{\text{abs}})\) (the estimated slopes are not subtracted, as in [IV](iv.md#overidentification-overid_statistic)), and dividing by \(n\) makes the statistic larger by the factor \(n/(n - n_{\text{abs}})\), which can reject too often when there are few periods. The numerator is the same as in the Sargan statistic of 2SLS with a dummy variable for every group (Frisch-Waugh-Lovell); the variance estimate uses the degrees of freedom that the absorbed fixed effects use up, whereas [IV](iv.md#overidentification-overid_statistic) divides by \(n\).

For `"hc1"`, `"hc2"`, `"hc3"` and `"cluster"`, the matrix \(S\) of [the weight table](#model-and-weight-matrix) (the `"robust"` row for the three HC types, the `"cluster"` row for `"cluster"`) is built from the structural residuals \(\hat\varepsilon\) of 2SLS, the coefficients are estimated again by GMM with the weight \(S^{-1}\), and

\[
J = (\tilde Z'\hat\varepsilon_S)'\,(c\,S)^{-1}\,(\tilde Z'\hat\varepsilon_S), \qquad c =
\begin{cases} n/(n - n_{\text{abs}}) & \text{robust} \\ 1 & \text{cluster} \end{cases}
\]

where \(\hat\varepsilon_S\) are the structural residuals at the second estimate. This is the [Hansen J statistic](#hansen-j-statistic) of `estimator="gmm"` with `gmm_type="two_step"` and the same weight, and the rescaling \(c\) is explained there. As in [IV](iv.md#overidentification-overid_statistic), the quadratic form evaluated at the 2SLS estimate itself would not be chi-squared under heteroskedasticity, so it is not used. `params`, `std_errors` and the other fields remain those of 2SLS.

`None` is also returned when the weight matrix is singular: with `"cluster"` whenever there are fewer clusters than the \(k_1 + m\) columns of \(\tilde Z\), and rarely for numerical reasons, for example with nearly collinear regressors. `fit()` still succeeds.

**Which `cov_type` to use on a panel.** The robust weight treats the transformed errors of different periods as uncorrelated, and on a short panel it is not in general robust to heteroskedasticity either, so `cov_type="cluster"` is usually the better choice. With few clusters the test with the cluster weight tends to reject less often than its nominal level.

### Endogeneity: `wu_hausman_statistic`

The regression-based version of [IV](iv.md#endogeneity-wu_hausman_statistic), as a fixed-effects regression: the first-stage residuals \(\hat v\) (which are within-transformed already) are added, \(\tilde y \sim [\tilde x_1, \tilde x_2, \hat v]\), with the covariance given by the `cov_type` of the fit, and the F test that the coefficients of \(\hat v\) are jointly zero is reported, \(F(k_2, \mathrm{df})\) with \(\mathrm{df}\) the inference degrees of freedom of that regression: \(G-1\) (`"cluster"`), \(T_d-1\) (`"dk"`), and \(n - k - k_2 - n_{\text{abs}}\) otherwise. `wu_hausman_df_num` and `wu_hausman_df_denom` are these degrees of freedom. The statistic is `None` when the auxiliary regression cannot be estimated: too few observations, a perfect fit, a singular design, or a covariance that cannot be inverted. With `dk_kernel="qs"`, it is also `None` when the bandwidth is \(1.2\,T_d/(k + k_2)\) or more, \(k + k_2\) being the number of slope coefficients of the auxiliary regression (\(\tilde x_1\), \(\tilde x_2\) and \(\hat v\)). The structural equation has only \(k\), so `fit()` itself can succeed.

Unlike the structural equation, the auxiliary regression does not need more clusters (or periods) than its slope coefficients, because only the \(k_2 \times k_2\) block of \(\hat v\) enters the test.

## First stage: `first_stage`

Holds, per endogenous variable, the fixed-effects regression of `x_endog[i]` on `x_exog` and `instruments` with the same `effects` and `cov_type` as the structural equation, as an [`FEResults`](../api/fe.md). Its overall F statistic (`f_statistic`, `f_p_value`, `f_df_num`, `f_df_denom`) is `None`, since it is not computed for a first stage; its standard errors are computed even when the number of clusters (or periods) is at most the number of its slope coefficients. It is not the partial F statistic above. Its `fixed_effects` holds the fixed effects of the first stage.

## Fixed effects: `fixed_effects`

The effects are recovered after estimation as in [FE](fe.md#fixed-effects-fixed_effects), with the structural equation: for one-way effects \(\hat\alpha_i = \bar y_{i\cdot} - \bar x_{i\cdot}'\hat\beta\), where \(x\) holds the actual endogenous variables (not their fitted values). The reference groups are those of FE. With `estimator="gmm"` the coefficients \(\hat\beta\) are the GMM coefficients. The first read of the property re-reads the copy of the data kept at `fit()` and estimates the model again, so it costs about as much as `fit()`.

## GMM estimator (`estimator="gmm"`)

With `estimator="gmm"` the within-transformed variables enter the generalized method of moments instead of 2SLS: the [IV](iv.md) GMM estimator after the [FE](fe.md) within transformation. The sections above define the model, the degrees of freedom, the first stage, the weak-instrument diagnostics, the Wu-Hausman test and the fixed effects; this part gives what is different for GMM: the moment conditions in the within space, the weight matrix, the covariance of the coefficients, the Hansen J and C statistics and their small-sample treatment of the absorbed effects, and the limits of the supported weights and diagnostics. The first stage, the weak-instrument diagnostics and the Wu-Hausman test depend only on the first stage and on a least-squares auxiliary regression, so they are defined exactly as above and take the same values for the same data and `cov_type`: they follow `cov_type`, never the GMM weight. `fixed_effects` holds the effects recovered with the GMM coefficients. The exogeneity of a regressor can also be tested by `c_stat()`, whose covariance of the moment conditions follows the GMM weight (defined below).

### Model and weight matrix

The structural equation, the notation (\(x_1\), \(x_2\), \(z\), \(k\), \(m\), \(D\) and \(n\)) and the absence of an intercept are those of [the model above](#model-and-estimator).

Every variable is transformed once with the within transformation of [FE](fe.md#model-and-estimator) (a tilde marks a transformed variable). With the regressors \(\tilde X = [\tilde x_1, \tilde x_2]\) and the instruments \(\tilde Z = [\tilde x_1, \tilde z]\) (\(l = k_1 + m\) columns), with \(\tilde w_{it}'\) the row of \(\tilde Z\) for observation \((i,t)\), the moment conditions are \(E[\tilde w_{it}\varepsilon_{it}] = 0\), and for a weight matrix \(W\)

\[
\hat\beta(W) = (\tilde X'\tilde Z\, W\, \tilde Z'\tilde X)^{-1}\, \tilde X'\tilde Z\, W\, \tilde Z'\tilde y
\]

The point estimate does not use a first-stage regression (the first stage is run only for the diagnostics, as above). `gmm_type` selects how \(W\) is obtained:

| `gmm_type` | Procedure |
|---|---|
| `"one_step"` | \(W = (\tilde Z'\tilde Z)^{-1}\) only. The point estimate is the 2SLS estimate of FEIV with `estimator="2sls"`. |
| `"two_step"` (default) | Estimate with \(W_0 = (\tilde Z'\tilde Z)^{-1}\), build \(S\) from its residuals, and re-estimate with \(W = S^{-1}\). |
| `"iterated"` | Repeat the second step, rebuilding \(S\) from the latest residuals, until every coefficient satisfies \(|\hat\beta_j - \hat\beta_j^{\text{prev}}| \le \max\big(\texttt{gmm\_tol}\cdot|\hat\beta_j^{\text{prev}}|,\ 10^{-8}\big)\), or until `gmm_max_iter` estimations (counting the first) have been run. |
| `"cue"` | Continuously updated GMM: minimize \(J(\beta) = m(\beta)'S(\beta)^{-1}m(\beta)\) over the coefficients, starting from the two-step estimate (see below). |

\(S\) is the estimated covariance of the moments \(\sum_{it}\tilde w_{it}\hat\varepsilon_{it}\), chosen by `gmm_weight_type`, with \(\hat\varepsilon\) the structural residuals of the previous estimate:

| `gmm_weight_type` | \(S\) |
|---|---|
| `"classical"` | \(\hat\sigma^2\tilde Z'\tilde Z\), with \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon / n\). With `"two_step"` this reproduces the 2SLS estimate. |
| `"robust"` | \(\sum_{it} \hat\varepsilon_{it}^2 \tilde w_{it}\tilde w_{it}'\) |
| `"cluster"` | \(\sum_g \big(\sum_{(i,t)\in g}\tilde w_{it}\hat\varepsilon_{it}\big)\big(\sum_{(i,t)\in g}\tilde w_{it}\hat\varepsilon_{it}\big)'\), over the \(G\) groups of `cluster` |

There is no `"hac"` weight. The weight type determines the point estimate and the Hansen J statistic. The type of standard error is chosen independently by `cov_type` (except with [`windmeijer=True`](#windmeijer-correction-windmeijertrue)), but its value depends on the weight matrix, which enters the covariance formula. `gmm_type="one_step"` does not use a weight type. A positive scalar multiple of \(S\) does not change \(\hat\beta\), so no small-sample factor is applied to the \(S\) of the point estimate.

The within transformation makes the errors of an entity sum to zero over its periods, so the transformed errors are negatively correlated over time and more so the shorter the panel. The `"robust"` weight, which treats them as uncorrelated, is therefore a poor estimate of the covariance of the moments when the number of periods is small, and `"cluster"` does not rely on that assumption.

#### Continuously updated GMM: `gmm_type="cue"`

Use `gmm_type="cue"` to check whether a two-step result, or its Hansen J test, depends on the first-step estimate; see [IV](iv.md#continuously-updated-gmm-gmm_typecue) for the motivation. The continuously updated estimator (CUE; Hansen, Heaton and Yaron, 1996) lets \(S\) depend on the coefficients and minimizes the Hansen J statistic itself, on the within-transformed data:

\[
\hat\beta_{\text{CUE}} = \arg\min_\beta\ J(\beta),\qquad
J(\beta) = m(\beta)'\,S(\beta)^{-1}\,m(\beta),\qquad m(\beta) = \tilde Z'(\tilde y - \tilde X\beta),
\]

where \(S(\beta)\) is the covariance of the moments of the chosen `gmm_weight_type`, built as above from the residuals \(\tilde y - \tilde X\beta\) (no small-sample factor). The estimator is the same as in IV, applied to the within-transformed data:

- **Computation.** The minimization starts from the two-step estimate with the same weight type. The objective is not convex, so the result is the local minimum found from that start; no global search is made. With the classical weight the CUE is the LIML estimator of the within-transformed model.
- **Convergence.** `gmm_max_iter` is the maximum number of optimizer iterations. The fit has converged when the last optimizer step changes every coefficient by at most `gmm_tol` relative to its previous value (with an absolute floor of \(10^{-8}\)) **and** the Newton step from the final point is shorter than `gmm_tol`, measured in units of the standard errors of the two-step estimate (the definition is in [IV](iv.md#continuously-updated-gmm-gmm_typecue)).
- **Exactly identified models.** The estimate is the 2SLS estimate and no optimization is run: `n_iter = 2`, `converged=True`, and there is no Hansen J statistic.
- **Covariance and diagnostics.** The Hansen J statistic is \(J(\hat\beta_{\text{CUE}})\), with the same rescaling for the absorbed effects as for the other types (the classical and robust weights are multiplied by \(n/(n - n_{\text{abs}})\), which does not change \(\hat\beta\)). The covariance of the coefficients is the general sandwich evaluated at \(\hat\beta_{\text{CUE}}\) with \(W = S(\hat\beta_{\text{CUE}})^{-1}\).

`converged` and `n_iter` report the outcome: `"one_step"` and `"two_step"` are always converged with 1 and 2 estimations, and only `"iterated"` and `"cue"` can fail to converge (for `"cue"`, `n_iter` is the number of optimizer iterations). In that case `fit()` raises a `ComputationError` unless `raise_on_non_convergence=False`.

### Clusters needed for the cluster weight

For `gmm_weight_type="cluster"` the weight matrix \(S\) is \(l \times l\) and has rank at most \(G\) (at most \(G-1\) when just identified, because the moments then sum to zero), so `fit()` raises a `ValidationError` unless \(G \ge l\) when overidentified with `gmm_type="two_step"`, or \(G > l\) when just identified or with `gmm_type="iterated"` or `"cue"`. The stricter condition for `"iterated"` and `"cue"` is needed because with \(G = l\) the objective \(m'S^{-1}m\) equals \(G\) wherever \(S\) is invertible (see [IV](iv.md#clusters)).

### Degrees of freedom of the GMM fit

As in [the definition above](#degrees-of-freedom): with \(n_{\text{abs}}\) the number of absorbed fixed-effect parameters, \(\mathrm{df}_{\text{model}} = k + n_{\text{abs}}\) and \(\mathrm{df}_{\text{resid}} = n - \mathrm{df}_{\text{model}}\). `fit()` raises a `ValidationError` when \(n \le k + n_{\text{abs}}\) or \(n \le l + n_{\text{abs}}\).

### GMM covariance of the coefficients

Except with [`windmeijer=True`](#windmeijer-correction-windmeijertrue), the covariance is the general sandwich

\[
\widehat{\mathrm{Var}}(\hat\beta) = B^{-1}\big(\tilde X'\tilde Z\,W\,\hat\Omega\,W\,\tilde Z'\tilde X\big)B^{-1}, \qquad B = \tilde X'\tilde Z\,W\,\tilde Z'\tilde X
\]

where \(W = S^{-1}\) is the weight matrix actually used for the point estimate (for `"one_step"`, \((\tilde Z'\tilde Z)^{-1}\)) and \(\hat\Omega\) is the covariance of the moments \(\tilde w_{it}\hat\varepsilon_{it}\) for `cov_type`, with the small-sample factors of [FE](fe.md#covariance-of-the-coefficients-cov_type). The simplification to \(B^{-1}\) for an efficient weight matrix is not taken, so without `windmeijer=True` `gmm_weight_type` and `cov_type` can differ freely. The default is `"classical"`, `"cluster"` requires `cluster`, and `"hc0"` is not available.

| `cov_type` | \(\hat\Omega\) |
|---|---|
| `"classical"` | \(\hat\sigma^2\tilde Z'\tilde Z\), with \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon/\mathrm{df}_{\text{resid}}\) |
| `"hc1"` | \(\dfrac{n}{\mathrm{df}_{\text{resid}}}\sum_{it}\hat\varepsilon_{it}^2\tilde w_{it}\tilde w_{it}'\) |
| `"hc2"`, `"hc3"` | \(\sum_{it} c_{it}\hat\varepsilon_{it}^2\tilde w_{it}\tilde w_{it}'\) with \(c_{it} = 1/(1-h_{it})\) or \(1/(1-h_{it})^2\) |
| `"cluster"` | the cluster form of \(S\) above, multiplied by the factor \(f\) of [FE](fe.md#cluster-robust-small-sample-factor), \(f = \frac{G}{G-1}\cdot\frac{n-1}{n-K}\), where \(K\) is the effective number of parameters defined there |
| `"dk"` | the Driscoll-Kraay form of [FE](fe.md#driscoll-kraay-dk) on the period sums of \(\tilde w_{it}\hat\varepsilon_{it}\), with the factor \(\frac{T_d}{T_d-1}\cdot\frac{n-1}{n-\mathrm{df}_{\text{model}}}\) |

For `"hc2"` and `"hc3"` the leverage is \(h_{it} = h^{\text{dummy}}_{it} + \tilde w_{it}'(\tilde Z'\tilde Z)^{-1}\tilde w_{it}\), the leverage of the effects alone plus the leverage of the instruments. It equals the diagonal of the hat matrix of the instruments with a dummy variable for every group, the same construction as in [the covariance above](#covariance-of-the-coefficients-cov_type), with the same limit as in FE: the groups of all columns of `effects` except the one with the most groups may number at most 3,000 in total (an error is raised above that; use another `cov_type`). The cluster correction \(K\), the Driscoll-Kraay bandwidth and the time periods are those of FE. The clusters of `cov_type="cluster"` and of the weight are both set by `cluster`.

The sandwich is symmetrized, so `cov_params` is symmetric up to rounding error.

`fit()` raises a `ValidationError` with `cov_type="cluster"` when there are fewer than two clusters or the number of clusters \(G\) does not exceed the number of slope coefficients, and with `cov_type="dk"` when the number of periods \(T_d\) does not exceed it. The reason is the rank of the covariance of the slopes. With 2SLS the cluster (or period) sums of \(\hat x_{it}\hat\varepsilon_{it}\), with \(\hat x_{it}'\) a row of \(\hat X\), add up to zero, and with GMM so do those of \(\tilde X'\tilde Z\,W\,\tilde w_{it}\hat\varepsilon_{it}\), so the rank is at most \(G-1\) (\(T_d-1\)) and the covariance is singular when the condition fails. The exception is an overidentified model with `gmm_type="cue"`: the sums do not add up to zero and the bound is \(G\) (\(T_d\)). `fit()` requires the same number there, although the covariance need not be singular.

Two things are not compared with an independent implementation. `"hc2"` and `"hc3"` with GMM are checked only against a direct computation of the formulas above (the instrument-based leverage is this package's construction; the `"hc2"` and `"hc3"` of `plm` 2.6.7 for within IV do not include the leverage of the fixed effects and so differ from this definition). And the cluster factor uses the convention for \(K\) of `fixest` 0.14.2 (see [FE](fe.md#cluster-robust-small-sample-factor)), whereas [IV](iv.md#covariance-of-the-coefficients-cov_type) uses \(K = k\), and `linearmodels` 7.1 applies no \(G/(G-1)\) factor in `IVGMM`. The cluster factor is compared with `fixest` through the reduction to FE-2SLS, but not for an overidentified robust or cluster weight.

### Windmeijer correction: `windmeijer=True`

The covariance of two-step GMM above treats the weight matrix \(S(\hat\beta_1)^{-1}\) as known, although it is built from the first-step estimate \(\hat\beta_1\). In small samples, and with many instruments, this makes the standard errors too small. `windmeijer=True` applies the Windmeijer (2005) correction, defined in [IV](iv.md#windmeijer-correction-windmeijertrue), to the within-transformed data: \(\tilde X\), \(\tilde Z\) and \(\tilde y\) take the place of \(X\), \(Z\) and \(y\), so the first-step weight matrix is \((\tilde Z'\tilde Z)^{-1}\) and \(S(\beta)\) is built from the within residuals \(\tilde y - \tilde X\beta\) with no rescaling for the absorbed effects. The point estimate and the Hansen J statistic are not changed; only `cov_params` is, and with it the standard errors, test statistics, p-values, confidence intervals and the overall Wald test.

The small-sample factor \(c\) of the corrected covariance \(c\,(V_2 + D V_2 + V_2 D' + D V_1 D')\) is the one of the [uncorrected covariance](#gmm-covariance-of-the-coefficients): \(n/\mathrm{df}_{\text{resid}}\) for `"hc1"` and the cluster factor \(f\) for `"cluster"`. Here \(V_2\) is the variance of efficient GMM, \(V_1\) that of the first-step estimator, and \(D = \partial\hat\beta_2/\partial\hat\beta_1'\) the \(k \times k\) derivative of the second-step estimate with respect to the first-step one, all as written out in [IV](iv.md#windmeijer-correction-windmeijertrue). This \(D\) is not the number of columns of `effects`, and the \(G = Z'X\) of those formulas (here \(\tilde Z'\tilde X\)) is not the number of clusters in \(f\). When the model is just identified, \(D = 0\) and the corrected covariance therefore equals the uncorrected one.

`windmeijer=True` requires `estimator="gmm"`, `gmm_type="two_step"`, and `gmm_weight_type` of `"robust"` with `cov_type="hc1"`, or `"cluster"` with `cov_type="cluster"` (the same `cluster`). The other weights, types and `cov_type` values are not allowed: the reasons are those given in [IV](iv.md#windmeijer-correction-windmeijertrue), and `"dk"` is not allowed either because there is no Driscoll-Kraay weight matrix. `fit()` raises a `ValidationError`.

The correction accounts only for the sampling error from estimating the weight matrix. The `"robust"` weight does not allow for the correlation that the within transformation puts into the errors of a group (see [the weight matrix](#model-and-weight-matrix)), and the correction does not remove that, so on a short panel prefer the cluster weight.

### GMM test distributions and confidence intervals

GMM is an asymptotic estimator with no finite-sample degrees of freedom: the coefficient statistics are standard normal (`test_stats` are z statistics, `stat_dist` is `"normal"`, `stat_df` is `None`) and the overall test is chi-squared. This differs from [the test distributions above](#test-distributions-and-confidence-intervals), which use the t and F distributions.

### GMM overall test and fit statistics

#### GMM overall test

`wald_statistic` is the Wald statistic that all \(k\) slope coefficients are zero, \(\hat\beta'\hat\Sigma^{-1}\hat\beta\), with \(\hat\Sigma\) the covariance of the coefficients for `cov_type`, not divided by \(k\). It is chi-squared with \(k\) degrees of freedom (`wald_dist` is `"chi2"`, `wald_df_num` is \(k\), `wald_df_denom` is `None`).

#### GMM fit statistics

`r_squared_within`, `r_squared_between` and `r_squared_overall` are defined as in [the fit statistics above](#fit-statistics), from the structural residuals, so an R² can be low or negative. The log-likelihood, AIC and BIC are not reported.

### GMM diagnostics

All the GMM diagnostics use the within-transformed variables. They count the absorbed fixed-effect parameters, except that the J and C statistics with the cluster weight are not adjusted for them.

#### Hansen J statistic

The Hansen J statistic, computed by `fit()`: \(J = (\tilde Z'\hat\varepsilon)'S^{-1}(\tilde Z'\hat\varepsilon)\), with \(\hat\varepsilon\) the final structural residuals and \(S\) the covariance of the moments of the weight actually used for the point estimate (so J follows `gmm_weight_type`; for `"one_step"` it is the classical \(S\)). It is chi-squared with \(m - k_2\) degrees of freedom (`overid_df`), and `None` when just identified.

\(S\) is rescaled for the absorbed effects for every weight except the cluster one: it is multiplied by \(n/(n - n_{\text{abs}})\), so J is \((n - n_{\text{abs}})/n\) times the value without the correction. For `"classical"` and `"one_step"` this means \(\hat\sigma^2 = \hat\varepsilon'\hat\varepsilon/(n - n_{\text{abs}})\). The within residuals have an expected sum of squares of about \(\sigma^2(n - n_{\text{abs}})\), and without the correction J would be too large when there are few periods. With this rescaling the J of a `"classical"` weight equals the Sargan statistic of [2SLS](#overidentification-overid_statistic). The coefficients and standard errors do not change with a scalar multiple of \(S\).

For `"robust"` the correction removes the bias in the scale of \(\sum \hat\varepsilon^2\tilde w\tilde w'\) under homoskedastic and uncorrelated errors, for which the within residuals have the variance \(\sigma^2(1 - 1/T) = \sigma^2(n - n_{\text{abs}})/n\) in a balanced one-way model and \(\sigma^2(1 - 1/T - 1/N + 1/n) = \sigma^2(n - n_{\text{abs}})/n\) in a balanced two-way model (in an unbalanced panel the variance differs between observations and a single factor is an approximation). It does not in general make the weight robust to heteroskedasticity on a short panel: with three or more periods the within residual of an observation depends on the error variances of the other periods of its group, so J can still reject too often or too rarely. (In a balanced one-way panel with exactly two periods, the rescaled robust weight equals the weight clustered by the entity.) For a one-way model this is the correction that the community-contributed Stata command `xtivreg2, fe` applies to the robust weight, as read from its source (Stata itself was not run). R `ivreg2r` reproduces it when `dofminus` is set to the number of absorbed effects; see [the verification notes](../guide/verification-details.md#feiv-with-gmm). With two or more effects, all absorbed parameters are counted, as for the classical weight. Prefer the cluster weight when the panel is short.

The `"cluster"` weight is not rescaled (the source of `xtivreg2` does not rescale it either, and `ivreg2r` with `dofminus` set gives the same statistics without rescaling the cluster weight). No rescaling is needed when every column of `effects` is nested in the clusters (for example one-way effects clustered by the entity, or by a coarser column): the transformed moments of a cluster then equal \(\sum_{(i,t)\in g}\tilde w_{it}\varepsilon_{it}\), the moments of the untransformed errors. With an effect that crosses the clusters, such as a time effect in a two-way model, this holds only approximately (the difference vanishes as the number of clusters grows), and it does not hold for clusters that cross the entities, such as the periods.

#### Exogeneity and instrument validity, post-estimation: `c_stat()`

`c_stat()` is a method, not a field: it is never computed by `fit()`. It re-reads the variables from the copy of the data kept at `fit()`, transforms them again, and tests the validity of a set of moment conditions with the C statistic (difference-in-Hansen test) exactly as [IV](iv.md#exogeneity-and-instrument-validity-post-estimation-c_stat) does, with the within-transformed \(\tilde Z_{\mathrm{full}} = [\tilde x_1,\ \tilde x_{2B},\ \tilde z]\) and \(\tilde Z_c = [\tilde x_1,\ \tilde z \setminus \tilde z_B]\), which leaves out the tested moment conditions, in place of \(Z_{\mathrm{full}}\) and \(Z_c\). Here \(\tilde x_{2B}\) are the \(k_{2B}\) tested endogenous variables and \(\tilde z_B\) the \(m_B\) tested instruments:

\[
C = J_e - J_c \sim \chi^2(k_{2B} + m_B)
\]

where, except for `gmm_type="cue"` (see below), \(J_e\) uses \(S_e\), the covariance of the moments of \(\tilde Z_{\mathrm{full}}\) built from the first-step residuals, and \(J_c\) uses the sub-matrix \(S_c\) of \(S_e\) that belongs to \(\tilde Z_c\). Both use the same \(S_e\), so \(C\) is never negative, and \(J_c\) is exactly 0 when \(\tilde Z_c\) is just identified.

The kind of \(S_e\) follows the fit: `gmm_weight_type` (with `cluster`) for `gmm_type` `"two_step"`, `"iterated"` and `"cue"`, and the classical one for `"one_step"`, which has no weight matrix. It does not depend on `cov_type`. For `"two_step"` and `"iterated"` it does not depend on `gmm_max_iter` or `gmm_tol` either, and a model fitted with `gmm_type="one_step"` or `"iterated"` gets the two-step statistic. For `gmm_type="cue"`, \(J_e\) is the CUE minimum with all instruments and \(J_c\) the CUE minimum without the tested ones, capped at the value of the restricted objective at the full-model estimate because the minimization is local (found with the same `gmm_max_iter` and `gmm_tol`; if either minimization does not converge, `c_stat()` raises a `ComputationError`), and \(C\) is still never negative. With `estimator="2sls"`, which has no weight to choose, \(S_e\) follows `cov_type` as in [IV](iv.md#exogeneity-and-instrument-validity-post-estimation-c_stat): the classical one for `"classical"`, the robust one for `"hc1"`, `"hc2"` and `"hc3"` (the small-sample factors of those types do not enter \(S_e\)), and the cluster one for `"cluster"` (grouped by the `cluster` column). `cov_type="dk"` has no weight matrix of this kind (the supported weights are the classical, robust and cluster ones), so `c_stat()` raises a `ValidationError`. The statistic of a 2SLS fit equals that of a two-step GMM fit with the matching weight. As for the Hansen J statistic, \(S_e\) is multiplied by \(n/(n - n_{\text{abs}})\) for the classical and robust weights, so \(C\) is \((n - n_{\text{abs}})/n\) times the value without the correction (the classical \(S_e\) uses \(\hat\sigma^2 = \hat\varepsilon^{(1)\prime}\hat\varepsilon^{(1)}/(n - n_{\text{abs}})\)), and the cluster weight is not adjusted. As for J, the cluster weight needs no adjustment when every column of `effects` is nested in the clusters. This holds only approximately when an effect crosses the clusters, and it does not hold for clusters that cross the entities (for example the periods). With the robust weight on a short panel, \(C\) is not in general robust to heteroskedasticity. \(J_e\) of a test of instruments only equals the Hansen J of a fit with the same weight for `"two_step"` (and `"one_step"` with the classical weight), and for `"cue"`, where both are the CUE minimum with all instruments; for `"iterated"` the fit's J uses the weight of the last iteration, whereas \(J_e\) always uses the first-step residuals.

The tested moment conditions must leave the model identified: at least as many excluded instruments as endogenous variables must remain. The statistic is not defined when a matrix it needs is singular: the instruments are collinear, the structural equation fits perfectly, or \(S_e\) has too little rank. With the cluster weight that last case occurs with fewer clusters than the \(k_1 + k_{2B} + m\) columns of \(\tilde Z_{\mathrm{full}}\), and with `gmm_type="cue"` also with as many clusters as columns. This can happen although the fit itself succeeds, because testing an endogenous variable adds a column to \(\tilde Z_{\mathrm{full}}\). `fit()` reports too few clusters for its weight as a `ValidationError`, whereas `c_stat()` can only detect it while computing, and raises a `ComputationError`.
