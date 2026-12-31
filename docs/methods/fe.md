# FE: definitions

**FE**: [Usage](../usage/fe.md) · [Options and results](../api/fe.md) · **Definitions**

This page defines what `FE` computes: the within estimator, the degrees of freedom, the covariance estimators behind `cov_type`, the test distributions, the panel R² statistics and the recovery of the fixed effects. For the arguments and return values see the [FE API reference](../api/fe.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md). The random effects counterpart is [RE](re.md), and the model with endogenous regressors is [FEIV](fe_iv.md).

## Model and estimator

The model for entity \(i\) at period \(t\) is

\[
y_{it} = x_{it}'\beta + \alpha_i + \varepsilon_{it} \quad \text{(one-way)}, \qquad
y_{it} = x_{it}'\beta + \alpha_i + \gamma_t + \varepsilon_{it} \quad \text{(two-way)}
\]

In general, with \(D\) columns in `effects`, \(y_{it} = x_{it}'\beta + \sum_{d=1}^{D} \alpha^{(d)}_{g_d(it)} + \varepsilon_{it}\), where \(g_d(it)\) is the group of the row in column \(d\); the one-way and two-way models are the cases \(D = 1\) and \(D = 2\), with \(\alpha^{(1)} = \alpha_i\) and \(\alpha^{(2)} = \gamma_t\). There are \(n\) observations, \(N\) entities, \(T\) periods and \(k\) slope coefficients. The entities are identified by the first column of `effects` (\(N\) is its value in `n_groups`); a second column in `effects` identifies the periods (\(T\) is its value in `n_groups`) and adds the time effects \(\gamma_t\), and each further column adds the effects of its groups (\(G_d\) is the value of column \(d\) in `n_groups`). The effects are absorbed, so there is **no intercept** and `const` never appears.

\(\hat\beta\) is the OLS estimator on the within-transformed data, which equals the least-squares dummy-variable estimator:

\[
\tilde y_{it} = y_{it} - \bar y_{i\cdot}, \qquad
\tilde y_{it} = y_{it} - \bar y_{i\cdot} - \bar y_{\cdot t} + \bar y_{\cdot\cdot}\ \text{(two-way)}, \qquad
\hat\beta = (\tilde X'\tilde X)^{-1}\tilde X'\tilde y
\]

A one-way model and a two-way model on a balanced panel (every combination of entity and period observed exactly once) use the closed forms above. Every other model is estimated by alternating projections: a two-way model on an unbalanced panel, and every model with three or more effects (balanced or not).

- The projections subtract the means of the groups of each column in turn, until the largest mean subtracted in a pass is at most `tol` times the largest absolute value left in the column after the first pass (`FEOptions.tol`, at most `FEOptions.max_iter` passes). The result is the same least-squares projection as including a dummy variable for every group of every column.
- The groups of the columns may form several disconnected sets (groups that no row links to the others). The slope coefficients are still identified, the degrees of freedom are not reduced for the disconnected sets (see [Degrees of freedom](#degrees-of-freedom)), and `fixed_effects` fixes a reference group in each connected set.
- Rows may repeat the same combination of values of the columns of `effects` (the columns need not be an entity and a period). A panel with a repeated combination is not balanced, because balance requires every combination exactly once.
- The following are rejected rather than handled: a group with a single observation in any column of `effects`, a regressor that the effects absorb completely (for example one that is constant within every entity), and an outcome with no variation left after the effects are removed. See [Validation and errors](../guide/validation.md).

## Residuals: `residuals`

`residuals` are the residuals of the within regression, \(\hat\varepsilon_{it} = y_{it} - x_{it}'\hat\beta - \hat\alpha_{it}\), where \(\hat\alpha_{it}\) is the sum of the estimated effects of the observation ([`fixed_effects`](#fixed-effects-fixed_effects)). They are on the scale of \(y\), but the fixed effects are removed, so \(y_{it} - x_{it}'\hat\beta\) is not equal to them. They are the `resid` of `fixest` and the `resids` of `linearmodels`' `PanelOLS`.

## Degrees of freedom

\[
\mathrm{df}_{\text{model}} = k + \sum_{d=1}^{D} G_d - (D-1), \qquad
\mathrm{df}_{\text{resid}} = n - \mathrm{df}_{\text{model}}
\]

which is \(k + N\) for one column in `effects` and \(k + N + T - 1\) for two. The effects count as estimated parameters, and each column after the first contributes one group fewer, because the dummy variables of every column add up to the same constant. This count does not take disconnected sets of groups or effects nested in one another into account (`fixest` 0.14.2 and `linearmodels` 7.1 count the same way), although the rank of the dummy-variable matrix is then smaller. `fit()` raises an error when \(n \le \mathrm{df}_{\text{model}}\).

## Covariance of the coefficients: `cov_type`

All options are sandwich estimators \((\tilde X'\tilde X)^{-1}\hat S(\tilde X'\tilde X)^{-1}\) on the within-transformed data, scaled as below. Standard errors are the square roots of the diagonal, and the covariance matrix of the coefficients is available as `cov_params` on the results (it holds the slope coefficients only, not the fixed effects). `cov_type` defaults to `"classical"`, as the default of `fixest` 0.14.2 (IID standard errors). Panel data almost always have within-entity serial correlation, so `"cluster"` is usually the better choice; it requires `cluster`, and no column of `effects` is used when it is not given (`fixest` clusters by its first fixed effect for `vcov = "cluster"`). `"hc0"` is not available.

| `cov_type` | Covariance |
|---|---|
| `"classical"` | \(\hat\sigma^2(\tilde X'\tilde X)^{-1}\), with \(\hat\sigma^2 = \mathrm{SSR}/\mathrm{df}_{\text{resid}}\) |
| `"hc1"` | \(\hat S = \sum_{it} \hat\varepsilon_{it}^2 \tilde x_{it}\tilde x_{it}'\) times \(n/\mathrm{df}_{\text{resid}}\) |
| `"hc2"`, `"hc3"` | \(\hat S = \sum_{it} c_{it}\hat\varepsilon_{it}^2 \tilde x_{it}\tilde x_{it}'\) with \(c_{it} = 1/(1-h_{it})\) or \(1/(1-h_{it})^2\), where \(h_{it}\) is the leverage of the full dummy-variable regression, not of the within-transformed data (see below) |
| `"cluster"` | \(f\,(\tilde X'\tilde X)^{-1}\big(\sum_g s_g s_g'\big)(\tilde X'\tilde X)^{-1}\), \(s_g = \sum_{(i,t)\in g}\tilde x_{it}\hat\varepsilon_{it}\) |
| `"dk"` | Driscoll-Kraay, below |

The leverage of the full dummy-variable regression is \(h_{it} = h^{\text{dummy}}_{it} + \tilde h_{it}\), the leverage of the effects alone plus the leverage of the within-transformed regressors. The first part has a closed form in a one-way model (\(1/T_i\), with \(T_i\) the number of rows of entity \(i\)) and in a balanced two-way model (\(1/T_i + 1/N_t - 1/n\), with \(N_t\) the number of rows of period \(t\)). Otherwise it is computed from a dense matrix over the groups of all columns except the one with the most groups, and the total number of those groups is limited to 3,000 (an error is raised above that; use another `cov_type`, see [Validation and errors](../guide/validation.md)).

### Cluster-robust: small-sample factor

With \(G\) clusters (the groups of the `cluster` column), the small-sample factor \(f\) is

\[
f = \frac{G}{G-1}\cdot\frac{n-1}{n-K}
\]

following `fixest`'s default `ssc()`. The effective number of parameters \(K\) depends on whether the effects of a column are *nested* in the clusters (each group of the column lies in a single cluster):

| Fixed effects | \(K\) |
|---|---|
| At least one column nested (a one-way model clustered by the entity has all its columns nested; in a two-way model typically the first column is) | \(\mathrm{df}_{\text{model}}\) minus the number of groups of the nested columns, plus the number of nested columns |
| No column nested | \(\mathrm{df}_{\text{model}}\) |

and \(K\) is never allowed to be below \(k+1\).

Every column nested in the clusters is removed from \(K\). In `fixest` 0.14.2, when the cluster column is itself one of the columns of `effects`, `fixest` does not check whether the other effects are nested in it and counts only that effect, so with three or more effects (for example a firm effect nested in an industry effect, clustered by industry) `fixest` can report a larger \(K\), and larger standard errors, than this package.

**Comparison with `linearmodels`.** With its default settings (`debiased=True`, `group_debias=False`), `linearmodels` 7.1 multiplies the clustered covariance by \(n/(n-\mathrm{extra\_df}-k)\) and applies no \(G/(G-1)\) factor. Here \(\mathrm{extra\_df}\) is the number of estimated effect levels (one fewer when the model contains a constant), or 0 when `PanelOLS` finds a single effect nested in the clusters (`auto_df=True`, the default). With `group_debias=True` it also multiplies the covariance by \(\frac{G}{G-1}\cdot\frac{n-1}{n}\). The cluster standard errors therefore differ from this package's whichever of these settings is used. For example, with one-way effects clustered by entity this package uses \(K = k+1\) where `linearmodels` effectively uses \(k\), so even with `group_debias=True` the variances differ by the factor \((n-k)/(n-k-1)\).

`fit()` raises an error with fewer than two clusters or when \(G\) does not exceed the number of slope coefficients. In the latter case the covariance of the slopes would be singular: the cluster sums of the scores add up to zero, so its rank is at most \(G-1\). It also rejects the degenerate case of two clusters in which every group of at least one column of `effects` has exactly one observation in each cluster, where the clustered covariance is identically zero.

### Driscoll-Kraay: `"dk"`

A panel HAC estimator that is robust to correlation across entities as well as within them (with the default kernel, `fixest`'s `vcov = "DK"` and Stata's `xtscc`). With the period scores \(h_t = \sum_i \tilde x_{it}\hat\varepsilon_{it}\) over \(T_d\) periods of the `dk_time` column:

\[
\hat S = \hat\Gamma_0 + \sum_{l \ge 1} w_l\big(\hat\Gamma_l + \hat\Gamma_l'\big), \quad
\hat\Gamma_l = \sum_{t=l+1}^{T_d} h_t h_{t-l}'
\]

where the kernel `dk_kernel` and the bandwidth \(L\) give the weights \(w_l\) and the lags that are summed:

| `dk_kernel` | Lags | Weight \(w_l\) |
|---|---|---|
| `"bartlett"` (default) | \(1\) to \(L\) | \(1 - z\), with \(z = l/(L+1)\) |
| `"parzen"` | \(1\) to \(L\) | with \(z = l/(L+1)\): \(1 - 6z^2 + 6z^3\) if \(z \le 1/2\), otherwise \(2(1-z)^3\) |
| `"qs"` (quadratic spectral) | \(1\) to \(T_d - 1\) (all) | \(\frac{3}{z^2}\big(\frac{\sin z}{z} - \cos z\big)\), with \(z = 6\pi l/(5L)\) |

The covariance is \(\frac{T_d}{T_d-1}\cdot\frac{n-1}{n-\mathrm{df}_{\text{model}}}\,(\tilde X'\tilde X)^{-1}\hat S(\tilde X'\tilde X)^{-1}\).

- `dk_time` is required and is never taken from the columns in `effects`, so the fixed effects and the kernel may use different time granularities (for example quarterly effects with yearly periods for the kernel).
- The bandwidth \(L\) is `dk_bandwidth` when given (\(0 \le L \le T_d - 1\); a whole number for `"bartlett"` and `"parzen"`, any real number in that range for `"qs"`), otherwise \(\lfloor 4\,(T_d/100)^{2/9}\rfloor\); the value used is `dk_bandwidth_used`, a `float`. Note that the rule uses the number of periods \(T_d\), not \(n\). It is the common rule of thumb for the Bartlett kernel and is used for every kernel; it is not tuned to the other two.
- The kernel used is `dk_kernel_used`. For `"bartlett"` and `"parzen"`, \(L\) is the last lag with a weight. For `"qs"`, \(L\) only scales the weights, which can be negative, and every lag is used; `dk_bandwidth=0` uses lag 0 only, as with the other kernels. With `"qs"` the computing time grows with \(T_d^2\). A bandwidth that is large relative to \(T_d\) puts substantial weight on long lags and, because the period scores sum to zero, biases the covariance towards zero (with every kernel).
- **With `"qs"`, the bandwidth must also be below \(1.2\,T_d/k\)**, where \(k\) is the number of slope coefficients. The matrix of weights between periods has an effective rank of only about \(1.2\,T_d/L\). When that does not exceed \(k\), the covariance of the slopes is close to singular and the tests of several coefficients (the overall F or Wald test) can be very large for data with no effect, so `fit()` raises `ValidationError` (`DK_QS_BANDWIDTH_TOO_LARGE`). The [Hausman test of RE](re.md#hausman-test) has a stricter limit. With few periods the default bandwidth is rejected too (for example with 3 or more slopes and \(T_d = 5\)). `"bartlett"` and `"parzen"` have no such limit. A bandwidth within the limit does not make the tests accurate, so keep it well below the limit.
- The periods are ordered by the **values** of `dk_time` (numerically, chronologically, by category order for an `Enum`, alphabetically for strings), never by the order of the rows. See [Accepted data](../guide/accepted-data.md#order-of-time-periods).
- It needs more periods than slope coefficients (\(T_d > k\)), because \(\hat S\) has rank at most \(T_d - 1\).
- **With few periods the tests of several coefficients reject a true null too often.** The estimator relies on a large \(T_d\), and the overall F test, compared with \(F(k, T_d-1)\), does not account for a \(k \times k\) covariance being estimated from \(T_d\) period scores. In simulations with 100 entities, independent errors, regressors without any effect and the default kernel and bandwidth, the overall F test of 5 regressors at the 5% level rejected about 70% of the time at \(T_d = 8\), 50% at 12, 20% at 40 and 12% at 100. With 1 regressor, where it is equivalent to the t test, the rates were about 10%, 9%, 7% and 6%. RE and FEIV use the same covariance estimator, and the [Hausman test of RE](re.md#hausman-test-with-driscoll-kraay) has a further problem.
- With `dk_bandwidth` equal to \(T_d - 1\), `vcov = DK(lag = T_d - 1)` in `fixest` 0.14.2 gave a standard error equal to the computation with the weights of bandwidth \(T_d - 1\) but without the last lag \(T_d - 1\). This package includes the last lag of the standard Bartlett kernel, so the two differ there only (with the default kernel); smaller bandwidths agree. The cause (definition or defect) was not determined.

## Test distributions and confidence intervals

Every `cov_type` uses the **t distribution**. The degrees of freedom are

| `cov_type` | degrees of freedom |
|---|---|
| `"classical"`, `"hc1"` to `"hc3"` | \(\mathrm{df}_{\text{resid}}\) |
| `"cluster"` | \(G-1\) |
| `"dk"` | \(T_d-1\) |

The value used is returned as `stat_df`.

## Overall test and fit statistics

### Overall F test

The overall F test (`f_statistic`) is the Wald test that all slope coefficients are zero, \(F = \hat\beta'\hat\Sigma^{-1}\hat\beta / k \sim F(k, \mathrm{df})\), with \(\hat\Sigma\) the covariance chosen by `cov_type` and the same degrees of freedom as the t tests. The fixed effects themselves are not part of the tested hypothesis.

### Fit statistics

Three R² values are reported, because "the" R² is not well defined once effects are involved. With \(\hat\beta\) applied to the respective variables:

| Statistic | Definition |
|---|---|
| `r_squared_within` | \(1 - \sum \hat\varepsilon_{it}^2 / \sum \tilde y_{it}^2\) on the within-transformed variables, with the transformation that was used (all the columns of `effects` removed) |
| `r_squared_between` | \(1 - \sum_i (\bar y_{i\cdot} - \bar x_{i\cdot}'\hat\beta)^2 / \sum_i \bar y_{i\cdot}^2\) on the means of the entities (the first column of `effects`) |
| `r_squared_overall` | \(1 - \sum (y_{it} - x_{it}'\hat\beta)^2 / \sum y_{it}^2\) on the original variables |

The between and overall values use uncentered total sums of squares, because the model has no constant, and the between value is not weighted by the number of observations per entity; both agree with `linearmodels` 7.1. The within value for a model with two or more columns in `effects` removes all of them, whereas `rsquared_within` of `linearmodels` 7.1 removes entity means only.

The log-likelihood is computed from the within residuals as for [OLS](ols.md#fit-statistics), and \(\mathrm{AIC} = -2\ell + 2\,\mathrm{df}_{\text{model}}\), \(\mathrm{BIC} = -2\ell + \mathrm{df}_{\text{model}}\ln n\).

## Fixed effects: `fixed_effects`

The effects are recovered after estimation from the coefficients:

- **One-way:** \(\hat\alpha_i = \bar y_{i\cdot} - \bar x_{i\cdot}'\hat\beta\), returned as a `dict` with the name of the `effects` column as its only key, whose value is a `polars.DataFrame` with that column (in its own dtype) and `"effect"`, one row per entity in ascending order of the values.
- **Two-way:** the split of the overall level between \(\alpha_i\) and \(\gamma_t\) is not identified, so the first period in time order is the reference with \(\hat\gamma = 0\) and the entity effects absorb the level (on an unbalanced panel whose groups form several disconnected sets, see the next item). The result has one table per column of `effects` (the entity column first, then the time column), and the periods are listed in time order. `fixest::fixef()` chooses its own reference levels, so its values for the time effects can differ from these by a constant.
- **Disconnected sets of groups, and three or more effects:** in each connected set of groups (groups linked through the rows), the entity effects absorb the level and one reference group of every other column is fixed to 0: the first period in time order for the second column, and for the other columns the first label in sorted order (the labels are compared as text, so `10` comes before `2`; the rows of the tables are in the order of the values, so this group need not be the first row). Only the sum of the effects of a row is identified when the groups of one column lie inside the groups of another, and that sum is what the fitted values use.

`FE` has no `predict()`, `augment()` or `summary()`.
