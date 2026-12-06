# RE: definitions

**RE**: [Usage](../usage/re.md) · [Options and results](../api/re.md) · **Definitions**

This page defines what `RE` computes: the variance components, the quasi-demeaning (GLS) transformation, the covariance estimators behind `cov_type`, the test distributions, the panel R² statistics and the Hausman test. For the arguments and return values see the [RE API reference](../api/re.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md). The fixed effects counterpart is [FE](fe.md), and the notation is the same. For endogenous regressors this package has a fixed effects estimator, [FEIV](fe_iv.md), but no random effects one.

## Model and estimator

\[
y_{it} = \beta_0 + x_{it}'\beta + u_i + \varepsilon_{it} \quad \text{(one-way)}, \qquad
y_{it} = \beta_0 + x_{it}'\beta + u_i + \lambda_t + \varepsilon_{it} \quad \text{(two-way)}
\]

The effects are random: \(u_i\), \(\lambda_t\) and \(\varepsilon_{it}\) are uncorrelated with the regressors and with each other, with variances \(\sigma_u^2\), \(\sigma_\lambda^2\) and \(\sigma_\varepsilon^2\). Unlike FE, RE keeps the intercept (`const` is always the first parameter) and **allows time-invariant regressors**. With two columns in `effects` it estimates entity effects (the first column) and time effects (the second column); with one column it estimates only entity effects. Unbalanced panels are allowed in both cases. An entity with a single observation is rejected, as in FE.

The estimator is feasible GLS, computed as OLS on quasi-demeaned data (all columns, including the constant, are transformed); \(y^*\) and \(X^*\) denote the quasi-demeaned outcome and regressors:

\[
y_{it} - \theta_i \bar y_{i\cdot}, \qquad \theta_i = 1 - \sqrt{\frac{\sigma_\varepsilon^2}{T_i\,\sigma_u^2 + \sigma_\varepsilon^2}}
\]

For the two-way model the transformation is \(y_{it} - \theta_1\bar y_{i\cdot} - \theta_2\bar y_{\cdot t} + \theta_3\bar y_{\cdot\cdot}\), with

\[
\theta_1 = 1 - \frac{\sigma_\varepsilon}{\sigma_1}, \quad
\theta_2 = 1 - \frac{\sigma_\varepsilon}{\sigma_2}, \quad
\theta_3 = \theta_1 + \theta_2 - 1 + \frac{\sigma_\varepsilon}{\sigma_4}
\]

and \(\sigma_1^2 = \sigma_\varepsilon^2 + T\sigma_u^2\), \(\sigma_2^2 = \sigma_\varepsilon^2 + N\sigma_\lambda^2\), \(\sigma_4^2 = \sigma_\varepsilon^2 + T\sigma_u^2 + N\sigma_\lambda^2\). With \(\theta = 0\) the estimator is pooled OLS; with \(\theta = 1\) it is the FE estimator. In a one-way model the weights \(\theta_i\) are returned as `theta_entity`, a dictionary keyed by entity. In a two-way model every entity of `theta_entity` has the value \(\theta_1\) and every period of `theta_time` the value \(\theta_2\); \(\theta_3\) follows from the variance components and is not returned. A design with perfectly collinear columns raises an error instead of being estimated on a reduced set of columns, with the exception described under [correlated random effects](#time-invariant-regressors-and-correlated-random-effects).

## Variance components: `variance_method`

All three methods estimate \(\sigma_\varepsilon^2\), \(\sigma_u^2\) (and \(\sigma_\lambda^2\) for two-way) by equating sums of squares of a first-stage regression's residuals to their expectations. Negative \(\sigma_u^2\) and \(\sigma_\lambda^2\) are set to 0. The method used is returned as `variance_method`; the components as `sigma2_eps`, `sigma2_u` and `sigma2_lambda`.

| `variance_method` | First-stage residuals |
|---|---|
| `"swamy_arora"` (default) | The within regression for \(\sigma_\varepsilon^2\), and the between regression on the entity means (the time means, for \(\sigma_\lambda^2\)) for the others |
| `"wallace_hussain"` | Pooled OLS of \(y\) on a constant and all regressors |
| `"amemiya"` | The within estimator |

**Swamy-Arora.** The between regression is the regression of the entity means \(\bar y_{i\cdot}\) on \(\bar z_i = (1, \bar x_{i\cdot}')'\), weighting entity \(i\) by its number of observations \(T_i\) (the same fit as pooled OLS of \(\bar y_{i\cdot}\) on \(\bar z_i\), repeated for every observation of the entity). Let \(\hat\gamma\) be its coefficients, \(\hat e_i = \bar y_{i\cdot} - \bar z_i'\hat\gamma\) the residual of entity \(i\), \(Q_{\text{between}} = \sum_i T_i \hat e_i^2\) the weighted sum of squared residuals, \(B = \sum_i T_i \bar z_i \bar z_i'\), and \(h_i = T_i\,\bar z_i' B^{-1} \bar z_i\) the leverage of entity \(i\) in this weighted regression. Then

\[
\hat\sigma_\varepsilon^2 = \frac{\mathrm{SSR}_{\text{within}}}{n - N - k_{tv}}, \qquad
\hat\sigma_u^2 = \max\Big(0,\ \frac{Q_{\text{between}} - (N - K_b - 1)\,\hat\sigma_\varepsilon^2}{n - \sum_i T_i h_i}\Big)
\]

where \(\mathrm{SSR}_{\text{within}}\) is the sum of squared residuals of the within regression, \(k_{tv}\) counts the time-varying regressors (those with within variation), and \(K_b\) is the number of non-constant columns kept in the between regression (columns whose entity means are constant or aliased are dropped, see [correlated random effects](#time-invariant-regressors-and-correlated-random-effects)); \(\bar z_i\) and \(B\) contain only the kept columns. \(\sum_i T_i h_i = \operatorname{tr}(B^{-1}S)\) with \(S = \sum_i T_i^2 \bar z_i \bar z_i'\). This is the moment equation of R's `plm` (`random.method = "swar"`, which uses this trace-term form on an unbalanced panel) and of `linearmodels`' `RandomEffects` with `small_sample=True`. When every entity has the same number of observations \(T\), \(Q_{\text{between}} = T\,\mathrm{SSR}_{\text{between}}\) with \(\mathrm{SSR}_{\text{between}} = \sum_i \hat e_i^2\) the unweighted sum of squared residuals, and the formula reduces to

\[
\hat\sigma_u^2 = \max\Big(0,\ \frac{\mathrm{SSR}_{\text{between}}}{N - K_b - 1} - \frac{\hat\sigma_\varepsilon^2}{T}\Big),
\]

which is the formula `linearmodels` and `plm` use on a balanced panel. The weighted form above therefore covers balanced and unbalanced panels with one formula. On an unbalanced panel, `linearmodels` with its default `small_sample=False` instead uses the unweighted between regression and the harmonic mean of the \(T_i\) in place of \(T\), which gives a different \(\hat\sigma_u^2\). In the two-way model on a balanced panel \(\hat\sigma_\varepsilon^2\) uses \(n - N - T + 1 - k_{tv}\), and \(\hat\sigma_u^2\), \(\hat\sigma_\lambda^2\) use the entity-mean and time-mean regressions with \(\sigma_\varepsilon^2/T\) and \(\sigma_\varepsilon^2/N\) subtracted. On an unbalanced two-way panel the three components solve the moment equations of R's `plm` (`ercomp`) jointly.

**Wallace-Hussain and Amemiya** follow `plm` (`random.method = "walhus"` and `"amemiya"`).

- *Closed and trace-term forms.* On a balanced panel (a one-way panel whose entities all have the same number of observations, or a two-way panel in which every combination appears exactly once) they use closed forms, and on an unbalanced panel the trace-term forms.
- *Not continuous.* The two forms do not give the same value even on a balanced panel, so the estimated variance components are not continuous when a row is dropped from a balanced panel. Swamy-Arora has no such jump, because its trace-term form reduces to the balanced formula.
- *Difference from `plm`.* `plm` treats a panel as balanced only when the entities also share the same periods. On a one-way panel whose entities have the same number of observations but different periods, these two methods therefore give values different from `plm`'s.
- *Unbalanced two-way panels.* All three methods are available. The three-weight transformation holds only on balanced panels; on an unbalanced panel the data are multiplied by the symmetric square root \(\sigma_\varepsilon\Omega^{-1/2}\) of the inverse covariance matrix of the errors, so the coefficients are exact GLS.
- *Non-positive \(\sigma_\varepsilon^2\).* If the estimate is not positive, `fit()` raises an error, whereas `plm` 2.6.7 sets it to 0 and continues (in a test case with unequal group sizes it then returned `theta = 1` for every entity).
- *Regressors without within variation.* `"amemiya"` rejects them (they would bias \(\sigma_u^2\)); `"wallace_hussain"` and `"swamy_arora"` accept them.

## Degrees of freedom

\(\mathrm{df}_{\text{model}} = k + 1\) counts all columns of the quasi-demeaned regression, and \(\mathrm{df}_{\text{resid}} = n - k - 1\) (with \(k\) slope coefficients). Nothing is subtracted for the effects in either the one-way or the two-way model, because the GLS transformation does not absorb entity or time dummies.

## Covariance of the coefficients: `cov_type`

The options are the same as for [FE](fe.md#covariance-of-the-coefficients-cov_type), computed on the quasi-demeaned data: `"classical"`, `"hc1"`, `"hc2"`, `"hc3"`, `"cluster"` (requires `cluster`) and `"dk"` (Driscoll-Kraay, requires `dk_time`, which is independent of the columns in `effects`; the kernel is `dk_kernel`, [as in FE](fe.md#driscoll-kraay-dk)). `"hc0"` is not available. The covariance matrix of the coefficients is available as `cov_params` on the results, with the constant first. Differences from FE:

- Because there are no absorbed dummies, the leverage in HC2 and HC3 is the plain \(h_{ii} = x_i^{*\prime}(X^{*\prime}X^*)^{-1}x_i^*\) of the quasi-demeaned design, and the small-sample factor uses \(K = \mathrm{df}_{\text{model}}\) in every case: \(\frac{G}{G-1}\cdot\frac{n-1}{n-K}\) for `"cluster"` (the form of `plm::vcovHC(type = "sss")`) and \(\frac{T_d}{T_d-1}\cdot\frac{n-1}{n-K}\) for `"dk"`.
- `"cluster"` needs more clusters \(G\) than slope coefficients, and `"dk"` needs more periods \(T_d\) than slope coefficients.

## Test distributions and confidence intervals

As for FE, every `cov_type` uses the **t distribution**, with \(\mathrm{df}_{\text{resid}}\) for `"classical"` and `"hc1"` to `"hc3"`, \(G-1\) for `"cluster"` and \(T_d-1\) for `"dk"`, returned as `stat_df`.

## Overall test and fit statistics

### Overall F test

The overall F test is the Wald test that the \(k\) slope coefficients are zero, \(F = \hat\beta_s'\hat\Sigma_s^{-1}\hat\beta_s/k\), with the covariance chosen by `cov_type` and the same degrees of freedom, so `f_df_denom` equals `stat_df`. The constant is not part of the tested hypothesis. This Wald form is used rather than the sum-of-squares form of `linearmodels`' `f_statistic`, which ignores `cov_type`.

### Fit statistics

The log-likelihood is computed from the residuals of the quasi-demeaned regression as for [OLS](ols.md#fit-statistics), and \(\mathrm{AIC} = -2\ell + 2(k+1)\), \(\mathrm{BIC} = -2\ell + (k+1)\ln n\).

The three R² values use \(\hat\beta_0\) and \(\hat\beta\) on the respective variables, with the usual centered total sum of squares (unlike FE, because the model has a constant):

| Statistic | Computed on |
|---|---|
| `r_squared_within` | The within-transformed variables (both effects removed in the two-way model); the slope coefficients only |
| `r_squared_between` | The entity means, each weighted by its number of observations \(T_i\), with the total sum of squares taken around the mean of all observations |
| `r_squared_overall` | The original variables |

Let \(\bar y_{\cdot\cdot}\) be the mean of all observations. Then

\[
R^2_{\text{between}} = 1 - \frac{\sum_i T_i(\bar y_{i\cdot} - \hat\beta_0 - \bar x_{i\cdot}'\hat\beta)^2}{\sum_i T_i(\bar y_{i\cdot} - \bar y_{\cdot\cdot})^2},
\]

whose denominator is the between part of \(\sum_{i,t}(y_{it} - \bar y_{\cdot\cdot})^2 = \sum_{i,t}(y_{it} - \bar y_{i\cdot})^2 + \sum_i T_i(\bar y_{i\cdot} - \bar y_{\cdot\cdot})^2\). On a balanced panel the weights are equal, and the three values agree with `linearmodels`' `rsquared_within`, `rsquared_between` and `rsquared_overall` for the one-way model with the classical covariance. On an unbalanced panel `r_squared_within` and `r_squared_overall` still agree with `linearmodels` when it uses `small_sample=True` (so that the variance components agree), but its `rsquared_between` does not weight the entity means. [FE](fe.md#fit-statistics)'s `r_squared_between` is a different statistic: uncentered, without an intercept and without weights. With no slope coefficient the three values are 0. `r_squared_between` can be negative.

## Time-invariant regressors and correlated random effects

A time-invariant regressor is allowed. So is a regressor together with its entity mean (and, in the two-way model, its time mean), the correlated random effects (Mundlak) specification. Such a design makes some auxiliary regressions rank deficient. The between regressions of the variance components and the Hausman auxiliary regression therefore drop aliased columns, the later of two dependent columns, using a relative tolerance of \(10^{-7}\), as R's `lm` does. The final regression keeps every column. A regressor that varies in only one dimension (for example a year trend on a balanced panel) is treated the same way.

## Hausman test

`hausman_statistic`, `hausman_p_value` and `hausman_df` are computed by `fit()`; they are `None` only when no slope coefficient can be tested. The test is the regression-based (auxiliary regression) version of Wooldridge (2010, section 10.7.3). It gives the same statistic as `plm::phtest(method = "aux")` when every regressor is tested (`hausman_df` equals the number of regressors) and the variance components are the same as plm's, which they are except for `"wallace_hussain"` and `"amemiya"` on a one-way panel whose entities have the same number of observations but different periods (see [Variance components](#variance-components-variance_method)). The quasi-demeaned \(y^*\) is regressed on an untransformed constant, the quasi-demeaned regressors \(X^*\) and the within-transformed regressors \(\tilde X\), and the Wald test that the coefficients of \(\tilde X\) are zero is reported:

\[
H = \hat\delta'\hat\Sigma_\delta^{-1}\hat\delta \sim \chi^2(\mathrm{df}), \qquad \mathrm{df} = \text{number of tested columns of } \tilde X
\]

where \(\hat\delta\) are the estimated coefficients of the tested columns of \(\tilde X\) and \(\hat\Sigma_\delta\) is their block of the covariance matrix chosen by `cov_type`.

- The statistic is non-negative by construction.
- The comparison is with the FE model of the same structure: entity effects, or entity and time effects when `effects` has two columns.
- The covariance follows `cov_type`, so `"cluster"` gives the cluster-robust Hausman test, and the default `"classical"` gives the classical version, which assumes that RE is fully efficient under the null. The small-sample factors are those of the RE standard errors, with \(K\) the number of regressors of the auxiliary regression (the constant, \(X^*\) and the tested columns of \(\tilde X\), up to \(2k+1\)) instead of \(k+1\). `"dk"` rests on large-\(T\) asymptotics and may be distorted for a short panel.
- Only time-varying regressors are tested. A column of \(\tilde X\) is left out of the test, and not counted in `hausman_df`, when it cannot be identified. This happens in two cases: its quasi-demeaned counterpart in \(X^*\) differs from it only by a constant (for example a regressor that varies only over time on a balanced panel), or the entity mean of the regressor is also a regressor (in the two-way model, both its entity mean and its time mean).
- The auxiliary regression has up to \(2k\) slope coefficients, so `cov_type="cluster"` needs more than that many clusters, and `"dk"` needs more periods than the slope coefficients. If the regression cannot be computed, `fit()` raises an error instead of returning `None`; use `cov_type="classical"` or more clusters.
