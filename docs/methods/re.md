# RE: definitions

**RE**: [Usage](../usage/re.md) · [Options and results](../api/re.md) · **Definitions**

This page defines what `RE` computes: the variance components, the GLS transformation, the covariance estimators behind `cov_type`, the test distributions, the panel R² statistics, the Hausman test, and the model without regressors with its intraclass correlation. For the arguments and return values see the [RE API reference](../api/re.md); for how the test distributions differ from R, statsmodels and linearmodels see [Inference conventions](../guide/inference-conventions.md). The fixed effects counterpart is [FE](fe.md), and the notation is the same. For endogenous regressors this package has a fixed effects estimator, [FEIV](fe_iv.md), but no random effects one.

## Model and estimator

\[
y_{it} = \beta_0 + x_{it}'\beta + u_i + \varepsilon_{it} \quad \text{(one-way)}, \qquad
y_{it} = \beta_0 + x_{it}'\beta + u_i + \lambda_t + \varepsilon_{it} \quad \text{(two-way)}
\]

The effects are random: \(u_i\), \(\lambda_t\) and \(\varepsilon_{it}\) are uncorrelated with the regressors and with each other, with variances \(\sigma_u^2\), \(\sigma_\lambda^2\) and \(\sigma_\varepsilon^2\). Unlike FE, RE keeps the intercept (`const` is always the first parameter) and **allows time-invariant regressors**. With two columns in `effects` it estimates entity effects (the first column) and time effects (the second column); with one column it estimates only entity effects. Unbalanced panels are allowed in both cases. An entity with a single observation is rejected, as in FE. So is a panel with only one entity (or, in a two-way model, only one period), because the variance of that effect is not identified.

The estimator is feasible GLS, computed as OLS on transformed data (all columns, including the constant, are transformed); \(y^*\) and \(X^*\) denote the transformed outcome and regressors. In the one-way model the transformation is the quasi-demeaning

\[
y_{it} - \theta_i \bar y_{i\cdot}, \qquad \theta_i = 1 - \sqrt{\frac{\sigma_\varepsilon^2}{T_i\,\sigma_u^2 + \sigma_\varepsilon^2}}
\]

In the two-way model on a balanced panel (every combination of entity and period observed exactly once) it is \(y_{it} - \theta_1\bar y_{i\cdot} - \theta_2\bar y_{\cdot t} + \theta_3\bar y_{\cdot\cdot}\), with

\[
\theta_1 = 1 - \frac{\sigma_\varepsilon}{\sigma_1}, \quad
\theta_2 = 1 - \frac{\sigma_\varepsilon}{\sigma_2}, \quad
\theta_3 = \theta_1 + \theta_2 - 1 + \frac{\sigma_\varepsilon}{\sigma_4}
\]

and \(\sigma_1^2 = \sigma_\varepsilon^2 + T\sigma_u^2\), \(\sigma_2^2 = \sigma_\varepsilon^2 + N\sigma_\lambda^2\), \(\sigma_4^2 = \sigma_\varepsilon^2 + T\sigma_u^2 + N\sigma_\lambda^2\). With \(\theta = 0\) the estimator is pooled OLS; with \(\theta = 1\) it is the FE estimator. In a one-way model the weights \(\theta_i\) are returned as `theta_entity`, a table with one row per entity. In a two-way model on a balanced panel every entity of `theta_entity` has the value \(\theta_1\) and every period of `theta_time` the value \(\theta_2\); \(\theta_3\) follows from the variance components and is not returned.

In the two-way model on an unbalanced panel (including a panel with repeated rows for the same entity and period) three weights cannot express the transformation. The data are multiplied by \(\sigma_\varepsilon\Omega^{-1/2}\), the symmetric square root of the inverse of the covariance matrix of the errors, \(\Omega = \sigma_\varepsilon^2 I + \sigma_u^2 D_u D_u' + \sigma_\lambda^2 D_\lambda D_\lambda'\), where \(D_u\) and \(D_\lambda\) are the dummy matrices of the entities and the periods. This is exactly the GLS transformation, and the coefficients are the exact GLS estimates for the estimated variance components. The root is computed from the integral representation \(A^{-1/2} = \frac{2}{\pi}\int_0^\infty (A + s^2 I)^{-1}\,ds\) for \(A = \Omega/\sigma_\varepsilon^2\), discretized with a midpoint rule after an elliptic-function change of variables (Hale, Higham and Trefethen, 2008), where each of the integrand's inverses is solved with the Woodbury identity and a dense matrix whose size is the number of levels of the smaller of the two effects. The relative error is below about \(10^{-11}\) for variance ratios up to \(10^6\); for larger ratios the error of the constant column grows in proportion to the ratio. If a variance ratio is so large that these matrices are not numerically positive definite (the limit depends on the panel and is far above \(10^{10}\) for a small one), `fit()` raises `TWO_WAY_TRANSFORM_SINGULAR`. The effect with fewer levels may have at most 3,000 levels (`TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE`). In this case `theta_entity` and `theta_time` are descriptive: the value for a level is \(1 - \sqrt{\sigma_\varepsilon^2 / (n_g\sigma^2 + \sigma_\varepsilon^2)}\) with the number of observations \(n_g\) of the level and the variance of its effect, and the transformation cannot be rebuilt from them. A design with perfectly collinear columns raises an error instead of being estimated on a reduced set of columns, with the exception described under [correlated random effects](#time-invariant-regressors-and-correlated-random-effects).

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

which is the formula `linearmodels` and `plm` use on a balanced panel. The weighted form above therefore covers balanced and unbalanced panels with one formula. On an unbalanced panel, `linearmodels` with its default `small_sample=False` instead uses the unweighted between regression and the harmonic mean of the \(T_i\) in place of \(T\), which gives a different \(\hat\sigma_u^2\). In the two-way model on a balanced panel \(\hat\sigma_\varepsilon^2\) uses \(n - N - T + 1 - k_{tv}\), and \(\hat\sigma_u^2\), \(\hat\sigma_\lambda^2\) use the entity-mean and time-mean regressions with \(\sigma_\varepsilon^2/T\) and \(\sigma_\varepsilon^2/N\) subtracted. On an unbalanced two-way panel the three components solve the moment equations of R's `plm` (`ercomp`) jointly: equating the three sums of squares \(Q_w\) (the residuals after removing both effects), \(Q_{id} = \sum_i T_i \bar e_{i\cdot}^2\) and \(Q_{ts} = \sum_t N_t \bar e_{\cdot t}^2\) to their expectations gives three linear equations in \((\sigma_\varepsilon^2, \sigma_u^2, \sigma_\lambda^2)\), which are solved directly, and negative \(\sigma_u^2\) and \(\sigma_\lambda^2\) are set to 0 without solving again. The degrees of freedom of the effects are \(N + T - 1\), also when the entities and periods form several disconnected groups, as in `plm` and in FE. The coefficients of the equations count the pairs of rows that share an entity and a period, so they stay valid when the same entity and period appear in more than one row (R's `plm` does not accept such rows).

**Wallace-Hussain and Amemiya** follow `plm` (`random.method = "walhus"` and `"amemiya"`).

- *Closed and trace-term forms.* On a balanced panel (a one-way panel whose entities all have the same number of observations, or a two-way panel in which every combination appears exactly once) they use closed forms, and on an unbalanced panel the trace-term forms.
- *Not continuous.* The two forms do not give the same value even on a balanced panel, so the estimated variance components are not continuous when a row is dropped from a balanced panel. Swamy-Arora has no such jump, because its trace-term form reduces to the balanced formula.
- *Difference from `plm`.* `plm` treats a panel as balanced only when the entities also share the same periods. On a one-way panel whose entities have the same number of observations but different periods, these two methods therefore give values different from `plm`'s.
- *Unbalanced two-way panels.* All three methods are available, with the equations above and the transformation described under [Model and estimator](#model-and-estimator). The moment equations are singular when the two effects define the same groups (`VARIANCE_COMPONENTS_MOMENTS_SINGULAR`).
- *Non-positive \(\sigma_\varepsilon^2\).* If the estimate is not positive, `fit()` raises an error, whereas `plm` 2.6.7 sets it to 0 and continues (in a test case with unequal group sizes it then returned `theta = 1` for every entity).
- *Regressors without within variation.* `"amemiya"` rejects them (they would bias \(\sigma_u^2\)); `"wallace_hussain"` and `"swamy_arora"` accept them.

## Residuals: `residuals`

`residuals` are the residuals of the transformed regression, \(\hat\varepsilon^*_{it} = y^*_{it} - x^{*\prime}_{it}\hat\beta\) (the constant column is transformed too). In every case they equal \(\sigma_\varepsilon\Omega^{-1/2}(y - X\hat\beta)\), the quasi-demeaned residuals, so the estimated random effect is removed and \(y - X\hat\beta\) is not equal to them. They are on the scale of \(y\). In a one-way model, and in a two-way model on a balanced panel, they are the `residuals` of R's `plm`, and in a one-way model the `resids` of `linearmodels`' `RandomEffects`. In a two-way model on an unbalanced panel `plm` returns \(y - X\hat\beta\) instead; the transformation here is the exact GLS one given above.

## Degrees of freedom

\(\mathrm{df}_{\text{model}} = k + 1\) counts all columns of the transformed regression, and \(\mathrm{df}_{\text{resid}} = n - k - 1\) (with \(k\) slope coefficients). Nothing is subtracted for the effects in either the one-way or the two-way model, because the GLS transformation does not absorb entity or time dummies.

## Covariance of the coefficients: `cov_type`

The options are the same as for [FE](fe.md#covariance-of-the-coefficients-cov_type), computed on the transformed data: `"classical"`, `"hc1"`, `"hc2"`, `"hc3"`, `"cluster"` (requires `cluster`) and `"dk"` (Driscoll-Kraay, requires `dk_time`, which is independent of the columns in `effects`; the kernel is `dk_kernel`, [as in FE](fe.md#driscoll-kraay-dk)). `"hc0"` is not available. The covariance matrix of the coefficients is available as `cov_params` on the results, with the constant first. Differences from FE:

- Because there are no absorbed dummies, the leverage in HC2 and HC3 is the plain \(h_{ii} = x_i^{*\prime}(X^{*\prime}X^*)^{-1}x_i^*\) of the transformed design, and the small-sample factor uses \(K = \mathrm{df}_{\text{model}}\) in every case: \(\frac{G}{G-1}\cdot\frac{n-1}{n-K}\) for `"cluster"` (the form of `plm::vcovHC(type = "sss")`) and \(\frac{T_d}{T_d-1}\cdot\frac{n-1}{n-K}\) for `"dk"`.
- `"cluster"` needs at least two clusters and more clusters \(G\) than slope coefficients, and `"dk"` needs at least two periods and more periods \(T_d\) than slope coefficients.

## Test distributions and confidence intervals

As for FE, every `cov_type` uses the **t distribution**, with \(\mathrm{df}_{\text{resid}}\) for `"classical"` and `"hc1"` to `"hc3"`, \(G-1\) for `"cluster"` and \(T_d-1\) for `"dk"`, returned as `stat_df`.

## Overall test and fit statistics

### Overall F test

The overall F test is the Wald test that the \(k\) slope coefficients are zero, \(F = \hat\beta_s'\hat\Sigma_s^{-1}\hat\beta_s/k\), with the covariance chosen by `cov_type` and the same degrees of freedom, so `f_df_denom` equals `stat_df`. The constant is not part of the tested hypothesis. This Wald form is used rather than the sum-of-squares form of `linearmodels`' `f_statistic`, which ignores `cov_type`.

### Fit statistics

The log-likelihood is computed from the residuals of the transformed regression as for [OLS](ols.md#fit-statistics), and \(\mathrm{AIC} = -2\ell + 2(k+1)\), \(\mathrm{BIC} = -2\ell + (k+1)\ln n\).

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

whose denominator is the between part of \(\sum_{i,t}(y_{it} - \bar y_{\cdot\cdot})^2 = \sum_{i,t}(y_{it} - \bar y_{i\cdot})^2 + \sum_i T_i(\bar y_{i\cdot} - \bar y_{\cdot\cdot})^2\). On a balanced panel the weights are equal, and the three values agree with `linearmodels`' `rsquared_within`, `rsquared_between` and `rsquared_overall` for the one-way model with the classical covariance. On an unbalanced panel `r_squared_within` and `r_squared_overall` still agree with `linearmodels` when it uses `small_sample=True` (so that the variance components agree), but its `rsquared_between` does not weight the entity means. [FE](fe.md#fit-statistics)'s `r_squared_between` is a different statistic: uncentered, without an intercept and without weights. With no slope coefficient ([model without regressors](#model-without-regressors)) the three values are reported as 0 by convention; on an unbalanced panel the between and overall formulas above can give negative values there, because \(\hat\beta_0\) differs from the mean of all observations. With regressors, `r_squared_between` can be negative.

## Time-invariant regressors and correlated random effects

A time-invariant regressor is allowed. So is a regressor together with its entity mean (and, in the two-way model, its time mean), the correlated random effects (Mundlak) specification. Such a design makes some auxiliary regressions rank deficient. The between regressions of the variance components and the Hausman auxiliary regression therefore drop aliased columns, the later of two dependent columns, using a relative tolerance of \(10^{-7}\), as R's `lm` does. The final regression keeps every column. A regressor that varies in only one dimension (for example a year trend on a balanced panel) is treated the same way.

## Hausman test

`hausman_statistic`, `hausman_p_value` and `hausman_df` are computed by `fit()`; they are `None` only when no slope coefficient can be tested. The test is the regression-based (auxiliary regression) version of Wooldridge (2010, section 10.7.3). It gives the same statistic as `plm::phtest(method = "aux")` when every regressor is tested (`hausman_df` equals the number of regressors) and the variance components are the same as plm's, which they are except for `"wallace_hussain"` and `"amemiya"` on a one-way panel whose entities have the same number of observations but different periods (see [Variance components](#variance-components-variance_method)). The transformed \(y^*\) is regressed on an untransformed constant, the transformed regressors \(X^*\) and the within-transformed regressors \(\tilde X\), and the Wald test that the coefficients of \(\tilde X\) are zero is reported:

\[
H = \hat\delta'\hat\Sigma_\delta^{-1}\hat\delta \sim \chi^2(\mathrm{df}), \qquad \mathrm{df} = \text{number of tested columns of } \tilde X
\]

where \(\hat\delta\) are the estimated coefficients of the tested columns of \(\tilde X\) and \(\hat\Sigma_\delta\) is their block of the covariance matrix chosen by `cov_type`.

- The statistic is non-negative by construction.
- The comparison is with the FE model of the same structure: entity effects, or entity and time effects when `effects` has two columns.
- The covariance follows `cov_type`, so `"cluster"` gives the cluster-robust Hausman test, and the default `"classical"` gives the classical version, which assumes that RE is fully efficient under the null. The small-sample factors are those of the RE standard errors, with \(K\) the number of regressors of the auxiliary regression (the constant, \(X^*\) and the tested columns of \(\tilde X\), up to \(2k+1\)) instead of \(k+1\). With `"dk"` the test can reject a true null far too often, as [described below](#hausman-test-with-driscoll-kraay).
- Only time-varying regressors are tested. A column of \(\tilde X\) is left out of the test, and not counted in `hausman_df`, when it cannot be identified. This happens in two cases: its transformed counterpart in \(X^*\) differs from it only by a constant (for example a regressor that varies only over time on a balanced panel), or the entity mean of the regressor is also a regressor (in the two-way model, both its entity mean and its time mean).
- The auxiliary regression has up to \(2k\) slope coefficients, so `cov_type="cluster"` needs more clusters than that. `"dk"` needs more periods than the \(k\) slope coefficients of the RE model. If the regression cannot be computed, `fit()` raises an error instead of returning `None`; use `cov_type="classical"` or more clusters.
- With `dk_kernel="qs"`, the [limit of the bandwidth](fe.md#driscoll-kraay-dk) applies to the auxiliary regression too: \(1.2\,T_d/L\) has to exceed its number of slope coefficients, or `fit()` raises `DK_QS_BANDWIDTH_TOO_LARGE`. This is up to twice as strict as the limit for the RE coefficients, and can reject the default bandwidth (for example when the test covers 3 or more regressors and \(T_d = 10\)).

### Hausman test with Driscoll-Kraay

With `cov_type="dk"` the Hausman test can reject a true null hypothesis far more often than its nominal level, and `fit()` raises no error or warning. There are two reasons. The rates below are rejections at the 5% level in simulations where the null is true, on balanced one-way panels with 100 entities, errors that are independent and have the same variance, and the default kernel and bandwidth.

- **Few periods.** The covariance is estimated from the \(T_d\) period scores, and the \(\chi^2\) reference distribution does not account for that. The distortion grows with the number of tested coefficients and shrinks slowly with \(T_d\): with 5 regressors the test rejected about 63% of the time at \(T_d = 12\), 25% at \(T_d = 40\) and 15% at \(T_d = 100\).
- **Entity effects whose variance depends on the regressors.** This distortion does not disappear as \(T_d\) grows. When the variance of the entity effect depended on the entity mean of a regressor (the effect still having mean zero given the regressors), the test rejected at \(T_d = 200\) about 27% of the time with 1 regressor and 23% with 5. The residuals of the auxiliary regression are orthogonal to its regressors, so the period scores sum to zero, and variation that is constant over time within an entity does not enter \(\hat S\). The uncertainty of the between-entity part of the comparison is therefore inferred from the variation over time within entities. That works when the quasi-demeaned errors are uncorrelated over time and have the same variance in every entity, but not in general.

Without cross-sectional dependence, use `cov_type="cluster"` with `cluster` set to the entity column: in these simulations it rejected between 5% and 12% of the time, with and without the dependence of the variance on the regressors. It needs more clusters than the slope coefficients of the auxiliary regression. With cross-sectional dependence `"cluster"` rejects a true null too often as well, so treat a rejection with caution.

## Model without regressors

With `REOptions(null_model=True)` and `x=[]` the model has only the intercept and the effects,

\[
y_{it} = \beta_0 + u_i + \varepsilon_{it} \quad \text{(one-way)}, \qquad
y_{it} = \beta_0 + u_i + \lambda_t + \varepsilon_{it} \quad \text{(two-way)},
\]

and it is estimated by the formulas above with no slope coefficients. For one-way effects `icc` is the intraclass correlation

\[
\hat\rho = \frac{\hat\sigma_u^2}{\hat\sigma_u^2 + \hat\sigma_\varepsilon^2},
\]

which is 0 when \(\hat\sigma_u^2\) is set to 0. It is `None` for two-way effects, where more than one share of the variance can be called an intraclass correlation (compute the one you need from `sigma2_u`, `sigma2_lambda` and `sigma2_eps`), and for models with regressors.

On a balanced one-way panel with \(N\) entities and \(T\) periods, `"swamy_arora"` is the ANOVA estimator: \(\hat\sigma_\varepsilon^2 = \mathrm{MSW}\) and \(\hat\sigma_u^2 = \max(0, (\mathrm{MSB} - \mathrm{MSW})/T)\), where MSB and MSW are the between-entity and within-entity mean squares. When \(\hat\sigma_u^2 > 0\) these equal the restricted maximum likelihood (REML) estimates.

With one-way or two-way effects, `"wallace_hussain"` and `"amemiya"` give the same values as each other in this model. On unbalanced panels `"swamy_arora"` gives those values too, and the moment estimators generally differ from REML and maximum likelihood. On balanced panels `"wallace_hussain"` and `"amemiya"` differ from `"swamy_arora"`: they divide the between sum of squares by \(N\) instead of \(N - 1\) (for the time effect, by \(T\) instead of \(T - 1\)), so their estimates of the effect variances are smaller unless both estimates are 0. On a balanced one-way panel they equal the maximum likelihood estimates when \(\hat\sigma_u^2 > 0\).

The only coefficient is the intercept, so there is no overall F test and no Hausman test, and the three panel R² are [reported as 0](#fit-statistics). Groups with a single observation (entities, or periods in a two-way model) are rejected, as with regressors.
