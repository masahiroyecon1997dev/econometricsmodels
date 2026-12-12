# Inference conventions

This page summarizes which reference distribution each method uses for its test statistics, p-values and confidence intervals, how to read the diagnostic statistics, and where the defaults differ from R, statsmodels and linearmodels. It matters when you compare output against another package. The diagnostics of IV and FEIV are described under [Weak instruments](#weak-instruments), [Overidentification tests](#overidentification-tests), [Endogeneity test](#endogeneity-test-wu-hausman) and [the C statistic](#exogeneity-and-instrument-validity-c-statistic).

## Reference distributions by method

Notation: `n` is the number of observations, `k` the number of coefficients, `G` the number of clusters, `N` the number of entities (the groups of the first column of `effects`, the first entry of `n_groups`), and `t_periods` the number of distinct periods of the `dk_time` column (the periods of the Driscoll-Kraay kernel). `n_abs` is the number of absorbed fixed-effect parameters in FE and FEIV: `sum(n_groups) - (number of columns in effects - 1)`.

In the last three columns, "none" means that the normal distribution is used, so there are no degrees of freedom, and "not available" means that the method does not accept that `cov_type`.

| Method | Coefficient statistics (`test_stats`) | Overall test | t degrees of freedom with `"classical"` or an HC type (OLS, WLS, IV: also `"hac"`) | with `"cluster"` | with `"dk"` |
|---|---|---|---|---|---|
| OLS, WLS | t | F (`f_statistic`) | `n - k` | `G - 1` | not available |
| FE | t | F (`f_statistic`) | `df_resid` | `G - 1` | `t_periods - 1` |
| RE (one-way and two-way) | t | F (`f_statistic`) | `df_resid` | `G - 1` | `t_periods - 1` |
| IV, `estimator="2sls"` | t | F (`wald_dist="f"`) | `df_resid` | `G - 1` | not available |
| IV, `estimator="gmm"` | normal | chi-squared (`wald_dist="chi2"`) | none | none | not available |
| FEIV, `estimator="2sls"` | t | F (`wald_dist="f"`) | `df_resid` | `G - 1` | `t_periods - 1` |
| FEIV, `estimator="gmm"` | normal | chi-squared (`wald_dist="chi2"`) | none | none | none |
| Logit, Probit | normal | likelihood-ratio chi-squared (`lr_statistic`, `lr_df`) | none | none | not available |
| Tobit | normal | Wald chi-squared (`wald_dist="chi2"`, `wald_df`) | none | none | not available |
| OrderedLogit, OrderedProbit | normal (coefficients and cutpoints) | likelihood-ratio chi-squared (`lr_statistic`, `lr_df`) | none | none | not available |

- `df_resid` is `n - k` in IV, `n - k - (sum of n_groups) + (number of columns in effects - 1)` in FE (`n - N - k` for one-way effects), `n - k - n_abs` in FEIV, and `n - k` in RE, where `k` counts all coefficients including the constant (see [Definitions: RE](../methods/re.md#degrees-of-freedom)).
- The F statistic of FE, RE and FEIV follows `cov_type`, so its denominator degrees of freedom (`f_df_denom`, in FEIV `wald_df_denom`) equal those of the t tests.
- In OrderedLogit and OrderedProbit, `lr_df` is the number of slope coefficients: the cutpoints are in both the fitted model and the null model of the likelihood-ratio test.

- Every results object reports the distribution actually used in `stat_dist` (`"t"` or `"normal"`) and the t degrees of freedom in `stat_df` (`None` for the normal distribution). `stat_df` is the value used for the p-values and confidence intervals, so it can differ from `df_resid` (for example with `cov_type="cluster"` in OLS, WLS, FE, FEIV, RE and 2SLS, or `cov_type="dk"` in FE, FEIV and RE). FEIV with `estimator="gmm"` uses the normal distribution, so `stat_df` is `None`.
- The degrees of freedom of every test statistic are exposed so you can recompute a p-value yourself: `f_df_num` / `f_df_denom` (OLS, WLS, FE, RE), `wald_df_num` / `wald_df_denom` (IV, FEIV), `wu_hausman_df_num` / `wu_hausman_df_denom`, `weak_instrument_f_df_num` / `weak_instrument_f_df_denom`, `overid_df` (IV, FEIV), `lr_df` (Logit, Probit, OrderedLogit, OrderedProbit), `wald_df` (Tobit), `hausman_df` (RE). A degrees-of-freedom field is `None` when its statistic is not available. The overall F statistic (`f_statistic`, `f_p_value`) is also `None` when it is not defined, for example for a first-stage regression with `cov_type="cluster"` and no more clusters than slope coefficients (see [Weak instruments](#weak-instruments)).
- `REOptions.variance_method` (`"swamy_arora"`, `"wallace_hussain"`, `"amemiya"`) selects how the RE variance components are estimated. All three follow `plm`, except that `"wallace_hussain"` and `"amemiya"` differ from `plm` on a one-way panel whose entities have the same number of observations but different periods. On an unbalanced one-way panel, Swamy-Arora weights the between regression by the number of observations per entity, as `plm` and linearmodels' `RandomEffects` with `small_sample=True` do. linearmodels' default (`small_sample=False`) does not weight it, so with that default the variance components and the estimates differ from linearmodels on an unbalanced panel (they agree on a balanced panel). The formulas and the cases that are rejected are in [Definitions: RE](../methods/re.md#variance-components-variance_method).
- Two-way RE (two columns in `effects`) reports the number of periods as the value for the second `effects` column in `n_groups`. The second column of `effects` only defines the time effect: the Driscoll-Kraay time column is the separate `dk_time` option.
- `wald_dist` names the distribution of the overall Wald statistic: `"f"` or `"chi2"` for IV and FEIV, depending on the estimator, and always `"chi2"` for Tobit.
- `marginal_effects()` always uses the normal distribution.

### Why the choice differs between methods

- **t / F (OLS, WLS, FE, FEIV, RE, 2SLS).** With normal, homoskedastic and uncorrelated errors, the standardized coefficient of OLS, WLS (with correct weights) and FE follows a t distribution exactly in finite samples; for 2SLS, FEIV and RE the t distribution is a finite-sample convention. The same t distribution is used for every `cov_type` (classical, HC0–HC3, cluster, HAC) so that switching the standard error type does not silently change the reference distribution.
- **Normal / chi-squared (GMM, Logit, Probit, Tobit, OrderedLogit, OrderedProbit).** The theory behind GMM and maximum likelihood is purely asymptotic. There is no finite-sample degrees-of-freedom argument, so a t distribution would claim a justification that does not exist.

## Differences from other packages

The defaults below were checked against the package versions listed under [Verification](verification.md#reference-implementations). Statements about a package apply to those versions.

### R

| R | Reference distribution | Difference from econometricsmodels |
|---|---|---|
| `lm` + `summary` | t, `n - k` | same as OLS |
| `lm` + `lmtest::coeftest` with `sandwich::vcovHC` / `vcovCL` | t, `n - k` | same as OLS for HC; with clustering, `cov_type="cluster"` uses `G - 1` degrees of freedom instead of `n - k` |
| `lm` + `sandwich::NeweyWest` | t, `n - k` | the standard errors agree only with `prewhite = FALSE` and `adjust = FALSE`. For `NeweyWest()`, change `prewhite` (its default is `TRUE`) and keep `adjust` (its default is already `FALSE`). `adjust = TRUE`, which is the default of `kernHAC()` and `vcovHAC()`, multiplies the covariance by `n/(n-k)` (standard errors by `sqrt(n/(n-k))`; 0.4% for n = 500, k = 4, 4% for n = 40, k = 3), which OLS, WLS and IV (HAC) here, statsmodels and linearmodels do not apply. For the 2SLS Wu-Hausman test the factor is `n/(n-k_aug)`, with one more regressor per endogenous variable |
| `glm(family = binomial)` (logit / probit) | z | same as Logit / Probit |
| `glm(family = gaussian)` | t | not applicable (use OLS) |
| `fixest::feols` | t, `n - k`; with `cluster`, t with `G - 1` | OLS matches; for FE and FEIV see [`fixest::feols`: FE and FEIV](#fixestfeols-fe-and-feiv) |
| `fixest::feglm` | z | same as Logit / Probit |
| `plm` (`within`) | t, `df.residual` (`n - N - k`) | same as FE for `classical` and `hc1`-`hc3`; with `cov_type="cluster"` or `"dk"` this package uses `G - 1` or `t_periods - 1` degrees of freedom |
| `plm` (`random`) | z (normal) | RE uses t, so p-values and confidence intervals differ; RE's `cov_type="cluster"` small-sample correction matches `plm::vcovHC(type="sss")` (Stata/R-style `G/(G-1)·(n-1)/(n-K)`) |
| `ivreg::ivreg` | t | same as 2SLS, except with cluster standard errors: `ivreg` takes the Wu-Hausman F denominator degrees of freedom from the observations (`n - k_aug`), while this package uses `G - 1` |
| `AER::tobit` | z | same as Tobit |
| `MASS::polr` | `summary()` reports a `t value` column without p-values | with `method = "logistic"` or `method = "probit"`, the statistic is the same ratio as the z statistic of OrderedLogit or OrderedProbit, which take their p-values from the normal distribution |

#### `fixest::feols`: FE and FEIV

The small-sample corrections of FE for `cov_type="cluster"` and `"dk"` and their degrees of freedom (`G - 1` and `t_periods - 1`) are aligned with the `ssc()` defaults of `fixest` (the default `K.fixef="nonnested"`, which the `fixest` documentation says equals `"full"` when the standard errors are not clustered). The differences are:

- **FE: Driscoll-Kraay at the largest bandwidth.** With `dk_bandwidth = t_periods - 1`, `vcov = DK(lag = t_periods - 1)` gave standard errors equal to the computation with the weights of bandwidth `t_periods - 1` but without the last lag, so they differ from this package, which includes the last lag of the standard Bartlett kernel (the default `dk_kernel`); smaller bandwidths agree. The `fixest` documentation does not state the maximum lag, so the cause was not determined.
- **FE: three or more effects.** When the cluster column is itself one of the effects, `fixest` 0.14.2 does not check whether the other effects are nested in the cluster and can count a larger `K` ([Definitions: FE](../methods/fe.md#cluster-robust-small-sample-factor)).
- **FEIV.** The Sargan statistic and `r_squared_within` differ from `fitstat(model, "sargan")` and `"wr2"`: see [Verification details: FEIV](verification-details.md#feiv).

### statsmodels

- With the default `cov_type="nonrobust"`, `OLS` uses the t distribution. With any other `cov_type` (HC0–HC3, `"cluster"`, `"HAC"`) it switches to the normal distribution (`use_t=False`). econometricsmodels uses t for every `cov_type`, so pass `use_t=True` to statsmodels when comparing.
- `Logit` and `Probit` use the normal distribution, as here.
- `OrderedModel` uses the normal distribution, as OrderedLogit and OrderedProbit do, but reports its threshold parameters (named `1/2`, `2/3`, …) as the first cutpoint followed by the logarithms of the gaps between consecutive cutpoints, so their values, standard errors and tests differ from the cutpoints of OrderedLogit and OrderedProbit (`1|2`, `2|3`, …), which are the cutpoints themselves. With `cov_type="HC1"` it returns the HC0 covariance (no `n/(n-k)` correction).

### linearmodels

- **IV (`IV2SLS`, `IVGMM`)**: `fit(debiased=False)` is the default, which reports normal and chi-squared statistics. econometricsmodels 2SLS always reports t and F (equivalent to `debiased=True`, except with `cov_type="cluster"`, where the degrees of freedom are `G - 1` and linearmodels uses `n - k`); GMM always reports normal and chi-squared (equivalent to `debiased=False`).
- **Panel (`PanelOLS`, `RandomEffects`)**: `fit(debiased=True)` is the default, which reports t and F, consistent with FE and RE here. Point estimates and the `classical` and `hc1` standard errors match linearmodels' `PanelOLS` on balanced and unbalanced panels with one or two effects, and `RandomEffects` on a balanced panel (linearmodels 7.1 has no HC2 or HC3 for its panel models). On an unbalanced panel they match `RandomEffects` only with `fit(small_sample=True)`; with the default `small_sample=False` the RE variance component σ_u² differs ([Definitions: RE](../methods/re.md#variance-components-variance_method)), and so do the RE estimates. On an unbalanced panel RE's `r_squared_between` also weights the entity means by their number of observations, which linearmodels does not with either setting.
    - The `cluster` and `dk` standard errors and their degrees of freedom differ from linearmodels. FE and RE use the small-sample correction of the default `ssc()` of fixest (R) (`G/(G-1)·(n-1)/(n-K)`), whereas linearmodels, with its default settings, uses `n/(n-extra_df-k)`. With `"dk"`, the kernels `dk_kernel="parzen"` and `"qs"` have the same default bandwidth as linearmodels' `DriscollKraay` with `kernel="parzen"` and `"qs"`, and the same weights for every bandwidth that this package accepts (whole numbers only for `"parzen"`, any value in the range for `"qs"`), so that the covariances differ only by this factor. The exact formulas are in [Definitions: FE](../methods/fe.md#covariance-of-the-coefficients-cov_type) and [Definitions: RE](../methods/re.md#covariance-of-the-coefficients-cov_type).
    - The RE F statistic is the Wald quadratic form (the same as `plm::pwaldtest(test = "F", vcov = ...)` and linearmodels' `f_statistic_robust`), not linearmodels' `f_statistic`. That one is a sum-of-squares version that ignores `cov_type`; the two agree only for the classical covariance on balanced panels.
    - RE accepts a time-invariant regressor (FE rejects it). The variance component σ_ε² is then estimated from the within regression of the time-varying regressors only, with `n - N - k_tv` degrees of freedom, as in `plm` and linearmodels' `RandomEffects`.

## Weak instruments

Which statistic to use:

| Errors | One endogenous variable | Several endogenous variables |
|---|---|---|
| Homoskedastic | `weak_instrument_f_statistics` (computed by `fit()`), or `cragg_donald()` for critical values | `cragg_donald()`, with critical values |
| Heteroskedastic, clustered or autocorrelated | `effective_f()`, with critical values | `kleibergen_paap()`, without critical values |

`effective_f()` and `kleibergen_paap()` follow the `cov_type` of the fit (not `gmm_weight_type`), so fit with a `cov_type` that matches the errors: with `cov_type="classical"`, the default of `IV`, they assume homoskedasticity. The Stock-Yogo critical values of `cragg_donald()` are tabulated for at most three endogenous variables and are `None` outside the tables.

`weak_instrument_f_statistics` returns, for each endogenous variable, the raw partial F statistic of the excluded instruments in the first stage. It always assumes homoskedasticity and does not depend on `cov_type`.

Because it is the classical (homoskedastic) statistic, it is not cluster-robust evidence of relevance: with `cov_type="cluster"` and few clusters it can look strong while the cluster-robust first stage is imprecise. Having many clusters does not change this: the statistic ignores the clustering altogether. For statistics that follow the clustering, use `kleibergen_paap()` or `effective_f()` (see the table above).

In FEIV the statistic is computed from the within-transformed data, and the absorbed fixed-effect parameters are subtracted from its denominator degrees of freedom (`n - l - n_abs`, where `l` is the number of exogenous variables plus excluded instruments). The same count applies to `cragg_donald()`, whose Stock-Yogo critical values are applied as tabulated (they are asymptotic results for independent, homoskedastic errors, and this package has not checked them against simulations with fixed effects). For `kleibergen_paap()` and `effective_f()` the count depends on `cov_type`; see [Definitions: FEIV](../methods/fe_iv.md#degrees-of-freedom-of-the-diagnostics).

With `cov_type="cluster"`, the structural equation needs more clusters than its slope coefficients. A first-stage regression returned by `first_stage()` can have more slope coefficients (the exogenous regressors plus all excluded instruments). When the number of clusters is larger than the structural slopes but not larger than the slopes of a first-stage regression, `fit()` still succeeds: that regression's overall F statistic (`f_statistic`, `f_p_value`, `f_df_num`, `f_df_denom`) is `None`, because the cluster-robust covariance of its slopes is singular. Its coefficients, standard errors and the weak-instrument F statistic are unaffected.

`weak_instrument_f_statistics` comes with no critical values, so no weak / strong verdict is reported; a commonly quoted rule of thumb is an F statistic above about 10, and whether that is adequate for your application is left to you. `cragg_donald()`, `kleibergen_paap()` and `effective_f()` (see the table above) are methods, computed only when called; see [Definitions: IV](../methods/iv.md#weak-instruments-post-estimation).

## Overidentification tests

`overid_statistic` and `overid_p_value` (chi-squared with `overid_df` degrees of freedom; `None` when just identified, and in the 2SLS cases described below) are computed differently by each estimator.

- **IV with `estimator="2sls"` follows `cov_type`.** With `"classical"` it is the Sargan test, computed under homoskedasticity. With any other `cov_type` it is the Hansen J statistic with the weight matrix of that covariance, evaluated at the GMM estimate that uses this weight matrix, so it is robust to the heteroskedasticity, clustering or autocorrelation the covariance allows for (see [Definitions: IV](../methods/iv.md#overidentification-overid_statistic)). `"hc0"` to `"hc3"` give the same value, because the weight matrix has no small-sample or leverage correction. The statistic is `None` when that weight matrix is singular: always with `cov_type="cluster"` and fewer clusters than the exogenous regressors (including the constant) and the excluded instruments together, and rarely, with nearly collinear regressors, for numerical reasons. The fit itself still succeeds.
- **GMM reports the Hansen J test.** It uses the weight matrix of the point estimate and therefore follows `gmm_weight_type`.
- **FEIV with `estimator="2sls"` follows `cov_type` as well**, on the within-transformed data. With `"classical"` it is the Sargan test with the error variance `e'e / (n - n_abs)`, where `n_abs` is the number of absorbed fixed-effect parameters (`fixest` divides by `n` instead, so its statistic is larger by the factor `n / (n - n_abs)`; see [Verification details: FEIV](verification-details.md#feiv)). With `"hc1"`, `"hc2"` and `"hc3"` it is the Hansen J statistic with the robust weight (one value for the three), and the statistic is multiplied by `(n - n_abs) / n`. With `"cluster"` it is the Hansen J statistic with the cluster weight, which is not rescaled. With `"dk"` it is `None`, because there is no Driscoll-Kraay weight matrix. It is also `None`, while the fit succeeds, when the weight matrix is singular, as for IV (always with `"cluster"` and fewer clusters than the exogenous regressors and excluded instruments together; FEIV has no constant). The robust weight does not allow for correlation over time, and on a short panel it is not in general robust to heteroskedasticity, so prefer `"cluster"` (see [Definitions: FEIV](../methods/fe_iv.md#overidentification-overid_statistic)).
- **FEIV with `estimator="gmm"` reports the Hansen J test of the within-transformed data.** It follows `gmm_weight_type` (classical by default; `gmm_type="one_step"` uses the classical covariance of the moment conditions, as the classical weight does). The covariance of the moment conditions is multiplied by `n / (n - n_abs)` for the classical and robust weights (for the classical weight, the error variance is `e'e / (n - n_abs)`) and is not rescaled for the cluster weight. With the robust weight on a short panel the test is not in general robust to heteroskedasticity, so prefer the cluster weight there (see [Definitions: FEIV](../methods/fe_iv.md#hansen-j-statistic)).

If you need an overidentification test that is robust to heteroskedasticity or clustering, change the default: with `estimator="2sls"` (IV or FEIV), set `cov_type` to an HC type or `"cluster"`; with `estimator="gmm"`, set `gmm_weight_type` to `"robust"` or `"cluster"`. On panel data with fixed effects use `"cluster"`: on a short panel the robust weight is not in general robust to heteroskedasticity (and FEIV has no such test with `cov_type="dk"`). To test whether a subset of the instruments is valid, use `c_stat(instruments=...)` (see [below](#exogeneity-and-instrument-validity-c-statistic)).

## Endogeneity test (Wu-Hausman)

`wu_hausman_statistic` and `wu_hausman_p_value` (IV and FEIV, with both estimators) are the regression-based test described in [Definitions: IV](../methods/iv.md#endogeneity-wu_hausman_statistic) (for FEIV, as a fixed-effects regression: [Definitions: FEIV](../methods/fe_iv.md#endogeneity-wu_hausman_statistic)). Unlike the weak-instrument statistic, it follows the `cov_type` passed to `fit()`; the F test has `wu_hausman_df_num` and `wu_hausman_df_denom` degrees of freedom. The reference distribution is F with `estimator="gmm"` too, although the coefficients of a GMM fit use z and chi-squared tests.

Because the test is based on a least-squares auxiliary regression, for the same data and `cov_type` it takes the same value with `estimator="2sls"` and `estimator="gmm"`, and it does not use the GMM weight. [`c_stat()`](#exogeneity-and-instrument-validity-c-statistic) is the alternative, based on Hansen J statistics.

## Exogeneity and instrument validity (C statistic)

`c_stat(variables=..., instruments=...)` is a post-estimation method, not computed by `fit()`, and works for IV and FEIV (both estimators). It tests the null that the named endogenous variables are exogenous and the named excluded instruments are valid, as the difference of two Hansen J statistics (chi-squared; `df` is the number of tested variables plus tested instruments). The remaining instruments are taken as valid. Use it for an exogeneity test built on Hansen J statistics (unlike the regression-based Wu-Hausman test, which also follows `cov_type`), or to test a subset of the instruments, which the overall Sargan or Hansen J statistic cannot do.

The covariance of the moment conditions (the weight) comes from `gmm_weight_type` or from `cov_type`, depending on the estimator and `gmm_type`. In FEIV, one-step GMM always uses the classical one, and `c_stat()` is not available for 2SLS with `cov_type="dk"`. The rules, including the rescaling for the absorbed effects in FEIV, are in [Definitions: IV](../methods/iv.md#exogeneity-and-instrument-validity-post-estimation-c_stat) and [Definitions: FEIV](../methods/fe_iv.md#exogeneity-and-instrument-validity-post-estimation-c_stat).

## Other diagnostics

- **White test (OLS, `white_test()`)**: a post-estimation diagnostic, not computed by `fit()`. `statistic="lm"` is `n * R²` of the auxiliary regression of the squared residuals on the regressors, their squares and cross products (chi-squared with `df` degrees of freedom); `statistic="f"` is the F version (`F(df, df_denom)`). The auxiliary regression always has a constant and does not depend on `cov_type`. Constant terms and terms numerically identical to an earlier one (such as the square of a 0/1 dummy) are dropped, and `df` counts the rank (`aux_terms` and `dropped_terms` show which terms). statsmodels `het_white` and R's `lmtest::bptest(studentize = TRUE)` give the same values.
- **Breusch-Pagan test (OLS, `breusch_pagan_test(variables=None)`)**: a post-estimation diagnostic, not computed by `fit()`. By default (`studentize=True`) it is Koenker's studentized version, which does not assume normal errors: `statistic="lm"` is `n * R²` of the auxiliary regression of the squared residuals on a constant and `variables` (chi-squared with `df` degrees of freedom) and `statistic="f"` is the F version (`F(df, df_denom)`). `variables` is a list of column names that may drive the error variance; it defaults to the model's regressors but can be any numeric columns, including ones that are not in the model. The auxiliary regression always has a constant and does not depend on `cov_type`. Constant columns and columns numerically identical to an earlier one are dropped, and `df` counts the rank (`aux_terms` and `dropped_terms` show which). With `studentize=False` the LM statistic is the original Breusch-Pagan `ESS / 2` (assumes normal errors; the F version is unchanged). R's `lmtest::bptest(studentize = TRUE / FALSE)` and statsmodels `het_breuschpagan(robust=True / False)` give the same values (statsmodels counts the chi-squared degrees of freedom from the number of columns, so it differs only when constant or duplicate columns are passed).
- **Breusch-Godfrey test (OLS, `breusch_godfrey_test(time, nlags)`)**: a post-estimation diagnostic for serial correlation of the errors, not computed by `fit()`. The residuals are regressed on the model's regressors and their own lags 1 to `nlags`; `statistic="lm"` is `n * R²` (chi-squared with `nlags` degrees of freedom) and `statistic="f"` is the F version (`F(nlags, n - k - nlags)`). `time` and `nlags` have no defaults: the row order is never used as the time order. Lags before the first observation are filled with zero, as in R's `lmtest::bgtest` and statsmodels. The auxiliary regression uses the model's regressors as they are, so a model fitted with `include_intercept=False` gets no constant (R and Greene); statsmodels adds a constant in that case, so its value differs there. It does not depend on `cov_type`.
- **Jarque-Bera test (OLS, `jarque_bera_test()`)**: a post-estimation diagnostic for normality of the errors, not computed by `fit()`. `JB = n / 6 * (S² + (K - 3)² / 4)` from the skewness `S` and kurtosis `K` (3 for a normal distribution) of the residuals, centered at their mean, with `n` the number of observations. It is chi-squared with 2 degrees of freedom (`distribution="chi2"`, `df=2`, `df_denom=None`), with no adjustment for the number of coefficients, and does not depend on `cov_type`. statsmodels `jarque_bera` and R's `tseries::jarque.bera.test` give the same values.
- **Hausman test (RE)**: `hausman_statistic` / `hausman_p_value` / `hausman_df` are the regression-based (auxiliary regression) version, equivalent to `plm::phtest(method = "aux")` with `effect = "individual"` (one-way) or `"twoways"` (when `effects` has two columns), provided that every regressor is tested (`hausman_df` equals the number of regressors in `x`) and that the variance components are the same as plm's (they differ only in the case noted in [Definitions: RE](../methods/re.md#variance-components-variance_method)). The comparison is against FE with the same structure as the RE model.
    - The Wald test follows the `cov_type` of the RE fit: `"cluster"` gives the cluster-robust Hausman test, and the default `"classical"` gives the classical version, which assumes RE is fully efficient under the null.
    - If the robust covariance is structurally singular (for example, no more clusters than the auxiliary slopes), `fit()` raises an error instead of returning `None`. The three values are `None` only when no slope coefficient can be tested.
    - Regressors that cannot be identified in the auxiliary regression are left out and `hausman_df` counts the rest: a regressor that does not vary within entities (in the two-way model, one that varies in only one dimension), a regressor that varies only over time on a balanced panel, or one whose entity mean is also a regressor (in the two-way model, both its entity mean and its time mean; correlated random effects).
    - When any regressor is left out, `plm::phtest(method = "aux")` (`plm` 2.6.7) is not equivalent: in checks it either stopped with an error or returned a statistic that changed with the order of the regressors in the formula. The statistic here does not depend on the column order.

    The definition and the exact rules are in [Definitions: RE](../methods/re.md#hausman-test).

## Where to look next

- The *Definitions* page of each method ([methods](../index.md#supported-methods)): the formulas behind the covariance types and test distributions.
- [Verification](verification.md): how each statistic is compared with the reference implementations, and the convention differences it adjusts for.
- [Validation and errors](validation.md): the errors raised for invalid input and options.
- [Accepted data](accepted-data.md): the input type and the column types each argument accepts.
