# DID: definitions

**DID**: [Usage](../usage/did.md) · [Options and results](../api/did.md) · **Definitions**

This page defines what `DID` computes: the group-time average treatment effects of Callaway and Sant'Anna (2021), the doubly robust estimator used with covariates (Sant'Anna and Zhao, 2020), their aggregations, the standard errors and the pre-trend test. For the arguments and return values see the [DID API reference](../api/did.md); for how the test distribution compares with other packages see [Inference conventions](../guide/inference-conventions.md).

## Setup

The periods are the distinct values of `time`, numbered \(1, \dots, T\) in time order. A treated unit belongs to the cohort \(g\), the first period of the data whose time value is at least its `treatment_time`. Control units (`treated` = 0) are never treated. Treatment is permanent: a unit of cohort \(g\) is treated in every period \(t \ge g\).

The *sampling unit* is the entity in a panel and the row in repeated cross sections, and \(n\) is the number of sampling units. In the results, `cohort` and `time` are values of the `time` column, not these period numbers.

With \(\delta\) the number of anticipation periods (`anticipation`), the base period of cohort \(g\) is

\[
b = g - 1 - \delta
\]

for every \(t\), before and after the treatment (the *universal* base period). Periods \(t < g - \delta\) are pre-treatment periods, \(g - \delta \le t < g\) are anticipation periods and \(t \ge g\) are post-treatment periods. Every cohort must have a base period (\(g \ge 2 + \delta\)).

## Estimand and assumptions

For \(t \ge g\), ATT(g,t) is the average effect of the treatment in period \(t\) on the units of cohort \(g\). The estimators below rely on:

- **No anticipation** more than \(\delta\) periods before the treatment.
- **Parallel trends**: without the treatment, the mean outcome of the cohort would have changed from \(b\) to \(t\) by as much as that of the control group. With `covariates`, this is needed only conditional on them. With `"not_yet_treated"`, later cohorts are part of the control group, so it is needed for them too.
- **Independent sampling** of the sampling units (of the clusters with `cov_type="cluster"`).
- With `covariates`, **overlap**: there are no covariate values at which only units of the cohort occur.
- In repeated cross sections, a composition of the cohorts and the controls (and of their covariates) that does not change between the periods.

## Control units

For cohort \(g\) and period \(t\), the control group \(\mathcal{C}\) is

- `control_group="never_treated"`: the units that are never treated;
- `control_group="not_yet_treated"`: the never treated, and the units of the other cohorts \(g'\) with \(\max(t, b) + \delta < g'\) (neither treated nor anticipating in either of the two periods).

## Group-time effects: ATT(g,t)

**Panel.** For the units observed in both \(t\) and \(b\), let \(\Delta y_i = y_{it} - y_{ib}\). With \(\mathcal{G}\) and \(\mathcal{C}\) the units of cohort \(g\) and of the control group among them, of sizes \(n_1\) and \(n_0\),

\[
\widehat{ATT}(g,t) = \frac{1}{n_1}\sum_{i \in \mathcal{G}} \Delta y_i - \frac{1}{n_0}\sum_{i \in \mathcal{C}} \Delta y_i .
\]

An unbalanced panel is handled by this restriction to the units observed in both periods, which can differ between (g,t).

**Repeated cross sections.** With \(\bar y_{\mathcal{G},s}\) and \(\bar y_{\mathcal{C},s}\) the means of the rows of period \(s\) in cohort \(g\) and in the control group,

\[
\widehat{ATT}(g,t) = (\bar y_{\mathcal{G},t} - \bar y_{\mathcal{G},b}) - (\bar y_{\mathcal{C},t} - \bar y_{\mathcal{C},b}) .
\]

In both designs, `n_treated` and `n_control` are the numbers of units of the cohort and of the controls used in period \(t\). The base period itself has \(ATT = 0\) and no inference. A (g,t) with an empty group (no control units, no unit of the cohort observed in both periods, or an empty cell of a repeated cross section) is not estimable: it has no value and is left out of the aggregations.

## Covariates: doubly robust estimator

With `covariates`, every ATT(g,t) other than the base period uses the doubly robust estimator of Sant'Anna and Zhao (2020). Write \(x_i\) for the covariates with a leading 1, and \(d_i = 1\) for an observation of cohort \(g\) and 0 for a control. The \(m\) observations of the comparison are the units of the two groups observed in both periods (panel), or their rows of both periods (repeated cross sections).

- The **propensity score** \(\hat p_i\) is the fitted probability of a logit model of \(d_i\) on \(x_i\), over all \(m\) observations.
- Control observations with \(\hat p_i \ge 0.995\) are **trimmed**: their weight is 0 (they still enter the logit model and the regressions).
- Treated observations have weight 1, controls the weight \(\hat p_i / (1 - \hat p_i)\) (0 if trimmed). Weights are normalized within each group (and period). \(M^1_s[v]\) and \(M^0_s[v]\) denote the weighted means of \(v\) over the treated and the control observations of period \(s\).

**Panel.** The outcome is \(\Delta y_i\) and there is a single period. \(\mu_0(x)\) is the least squares regression of \(\Delta y\) on \(x\) over the controls, and \(r_i = \Delta y_i - \mu_0(x_i)\):

\[
\widehat{ATT}(g,t) = M^1[r] - M^0[r] .
\]

The covariate values are those of the earlier of the two compared periods.

**Repeated cross sections.** This is the locally efficient estimator of Sant'Anna and Zhao. For each period \(s \in \{t, b\}\), \(\mu_{0s}\) and \(\mu_{1s}\) are the least squares regressions of \(y\) on \(x\) over the controls and over the cohort of that period, \(r_i = y_i - \mu_{0s}(x_i)\), and \(D[v]\) is the mean of \(v\) over all treated observations of both periods. With \(\mathrm{gap}_s = \mu_{1s}(x) - \mu_{0s}(x)\),

\[
\tau_s = M^1_s[r] - M^0_s[r] + D[\mathrm{gap}_s] - M^1_s[\mathrm{gap}_s], \qquad
\widehat{ATT}(g,t) = \tau_t - \tau_b .
\]

Each row uses its own covariate values.

The estimate is consistent if either the logit model or the regression models of the control units are correctly specified. A (g,t) that cannot be estimated (the logit model has no maximum likelihood estimate or does not converge, a regression is rank deficient or does not have more rows than coefficients, or all controls of a period are trimmed) is an error.

## Influence functions

The standard errors are based on influence functions \(\psi_i\), one value per sampling unit, with \(\widehat\theta - \theta \approx \frac1n \sum_i \psi_i\). Units that do not enter a comparison have \(\psi_i = 0\).

**Without covariates**, for a panel,

\[
\psi_i(g,t) = \frac{n}{n_1} 1\{i \in \mathcal{G}\}\,(\Delta y_i - \overline{\Delta y}_{\mathcal{G}}) - \frac{n}{n_0} 1\{i \in \mathcal{C}\}\,(\Delta y_i - \overline{\Delta y}_{\mathcal{C}}) ,
\]

and for repeated cross sections the analogous sum over the four cells, \(\sum_{c} \sigma_c \frac{n}{n_c} 1\{i \in c\}(y_i - \bar y_c)\), with signs \(\sigma_c = +1\) for \((\mathcal{G},t)\) and \((\mathcal{C},b)\) and \(-1\) for \((\mathcal{G},b)\) and \((\mathcal{C},t)\).

**With covariates**, the influence function also accounts for the estimation of the logit model and of the regressions, following Sant'Anna and Zhao (2020). Let \(\sigma_s = +1\) for \(s = t\) and \(-1\) for \(s = b\), \(H = \sum_i \hat p_i (1 - \hat p_i) x_i x_i'\), \(\pi_{1s}\) and \(\pi_{0s}\) the sums of the treated and control weights of period \(s\) divided by \(m\), and \(w_i\) the control weight (0 if trimmed). In a panel there is a single period, with \(s = t\) and \(y_i\) the change \(\Delta y_i\). An observation of period \(s\) contributes

\[
\phi_i = -(d_i - \hat p_i)\, x_i' h_p + d_i \,\sigma_s \frac{r_i - M^1_s[r]}{\pi_{1s}} - (1 - d_i)\,\sigma_s \left( w_i \frac{r_i - M^0_s[r]}{\pi_{0s}} + r_i\, x_i' h_{0s} \right),
\]

with \(h_p = m H^{-1} \sum_s \sigma_s M^0_s[(r - M^0_s[r])\, x]\) and \(h_{0s} = m (X_{0s}'X_{0s})^{-1}(\bar x_{s} - M^0_s[x])\), where \(X_{0s}\) is the design matrix of the control regression and \(\bar x_s\) is \(M^1[x]\) in a panel and \(D[x]\) in repeated cross sections. In repeated cross sections, treated observations also contribute

\[
\sum_{s'} \sigma_{s'} \frac{\mathrm{gap}_{s'}(x_i) - D[\mathrm{gap}_{s'}]}{\pi_D}
- \sigma_s \frac{\mathrm{gap}_s(x_i) - M^1_s[\mathrm{gap}_s]}{\pi_{1s}}
+ \sigma_s \,(y_i - \mu_{1s}(x_i))\, x_i' h_{1s},
\]

where \(\pi_D\) is the share of treated observations among the \(m\), \(X_{1s}\) is the design matrix of the treated regression of period \(s\), and \(h_{1s} = m (X_{1s}'X_{1s})^{-1}(D[x] - M^1_s[x])\). Finally \(\psi_i = (n/m)\,\phi_i\) (each sampling unit contributes at most one observation to a comparison).

## Aggregations

Let \(N_g\) be the number of sampling units in cohort \(g\) (all of them, including units that enter no comparison). Only estimable (g,t) other than base periods enter an average.

| Result | Average | Weights |
|---|---|---|
| `cohort_effects`, \(\theta_g\) | \(ATT(g,t)\) over the post-treatment periods of cohort \(g\) | equal |
| `params["att"]` | \(\theta_g\) over the cohorts | \(\propto N_g\) |
| `calendar_effects`, period \(t\) | \(ATT(g,t)\) over the cohorts with \(g \le t\) | \(\propto N_g\) |
| `event_study`, relative time \(e\) | \(ATT(g,t)\) over the (g,t) at relative time \(e\), before and after the treatment | \(\propto N_g\) |

The relative time of (g,t) is \(e = t - g\) with `relative_time="periods"`, and the difference of the time values of periods \(t\) and \(g\) with `"values"`. A relative time that holds only base periods has the effect 0 and no inference; where a base period of one cohort and an estimate of another share a relative time, only the estimates are averaged. Anticipation periods do not enter \(\theta_g\), `params["att"]` or `calendar_effects`.

The influence function of an average \(\theta = \sum_{j} q_j a_j\), with \(q_j\) the weights and \(a_j\) the averaged values, is \(\sum_j q_j \psi(a_j)\). When the weights are the cohort shares, they are estimated too, and a unit of cohort \(g_j\) gets the additional term

\[
\frac{a_j - \theta}{P}, \qquad P = \sum_{l} N_{g_l} / n ,
\]

with the sum over the cohorts in the average.

## Standard errors: `cov_type`

| `cov_type` | Standard error of \(\widehat\theta\) |
|---|---|
| `"robust"` (default) | \(\frac1n \sqrt{\sum_i \psi_i^2}\) |
| `"cluster"` | \(\frac1n \sqrt{\sum_c \left(\sum_{i \in c} \psi_i\right)^2}\) |

There is no small-sample correction (no factor \(G/(G-1)\), where \(G\) is the number of clusters), following the analytical standard errors of the R package `did`. `event_study_cov` holds the corresponding sums of cross products of the influence functions of the event study effects (summed within clusters first with `"cluster"`), divided by \(n^2\). Because each unit's influence function sums its observations, serial correlation within a unit is accounted for with both `cov_type` values. At least two clusters are required, and `cluster` must be constant within each entity of a panel.

## Test distributions and confidence intervals

Tests and confidence intervals use the standard normal distribution, also with clusters. Where a standard error is zero up to rounding (for example, the changes are the same for all units within each of the two groups, or one cluster holds the cohort and another the controls), the statistic, p-value and interval are not defined and are `None`.

## Pre-trend test

`pre_trend_test()` is a Wald test that the event study effects of pre-treatment periods are zero:

\[
W = \hat\theta_{pre}' \,\hat V_{pre}^{-1}\, \hat\theta_{pre} \;\overset{a}{\sim}\; \chi^2_q ,
\]

with \(\hat\theta_{pre}\) the \(q\) tested coefficients and \(\hat V_{pre}\) the corresponding block of `event_study_cov`. The tested coefficients are the relative times that average at least one pre-treatment (g,t). A coefficient that also averages anticipation periods (possible with `relative_time="values"` and unequally spaced periods), or whose standard error is zero up to rounding, is left out and listed in `excluded`. The test is an error if no coefficient is left, or if \(\hat V_{pre}\) is singular, which it always is when there are no more independent units (clusters with `cov_type="cluster"`, otherwise entities, or rows of repeated cross sections) than coefficients.

## References

- Callaway, B. and Sant'Anna, P. H. C. (2021). Difference-in-Differences with multiple time periods. *Journal of Econometrics*, 225(2), 200-230.
- Sant'Anna, P. H. C. and Zhao, J. (2020). Doubly robust difference-in-differences estimators. *Journal of Econometrics*, 219(1), 101-122.
