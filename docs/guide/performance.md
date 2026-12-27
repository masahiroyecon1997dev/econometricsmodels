# Performance

The computational core is written in Rust. This page summarizes how its execution time and memory use compare with the reference implementations the results are verified against ([statsmodels](https://www.statsmodels.org/) and [linearmodels](https://bashtage.github.io/linearmodels/)), what the numbers do and do not tell you, and the known performance limitations. The full per-method tables are on [Performance results](performance-results.md). To run several fits at once, see [Using fits from threads](#using-fits-from-threads).

## Summary

The first table shows each method with its default standard error (classical) at the largest sample size at which every library was measured (`k = 5` regressors). "Speed-up" is the reference time divided by the econometricsmodels time; a value below 1 means the reference was faster. Rows can differ in `n` because the reference implementation is not timed at the largest sizes for every method (for example Probit stops at 100,000).

The second table covers every standard-error type of every method at one sample size, so that no covariance path is left out of the comparison.

<!-- BEGIN GENERATED SUMMARY (performance.render_docs_results) -->

| Method | Standard error | n | econometricsmodels | Reference | Speed-up | Peak RSS (econometricsmodels / reference) |
|---|---|---|---|---|---|---|
| OLS | classical | 1,000,000 | 0.1258s vs 0.2633s | statsmodels | 2.1x | 352.6MB / 764.3MB |
| WLS | classical | 1,000,000 | 0.1189s vs 0.2195s | statsmodels | 1.8x | 377.0MB / 816.2MB |
| Logit | classical | 1,000,000 | 0.8641s vs 1.1086s | statsmodels | 1.3x | 446.5MB / 610.2MB |
| Probit | classical | 100,000 | 0.1026s vs 0.1472s | statsmodels | 1.4x | 208.1MB / 306.8MB |
| Tobit | classical | 1,000,000 | 2.4658s | - | - | 482.7MB |
| IV | classical | 1,000,000 | 0.7269s vs 10.9958s | linearmodels | 15.1x | 713.5MB / 4829.5MB |
| FE | classical | 1,000,000 | 0.2368s vs 3.0090s | linearmodels | 12.7x | 738.4MB / 1257.2MB |
| FEIV | classical | 1,000,000 | 0.5379s | - | - | 700.0MB |
| RE | classical | 1,000,000 | 0.9354s vs 5.0051s | linearmodels | 5.4x | 900.9MB / 1538.9MB |

**Speed-up by standard-error type**

Every standard-error type is measured at a single sample size (`n = 100,000`, `k = 5`). Each cell is the reference time divided by the econometricsmodels time (below 1: the reference was faster). `cluster` is the lowest value over the cluster cases (50 clusters or `n / 10` clusters, with the rows of a cluster scattered or contiguous); FE and RE are clustered by entity only. `engine only` marks standard errors that the reference implementation does not offer, and `-` those the method does not support. Times and peak memory for every case are on [Performance results](performance-results.md).

| Method | classical | hc0 | hc1 | hc2 | hc3 | opg | hac | dk | cluster |
|---|---|---|---|---|---|---|---|---|---|
| OLS | 2.7x | 3.1x | 2.8x | 2.5x | 2.7x | - | 2.8x | - | 2.4x |
| WLS | 2.4x | 2.0x | 1.9x | 1.8x | 1.9x | - | 2.4x | - | 2.1x |
| Logit | 1.2x | 1.2x | engine only | - | - | engine only | - | - | 1.2x |
| Probit | 1.4x | 1.4x | engine only | - | - | engine only | - | - | 1.4x |
| Tobit | engine only | engine only | engine only | - | - | engine only | - | - | engine only |
| IV | 14.5x | 13.0x | 13.2x | engine only | engine only | - | 10.1x | - | 10.5x |
| FE | 14.2x | - | 12.8x | engine only | engine only | - | - | 11.8x | 16.0x |
| FEIV | engine only | - | engine only | engine only | engine only | - | - | engine only | engine only |
| RE | 6.8x | - | 6.2x | engine only | engine only | - | - | 6.4x | 7.2x |

<!-- END GENERATED SUMMARY -->

## How to read these numbers

- **Relative, not absolute.** The numbers come from the *Benchmark (performance)* workflow on shared GitHub Actions runners, so absolute times vary from run to run, often by tens of percent. Compare the two columns within a row, not the absolute values across pages or releases. They are refreshed at each release.
- **Single-threaded.** The linear-algebra backends of both sides are pinned to one thread. This isolates the efficiency of the computation itself from thread-pool behavior. It does not appear to favor this package: in one local check with statsmodels OLS (12 logical cores, `n = 1,000,000`, `k = 5`), multi-threaded BLAS made the reference slower than one thread. Other references and wider models were not tested that way. Speed on many cores for very wide models is a different question that these tables do not answer.
- **Like for like.** The package computes the full set of reported statistics (fit statistics, tests, information criteria) in every call, while the reference packages compute many of them lazily. The benchmark touches those lazy results so both sides do the same work. Converting a polars frame to pandas for the reference packages is excluded from the timing, since it is not part of their estimation.
- **End to end.** Times include the Python call, the Arrow hand-over and the conversion of results, as a user would experience them.
- **Peak RSS** is the peak resident memory of the whole process, including the Python interpreter and imported libraries. At small `n` it mostly reflects that baseline rather than the estimator.
- **Release build.** The extension is built in release mode. A debug build can be more than ten times slower.
- **Scope of the sweeps.** Each method is measured over sample size (`k = 5`) and number of regressors (`n = 10,000`) for the default standard error, and over every standard-error type it supports at one sample size (`n = 100,000`, `k = 5`). Clustered errors are measured for 50 clusters and for `n / 10` clusters, with the rows of each cluster either scattered through the data or contiguous, because the cost of the cluster computation depends on both. Solver, estimator and effects variants are measured at one representative point; for IV, three GMM variants are part of the standard-error sweep (`gmm_cluster_weight`: two-step GMM with a cluster weight matrix and cluster-robust errors; `gmm_iterated`: iterated GMM with a heteroskedasticity-robust weight matrix; `gmm_cue`: continuously updated GMM with a heteroskedasticity-robust weight matrix, timed against linearmodels `IVGMMCUE`). This is meant to show relative trends and to make a slowdown in any covariance path visible, not to cover every option combination.

## Known limitations

Performance is a goal rather than a guarantee. The points below are the ones worth knowing about.

- **Driscoll-Kraay for FE, RE and FEIV is measured with `k = 5` only.** The Driscoll-Kraay covariance has rank at most `T - 1` (the number of time periods minus one), so a joint test of more coefficients than that is not possible. With six periods and `k = 20`, `fit()` rejects `cov_type="dk"` with a `ValidationError`: for FE because of the slope F-test, for RE because of the Hausman test, which is always included, and for FEIV because of the overall F test of the slope coefficients. The standard-error sweep therefore uses `k = 5`, and the regressor sweep uses the classical covariance.
- **RE: this package does more work than the reference.** `RE.fit()` always computes the Hausman test (which includes an internal fixed-effects fit), while linearmodels' `RandomEffects` has no equivalent, so the RE speed-up understates the difference in efficiency.
- **Some standard errors are timed for this package alone.** Where a reference implementation has no equivalent, the row shows only the econometricsmodels time and the speed-up matrix says "engine only": HC2 and HC3 for IV, FE and RE (linearmodels has no equivalent), and the outer-product-of-gradients (`opg`) and `hc1` covariances for Logit, Probit, OrderedLogit and OrderedProbit. statsmodels 0.15.0 offers no `opg` choice of `cov_type` for these models, and its `hc1` returns the `hc0` values. Its `OrderedModel` (the reference for OrderedLogit and OrderedProbit) also carries an outer-product covariance from numerical scores as a separate attribute, which is not timed. Cluster-robust errors for FE and RE are clustered by entity only.
- **RE with two-way effects is timed for this package alone, on its own panels.** linearmodels' `RandomEffects` has only one-way effects, so there is nothing to compare with. The two-way rows use 12 periods (a two-way fit needs more periods than coefficients plus one) where the one-way rows use 6, so the difference between a one-way and a two-way row is not the cost of the extra effect. They cover a balanced panel, an unbalanced one (30% of the rows removed) and an unbalanced one with as many periods as entities, which is the heaviest case for the transformation of the data; only the classical standard errors are timed.
- **FE with three effects is compared with a different reference function.** linearmodels `PanelOLS` absorbs at most two effects, so the three-effect case uses `AbsorbingLS` with its default solver tolerance, and only for the classical covariance (HC2 and HC3 are timed for this package alone). `AbsorbingLS` has no panel R-squared or F statistic, so the statistics that this package always computes add to its time and the speed-up is slightly understated. The third effect is assigned at random, which is a well-connected case; nested or many-level effects are not measured. The unbalanced two-way case keeps about 70% of the rows of the balanced panel, so its times are not comparable with the balanced rows of the same table.
- **FE and RE `cluster` and `dk` are compared although the standard errors differ.** These covariances use the small-sample corrections and degrees of freedom of fixest/Stata, which differ from linearmodels 7.1 by a scalar factor. For `cluster` the ratio of the standard errors is about 1.01 with 50 clusters, 1.0005 with 1,000 and 1.00005 with 10,000. For `dk` with six periods it is about 1.10, that is `sqrt(6/5)`. The amount of computation is the same, so the rows are compared. `classical` and `hc1` agree to machine precision.
- **Logit and Probit are on par with statsmodels rather than far ahead.** They are iterative maximum-likelihood fits, so the ratio to statsmodels is modest (about 1.2x to 1.4x in the summary tables above) and can be close to 1 at some sizes and standard-error types; the tables above and on [Performance results](performance-results.md) show the current values. The speed-up shrinks as the number of regressors grows (see the k-axis tables of Logit and Probit on [Performance results](performance-results.md)). The default `newton` solver is the fastest or tied for fastest; `bfgs` and `lbfgs` are about equal or slower.
- **Logit, Probit, OrderedLogit and OrderedProbit: the time includes a separation check.** For every fit that converges, this package also checks whether the data are separated (complete or quasi-complete separation, see [Definitions: Logit](../methods/logit.md#separation) and [Definitions: OrderedLogit](../methods/ordered_logit.md#separation)) by solving a linear program, up to numerical tolerances. statsmodels 0.15.0 `Logit` and `Probit` use a different test: during the iterations they issue a `PerfectSeparationWarning` when the fitted probabilities reproduce the outcomes, rather than solving for a separating direction.
- **OrderedLogit and OrderedProbit: the speed-up includes the reference's numerical derivatives.** statsmodels 0.15.0 `OrderedModel` computes the score and the Hessian by finite differences; the Hessian alone takes a number of log-likelihood evaluations that grows with the square of the number of parameters (the `k` slopes plus the `K - 1` cutpoints, where `K` is the number of categories). This package uses analytic derivatives. The speed-up therefore reflects both compiled code and analytic derivatives, not compiled code alone, and it widens as `k` grows (see the k-axis tables of OrderedLogit and OrderedProbit on [Performance results](performance-results.md)). All sweeps use four outcome categories; in local checks the time of this package grew much less with the number of categories than the time of the reference.
- **OrderedLogit and OrderedProbit: how the reference is run.** statsmodels is fitted with `method="newton"` (its default for `OrderedModel` is Nelder-Mead), and both packages use their default convergence settings; both fits reach the same estimates (in local checks the slopes agreed to within about `1e-8` in relative terms). At their default settings, statsmodels' `bfgs` and `lbfgs` stop farther from the maximum than statsmodels' `newton` and than this package with any solver (in local checks their slopes differed from the Newton solution by up to about `2e-4` for OrderedLogit and about `1e-5` for OrderedProbit, in relative terms), so their rows in the Variants tables of OrderedLogit and OrderedProbit on [Performance results](performance-results.md) time a looser fit.
- **Probit, OrderedLogit and OrderedProbit at the largest sizes are timed for this package alone.** The reference implementation is not timed at `n = 200,000` and `n = 1,000,000` for these three methods, so their largest comparison is at 100,000 observations. Tobit has no reference timing at any size (see the next item).
- **Tobit has no reference timing.** No Python reference is timed for Tobit (statsmodels 0.15.0 has no Tobit model), so the Tobit rows show this package alone (absolute time and scaling with `n` and `k`). Its correctness is checked against R, see [Verification](verification.md).
- **FEIV has no reference timing.** linearmodels has no fixed-effects instrumental-variable model, and a stand-in (demeaning in pandas and then `IV2SLS`, or dummy variables) would mostly time the stand-in, so the FEIV rows show this package alone. Its correctness is checked against `fixest`, `plm`, `ivDiag`, `momentfit`, linearmodels `IVGMM` and a dummy-variable implementation, see [Verification](verification.md).
- **What the FEIV rows measure.**
    - `k` is the number of slope coefficients, endogenous variables included (FE uses the same `k`; IV counts only the exogenous ones).
    - The time includes the diagnostics that `fit()` always computes (the overidentification test, Wu-Hausman, the weak-instrument partial F) but not `cragg_donald()`, `kleibergen_paap()` and `effective_f()`, which are computed on demand.
    - The GMM variants (`estimator="gmm"`, two-step, iterated and continuously updated) are timed at one representative point and for the standard errors. Their `fit()` computes the Hansen J test and the same first stage, Wu-Hausman test and weak-instrument statistics as 2SLS, and also estimates the weight matrix. With `cov_type` `"hc1"` to `"hc3"` or `"cluster"`, the 2SLS `fit()` also estimates a weight matrix and the GMM coefficients, for its Hansen J test. The `robust` weight matrix is timed only to compare the cost of the weight types; for a short panel it is not a statistically sound choice, so the other GMM rows use the `cluster` weight (the package default is `classical`).
    - The unbalanced two-way case and the third effect of the three-effect case are set up as for FE (see the item on FE with three effects above), and Driscoll-Kraay is measured with `k = 5` only (see the first item).
- **Instrumental variables: part of the gap is symmetric work.** linearmodels computes its first-stage diagnostics by re-fitting each first stage, and the benchmark includes that, because this package always reports the weak-instrument statistics from the same pass. With a covariance other than classical, 2SLS in this package computes the Hansen J statistic with the weight matrix of that covariance. linearmodels 7.1 `IV2SLS` has no such test, so the benchmark times its `wooldridge_overid` (a heteroskedasticity-robust score test that does not depend on `cov_type`), so that each fit computes one overidentification test. For the cluster and HAC covariances it is not the same statistic, and the two tests do not cost the same. GMM with a kernel (HAC) weight matrix is not benchmarked, because linearmodels takes tens of seconds even at 100,000 observations.

## Using fits from threads

`fit()` releases the Python global interpreter lock (GIL) while it estimates, for every method. Other Python threads keep running during a long fit, so a web server or a GUI is not blocked, and fits running in separate threads run in parallel.

- The linear algebra of each fit runs on a single thread. Speed-ups on many cores come from running several fits at once, for example a thread pool over bootstrap samples, specifications or groups.
- Each running fit holds its own copy of the numeric columns it uses, so peak memory grows with the number of fits in flight.
- A running fit cannot be interrupted with `KeyboardInterrupt`; the interrupt is raised when the fit returns.
- To run fits in separate processes instead, see [Pickling and copying](pickling.md#sending-results-between-processes).
- `fit()` takes the columns it needs from the `polars.DataFrame` while it still holds the lock, and releases the lock for what follows, including the conversion of those columns to numeric arrays and the estimation. The diagnostic tests on OLS results (`white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `jarque_bera_test()`, `reset_test()`, `durbin_watson_test()`) and `marginal_effects()` on Logit, Probit, Tobit, MultinomialLogit, OrderedLogit and OrderedProbit results also release the lock while they compute. The other methods on a results object (`predict()`, `augment()` and so on) are cheap and still hold it.

## Reproducing

The measurement scripts live in the [`performance/`](https://github.com/masahiroyecon1997dev/econometricsmodels/tree/main/performance) directory of the repository; `performance/compare_<method>.py` runs one method and the shared harness takes care of process isolation, thread pinning and the symmetric measurement. Build the extension with `maturin develop --release` first.

## Where to look next

- [Verification](verification.md): the reference implementations the timings are compared with, and the tolerances of the numerical checks.
- [Pickling and copying](pickling.md): sending options and results between processes.
- [Accepted data](accepted-data.md): what the estimators read from the data frame.
