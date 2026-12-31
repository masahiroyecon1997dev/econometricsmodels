# Performance

The computational core is written in Rust. This page summarizes how its execution time and memory use compare with the reference implementations the results are verified against ([statsmodels](https://www.statsmodels.org/) and [linearmodels](https://bashtage.github.io/linearmodels/)), what the numbers do and do not tell you, and the known performance limitations. The full per-method tables are on [Performance results](performance-results.md). To run several fits at once, see [Using fits from threads](#using-fits-from-threads).

## Summary

The first table shows each method with its default standard error (classical) at the largest sample size at which every library was measured (`k = 5` regressors). "Speed-up" is the reference time divided by the econometricsmodels time; a value below 1 means the reference was faster. Rows can differ in `n` because the reference implementation is not timed at the largest sizes for every method (for example Probit stops at 100,000).

The second table covers every standard-error type of every method at one sample size, so that no covariance path is left out of the comparison.

<!-- BEGIN GENERATED SUMMARY (performance.render_docs_results) -->

| Method | Standard error | n | econometricsmodels | Reference | Speed-up | Peak RSS (econometricsmodels / reference) |
|---|---|---|---|---|---|---|
| OLS | classical | 1,000,000 | 0.1375s vs 0.1778s | statsmodels | 1.3x | 258.6MB / 565.8MB |
| WLS | classical | 1,000,000 | 0.0954s vs 0.1238s | statsmodels | 1.3x | 356.7MB / 687.0MB |
| Logit | classical | 1,000,000 | 0.4897s vs 1.0006s | statsmodels | 2.0x | 402.2MB / 539.5MB |
| Probit | classical | 100,000 | 0.1150s vs 0.1714s | statsmodels | 1.5x | 209.7MB / 343.8MB |
| Tobit | classical | 1,000,000 | 2.0887s | - | - | 431.1MB |
| Heckman | classical | 1,000,000 | 1.1800s | - | - | 608.2MB |
| MultinomialLogit | classical | 100,000 | 0.1524s vs 3.0302s | statsmodels | 19.9x | 211.7MB / 356.0MB |
| OrderedLogit | classical | 100,000 | 0.1873s vs 3.9075s | statsmodels | 20.9x | 209.8MB / 312.3MB |
| OrderedProbit | classical | 100,000 | 0.1577s vs 5.3685s | statsmodels | 34.0x | 209.3MB / 312.2MB |
| IV | classical | 1,000,000 | 1.1631s vs 15.0400s | linearmodels | 12.9x | 742.5MB / 4092.1MB |
| FE | classical | 1,000,000 | 0.2201s vs 3.5233s | linearmodels | 16.0x | 548.5MB / 1066.9MB |
| FEIV | classical | 1,000,000 | 0.7336s | - | - | 683.4MB |
| RE | classical | 1,000,000 | 0.7745s vs 4.7869s | linearmodels | 6.2x | 793.1MB / 1312.6MB |

**Speed-up by standard-error type**

Every standard-error type is measured at a single sample size (`n = 100,000`, `k = 5`). Each cell is the reference time divided by the econometricsmodels time (below 1: the reference was faster). `cluster` is the lowest value over the cluster cases (50 clusters or `n / 10` clusters, with the rows of a cluster scattered or contiguous); FE and RE are clustered by entity only. `engine only` marks standard errors that the reference implementation does not offer, and `-` those the method does not support. Times and peak memory for every case are on [Performance results](performance-results.md).

| Method | classical | hc0 | hc1 | hc2 | hc3 | opg | hac | dk | cluster |
|---|---|---|---|---|---|---|---|---|---|
| OLS | 1.1x | 1.2x | 1.2x | 1.2x | 1.2x | - | 2.3x | - | 1.2x |
| WLS | 1.4x | 1.2x | 1.2x | 1.2x | 1.2x | - | 1.9x | - | 1.3x |
| Logit | 1.0x | 1.1x | engine only | - | - | engine only | - | - | 1.1x |
| Probit | 1.4x | 1.3x | engine only | - | - | engine only | - | - | 1.5x |
| Tobit | engine only | engine only | engine only | - | - | engine only | - | - | engine only |
| Heckman | engine only | engine only | engine only | - | - | engine only | - | - | engine only |
| MultinomialLogit | 20.2x | 11.3x | engine only | - | - | engine only | - | - | 10.7x |
| OrderedLogit | 20.8x | 22.0x | engine only | - | - | engine only | - | - | 21.7x |
| OrderedProbit | 33.8x | 36.4x | engine only | - | - | engine only | - | - | 34.9x |
| IV | 15.1x | 14.3x | 14.0x | engine only | engine only | - | 9.8x | - | 15.3x |
| FE | 17.3x | - | 15.5x | engine only | engine only | - | - | 12.8x | 15.6x |
| FEIV | engine only | - | engine only | engine only | engine only | - | - | engine only | engine only |
| RE | 9.3x | - | 7.3x | engine only | engine only | - | - | 7.5x | 8.2x |

<!-- END GENERATED SUMMARY -->

## How to read these numbers

- **Relative, not absolute.** The numbers come from the *Benchmark (performance)* workflow on shared GitHub Actions runners, so absolute times vary from run to run, often by tens of percent. Compare the two columns within a row, not the absolute values across pages or releases. They are refreshed at each release.
- **Ratios also vary between runs.** The CI runners do not all have the same CPU. For example, the Logit ratio at `n = 1,000,000` ranged from about 1.5x to 2.3x over six runs (the value in the summary table is 2.0x), and at `n = 100,000` it was about 1.4x in one run and 1.0x in the next. Timings of only a few milliseconds are also noisy, since each value is the median of just three runs. Treat small differences from 1x as inconclusive.
- **Times at large `n` depend on memory allocation.** At `n = 1,000,000`, this package and the reference packages can both spend a noticeable part of the time in the C memory allocator, which returns freed memory to the operating system and then requests it again. The benchmark uses the default allocator settings. In a separate check on a Linux CI runner, with glibc told to keep freed memory (`MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_`), OLS and IV in this package took about half as long and statsmodels Logit about 30% less time; some other fits hardly changed, and peak memory rose for some. These settings can therefore move the speed-up ratios at this size in either direction. Only Linux was checked.
- **Single-threaded.** The linear-algebra backends of both sides are pinned to one thread. This isolates the efficiency of the computation itself from thread-pool behavior. Speed on many cores for very wide models is a different question that these tables do not answer.
- **Like for like.** The package computes the full set of reported statistics (fit statistics, tests, information criteria) in every call, while the reference packages compute many of them lazily. The benchmark touches those lazy results so both sides do the same work. For MultinomialLogit this decides which package comes out faster (see [Known limitations](#known-limitations)).
- **End to end.** For this package, times include the Python call, the Arrow hand-over and the conversion of results, as a caller of `fit()` experiences them.
- **The reference packages receive prepared data.** Their input is prepared once, outside the timed region: the polars frame is converted to pandas, the columns are selected, the constant is added and the cluster labels are extracted. No formula interface is used: statsmodels receives NumPy arrays and linearmodels receives pandas objects. The time of this package includes taking the columns from the polars frame, adding the constant and validating the input. The reference time does not include column selection or the constant, but it does include building the model object from the prepared data, with whatever checks and conversions the package performs there.
- **Peak RSS** is the peak resident memory of the whole process, read right after the first fit, so memory accumulated by the later timed runs is not counted. It includes the Python interpreter, the imported libraries, generating and holding the test data, and the fit. The reference processes also keep a pandas version of the data and the prepared inputs next to the original polars frame, while the process for this package holds only the polars frame, so part of the difference between the two numbers is data held by the benchmark rather than memory used by the estimator. At small `n` it mostly reflects the interpreter and library baseline.
- **Release build.** The extension is built in release mode. A debug build can be more than ten times slower.
- **Scope of the sweeps.** Each method is measured over sample size (`k = 5`) and number of regressors (`n = 10,000`) for the default standard error, and over every standard-error type it supports at one sample size (`n = 100,000`, `k = 5`). Clustered errors are measured for 50 clusters and for `n / 10` clusters, with the rows of each cluster either scattered through the data or contiguous, because the cost of the cluster computation depends on both. Solver, estimator and effects variants are measured at one representative point; for IV, three GMM variants are part of the standard-error sweep (`gmm_cluster_weight`: two-step GMM with a cluster weight matrix and cluster-robust errors; `gmm_iterated`: iterated GMM with a heteroskedasticity-robust weight matrix; `gmm_cue`: continuously updated GMM with a heteroskedasticity-robust weight matrix, timed against linearmodels `IVGMMCUE`). This is meant to show relative trends and to make a slowdown in any covariance path visible, not to cover every option combination. MultinomialLogit also has two variants with ten categories, one of them at a different `n` and `k` (see [Known limitations](#known-limitations)).

## Known limitations

Performance is a goal rather than a guarantee. The points below are the ones worth knowing about.

- **OLS and WLS are not far ahead of statsmodels.** Both packages run the heavy linear algebra of these closed-form estimators in compiled code. With the classical, heteroskedasticity-robust and cluster-robust standard errors the ratio is modest (about 0.9x to 2x in the tables above and on [Performance results](performance-results.md)), and for OLS the two are about equal at some points. For `hac` it is about 2x.
- **Logit and Probit are not far ahead of statsmodels, and are slower with 20 regressors.** They are iterative maximum-likelihood fits. At `n = 100,000` with `k = 5` the ratio is about 1.0x to 1.5x across standard-error types. It shrinks as the number of regressors grows: with `k = 20` and `n = 10,000` this package takes about 1.2 times as long as statsmodels for Logit and 1.7 times as long for Probit (see the k-axis tables on [Performance results](performance-results.md)). Logit shows a larger ratio at `n = 1,000,000`, where memory allocation plays a part (see [How to read these numbers](#how-to-read-these-numbers)). In this package, the default `newton` solver is as fast as or faster than `bfgs` and `lbfgs`.
- **MultinomialLogit: the advantage over statsmodels comes from the null model.** statsmodels 0.15.0 `MNLogit` estimates the intercept-only model by numerical optimization when its log-likelihood (and with it the pseudo R-squared and the likelihood-ratio test) is first read, while this package computes it from the category counts. The benchmark reads these values, as for the other methods. Estimating the model itself is not faster in this package: in a separate breakdown on the same kind of CI runner (`k = 5` or `20`, `n` from 10,000 to 1,000,000), it took about 1.2 to 1.9 times as long as in statsmodels with four categories, and about the same time with ten. So if you do not need those statistics, statsmodels can be somewhat faster.
- **Driscoll-Kraay for FE, RE and FEIV is measured with `k = 5` only.** The Driscoll-Kraay covariance has rank at most `T - 1` (the number of time periods minus one), so a joint test of more coefficients than that is not possible. With six periods and `k = 20`, `fit()` rejects `cov_type="dk"` with a `ValidationError`: for FE because of the slope F-test, for RE because of the Hausman test, which is always included, and for FEIV because of the overall F test of the slope coefficients. The standard-error sweep therefore uses `k = 5`, and the regressor sweep uses the classical covariance.
- **RE: this package does more work than the reference.** `RE.fit()` always computes the Hausman test (which includes an internal fixed-effects fit), while linearmodels' `RandomEffects` has no equivalent, so the RE speed-up understates the difference in efficiency.
- **Some standard errors are timed for this package alone.** Where a reference implementation has no equivalent, the row shows only the econometricsmodels time and the speed-up matrix says "engine only": HC2 and HC3 for IV, FE and RE (linearmodels has no equivalent), and the outer-product-of-gradients (`opg`) and `hc1` covariances for Logit, Probit, MultinomialLogit, OrderedLogit and OrderedProbit. statsmodels 0.15.0 offers no `opg` choice of `cov_type` for these models, and its `hc1` returns the `hc0` values. Its `OrderedModel` (the reference for OrderedLogit and OrderedProbit) also carries an outer-product covariance from numerical scores as a separate attribute, which is not timed. Cluster-robust errors for FE and RE are clustered by entity only.
- **RE with two-way effects is timed for this package alone, on its own panels.** linearmodels' `RandomEffects` has only one-way effects, so there is nothing to compare with. The two-way rows use 12 periods (a two-way fit needs more periods than coefficients plus one) where the one-way rows use 6, so the difference between a one-way and a two-way row is not the cost of the extra effect. They cover a balanced panel, an unbalanced one (30% of the rows removed) and an unbalanced one with as many periods as entities, which is the heaviest case for the transformation of the data; only the classical standard errors are timed.
- **FE with three effects is compared with a different reference function.** linearmodels `PanelOLS` absorbs at most two effects, so the three-effect case uses `AbsorbingLS` with its default solver tolerance, and only for the classical covariance (HC2 and HC3 are timed for this package alone). `AbsorbingLS` has no within, between or overall R-squared, and the benchmark does not read its model F statistic, so the statistics that this package always computes add to its time and the speed-up is slightly understated. The third effect is assigned at random, which is a well-connected case; nested or many-level effects are not measured. The unbalanced two-way case keeps about 70% of the rows of the balanced panel, so its times are not comparable with the balanced rows of the same table.
- **FE and RE `cluster` and `dk` are compared although the standard errors differ.** These covariances use the small-sample corrections and degrees of freedom of fixest/Stata, which differ from linearmodels 7.1 by a scalar factor. For `cluster` the ratio of the standard errors is about 1.01 with 50 clusters, 1.0005 with 1,000 and 1.00005 with 10,000. For `dk` with six periods it is about 1.10, that is `sqrt(6/5)`. The amount of computation is the same, so the rows are compared. `classical` and `hc1` agree to machine precision.
- **MultinomialLogit: how the reference is run.** Both packages are fitted with Newton's method (`solver="newton"` and `method="newton"`) and their default convergence settings. At their default settings, statsmodels' `bfgs` and `lbfgs` stop farther from the maximum than its `newton` (in local checks their coefficients differed from the Newton solution by up to about `4e-4` in relative terms), so their rows in the Variants table time a looser fit.
- **MultinomialLogit: the variants with ten categories.** In the Variants table on [Performance results](performance-results.md), `ten_categories` uses ten categories with `k = 5` and `n = 100,000`, and `ten_categories_many_regressors` ten categories with 20 regressors and `n = 10,000` (189 coefficients). The second is timed for this package alone, because statsmodels needs several GB of memory at this size.
- **Logit, Probit, MultinomialLogit, OrderedLogit, OrderedProbit and the selection probit of Heckman: the time includes a separation check.** For every fit that converges, this package also checks whether the data are separated (complete or quasi-complete separation, see [Definitions: Logit](../methods/logit.md#separation), [Definitions: MultinomialLogit](../methods/multinomial_logit.md#separation) and [Definitions: OrderedLogit](../methods/ordered_logit.md#separation)) by solving a linear program, up to numerical tolerances. statsmodels 0.15.0 `Logit` and `Probit` use a different test: during the iterations they issue a `PerfectSeparationWarning` when the fitted probabilities reproduce the outcomes, rather than solving for a separating direction.
- **OrderedLogit and OrderedProbit: the speed-up includes the reference's numerical derivatives.** statsmodels 0.15.0 `OrderedModel` computes the score and the Hessian by finite differences; the Hessian alone takes a number of log-likelihood evaluations that grows with the square of the number of parameters (the `k` slopes plus the `K - 1` cutpoints, where `K` is the number of categories). This package uses analytic derivatives. The speed-up therefore reflects both compiled code and analytic derivatives, not compiled code alone, and it widens as `k` grows (see the k-axis tables of OrderedLogit and OrderedProbit on [Performance results](performance-results.md)). All sweeps use four outcome categories.
- **OrderedLogit and OrderedProbit: how the reference is run.** statsmodels is fitted with `method="newton"` (its default for `OrderedModel` is Nelder-Mead), and both packages use their default convergence settings; both fits reach the same estimates (in local checks the slopes agreed to within about `1e-8` in relative terms). At their default settings, statsmodels' `bfgs` and `lbfgs` stop farther from the maximum than statsmodels' `newton` and than this package with any solver (in local checks their slopes differed from the Newton solution by up to about `2e-4` for OrderedLogit and about `1e-5` for OrderedProbit, in relative terms), so their rows in the Variants tables of OrderedLogit and OrderedProbit on [Performance results](performance-results.md) time a looser fit.
- **Probit, MultinomialLogit, OrderedLogit and OrderedProbit at the largest sizes are timed for this package alone.** The reference implementation is not timed at `n = 200,000` and `n = 1,000,000` for these four methods, so their largest comparison is at 100,000 observations. Tobit and Heckman have no reference timing at any size (see the next item).
- **Tobit and Heckman have no reference timing.** No Python reference is timed for them (statsmodels 0.15.0 has neither a Tobit nor a Heckman model), so their rows show this package alone (absolute time and scaling with `n` and `k`). Their correctness is checked against R, see [Verification](verification.md). For Heckman, `n` counts all rows, selected or not (about 60% are selected in the benchmark data), and `k` is the number of regressors of the outcome equation (the selection equation has one more). Unless stated otherwise, the rows time the two-step estimator. In the Variants table, `bfgs` and `lbfgs` change the solver of the selection probit in the two-step estimator, and `mle_newton` is joint maximum likelihood with Newton's method. In the standard-error table, the `mle_opg` row is maximum likelihood, the only estimator of Heckman that offers `opg`, so compare it with `mle_newton` rather than with the two-step rows.
- **FEIV has no reference timing.** linearmodels has no fixed-effects instrumental-variable model, and a stand-in (demeaning in pandas and then `IV2SLS`, or dummy variables) would mostly time the stand-in, so the FEIV rows show this package alone. Its correctness is checked against `fixest`, `plm`, `ivDiag`, `momentfit`, linearmodels `IVGMM` and a dummy-variable implementation, see [Verification](verification.md).
- **What the FEIV rows measure.**
    - `k` is the number of slope coefficients, endogenous variables included (FE uses the same `k`; IV counts only the exogenous ones).
    - The time includes the diagnostics that `fit()` always computes (the overidentification test, Wu-Hausman, the weak-instrument partial F) but not `cragg_donald()`, `kleibergen_paap()` and `effective_f()`, which are computed on demand.
    - The GMM variants (`estimator="gmm"`, two-step, iterated and continuously updated) are timed at one representative point and for the standard errors. Their `fit()` computes the Hansen J test and the same first stage, Wu-Hausman test and weak-instrument statistics as 2SLS, and also estimates the weight matrix. With `cov_type` `"hc1"` to `"hc3"` or `"cluster"`, the 2SLS `fit()` also estimates a weight matrix and the GMM coefficients, for its Hansen J test. The `robust` weight matrix is timed only to compare the cost of the weight types; for a short panel it is not a statistically sound choice, so the other GMM rows use the `cluster` weight (the package default is `classical`).
    - The unbalanced two-way case and the third effect of the three-effect case are set up as for FE (see the item on FE with three effects above), and Driscoll-Kraay is measured with `k = 5` only (see the item on Driscoll-Kraay above).
- **Instrumental variables: part of the gap is symmetric work.** linearmodels computes its first-stage diagnostics by re-fitting each first stage, and the benchmark includes that, because this package always reports the weak-instrument statistics from the same pass. With a covariance other than classical, 2SLS in this package computes the Hansen J statistic with the weight matrix of that covariance. linearmodels 7.1 `IV2SLS` has no such test, so the benchmark times its `wooldridge_overid` (a heteroskedasticity-robust score test that does not depend on `cov_type`), so that each fit computes one overidentification test. For the cluster and HAC covariances it is not the same statistic, and the two tests do not cost the same. GMM with a kernel (HAC) weight matrix is not benchmarked, because the reference run would be too slow to include.

## Using fits from threads

`fit()` holds the Python global interpreter lock (GIL) while it takes the columns it needs from the `polars.DataFrame`, and then releases it for what follows, including the conversion of those columns to numeric arrays and the estimation. This applies to every estimator. Other Python threads keep running during a long fit, so a web server or a GUI is not blocked, and fits running in separate threads run in parallel.

The columns taken this way still share memory with your DataFrame. While a call is running, do not write from another thread into a buffer that the DataFrame shares, such as a NumPy array it was built from; see [Data kept by results](accepted-data.md#data-kept-by-results).

- The linear algebra of each fit runs on a single thread. Speed-ups on many cores come from running several fits at once, for example a thread pool over bootstrap samples, specifications or groups.
- Each running fit holds its own copy of the numeric columns it uses, so peak memory grows with the number of fits in flight.
- A running fit cannot be interrupted with `KeyboardInterrupt`; the interrupt is raised when the fit returns.
- To run fits in separate processes instead, see [Pickling and copying](pickling.md#sending-results-between-processes).

These methods of results objects also release the GIL while they compute, so other Python threads keep running, and calls made in separate threads can run in parallel:

| Methods | Estimators |
|---|---|
| `white_test()`, `breusch_pagan_test()`, `breusch_godfrey_test()`, `jarque_bera_test()`, `reset_test()`, `durbin_watson_test()` | OLS, WLS |
| `augment(interval=...)` | OLS, WLS |
| `marginal_effects()`, `marginal_effects_cov()` | Logit, Probit, Tobit, Heckman, MultinomialLogit, OrderedLogit, OrderedProbit |
| `cragg_donald()`, `kleibergen_paap()`, `effective_f()`, `c_stat()` | IV, FEIV |
| `fixed_effects()` | FEIV |

As for `fit()`, a running call to one of the methods in the table cannot be interrupted, and those that read the data again hold their own copy of the columns they use while they run.

The other methods of a results object hold the GIL. None of them estimates the model again. Those that go through the rows of the data, such as `predict()`, `augment()` without `interval` and `fixed_effects()` on FE results, keep other threads waiting longer as the data grows.

## Reproducing

The measurement scripts live in the [`performance/`](https://github.com/masahiroyecon1997dev/econometricsmodels/tree/main/performance) directory of the repository; `performance/compare_<method>.py` runs one method and the shared harness takes care of process isolation, thread pinning and the symmetric measurement. Build the extension with `maturin develop --release` first.

## Where to look next

- [Verification](verification.md): the reference implementations the timings are compared with, and the tolerances of the numerical checks.
- [Pickling and copying](pickling.md): sending options and results between processes.
- [Accepted data](accepted-data.md): what the estimators read from the data frame.
