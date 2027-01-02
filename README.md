# econometricsmodels

[![CI (engine)](https://github.com/masahiroyecon1997dev/econometricsmodels/actions/workflows/ci_engine.yml/badge.svg)](https://github.com/masahiroyecon1997dev/econometricsmodels/actions/workflows/ci_engine.yml)
[![CI (python)](https://github.com/masahiroyecon1997dev/econometricsmodels/actions/workflows/ci_python.yml/badge.svg)](https://github.com/masahiroyecon1997dev/econometricsmodels/actions/workflows/ci_python.yml)
[![Docs](https://github.com/masahiroyecon1997dev/econometricsmodels/actions/workflows/cd_docs.yml/badge.svg)](https://masahiroyecon1997dev.github.io/econometricsmodels/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/masahiroyecon1997dev/econometricsmodels/blob/main/LICENSE)

## What is econometricsmodels?

**econometricsmodels** is a Python package of econometric estimators built for embedding in scripts, pipelines, and apps. It rejects invalid input rather than silently dropping or repairing it, and returns result objects that are easy to work with directly and can also be exported as JSON-ready data. Every estimator is numerically checked against established reference implementations such as statsmodels, linearmodels, and R, and the comparisons are published.

## Key Design Principles

- **Consistent API** — Every model follows the same conventions: a polars
  DataFrame, column names as strings, and an options object in; a `.fit()`
  call out, returning a result with the same accessors. One rule decides the
  layout: a required column is an argument, and an optional setting is an
  option. Methods with extra inputs (instruments for IV, the entity and
  optional time columns, passed as `effects`, for panel models) add arguments,
  but moving from OLS to Logit, IV, or panel models doesn't mean learning a new
  interface design
  ([Arguments and options](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/api-conventions/)).
- **Programmatic specification and results** — Models are defined with
  explicit arguments and an options object, not a formula string. Results
  come back as Python objects (`.params`, `.std_errors`, `.p_values`,
  `.conf_int`), not a formatted report, so they are easy to build,
  inspect, and feed into other code. Printing a result shows only a
  one-line header and a short table of coefficients and standard errors
  for a quick look. Parameter tables (`params_table()`) are plain lists
  of dicts that can be passed straight to polars or `json.dumps`.
- **Explicit validation** — Invalid input is rejected rather than silently
  dropped or repaired. Missing values, perfectly collinear columns,
  degenerate groups, and options that would have no effect raise an error
  instead of being quietly handled, and the error message states the cause
  (for example "perfect multicollinearity detected") rather than a bare
  "singular matrix" (see
  [Validation and errors](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/validation/)).
- **Modern dataframe workflow** — Built for [polars](https://pola.rs/),
  with data passed to the Rust core through Arrow, avoiding unnecessary
  conversions and copies.
- **Verified against established packages** — statsmodels, linearmodels,
  and the R ecosystem are mature yardsticks, and building after them means
  every estimator can be tested against them from the start. Each estimator
  is compared against at least one reference implementation, the
  comparisons run in CI on every pull request, and differences in
  conventions (such as small-sample corrections) are documented (see
  [Numerical verification](#numerical-verification)).
- **Performance as a design goal** — Strict validation should not come at
  the cost of speed. The Rust core is designed to be competitive in speed
  and memory with the packages it is verified against, and representative
  cases of each implemented method are benchmarked (against those packages
  wherever a comparable implementation exists), with results published as
  measured, including cases where it is not faster (see
  [Performance](#performance)).

## Is this for you?

**Good fit:**

- Calling estimation methods from scripts, pipelines, or apps — the API is
  built for programmatic construction, not interactive formula-writing.
- Wanting invalid input to fail loudly instead of being silently dropped or
  repaired — missing values, perfectly collinear columns, and unusable
  options raise an error that says why (see
  [Validation and errors](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/validation/)).
- Needing to confirm that results match statsmodels, R, or linearmodels —
  for example when migrating an existing analysis, or when you have to show
  how your numbers were checked (see
  [Numerical verification](#numerical-verification)).
- Projects that use more than one method over time — the same interface
  covers linear, discrete-choice, IV, panel and difference-in-differences
  models today, with more on the way (see [Implemented models](#implemented-models)).
- Already working in polars, where handing data to the Rust core through
  Arrow avoids unnecessary conversion overhead.

**Probably not a good fit:**

- You prefer R-style formula syntax (`y ~ x1 + x2`).
- You need the broader diagnostics and edge-case coverage of
  long-established tools like statsmodels and the R ecosystem.

## Installation

```bash
pip install econometricsmodels
```

Requires Python 3.12 or later and polars 1.38.1 or later (there is no upper
limit, so an installed polars is never downgraded). The test suite runs in CI
against the oldest supported polars (1.38.1) and the newest one pinned in the
lockfile; older versions are not supported, because some of them read
`Enum` columns as different values or cannot read `Float16` columns. The
computational core is pure Rust (no system BLAS/LAPACK dependency), with
prebuilt wheels for Linux, macOS, and Windows.

## Quickstart

```python
import random

import polars as pl
from econometricsmodels import OLS, Logit, Probit

# Simulated data with a binary outcome.
random.seed(0)
n = 500
x1 = [random.gauss(0, 1) for _ in range(n)]
x2 = [random.gauss(0, 1) for _ in range(n)]
y = [int(0.3 + a - 0.8 * b + random.gauss(0, 1) > 0) for a, b in zip(x1, x2)]
df = pl.DataFrame({"y": y, "x1": x1, "x2": x2})

# The same call shape for every model. Since y is binary, OLS here is a
# linear probability model.
for name, model in [("OLS", OLS), ("Logit", Logit), ("Probit", Probit)]:
    result = model(df, y="y", x=["x1", "x2"]).fit()
    print(name)
    print(result.params)
    print(result.std_errors)
```

Estimation options are passed as an options object. For example,
cluster-robust standard errors:

```python
from econometricsmodels import OLS, OLSOptions

df_grouped = df.with_columns((pl.int_range(pl.len()) % 50).alias("group"))
options = OLSOptions(cov_type="cluster", cluster="group")
clustered = OLS(df_grouped, y="y", x=["x1", "x2"], options=options).fit()
print(clustered.std_errors)
```

## Programmatic Results & Reporting

Results expose their values as ordinary Python data structures, including
dictionaries for parameter values and row-oriented data from
`params_table()`. The output below is for the last model in the Quickstart
(Probit), rounded:

```python
result.params
# {"const": 0.32, "x1": 1.04, "x2": -0.87}

result.params_table()
# [
#     {"param_name": "const", "param": 0.32, "std_error": 0.07,
#      "test_stat": 4.46, "p_value": 8e-06,
#      "conf_lower": 0.18, "conf_upper": 0.46},
#     {"param_name": "x1", "param": 1.04, "std_error": 0.09, ...},
#     {"param_name": "x2", "param": -0.87, "std_error": 0.09, ...},
# ]
```

Each key of a row is the singular of the matching result attribute
(`param_name` / `param_names`, `param` / `params`, `std_error` / `std_errors`,
`test_stat` / `test_stats`, `p_value` / `p_values`; `conf_lower` and `conf_upper`
are the two ends of `conf_int`). The rows of `marginal_effects()` use the same keys,
with `effect` in place of `param` (and, for MultinomialLogit and the ordered
models, a `category` key with the category code).

The printed table is for reading, not parsing. `params_table()` is shaped
so it can be passed directly into a Polars DataFrame, a JSON API response, or an
automated reporting workflow:

```python
import json

import polars as pl

pl.DataFrame(result.params_table())

json.dumps(result.params_table())
```

## Input Validation

Invalid input is rejected instead of being silently dropped or repaired.
A `ValidationError` means the input or an option cannot be used as given;
a `ComputationError` means the inputs are acceptable on their face but the
numerical computation fails. Two examples, using the `df` from the
Quickstart:

**Missing values are never dropped.** A null, NaN, or infinite value in any
column the model uses raises an error, so the number of observations never
changes without you choosing it.

```python
df_missing = df.with_columns(
    pl.when(pl.int_range(pl.len()) == 3)
    .then(None)
    .otherwise(pl.col("x1"))
    .alias("x1")
)
OLS(df_missing, y="y", x=["x1", "x2"]).fit()
# ValidationError: Column 'x1' (given as x) in data contains 1 missing value(s)
# (null), and missing values are never dropped automatically. Check why column
# 'x1' has missing values, then handle them, for example by removing the rows
# or imputing the values.
```

**Perfectly collinear columns are never removed.** A perfectly collinear
design raises an error that names the cause, instead of being estimated on a
reduced set of regressors or failing with a bare "singular matrix". A design
that is only numerically near-singular (for example, regressors on extremely
different scales) raises a separate error that says so.

```python
df_collinear = df.with_columns((pl.col("x1") * 2).alias("x1_double"))
OLS(df_collinear, y="y", x=["x1", "x1_double"]).fit()
# ComputationError: design matrix is singular (perfect multicollinearity
# detected)
```

Options are checked in the same spirit: for example, passing `cluster`
while `cov_type` is not `"cluster"` raises an error instead of being
ignored. The exception class is the stable interface; the message text may
change between versions. See
[Validation and errors](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/validation/)
for what raises which error and what is deliberately not checked, and
[Accepted data](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/accepted-data/)
for the accepted input and column types.

## Implemented Models

Currently implemented:

- OLS, WLS
- Logit, Probit, Tobit
- Heckman (sample selection model, two-step and maximum likelihood estimators)
- MultinomialLogit (multinomial logistic regression)
- OrderedLogit, OrderedProbit (ordered logistic and ordered probit regression)
- IV (2SLS, GMM, LIML, k-class)
- FE (fixed effects), FEIV (fixed effects two-stage least squares or GMM),
  RE (random effects)
- DID (difference-in-differences with single or staggered treatment timing,
  Callaway and Sant'Anna)

More methods are planned, including further discrete-choice models and
other causal inference designs. What is planned or in progress, and in what
order, is tracked in
[GitHub Issues](https://github.com/masahiroyecon1997dev/econometricsmodels/issues).

See the [documentation](https://masahiroyecon1997dev.github.io/econometricsmodels/)
for usage details on each method.

## Numerical Verification

Every estimator is compared numerically against established reference
implementations before it is considered done. For each method, a primary
reference whose statistical conventions match is chosen, and where one
exists an independent implementation (mostly R) is used as a cross-check.
The comparison covers the main reported statistics — coefficients, standard
errors, test statistics, p-values, confidence intervals, fit statistics, and
model tests — for each supported covariance type.

| Method | Primary reference | Independent cross-check | Relative tolerance (primary / cross-check) |
|---|---|---|---|
| OLS | statsmodels `OLS` | R `lm` + `sandwich`/`lmtest` | 1e-8 / 1e-8 |
| WLS | statsmodels `WLS` | R `lm(weights=)` + `sandwich`/`lmtest` | 1e-8 / 1e-8 |
| Logit | statsmodels `Logit` | R `glm` + `sandwich`, `marginaleffects` | 1e-8 / 2e-7 |
| Probit | statsmodels `Probit` | R `glm` + `sandwich`, `marginaleffects` | 1e-8 / 2e-7 |
| Tobit<sup>2</sup> | R `AER::tobit` | R `censReg` | 1e-8 / 1e-8 (exceptions on the verification page) |
| Heckman (two-step) | R `sampleSelection` (classical standard errors); a computation in R from the definitions for what it does not provide | A computation in R from the definitions; R `momentfit` for the HC0 and cluster covariances | 1e-7 / 1e-8 (exceptions on the verification page) |
| Heckman (maximum likelihood) | R `sampleSelection` | A computation in R from the definitions | 1e-8 / 1e-8 (exceptions on the verification page) |
| MultinomialLogit | statsmodels `MNLogit`; R `nnet::multinom` + `sandwich` for HC1 and OPG | R `nnet::multinom` + `sandwich`, `marginaleffects` | 1e-8 / 1e-8 for estimates (marginal effects looser in the cross-check, see the verification page) |
| OrderedLogit | statsmodels `OrderedModel`; R `MASS::polr` + `sandwich` for HC1 and OPG; R `marginaleffects` for the marginal effects | R `MASS::polr` + `sandwich`; R `erer::ocME` for the marginal effects at the mean | 5e-8 / 3e-6 for estimates; 3e-5 / 1e-6 for standard errors (details on the verification page) |
| OrderedProbit | statsmodels `OrderedModel`; R `MASS::polr(method = "probit")` + `sandwich` for HC1 and OPG; R `marginaleffects` for the marginal effects | R `MASS::polr(method = "probit")` + `sandwich`; R `erer::ocME` for the marginal effects at the mean | 3e-7 / 1e-5 for estimates; 5e-5 / 5e-6 for standard errors (details on the verification page) |
| IV (2SLS) | linearmodels `IV2SLS` | R `ivreg` + `sandwich`/`lmtest` | 1e-8 / 1e-8 |
| IV (GMM) | linearmodels `IVGMM` | R `momentfit` | 1e-8 / 1e-8 |
| IV (LIML, Fuller, k-class) | linearmodels `IVLIML` | R `ivreg2r` | 1e-8 / 1e-8 |
| FE<sup>1</sup> | linearmodels `PanelOLS`, R `fixest` | R `fixest`, R `plm` | 1e-8 / 1e-8 |
| FEIV<sup>3</sup> | R `fixest` (`feols` with instruments) | linearmodels `IV2SLS` with dummy variables, R `plm`, R `ivDiag` | 1e-8 / 1e-8 |
| FEIV (`estimator="gmm"`)<sup>4</sup> | linearmodels `IVGMM` on within-transformed data | R `momentfit` on within-transformed data, FE-2SLS references (`fixest`, `plm`) | 1e-8 / 1e-8 |
| RE<sup>1</sup> | linearmodels `RandomEffects`, R `plm` | R `plm`, statsmodels `OLS` and `GLS` | 1e-8 / 1e-8 |
| DID | R `did`; R `DRDID` for unbalanced panels | R `fixest` event study (one treatment date, no covariates); `differences` and `diff-diff` with covariates | 1e-8 / 1e-8 (1e-6 for the primary with covariates; see the verification page) |

<sup>1</sup> For FE and RE, linearmodels covers only classical and HC1
standard errors. Its cluster and Driscoll-Kraay standard errors use
different small-sample corrections, so R (`fixest`, `plm`) is the primary
reference for those. On unbalanced panels, linearmodels estimates the RE
variance components the same way as this package and `plm` only when fitted
with `small_sample=True`; the comparison uses that setting, because its
default (`small_sample=False`) gives different values there.
Which implementation checks which statistic is detailed on the
verification page.

<sup>2</sup> No Python reference is used for Tobit (statsmodels 0.15.0 has no
Tobit model), so both references are R packages. They are different implementations (`survreg` and `maxLik`
based), so the second one is a genuine cross-check, but there is no
reference from outside R.

<sup>3</sup> `fixest` does not provide HC2 and HC3 standard errors for
instrumental variables, so a dummy-variable two-stage least squares written in
numpy is their only reference. The verification page lists what each reference
covers.

<sup>4</sup> No package estimates fixed effects GMM, so both references are
applied to the within-transformed data (the effects are removed by a
different computation than the engine's). The standard errors of the
overidentified model with HC2, HC3 and Driscoll-Kraay covariances have only a
hand-written reference; the verification page lists what each reference
covers.

- **Tolerance.** The target relative tolerance against the primary
  reference is 1e-8 (with a tiny absolute floor for values near zero); for
  closed-form estimators the measured agreement is about 1e-14. Where
  implementations legitimately differ, looser documented values are used
  instead: the Logit/Probit cross-check (both sides are iterative
  optimizers), the Tobit exceptions, OrderedLogit and OrderedProbit
  (statsmodels computes their standard errors by numerical
  differentiation; R's `polr`, which always optimizes with BFGS, stops
  about 1e-7 to 1e-6 from the maximum; and for OrderedProbit, the Newton
  runs of both statsmodels and this package can stop a few times 1e-7
  short of the maximum where the likelihood is flat), and some solver
  options and real-data cases listed on the verification page. The full
  list of tolerances and the reasons are on the verification page.
- **Single-reference cases.** Some statistics have only one reference. For
  example, IV (2SLS) with HC2/HC3 standard errors is checked against `ivreg`
  only, because linearmodels has no equivalent. These cases are listed on the
  verification page.
- **Reproducible and continuous.** Reference values are generated once from
  pinned package versions and stored in the repository, and the comparisons
  run in CI on every pull request on Python 3.12, 3.13, 3.14 and 3.15. The Rust
  engine also has its own unit and property-based tests.

For the statistics compared, the test data, tolerances, and the cases
without a second reference, see the
[verification page](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/verification/).
Test distributions and degrees of freedom for each method are in the
[inference conventions guide](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/inference-conventions/).

## Performance

The computational core is written in Rust. Speed and memory are measured for
each implemented method over sample size and number of regressors with the
default standard error, and over every standard-error type it supports at one
sample size, not for every option combination.

**Single-threaded.** The core currently runs its linear algebra on a single
thread, and the reference packages were pinned to one thread as well, so the
comparison measures the efficiency of the computation itself. Speed on many
cores, for example for very wide models, is not covered by these numbers.

Time for one `fit()` call at 1,000,000 observations, with 5 regressors and
classical standard errors:

| Method | `fit()` time |
|---|---|
| OLS | 0.14 s |
| WLS | 0.095 s |
| Logit | 0.49 s |
| Probit | 1.2 s |
| Tobit | 2.1 s |
| Heckman (two-step) | 1.2 s |
| MultinomialLogit | 1.6 s |
| OrderedLogit | 1.9 s |
| OrderedProbit | 1.6 s |
| IV (2SLS) | 1.2 s |
| FE | 0.22 s |
| FEIV | 0.73 s |
| RE | 0.77 s |

Execution time and memory are compared against statsmodels and linearmodels
(for DID, differences and diff-diff) wherever a comparable Python implementation
exists. Some examples (reference
time divided by ours; 1,000,000 observations and 5 regressors unless stated
otherwise):

- IV (2SLS): about 13x faster than linearmodels.
- FE: about 16x faster than linearmodels.
- OLS: about 1.3x faster than statsmodels, and roughly on par with it at
  100,000 observations.
- Logit: roughly on par with statsmodels at 100,000 observations with
  classical standard errors (about 1.4x faster in an earlier CI run). At
  1,000,000 observations the ratio was 2.0x in the run shown, but it ranged
  from about 1.5x to 2.3x over six CI runs and partly reflects how memory
  is allocated.
- Logit and Probit with 20 regressors (10,000 observations): statsmodels
  is faster than this package (ratios of about 0.9x and 0.6x).
- Tobit, Heckman and FEIV are not compared with a Python implementation, so
  only their own times are shown.

In the largest cases measured, peak memory is lower than that of the
reference packages: IV (2SLS) peaks at about 0.74 GB against about 4.1 GB for
linearmodels, and OLS at about 0.26 GB against about 0.57 GB for statsmodels.
These are whole-process peaks after one fit, including the Python
interpreter, the libraries and the input data; the reference processes also
hold a pandas version of the data and the prepared inputs.

The reference packages are given prepared data (NumPy arrays or pandas
objects), so formula parsing and building the design matrix are not part of
their time.

Times are end-to-end measurements from CI on shared runners. Absolute values
vary from run to run, and the ratios between packages can vary too. See the
[performance page](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/performance/)
for the current numbers, measurement conditions, and known limitations, and
the
[full results](https://masahiroyecon1997dev.github.io/econometricsmodels/guide/performance-results/)
per method.

## Limitations / Disclaimer

This is a personal, pre-1.0 project maintained by one person. It has not
yet undergone the years of community scrutiny and extensive edge-case
testing that established tools such as statsmodels and the R ecosystem
have. See
[Numerical verification](#numerical-verification) for how estimates are
checked. For published research or other important analyses, we recommend
cross-checking results against a trusted, established package.

Before 1.0, breaking changes may be introduced in minor version releases,
not just major ones.

## Attribution and Rights

econometricsmodels is an independent project. It is not affiliated with or
endorsed by any of the software projects, authors or publishers named in its
documentation. Product and package names belong to their respective owners.

- **Reference implementations.** statsmodels, linearmodels, the R packages and
  other software named in the documentation are used to check numerical
  results. Their source code is not included in this package, and each remains
  under its own license.
- **Data.** Some tests load datasets that accompany J. M. Wooldridge's
  *Introductory Econometrics* through the third-party `wooldridge` package.
  The datasets are not included in this repository or in the distributed
  packages; only values computed from them are stored. Rights to the data
  remain with their original owners.
- **Published tables.** The Stock-Yogo critical values are transcribed from
  Tables 1 and 2 of Stock and Yogo, NBER Technical Working Paper 284.
- **Dependencies.** The licenses of the Rust crates compiled into the package
  are listed in `THIRD-PARTY-LICENSES.html`, shipped with each distribution.

If you hold rights to any material here and believe that it is used or
credited incorrectly, please open a
[GitHub issue](https://github.com/masahiroyecon1997dev/econometricsmodels/issues).
It will be reviewed, and corrected or removed where appropriate.

## Documentation / Links

- [Documentation](https://masahiroyecon1997dev.github.io/econometricsmodels/) — usage guides and full API reference
- [PyPI](https://pypi.org/project/econometricsmodels/)
- [GitHub Issues](https://github.com/masahiroyecon1997dev/econometricsmodels/issues) — bug reports, feature requests, roadmap status
- [Contributing](https://github.com/masahiroyecon1997dev/econometricsmodels/blob/main/CONTRIBUTING.md) — how to report bugs and propose methods (issues welcome; pull requests cannot be reviewed)
- [Changelog](https://github.com/masahiroyecon1997dev/econometricsmodels/blob/main/CHANGELOG.md)
- [License](https://github.com/masahiroyecon1997dev/econometricsmodels/blob/main/LICENSE) — MIT
