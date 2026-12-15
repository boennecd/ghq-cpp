# Package development

Paths are relative to the package root (`quadLik/`) unless stated otherwise.
The repository's `AGENTS.md` is a symlink to this file.

- Put reusable C++ headers in `inst/include/quadLik`. Include them as
  `<quadLik/header.h>` from `src`.
- Keep the integrand independent of the integration measure. Put Gaussian rules,
  covariance transformations, and mode adaptation in `quadLik::gaussian`.
  Include them from `<quadLik/gaussian/...>`.
- Put native tests in `src/test-*.cpp`. Use the Catch runner so that
  `R CMD check` runs the tests.
- Test quadrature against a direct Monte Carlo estimate of the same
  integrand. Use a fixed seed and enough samples to make the Monte Carlo
  standard error small. Estimate the quadrature error with a finer rule.
  Set the tolerance to the quadrature error plus a stated multiple of the
  Monte Carlo standard error. Check that the quadrature error is small.
- Sweep quadrature levels for every built-in integrand and the logit–Weibull
  product. Check values and gradients separately, with and without adaptation.
  Use a finer reference and record its discrepancy on refinement.
- Edit `vignettes/quadLik.Rmd` to change the README. From the repository
  root, run `Rscript create-vignette.R` to render `quadLik/inst/doc/quadLik.html`
  and the repository README. The script also generates `inst/quadLik.md`
  from the README for coding agents. Commit all three outputs so direct
  installations include them. R CMD build rebuilds the HTML vignette.
- In vignette examples, explain a choice of sample values only when it
  helps readers use the interface or interpret the result.
- List vignette `Rcpp::sourceCpp()` dependencies in `Suggests` if they
  appear only in `LinkingTo`. The vignette rebuild needs them at run time.

## Scratch workspace

- Own new scratch allocations with a named `simple_mem_stack<T>::scope`
  declared before the allocations. Each scope restores its own entry cursor.
- Establish a nested scope before invoking a callback that borrows live
  scratch buffers. Legacy external callbacks may rewind to the active mark.
  Keep the legacy guard and manual marks available for downstream C++ callers.

## Thread safety

- Keep the C++ core safe for concurrent calls, including calls from OpenMP
  workers. Give each worker its own mutable quadrature workspace.
- Share prepared grids as immutable data. Synchronize lookup, publication,
  and eviction in shared mutable caches. Keep a grid alive until every
  worker using it finishes.

## C++ and R boundary

- Keep the C++ algorithms independent of the R runtime where possible.
  Keep Rcpp conversions, R API calls, and R-specific build code in the R layer.
- Put R-dependent numerical calls behind small adapters. Keep their interfaces
  independent of R types so that bindings for other languages can reuse the C++
  algorithms.

## Armadillo interface

- Keep the pointer-based implementation as the core of the package.
  Always build the Armadillo interface on top of it.
- Give safety and ease of use priority in the Armadillo interface. Keep
  dimension checks, const input views, and results returned by value.
- Measure overhead before you optimize the Armadillo interface. Keep the
  pointer interface available for performance-sensitive code.

## Licensing and standalone builds

- License the headers under `inst/include/quadLik/` under Apache-2.0.
  Keep the license text in that directory and add an SPDX identifier to
  each header. Check the provenance and license of new code and data.
- Keep the package and R bindings under GPL-3.0-or-later. Put installed
  R adapters in `inst/include/quadLikR/` and include `<RcppArmadillo.h>`
  before the core headers in R translation units.
- Keep the core independent of R, Rcpp and RcppArmadillo. Use standalone
  Armadillo, BLAS and psqn headers without PSQN_W_LAPACK. Never include
  an R adapter from a core header.
- Extend `tools/standalone.cpp` when adding a public header. Run the
  standalone command in the README and the R package tests after changes
  to the core. Keep the two licensing scopes clear in the vignette.

## Hermite rules

- Derive the Hermite rules from the orthonormal recurrence. Generate the
  tables with `tools/generate-hermite.cpp` when the solver changes.

## Test the installed guide with a fresh agent

The installed guide in `inst/AGENTS.md` helps users approximate integrals.
Keep the question and acceptance criteria outside the installed package.

Run this regression when requested or when a change can affect the result.
Examples include changes to the guide, installation, public headers, quadrature,
covariance transformations, derivative checks or the vignette.

1. From the repository root, run `R CMD build quadLik`. Install the resulting
   tarball into a clean library with the package dependencies available.
   Verify that `system.file("AGENTS.md", package = "quadLik", mustWork = TRUE)`
   returns the installed guide. Check that the tarball excludes the developer
   instructions and the scripts in `tools/`.
2. Start a new subagent with cleared context (`fork_turns="none"` in Codex).
   Use an empty working directory outside the checkout. Pass **only** the
   question below, with the installed package path and Rscript path substituted.
   Do not send the guide, hints, this checklist, earlier code or test results.
3. Review the returned code. Use the interface below to run the independent
   checks in the agent's directory. Keep its solution and your adapter
   outside the checkout.
4. If a check fails, improve the general installed guidance. Rebuild and repeat
   with a new agent. Record the results and any limitations in the PR.

### Question

> Can you approximate the likelihood for my model in R so I can estimate
> beta and Sigma? I have independent clusters. Each cluster has a vector
> of random effects u drawn from N(0, Sigma). The effects can be correlated.
> Given u, observations are independent. Each observation is positive with
> probability sigmoid(x1' beta + z1' u) and zero otherwise. Positive values
> are exponential with rate exp(x2' beta + z2' u).
>
> Use the installed quadLik package at PACKAGE_PATH (Rscript is RSCRIPT_PATH).

### Developer checks

Do not give the agent the interface or the tests. After it finishes, adapt
its function names, data layout and parameter order as needed. Do not supply
missing derivatives or dimension reductions.

In the solution directory, provide `model.R` with `fit_terms(clusters, beta, Sigma)`.
Each cluster has `y`, `X1`, `X2`, `Z1` and `Z2` with one row per observation.
Return a list with scalar `logLik`, vector `gradient` and matrix `hessian`.
Use beta followed by `Sigma[lower.tri(x = Sigma, diag = TRUE)]` in column order.

Run `Rscript /path/to/checkout/quadLik/tools/check-agent.R` with the same library.

### Acceptance criteria

- Verify that the agent used the installed package. Require successful calls to
  `check_adaptive_derivatives()` and `check_extended_derivatives()`. Check the
  full likelihood Hessian, including covariance parameters, before and after
  integration. Inspect the results for several parameter vectors.
- Verify that the solution uses `quadLik::log_likelihood()` or
  `quadLik::add_log_likelihood()` on raw integrals. Check that the agent
  transforms each contribution once and sums in common parameter coordinates.
- Inspect the executed branches. This model has at most `2 m` predictor rows,
  or m plus the number of positive outcomes if unused rows are omitted.
  For fewer rows than random effects and full row rank, expect integration
  over `Z u` with covariance `Z Sigma Z'` for stacked Z.
  Check the handling of dependent rows. An equivalent smaller basis is valid.
  Check that the agent differentiates in predictor space when X has fewer
  rows than columns. Verify both Jacobians and their mixed Hessian block.
- Require the independent script to pass. It compares all entries with a direct
  three-dimensional tensor sum and finite differences of its log likelihood.
  It includes a mixed cluster, a positive singleton, dependent rows and a
  zero singleton. It also exercises each reduction separately. Confirm
  convergence under rule refinement.

### Optional simulation and parameter recovery

Expose an `order` argument in the adapter for adaptive Gauss-Hermite
quadrature. From the solution directory, run

```sh
Rscript /path/to/checkout/quadLik/tools/simulate-agent.R
```

The script simulates 40 samples of 600 clusters with six observations each.
Separate random intercepts affect the positive probability and the rate.
Each fit starts at the true coefficients and covariance. Check the convergence
count, the effect of increasing the order, and the bias relative to its
Monte Carlo standard error. Keep this study outside routine package checks.
