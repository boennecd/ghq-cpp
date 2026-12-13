# Package development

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
- Edit `vignettes/quadLik.Rmd` to change the README. From the package root,
  run `Rscript tools/render-readme.R` to regenerate the README.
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

## Installed guide

Run the [fresh-agent regression](../AGENTS.md#test-the-installed-guide-with-a-fresh-agent)
when requested or when a change can affect custom likelihoods or the installed guide.
Keep the question and acceptance criteria outside the installed package.
