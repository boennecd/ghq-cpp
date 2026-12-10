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
- Sweep quadrature levels for every built-in integrand and the logit–probit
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

## Licensing

- The repository uses GNU GPL version 3 or later. The R package declares
  `GPL (>= 3)` in `DESCRIPTION`.
- Keep the original copyright and GPL version 2-or-later notice in
  `src/qnorm.c`. The bundled routine requires GPL terms for the combined code.
  GPLv3 is compatible with the Apache 2.0 license of the `psqn` headers.
- For a permissively licensed C++ core, keep `qnorm.c` outside the core or
  replace it with a compatible implementation. Review the remaining source
  and dependency licenses before choosing a license.

## Hermite rules

- Derive the Hermite rules from the orthonormal recurrence. Generate the
  tables with `tools/generate-hermite.cpp` when the solver changes.
