# Package development

- Put reusable C++ headers in `inst/include/ghqCpp`. Include them as
  `<ghqCpp/header.h>` from `src`.
- Put native tests in `src/test-*.cpp`. Use the Catch runner so that
  `R CMD check` runs the tests.
- Test quadrature against a direct Monte Carlo estimate of the same
  integrand. Use a fixed seed and enough samples to make the Monte Carlo
  standard error small. Estimate the quadrature error with a finer rule.
  Set the tolerance to the quadrature error plus a stated multiple of the
  Monte Carlo standard error. Check that the quadrature error is small.
- Edit `vignettes/ghqCpp.Rmd` to change the README. From the package root,
  run `Rscript tools/render-readme.R` to regenerate the README.

## C++ and R boundary

- Keep the C++ algorithms independent of the R runtime where possible.
  Keep Rcpp conversions, R API calls, and R-specific build code in the R layer.
- Put R-dependent numerical calls behind small adapters. Keep their interfaces
  independent of R types so that bindings for other languages can reuse the C++
  algorithms.
