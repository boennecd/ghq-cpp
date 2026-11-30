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
