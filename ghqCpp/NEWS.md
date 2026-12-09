# ghqCpp 0.1.0

- Use `genz_keister(dimension, level)` for a reusable nested normal-weight
  quadrature rule. Choose levels 1 through 16 for fixed or adaptive integration.
- Preparing a Genz–Keister grid now writes sign variants in batches and computes
  only the final weight needed at each leaf.
- Use `cached_genz_keister()` to share prepared grids across workers. Call
  `clear_genz_keister_cache()` to release the cache’s ownership.
- Mixed multinomial logit gradient evaluation now processes adjacent points
  together and reuses the output buffer.

- Benchmark mixed-logit gradients at a fixed accuracy and compare the pointer
  and Armadillo interfaces on the same mixed-probit integral in the vignette.
- Add checked Armadillo functions for existing quadrature problems. Derive from
  `arma_problem` to define callbacks that take read-only Armadillo views and
  return their results.
- Provide C++ headers for fixed and adaptive Gauss-Hermite quadrature.
  Other R packages can use the headers through `LinkingTo`.
- Add a C++ utility for numerical Jacobians. Use it to compare adaptive
  Gauss-Hermite quadrature derivatives with finite differences at selected
  points.
- Run the C++ tests during `R CMD check`. The tests include comparisons
  with direct Monte Carlo estimates.
- Built-in integrands, adaptive fitting, derivative checks and R entry points
  now use lexical scratch scopes. Legacy mark functions retain their existing
  behavior for downstream C++ callers.
- Tensor and sparse integration now release scratch on scope exit and restore
  the caller’s allocation position, including when a callback throws.
- Keep each scratch memory guard in a named variable. The guard cannot
  be copied. The compiler can warn if you discard it.
- Remove the bivariate normal examples and the bundled Fortran routine.
  Keep the standalone normal quantile implementation.
