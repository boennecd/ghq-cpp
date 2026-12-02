# ghqCpp 0.1.0

- Use `genz_keister(dimension, level)` for a reusable nested normal-weight
  quadrature rule. Choose levels 1 through 16 for fixed or adaptive integration.
- Mixed multinomial logit gradient evaluation now processes adjacent points
  together and reuses the output buffer.

- Use `prepared_smolyak` to combine repeated nodes and reuse a sparse grid
  across integrations of the same dimension.
- Supply Hermite rules of orders 1 through k to `ghq()` to use Gaussian
  Smolyak quadrature. The vignette compares runtime and likelihood error
  for fixed and adaptive tensor and sparse rules.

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
- Keep each scratch memory guard in a named variable. The guard cannot
  be copied. The compiler can warn if you discard it.
- Remove the bivariate normal examples and the bundled Fortran routine.
  Keep the standalone normal quantile implementation.
