# ghqCpp (development)

- Add a C++ utility for numerical Jacobians. Use it to compare adaptive
  Gauss-Hermite quadrature derivatives with finite differences at selected
  points.

# ghqCpp 0.1.0

- Provide C++ headers for fixed and adaptive Gauss-Hermite quadrature.
  Other R packages can use the headers through `LinkingTo`.
- Run the C++ tests during `R CMD check`. The tests include comparisons
  with direct Monte Carlo estimates.
- Keep each scratch memory guard in a named variable. The guard cannot
  be copied. The compiler can warn if you discard it.
- Remove the bivariate normal examples and the bundled Fortran routine.
  Keep the standalone normal quantile implementation.
