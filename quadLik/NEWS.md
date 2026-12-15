# quadLik 0.1.0

This is the first release of quadLik.

## Gaussian quadrature

- Compute Gaussian expectations with fixed or adaptive quadrature. Choose
  a tensor Gauss-Hermite rule or a Genz-Keister sparse grid.
- In R, use `hermite_rule(order = 16L)` to inspect the standard normal
  nodes and probability weights. The weights sum to one.
- Use the R examples for mixed multinomial logit, conditional Weibull,
  expected survival and joint logit-Weibull models.
- Open `vignette(topic = "quadLik", package = "quadLik")` to fit a Poisson
  mixed model and compare quadrature rules at a given accuracy.

## C++ interface

- Include `<quadLik.h>` in an R package. Define a custom integrand with
  `quadLik::integrand` or `quadLik::arma_integrand`. For fixed quadrature,
  implement `n_vars()`, `n_out()` and `eval()`.
- Use `quadLik::gaussian::hermite{order}` for tensor quadrature. Orders
  1 through 64 use tables. Larger orders share a cached rule.
- Use `quadLik::gaussian::genz_keister{level}` for a temporary grid or
  `quadLik::gaussian::genz_keister_cached{level}` to share a grid across
  workers. Give each worker its own workspace.
- Use `quadLik::gaussian::check_extended_derivatives()` to check the adaptive
  callbacks and verify likelihood gradients and optional Hessians before
  and after integration.
- Use `quadLik::log_likelihood()` to transform an integrated likelihood
  and its derivatives to the log scale. Use `quadLik::add_log_likelihood()`
  to sum contributions from independent clusters.
- Find the guide for coding agents with
  `system.file("AGENTS.md", package = "quadLik")`. It explains how to
  reduce the integration dimension and check covariance derivatives.
- The standalone C++ headers in `inst/include/quadLik/` use Apache License
  2.0. The R package and R adapters use GPL version 3 or later.
