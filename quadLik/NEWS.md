# quadLik 0.1.0

- Find the guide for coding agents with `system.file("AGENTS.md", package = "quadLik")`.
  It covers fixed and adaptive quadrature for Gaussian expectations. For
  likelihoods, it shows how to reduce the integration dimension and check
  derivatives for fixed effects and a full covariance matrix.

- Replace `mixed_probit_example()`, `mixed_mult_logit_n_probit_term()` and
  `mixed_probit_term` with `mixed_weibull_example()`,
  `mixed_mult_logit_n_weibull_term()` and `mixed_weibull_term`. Supply one
  time, event indicator, log-scale offset and column of `Z` per observation.
  The cluster shares a positive shape and one vector of random effects.
  Use a matrix for `Z` even for one observation. Call `mixed_weibull_example_grad()`
  for a list with `value`, `eta`, `shape` and `Z`. Recompile downstream C++ code.

- Use `quadLik::gaussian::check_extended_derivatives()` to run the adaptive
  callback check and verify likelihood gradients and optional Hessians before
  and after integration at one parameter vector. The vignette checks
  several vectors.
- Use `quadLik::log_likelihood()` in C++ to transform an integrated likelihood
  and its derivatives to the log scale. Use `quadLik::add_log_likelihood()`
  to accumulate contributions from independent clusters.
  The Poisson vignette uses `nlminb()` to fit the intercept and slope for `x`.

- In R and C++, `hermite_rule()` returns standard normal nodes and
  probability weights that sum to one.

- The R integration functions now require `order`. Replace the `nodes` and
  `weights` arguments with the number of nodes per dimension. Use
  `hermite_rule(order = 16L)` to inspect a rule in R.
- In C++, pass `gaussian::hermite{order}` to `integrate()`. Orders 1 through 64 use
  tables. Larger orders share a cached rule.

- The package is now `quadLik`. Change `ghqCpp` to `quadLik` in R calls,
  `LinkingTo`, `Rcpp::depends`, C++ includes, and C++ namespace qualifiers.
  Recompile downstream packages after updating their sources.
- Include `<quadLik/quadrature.h>` or `<quadLik/quadrature-armadillo.h>`
  in place of `ghq.h` or `ghq-armadillo.h`. Use `integrand` for
  `ghq_problem`, `integrate()` for `ghq()`, and `quadLik::gaussian::hermite{order}` for
  `ghq_data`. Use `quadLik::gaussian::check_adaptive_derivatives()` for `check_adaptive_ghq()`.

- Replace `arma_problem` with `arma_integrand` and `combined_problem` with
  `quadLik::integrands::likelihood_product`. Fixed rules require only
  `n_vars()`, `n_out()`, and `eval()`. Log derivatives remain optional.
- Include Gaussian rule and transformation headers from `<quadLik/gaussian/>`.
  Pass an order to `gaussian::integrate_hermite()` or `list(order = n)` to
  `gaussian::integrate_hermite_r_rule()`. These interfaces replace the raw
  node and weight inputs.
- Pass `gaussian::genz_keister{level}` to build a temporary grid or
  `gaussian::genz_keister_cached{level}` to use the shared cache.
  Both infer the dimension from the integrand. To prepare a reusable grid,
  replace `genz_keister(dimension, level)` with
  `make_genz_keister_grid(dimension, level)` in `quadLik::gaussian`.
- Preparing a Genz–Keister grid now writes sign variants in batches and computes
  only the final weight needed at each leaf.
- Use `quadLik::gaussian::cached_genz_keister()` to share prepared grids across workers. Call
  `quadLik::gaussian::clear_genz_keister_cache()` to release the cache’s ownership.
- Mixed multinomial logit gradient evaluation now processes adjacent points
  together and reuses the output buffer.

- Benchmark mixed-logit gradients at a fixed accuracy and compare the pointer
  and Armadillo interfaces on the same conditional Weibull integral in the vignette.
- Add checked Armadillo functions for existing quadrature problems. Derive from
  `arma_integrand` to define callbacks that take read-only Armadillo views and
  return their results.
- Provide C++ headers for fixed and adaptive Gauss-Hermite quadrature.
  Other R packages can use the headers through `LinkingTo`.
- Add a C++ utility for numerical Jacobians. Use it to compare adaptive
  Gauss-Hermite quadrature derivatives with finite differences at selected
  points.
- Run the C++ tests during `R CMD check`. The tests include comparisons
  with direct Monte Carlo estimates.
- Tensor and sparse integration now release scratch on scope exit and restore
  the caller’s allocation position, including when a callback throws.
- Keep each scratch memory guard in a named variable. The guard cannot
  be copied. The compiler can warn if you discard it.
- Remove the bivariate normal examples and the bundled Fortran routine.
  Remove the unused normal quantile implementation.

- Use the C++ headers in `inst/include/quadLik/` under Apache-2.0.
  The R package and R adapters remain under GPL-3.0-or-later.
  In R code written in C++, include `<RcppArmadillo.h>` first. Change
  `<quadLik/gaussian/rcpp-rule.h>` to `<quadLikR/rcpp-rule.h>`.
