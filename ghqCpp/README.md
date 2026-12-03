ghqCpp
================

<!-- Generated from vignettes/ghqCpp.Rmd. Run Rscript tools/render-readme.R. -->

[![R-CMD-check](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/boennecd/ghq-cpp/actions/workflows/R-CMD-check.yaml)

ghqCpp provides C++ headers for fixed and adaptive Gauss-Hermite
quadrature. Use them to approximate the expectation of an integrand
under a multivariate normal distribution.

## Install

Install the development version from GitHub with `remotes`.

``` r
remotes::install_github(repo = "boennecd/ghq-cpp", subdir = "ghqCpp")
install.packages(pkgs = c("fastGHQuad", "microbenchmark"))
```

## Use the Armadillo interface

Derive from `arma_problem` to define callbacks with Armadillo vectors
and matrices. Each row of `points` contains one point. The callbacks
receive const views of the input buffers. Treat the views and their
aliases as read-only. Use them only during the call. Return owning
results by value.

Consider a cluster of four Poisson counts with three random effects.
Given $u \sim N(0, \Sigma)$, the counts are independent with means
$\exp(\eta_i + z_i^\top u)$. The marginal likelihood is the integral of
the product of the four conditional probabilities over $u$.

The vignette compiles the code with `Rcpp::sourceCpp()`. To try it
locally, save it as `poisson.cpp` and use a C++17 compiler and the R
package build tools for your platform.

``` cpp
// Request Fortran character lengths on older R versions.
#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif

#include <ghqCpp/ghq-armadillo.h>
#include <ghqCpp/rcpp-rule.h>
#include <ghqCpp/genz-keister.h>
#include <ghqCpp/derivative-check.h>

// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class poisson_cluster final : public ghqCpp::arma_problem {
  const arma::vec y, eta;
  const arma::mat Z;
  const double log_factorial;

public:
  poisson_cluster(const arma::vec &y, const arma::vec &eta, const arma::mat &Z)
    : y(y), eta(eta), Z(Z), log_factorial(arma::accu(arma::lgamma(y + 1))) {
    if (y.is_empty() || eta.n_elem != y.n_elem || Z.n_rows != y.n_elem)
      throw std::invalid_argument("Supply one offset and design row per count");
  }

  std::size_t n_vars() const override { return Z.n_cols; }
  std::size_t n_out() const override { return 1; }

protected:
  arma::mat eval(const arma::mat &points,
                 ghqCpp::simple_mem_stack<double> &) const override {
    arma::mat predictor = points * Z.t();
    predictor.each_row() += eta.t();
    return arma::exp(predictor * y - arma::sum(arma::exp(predictor), 1)
                     - log_factorial);
  }

  double log_integrand(const arma::vec &u,
                       ghqCpp::simple_mem_stack<double> &) const override {
    const arma::vec predictor = eta + Z * u;
    return arma::dot(y, predictor) - arma::accu(arma::exp(predictor))
      - log_factorial;
  }

  ghqCpp::log_integrand_gradient log_integrand_grad(
      const arma::vec &u, ghqCpp::simple_mem_stack<double> &) const override {
    const arma::vec predictor = eta + Z * u;
    const arma::vec mean = arma::exp(predictor);
    return {arma::dot(y, predictor) - arma::accu(mean) - log_factorial,
            Z.t() * (y - mean)};
  }

  arma::mat log_integrand_hess(
      const arma::vec &u, ghqCpp::simple_mem_stack<double> &) const override {
    const arma::vec mean = arma::exp(eta + Z * u);
    arma::mat weighted_Z = Z;
    weighted_Z.each_col() %= mean;
    return -Z.t() * weighted_Z;
  }
};

// [[Rcpp::export(rng = false)]]
double poisson_integral(const arma::vec &y, const arma::vec &eta,
                        const arma::mat &Z, const arma::mat &Sigma,
                        const Rcpp::List &rule, bool adaptive) {
  ghqCpp::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  const ghqCpp::rescale_problem<> problem(Sigma, cluster);
  auto integrate = [&](const ghqCpp::ghq_problem &model) {
    if (rule.containsElementNamed("gk_level")) {
      const auto grid = ghqCpp::genz_keister(model.n_vars(), Rcpp::as<int>(rule["gk_level"]));
      return ghqCpp::ghq(grid, model, workspace)[0];
    }
    return ghqCpp::integrate_r_rule(rule, model, workspace)[0];
  };
  if (adaptive) {
    const ghqCpp::adaptive_problem adapted(problem, workspace);
    return integrate(adapted);
  }
  return integrate(problem);
}

// [[Rcpp::export(rng = false)]]
bool check_poisson_derivatives(const arma::vec &y, const arma::vec &eta,
                               const arma::mat &Z, const arma::mat &Sigma) {
  ghqCpp::simple_mem_stack<double> workspace;
  const poisson_cluster cluster(y, eta, Z);
  const ghqCpp::rescale_problem<> problem(Sigma, cluster);
  const auto result =
    ghqCpp::check_adaptive_ghq(problem, {{0., 0., 0.}, {0.5, -0.4, 0.2}}, workspace);
  return result.passed();
}
```

For these deterministic functions, `rng = false` skips Rcpp’s RNG setup.

Compile the file from its directory in R.

``` r
Rcpp::sourceCpp(file = "poisson.cpp")
```

``` r
y <- c(0, 2, 1, 1)
Z <- cbind(intercept = 1, time = c(-1, -0.4, 0.35, 1), group = c(0, 1, 0, 1))
Sigma <- matrix(data = c(0.7, 0.16, -0.1,
                         0.16, 0.6, 0.09,
                         -0.1, 0.09, 0.45), nrow = 3)
eta <- log(x = c(0.9, 1, 1.1, 1)) - rowSums(x = (Z %*% Sigma) * Z) / 2
```

`rescale_problem` applies the covariance. `adaptive_problem` uses the
derivatives to find the mode and scale the rule around it.

Choose the grid and adaptation separately. Pass one Hermite rule for a
tensor grid. Supply nodes and weights for $\exp(-x^2)$.

For a nested sparse grid, pass `list(gk_level = k)` to this example. The
Genz–Keister rules extend earlier Hermite rules and share their nodes.
The package supplies the tables and evaluates each distinct point once.
Levels 1 through 16 use the smallest available one-dimensional rule
exact through degree $2k-1$. [Genz and Keister
(1996)](https://doi.org/10.1016/0377-0427(95)00232-4)

The tensor rule evaluates all $k^D$ combinations. The nested sparse grid
uses signed weights. A coarse grid can give a nonpositive likelihood
estimate. Check convergence before taking its logarithm.

``` r
cluster_likelihood <- function(rule, adaptive) {
  poisson_integral(y = y, eta = eta, Z = Z, Sigma = Sigma,
                   rule = rule, adaptive = adaptive)
}
tensor8 <- fastGHQuad::gaussHermiteData(n = 8L)
data.frame(
  grid = rep(x = c("Tensor", "Genz–Keister"), each = 2L),
  adaptive = rep(x = c(FALSE, TRUE), times = 2L),
  likelihood = c(cluster_likelihood(rule = tensor8, adaptive = FALSE),
                 cluster_likelihood(rule = tensor8, adaptive = TRUE),
                 cluster_likelihood(rule = list(gk_level = 8L), adaptive = FALSE),
                 cluster_likelihood(rule = list(gk_level = 8L), adaptive = TRUE))
)
```

    ##           grid adaptive  likelihood
    ## 1       Tensor    FALSE 0.003919389
    ## 2       Tensor     TRUE 0.003904998
    ## 3 Genz–Keister    FALSE 0.003935338
    ## 4 Genz–Keister     TRUE 0.003905705

To evaluate the integrand at specific points, use
`ghqCpp::eval(problem, points, workspace)`. The checked functions raise
`std::invalid_argument` for incompatible dimensions. The checked `ghq()`
overload accepts up to 512 variables to limit recursion. Use the pointer
interface when you need to avoid the wrapper’s allocations and copies.

## Check the adaptive derivatives

Compare the analytic derivatives against finite differences at two
points in the standardized random-effect coordinates. At each point, the
selected integrand output must be positive and finite.

``` r
check_poisson_derivatives(y = y, eta = eta, Z = Z, Sigma = Sigma)
```

    ## [1] TRUE

The call returns `TRUE` in R. If it returns `FALSE`, inspect
`result.failures` in the C++ function. Each failure records the point
and component indices, derivative order, and both values.

## Compare runtime and error

Use the adaptive rule with 64 nodes per dimension as the reference.
Check it against a fixed rule with 80 nodes per dimension before
comparing errors for smaller rules.

``` r
reference <- cluster_likelihood(
  rule = fastGHQuad::gaussHermiteData(n = 64L), adaptive = TRUE
)
reference_check <- cluster_likelihood(
  rule = fastGHQuad::gaussHermiteData(n = 80L), adaptive = FALSE
)
stopifnot(abs(x = reference - reference_check) < 1e-12)
```

`microbenchmark` reports elapsed time per call. Each point shows the
median of ten calls. Timing includes the R call, covariance setup, grid
traversal, and mode finding for adaptive quadrature. The Genz–Keister
timing includes preparation on every call. For repeated calls, keep the
grid as shown below. Generate the one-dimensional rules before timing.
Use the horizontal axis to compare accuracy at a given runtime. Points
at the reference discrepancy are unresolved.

``` r
settings <- expand.grid(grid = c("Tensor", "Genz–Keister"), adaptive = c(FALSE, TRUE),
                        stringsAsFactors = FALSE)
resolution <- max(abs(x = reference - reference_check),
                  .Machine$double.eps * abs(x = reference))
measure_setting <- function(grid, adaptive) {
  orders <- if (grid == "Tensor") c(2L, 4L, 8L, 16L, 32L) else c(2L, 4L, 6L, 8L, 12L)
  vapply(X = orders, FUN.VALUE = c(us = 0, error = 0), FUN = function(k) {
    rule <- switch(grid, Tensor = fastGHQuad::gaussHermiteData(n = k),
                   list(gk_level = k))
    value <- cluster_likelihood(rule = rule, adaptive = adaptive)
    timing <- microbenchmark::microbenchmark(
      cluster_likelihood(rule = rule, adaptive = adaptive), times = 10L)
    c(us = median(x = timing$time) / 1e3, error = abs(x = value - reference))
  })
}
results <- Map(f = measure_setting, grid = settings$grid, adaptive = settings$adaptive)
```

<img src="man/figures/README-speed-and-error-1.png" alt="Absolute Poisson likelihood error versus median runtime for fixed and adaptive tensor and Genz–Keister rules"  />

The plot uses selected levels. The signed sparse-grid error can rise on
refinement. On this cluster, adaptive Genz–Keister has absolute
likelihood error about $2.7 \times 10^{-8}$ at level 6 and
$6.9 \times 10^{-7}$ at level 8. A separate benchmark checks every level
from 1 through 16 against a finer tensor reference. At level 8 the
sparse rule uses 381 points. The tensor rule uses 512. Reusing the
sparse grid reduces runtime, but gives the same estimate. For absolute
error below $10^{-9}$, only the tensor rule met the target on this
fixture. See the [Poisson
benchmark](https://github.com/boennecd/ghq-cpp/blob/genz-keister/ghqCpp/benchmark/genz-keister-results/README.md#vignette-poisson-cluster).

## Use the pointer interface

Give `ghq_data` the nodes and weights for the weight function
$\exp(-x^2)$. Keep the arrays alive while you use the rule. The `ghq()`
function scales the rule for a standard normal distribution and uses the
same rule for each dimension.

For repeated Genz–Keister integrations, prepare the grid once. Reuse it
for problems of the same dimension. Each problem can use its own mode
and curvature.

``` cpp
#include <ghqCpp/genz-keister.h>

auto grid = ghqCpp::genz_keister(problem.n_vars(), 8);
auto result = ghqCpp::ghq(grid, problem, workspace);
```

When independent calls need the same grid, use the shared cache. It keys
grids by dimension, level, and batch size. Each worker keeps two recent
grid keys and weak references. A hit in either slot bypasses the map
mutex. Workers can share the same grid storage.

``` cpp
#include <ghqCpp/genz-keister-cache.h>

auto grid = ghqCpp::cached_genz_keister(problem.n_vars(), 8);
auto result = ghqCpp::ghq(*grid, problem, workspace);
ghqCpp::clear_genz_keister_cache();  // grid remains usable by this caller
```

For an OpenMP loop over one grid, acquire the handle before the loop and
use a separate workspace for each worker. Clear the cache when you
finish a series of calls and want to release its ownership. Other owners
keep their grids alive. The cache uses a 100 MB retention budget and
evicts the oldest inserted grids first. An oversized grid is returned
directly. Construction and active handles can use additional memory. The
cache is header-defined. Separately loaded libraries can have separate
instances. Call the release function from the same library that acquired
the grids.

To integrate $x_1^2 + x_2^2 + x_3^2$, put this code in
`second-moment.cpp`. The callback receives a column-major matrix with
one row per point and one column per variable. Write one column of
outputs per quantity you want to integrate.

``` cpp
#include <ghqCpp/ghq.h>

// [[Rcpp::depends(ghqCpp, psqn, RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

class squared final : public ghqCpp::ghq_problem {
public:
  std::size_t n_vars() const override { return 3; }
  std::size_t n_out() const override { return 1; }

  void eval(const double *points, std::size_t n_points, double *out,
            ghqCpp::simple_mem_stack<double> &) const override {
    for (std::size_t i = 0; i < n_points; ++i) {
      out[i] = 0.0;
      for (std::size_t j = 0; j < n_vars(); ++j) {
        const double x = points[i + j * n_points];
        out[i] += x * x;
      }
    }
  }
};

// [[Rcpp::export(rng = false)]]
double second_moment(const arma::vec &nodes, const arma::vec &weights) {
  if (nodes.is_empty() || nodes.n_elem != weights.n_elem)
    throw std::invalid_argument("Supply one weight per node");
  const ghqCpp::ghq_data rule{nodes.memptr(), weights.memptr(), nodes.n_elem};
  ghqCpp::simple_mem_stack<double> workspace;

  return ghqCpp::ghq(rule, squared{}, workspace)[0];
}
```

Compile the file, then call the exported function.

``` r
Rcpp::sourceCpp(file = "second-moment.cpp")
second_moment(nodes = tensor8$x, weights = tensor8$w)
```

The function `second_moment()` returns 3, the expected squared norm of a
three-dimensional standard normal vector.

Use `rescale_problem` for a centered normal distribution with a
covariance matrix. Use `rescale_shift_problem` to also supply a mean
vector. To use `adaptive_problem`, implement the log integrand, its
gradient, and its Hessian for the output that determines the adaptation.

## Try a built-in integrand from R

Reuse the eight-node rule and the three-dimensional covariance to
integrate a survival term with zero random-effect coefficients. The
result is $\exp(-1)$.

``` r
ghqCpp::expected_survival_term(
  eta = 0,
  ws = 1,
  M = matrix(data = 0, nrow = 1L, ncol = 3L),
  Sigma = Sigma,
  nodes = tensor8$x,
  weights = tensor8$w,
  use_adaptive = FALSE
)
```

    ## [1] 0.3678794

## Use the C++ headers in an R package

Copy the C++ files you tried with `sourceCpp()` into the package’s `src`
directory. Keep the `Rcpp::export` attributes.

Add the following fields to `DESCRIPTION`. Merge the dependencies with
the package’s existing entries.

```dcf
Imports: Rcpp
LinkingTo: ghqCpp, psqn, Rcpp, RcppArmadillo
SystemRequirements: C++17
```

Add the following settings to `src/Makevars` and to `src/Makevars.win`
if you use that file. Keep any existing compiler flags and libraries.

```make
CXX_STD = CXX17
PKG_CPPFLAGS = -DUSE_FC_LEN_T
PKG_LIBS = $(LAPACK_LIBS) $(BLAS_LIBS) $(FLIBS)
```

Add these lines to `NAMESPACE`. Replace `yourPackage` with the package
name in `DESCRIPTION`.

``` r
useDynLib(yourPackage, .registration = TRUE)
importFrom(Rcpp, sourceCpp)
```

Run `Rcpp::compileAttributes()` from the package root to generate the R
and C++ bindings. To make the examples available to users of your
package, add the exports for the functions you included.

``` r
export(poisson_integral)
export(check_poisson_derivatives)
export(second_moment)
```

If you use roxygen2, add the namespace directives and exports in roxygen
comments and regenerate `NAMESPACE`. Install the package to call the
exported functions from R.
